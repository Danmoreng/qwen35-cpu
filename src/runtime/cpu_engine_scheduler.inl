// Included after CpuEngine::Impl and the direct execution methods.
bool CpuEngine::step(bool &progressed, std::string &error) {
  progressed = false;
  error.clear();
  auto &e = *impl_;
  if (!e.config.max_queued_requests || e.scheduling) {
    error = "step requires serving mode and a non-reentrant owner.";
    return false;
  }
  struct Guard {
    bool &value;
    explicit Guard(bool &v) : value(v) { value = true; }
    ~Guard() { value = false; }
  } guard(e.scheduling);
  std::size_t resident = 0;
  std::vector<CpuRequestId> queued_ids;
  for (auto &[id, s] : e.requests) {
    e.retire(*s);
    resident += s->resident;
    if (s->result.status == CpuRequestStatus::queued) queued_ids.push_back(id);
  }
  std::sort(queued_ids.begin(), queued_ids.end());
  std::size_t admitted = 0;
  for (auto queued : queued_ids) {
    if (resident >= e.config.max_resident_requests || admitted >= e.config.max_prefill_requests) break;
    if (!e.prefix_admissible(*e.requests.at(queued))) continue;
    ++admitted;
    ++resident;
    auto &s = *e.requests.at(queued);
    s.turn = e.next_turn++;
    s.result.queue_ms = elapsed_ms(s.arrival);
    s.resident = true; // Also makes partial allocations eligible for cleanup.
    bool ok = false;
    try {
      ok = e.activate(s, error);
    } catch (const std::bad_alloc &) {
      error = "Could not allocate admitted request state.";
    }
    progressed = true;
    if (!ok) {
      s.result.status = CpuRequestStatus::failed;
      s.result.error = error;
      e.retire(s);
      return false;
    }
  }
  // Enqueue on admission and requeue only the rows we run. Newer request IDs
  // must not keep an older runnable row waiting indefinitely for a wraparound.
  std::vector<std::pair<std::uint64_t, CpuRequestId>> prefill, decode;
  for (const auto &[id, s] : e.requests) {
    if (!e.output_ready(*s))
      continue;
    if (s->result.status == CpuRequestStatus::prefill)
      prefill.emplace_back(s->turn, id);
    if (s->result.status == CpuRequestStatus::decode)
      decode.emplace_back(s->turn, id);
  }
  if (prefill.empty() && decode.empty())
    return true;
  const bool do_decode =
      !decode.empty() && (prefill.empty() || e.prefer_decode);
  auto &ready = do_decode ? decode : prefill;
  std::sort(ready.begin(), ready.end());
  std::vector<CpuRequestId> work;
  if (do_decode) {
    const auto count = std::min(decode.size(), e.config.max_decode_batch_size);
    work.reserve(count);
    for (std::size_t i = 0; i < count; ++i)
      work.push_back(decode[i].second);
  } else {
    work.push_back(prefill.front().second);
    if (e.config.max_prefill_requests > 1 && e.short_readout(*e.requests.at(work.front())))
      for (const auto &[turn, id] : std::span(prefill).subspan(1)) {
        if (work.size() == e.config.max_prefill_requests) break;
        if (e.short_readout(*e.requests.at(id))) work.push_back(id);
      }
  }
  e.prefer_decode = !do_decode;
  progressed = true;
  bool ok = false;
  bool group_failure = false;
  try {
    if (do_decode) ok = advance_batch(work, error);
    else if (work.size() == 1) ok = advance(work.front(), error);
    else {
      ok = e.shared_prefill(work, error);
      group_failure = !ok; // Stateful segments cannot be retried after a partial forward.
    }
  } catch (const std::exception &exception) {
    error = exception.what();
    group_failure = true;
  }
  if (group_failure) {
    for (auto id : work) {
      auto &s = *e.requests.at(id);
      s.result.status = CpuRequestStatus::failed;
      s.result.error = error;
    }
  }
  for (auto id : work) {
    auto &s = *e.requests.at(id);
    s.turn = e.next_turn++;
    e.retire(s);
  }
  return ok;
}

bool CpuEngine::read_output(CpuRequestId id, std::size_t max_tokens,
                            std::vector<std::int32_t> &output,
                            std::string &error) {
  error.clear();
  if (!impl_->config.max_queued_requests) {
    error = "read_output requires serving mode.";
    return false;
  }
  const auto it = impl_->requests.find(id);
  if (it == impl_->requests.end()) {
    error = "Unknown request ID.";
    return false;
  }
  auto &s = *it->second;
  const auto count = std::min(max_tokens, Impl::confirmed(s) - s.consumed);
  output.insert(output.end(), s.result.output_tokens.begin() + s.consumed,
                s.result.output_tokens.begin() + s.consumed + count);
  s.consumed += count;
  return true;
}
