// Exercise private projection dispatch with an independent dequantized oracle.
// Including the runtime TU avoids exposing its internal tensors as public API.
#include "../src/runtime/cpu_runtime.cpp"
#include <iostream>

namespace {
// Compare the head-major prefill path with the original token-major
// convolution, including the history consumed by the next chunk.
bool prefill_heads_match() {
  using namespace qwen35x;
  constexpr std::size_t width = 128, channels = 5 * width, stride = channels + 37;
  std::vector<float> input(131 * stride), weights(4 * channels), history(3 * channels);
  for (auto *v : {&input, &weights, &history})
    for (std::size_t i = 0; i < v->size(); ++i) (*v)[i] = std::sin(i * .037F);
  for (auto backend : {cpu::Q8_0Backend::scalar, cpu::Q8_0Backend::avx2, cpu::Q8_0Backend::auto_select}) {
    if (!cpu::q8_0_backend_available(backend)) continue;
    auto actual = history, expected = history;
    std::size_t ring = 2;
    for (std::size_t n : {128U, 131U, 1U}) {
      std::vector<float> rows(n * channels), head(n * width);
      CausalConvBatchCpuJob job{actual.data(), ring, input.data(), weights.data(),
                                nullptr, n, stride, channels, 4, backend};
      cpu::causal_conv1d_silu_f32(expected.data(), ring, input.data(), stride, weights.data(),
                                  rows.data(), n, channels, 4, 0, channels, backend);
      for (std::size_t c = 0; c < channels; c += width) {
        convolve_prefill_head(job, c, head.data());
        for (std::size_t i = 0; i < n; ++i)
          if (std::memcmp(head.data() + i * width, rows.data() + i * channels + c,
                          width * sizeof(float))) return false;
      }
      if (actual != expected) return false;
      ring = (ring + n) % 3;
    }
  }
  return true;
}

// Compare a grouped layer with the same keys and queries repeated for each
// value head. The parallel split crosses both projection and history ranges.
bool grouped_decode_matches() {
  using namespace qwen35x;
  constexpr int heads = 10, width = 128;
  auto dims = [](int keys) {
    RuntimeDims d;
    d.linear_kernel = 4;
    d.linear_num_k_heads = keys;
    d.linear_num_v_heads = heads;
    d.linear_head_k_dim = d.linear_head_v_dim = width;
    d.linear_q_dim = keys * width;
    d.linear_v_dim = heads * width;
    d.linear_conv_channels = 2 * d.linear_q_dim + d.linear_v_dim;
    return d;
  };
  const auto shared = dims(heads / 2), expanded = dims(heads);
  const auto size = [](const RuntimeDims &d) {
    return d.linear_conv_channels + d.linear_v_dim + 2 * heads;
  };
  auto make_layer = [](const RuntimeDims &d) {
    LayerWeights layer;
    layer.linear.norm.data.assign(width, 1.0F);
    layer.linear.ssm_a.assign(heads, -0.75F);
    layer.linear.dt_bias.data.assign(heads, 0.1F);
    for (int i = 0; i < d.linear_kernel; ++i) {
      auto &weights = layer.linear.conv1d_kernel_major;
      weights.insert(weights.end(), d.linear_conv_channels, 0.1F * (i + 1));
    }
    return layer;
  };
  const auto layer = make_layer(expanded), grouped = make_layer(shared);
  std::string error;
  auto ctx = make_cpu_execution_context(3, error);
  if (!ctx) return false;
  LinearAttentionState a, b;
  a.conv_state.resize(shared.conv_state_size());
  b.conv_state.resize(expanded.conv_state_size());
  a.recurrent_state.resize(shared.recurrent_state_size());
  b.recurrent_state.resize(expanded.recurrent_state_size());
  std::vector<float> input(size(shared)), repeated(size(expanded)), actual, expected;
  for (int step = 0; step < 5; ++step) {
    for (std::size_t i = 0; i < input.size(); ++i)
      input[i] = std::sin(i * 0.013F + step);
    for (int h = 0; h < 2 * heads; ++h)
      std::copy_n(input.data() + (h / 2) * width, width, repeated.data() + h * width);
    std::copy(input.begin() + 2 * shared.linear_q_dim, input.end(), repeated.begin() + 2 * expanded.linear_q_dim);
    if (!run_linear_attention_step(ctx.get(), grouped, shared, a, {}, actual, error, input, true) ||
        !run_linear_attention_step(nullptr, layer, expanded, b, {}, expected, error, repeated, true) ||
        actual != expected || a.recurrent_state != b.recurrent_state || a.conv_ring_index != b.conv_ring_index) {
      std::cerr << "Grouped decode mismatch at step " << step << ' ' << error << '\n';
      return false;
    }
  }
  return true;
}

bool normalized_gate_projection_matches() {
  using namespace qwen35x;
  constexpr std::size_t cols = 1024, body_rows = 32, gate_rows = 32;
  constexpr std::size_t stride = body_rows + gate_rows, blocks = cols / 32;
  constexpr float eps = 1.0e-6F;
  TensorData w;
  w.shape = {stride, cols};
  w.q4_dot4 = true;
  w.q4_nl = true;
  w.uses_q4_h128_transform = true;
  w.q4_h128_sign_seed = cpu::q4_h128_default_sign_seed;
  w.q4_h128_signs.resize(cols / 128);
  cpu::q4_h128_prepare_signs(w.q4_h128_signs.data(), w.q4_h128_signs.size(), w.q4_h128_sign_seed);
  w.q8_0_backend = cpu::Q8_0Backend::auto_select;
  w.packed_q4_0_blocks.resize(body_rows / 8 * blocks);
  for (std::size_t b = 0; b < w.packed_q4_0_blocks.size(); ++b) {
    auto &block = w.packed_q4_0_blocks[b];
    for (auto &scale : block.d) scale = 0x2810;
    for (std::size_t j = 0; j < sizeof(block.qs); ++j)
      block.qs[j] = static_cast<std::uint8_t>(31 * b + 53 * j);
  }
  std::vector<float> gates(gate_rows * cols);
  for (std::size_t i = 0; i < gates.size(); ++i)
    gates[i] = std::cos(static_cast<float>(i) * 0.071F);
  w.q8_gate_rows = gate_rows;
  w.q8_gate_blocks.resize(gate_rows * blocks);
  w.q8_gate_scales.resize(w.q8_gate_blocks.size());
  cpu::q8_0_quantize(gates.data(), w.q8_gate_blocks.data(), w.q8_gate_blocks.size(), w.q8_0_backend);
  cpu::q8_0_scales_to_f32(w.q8_gate_blocks.data(), w.q8_gate_scales.data(), w.q8_gate_blocks.size());
  TensorData norm;
  norm.shape = {cols};
  norm.data.resize(cols);
  for (std::size_t i = 0; i < cols; ++i)
    norm.data[i] = static_cast<float>(static_cast<int>(i % 41) - 20) / 32.0F;

  std::string error;
  auto context = make_cpu_execution_context(2, error);
  if (!context) { std::cerr << error << '\n'; return false; }
  TensorData packed_q8;
  packed_q8.shape = {gate_rows, cols};
  packed_q8.q8_0_backend = w.q8_0_backend;
  packed_q8.packed_q8_0_weights.resize(gate_rows / 8 * blocks);
  cpu::q8_dot4_pack_rows_8(w.q8_gate_blocks.data(), packed_q8.packed_q8_0_weights.data(),
                           gate_rows, blocks);
  auto check = [&](const TensorData &projection, std::size_t count, bool fused) {
    std::vector<float> input(count * cols), addend(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
      input[i] = std::sin(static_cast<float>(i) * 0.113F) * 3.0F;
      addend[i] = std::cos(static_cast<float>(i) * 0.027F);
    }
    for (bool residual_norm : {false, true}) {
      std::vector<float> sum(input.size()), normalized(input.size()), expected;
      if (residual_norm) cpu::add_f32(input.data(), addend.data(), sum.data(), sum.size());
      cpu::rms_norm_f32(residual_norm ? sum.data() : input.data(), norm.data.data(),
                        normalized.data(), count, cols, eps, 1.0F);
      if (!matmul_2d_quantized_batch(context.get(), projection, normalized, count, expected, error)) {
        std::cerr << error << '\n'; return false;
      }
      context->quantized_batch.clear();
      std::vector<float> scratch, actual, residual(input.size());
      if (!project_prefill_norm(context.get(), projection, input, norm, eps, count, cols, scratch,
                                actual, error, residual_norm ? &addend : nullptr,
                                residual_norm ? &residual : nullptr)) {
        std::cerr << error << '\n'; return false;
      }
      // The materialized path can produce identical answers while silently
      // discarding fusion for every complete tile when there is a tail.
      if (scratch.empty() != fused ||
          (fused && projection.q8_gate_rows &&
           context->quantized_batch.size() != (count % cpu::q8_0_packed_vectors) * blocks)) {
        std::cerr << "Unexpected prefill preparation path, tokens=" << count << '\n';
        return false;
      }
      if (actual.size() != count * static_cast<std::size_t>(projection.shape[0]) ||
          expected.size() != actual.size() ||
          std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)) != 0 ||
          (residual_norm && std::memcmp(residual.data(), sum.data(), sum.size() * sizeof(float)) != 0)) {
        std::cerr << "Normalized projection mismatch, tokens=" << count
                  << ", residual=" << residual_norm << '\n';
        return false;
      }
    }
    return true;
  };
  for (auto backend : {cpu::Q8_0Backend::auto_select, cpu::Q8_0Backend::avx_vnni,
                       cpu::Q8_0Backend::avx2}) {
    if (!cpu::q8_0_backend_available(backend)) continue;
    w.q8_0_backend = backend;
    for (std::size_t count : {31U, 32U, 33U, 34U, 35U, 36U, 125U, 126U, 127U}) {
      if (!check(w, count, count >= 32 && cpu::q8_0_backend_uses_avx_vnni(backend))) return false;
    }
  }
  w.q8_0_backend = cpu::Q8_0Backend::auto_select;
  w.shape[0] = body_rows;
  w.q8_gate_rows = 0;
  for (std::size_t count : {7U, 8U, 9U, 10U, 11U, 33U, 34U, 35U}) {
    if (!check(w, count, count >= 8)) return false;
    if (cpu::q8_dot4_backend_supported(packed_q8.q8_0_backend) &&
        !check(packed_q8, count, count >= 32 && cpu::q8_0_backend_uses_avx512(packed_q8.q8_0_backend)))
      return false;
  }
  return true;
}
}

int main() {
  for (int improvement : {-10, 0, 1, 10}) {
    qwen35x::CpuExecutionContext context;
    auto &choice = context.greedy_choice;
    for (unsigned i = 0; i < 20; ++i) {
      const bool alternate = i % 4 == 1 || i % 4 == 2;
      if (choice.settled() || choice.alternate() != alternate) return 40;
      context.observe_greedy_step(alternate ? 1 : 1000);
      if (choice.calls != i) return 42;
      context.observe_greedy_step(i == 3 || i == 6 ? 500 : 100 - (alternate ? improvement : 0));
    }
    if (!choice.settled() || choice.measure([](bool alt) { return alt; }) != (improvement > 1) ||
        choice.calls != 20) return 41;
    auto *panel = context.panel_choice(1024, 112, 128);
    if (!panel || panel->settled() || panel != context.panel_choice(1024, 112, 128) ||
        panel == context.panel_choice(1024, 112, 64)) return 43;
  }
  using namespace qwen35x;
  if (!prefill_heads_match()) return 16;
  CpuExecutionContext scratch;
  scratch.packed_activations(64).back().sums[0] = 123;
  if (!scratch.packed_activations(0).empty() || scratch.packed_activations(8).size() != 8 ||
      scratch.packed_activations(64).back().sums[0] != 123) return 17;
  if (!normalized_gate_projection_matches()) return 12;
  if (!grouped_decode_matches()) return 13;
  // Five tiles across three workers also split the 32 gate rows unevenly.
  constexpr std::size_t cols=128, main_rows=40, gates=32, blocks=cols/32;
  std::vector<float> source(main_rows*cols), gate_source(gates*cols);
  for (std::size_t i=0;i<source.size();++i) source[i]=std::sin(float(i)*.173F);
  for (std::size_t i=0;i<gate_source.size();++i) gate_source[i]=std::cos(float(i)*.071F);
  for (auto backend : {cpu::Q8_0Backend::scalar,cpu::Q8_0Backend::avx2,cpu::Q8_0Backend::auto_select}) {
    TensorData w;
    w.shape={main_rows+gates,cols}; w.q4_dot4=true;
    w.uses_q4_h128_transform=true; w.q4_h128_sign_seed=cpu::q4_h128_default_sign_seed;
    w.q8_0_backend=backend; w.q4_h128_signs.resize(1);
    cpu::q4_h128_prepare_signs(w.q4_h128_signs.data(),1,w.q4_h128_sign_seed);
    std::vector<cpu::Q4_0Block> canonical(main_rows*blocks);
    if (!cpu::q4_h128_quantize_matrix(source.data(),canonical.data(),main_rows,cols)) return 1;
    w.packed_q4_0_blocks.resize(main_rows/8*blocks);
    cpu::q4_dot4_pack_rows_8(canonical.data(),w.packed_q4_0_blocks.data(),main_rows,blocks);
    w.q8_gate_rows=gates; w.q8_gate_blocks.resize(gates*blocks);
    cpu::q8_0_quantize(gate_source.data(),w.q8_gate_blocks.data(),gates*blocks,cpu::Q8_0Backend::scalar);
    w.q8_gate_scales.resize(gates*blocks);
    cpu::q8_0_scales_to_f32(w.q8_gate_blocks.data(),w.q8_gate_scales.data(),gates*blocks);
    std::vector<float> q4_float(main_rows*cols),q8_float(gates*cols);
    cpu::q4_0_dequantize(canonical.data(),q4_float.data(),canonical.size(),cpu::Q8_0Backend::scalar);
    cpu::q8_0_dequantize(w.q8_gate_blocks.data(),q8_float.data(),gates*blocks,cpu::Q8_0Backend::scalar);
    for (int threads : {0,2,3}) {
      std::string error;
      auto context = threads ? make_cpu_execution_context(threads,error) : std::make_unique<CpuExecutionContext>();
      if (!context) return 2;
      for (std::size_t count : {1,2,3,4,5,16}) {
        std::vector<float> input(count*cols), output;
        for (std::size_t i=0;i<input.size();++i) input[i]=std::sin(float(i)*.113F)*3;
        if (!matmul_2d_quantized_batch(context.get(),w,input,count,output,error)) {
          std::cerr<<error; return 3;
        }
        if (output.size()!=count*(main_rows+gates)) return 4;
        for (std::size_t v=0;v<count;++v) {
          std::vector<cpu::Q8_0BlockX1> hinput(blocks);
          if (!prepare_q4_decode_activation(w,input.data()+v*cols,cols,hinput.data(),error)) return 5;
          std::vector<cpu::Q8_0Block> plain(blocks);
          std::vector<float> plain_float(cols);
          cpu::q8_0_quantize(input.data()+v*cols,plain.data(),blocks,backend);
          cpu::q8_0_dequantize(plain.data(),plain_float.data(),blocks,cpu::Q8_0Backend::scalar);
          for (std::size_t row=0;row<main_rows+gates;++row) {
            double expected=0, magnitude=0;
            for (std::size_t c=0;c<cols;++c) {
              const double product=row<main_rows
                ? double(q4_float[row*cols+c])*hinput[c/32].qs[c%32]*hinput[c/32].scales[0]
                : double(q8_float[(row-main_rows)*cols+c])*plain_float[c];
              expected+=product; magnitude+=std::abs(product);
            }
            if (std::abs(output[v*(main_rows+gates)+row]-expected)>1e-5*(1+magnitude)) {
              std::cerr<<"Mixed projection mismatch: "<<count<<" token "<<v<<" row "<<row; return 6;
            }
          }
          std::vector<float> one(input.begin()+v*cols,input.begin()+(v+1)*cols),single;
          if (!matvec_2d(context.get(),w,one,single,error)) return 7;
          std::vector<float> serial;
          if (!matvec_2d(nullptr,w,one,serial,error) || serial != single) return 14;
          for(std::size_t r=0;r<single.size();++r)
            if(std::abs(single[r]-output[v*single.size()+r])>1e-3F) return 8;
        }
      }
      // A Q8 head must use full logits for greedy selection, preserving penalties
      // and lowest-index ties rather than entering the packed-Q4-only shortcut.
      TensorData head;
      head.shape={gates,cols}; head.q8_0_backend=backend;
      head.q8_0_blocks=w.q8_gate_blocks; head.q8_0_scales=w.q8_gate_scales;
      std::vector<float> zero(cols,0),logits;
      std::vector<int> counts(gates,1);
      std::vector<CpuDecodeStage> stages;
      context->decode_stages = &stages;
      if (!matvec_2d(context.get(),head,zero,logits,error) || stages.size()!=1 ||
          stages[0].kind!="q8-matvec" || stages[0].rows!=gates || stages[0].columns!=cols ||
          stages[0].participants!=static_cast<std::size_t>(std::max(1,threads))) return 15;
      context->decode_stages = nullptr;
      int selected=-1;
      if (!greedy_q4_token(context.get(),head,zero,counts,1.05F,selected,error) || selected!=0) return 9;
      for(std::size_t c=0;c<cols;++c) zero[c]=std::sin(float(c)*.23F);
      if (!matvec_2d(context.get(),head,zero,logits,error) ||
          !greedy_q4_token(context.get(),head,zero,counts,1.05F,selected,error)) return 10;
      int expected=0;
      for(std::size_t i=0;i<logits.size();++i) logits[i]=logits[i]>0?logits[i]/1.05F:logits[i]*1.05F;
      for(std::size_t i=1;i<logits.size();++i) if(logits[i]>logits[expected]) expected=static_cast<int>(i);
      if(selected!=expected) return 11;
    }
  }
  std::cout<<"Mixed H128-Q4/identity-Q8 rows match the FP64 oracle for scalar/SIMD, batches and tails\n";
}
