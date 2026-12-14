#!/usr/bin/env python3
"""Exercise tuning and cache reuse through a real CPU server on loopback."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
from urllib.request import build_opener, ProxyHandler, Request


@contextmanager
def server(binary, model, cache, *options):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [str(binary.resolve()), "--model-dir", str(model.resolve()), "--port", str(port),
               "--max-context", "512", "--tune-cache", str(cache), *options]

    def request(path, body=None, timeout=30):
        data = json.dumps(body).encode() if body is not None else None
        req = Request(f"http://127.0.0.1:{port}{path}", data=data,
                      headers={"Content-Type": "application/json"})
        with build_opener(ProxyHandler({})).open(req, timeout=timeout) as response:
            return json.load(response)

    with tempfile.TemporaryFile() as log:
        child = subprocess.Popen(command, stdout=log, stderr=log,
                                 env={**os.environ, "QWEN35_API_KEY": ""})
        try:
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                if child.poll() is not None:
                    log.seek(0)
                    raise RuntimeError(f"Server exited: {log.read().decode(errors='replace')}")
                try:
                    if request("/health", timeout=1)["status"] == "ok":
                        break
                except OSError:
                    time.sleep(.05)
            else:
                raise TimeoutError("Server failed to start")
            yield request("/v1/batch-config"), request
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


def sampled_chat(request):
    body = {"messages": [{"role": "user", "content": "Name three planets."}],
            "max_tokens": 6, "seed": 123, "temperature": 0.7, "top_k": 20, "top_p": 0.8}
    response = request("/v1/chat/completions", body)
    assert response["usage"]["completion_tokens"] > 0
    return response["choices"], response["usage"]


def check_chat(binary, model, cache):
    options = ("--residents", "2", "--batch-width", "2")
    with server(binary, model, cache, *options) as (cold, request):
        assert cold["profile"] == "latency" and cold["cache"] == "stored", cold
        assert 1 <= cold["threads"] <= cold["cpu_capacity"]
        assert cold["memory"]["estimated_bytes_per_request"] > cold["memory"]["kv_bytes_per_request"] > 0
        assert cold["topology"] and cold["placement"]["name"] and not cold["placement_failed"]
        cpus = cold["placement"]["cpus"]
        assert len(set(cpus)) == len(cpus)
        assert any(p["phase"] == "threads" and p["width"] == 1 and p["prompt_tokens"] > 4
                   and p["positions_per_second"] > 0 for p in cold["probes"]), cold
        reference = sampled_chat(request)
    with server(binary, model, cache, *options) as (warm, request):
        assert warm["cache"] == "hit", warm
        for key in ("profile", "threads", "placement", "residents", "batch_width",
                    "prefill_chunk", "prefill_requests", "probes", "chunk_probes"):
            assert warm[key] == cold[key], key
        assert sampled_chat(request) == reference
    with server(binary, model, cache, *options, "--tune-profile", "throughput") as (changed, _):
        assert changed["profile"] == "throughput" and changed["cache"] == "stored", changed
        assert changed["batch_width"] == 2 and any(
            p["width"] == 2 and p["batch_ticks"] > 0 for p in changed["probes"]), changed
    with server(binary, model, cache, *options, "--tune-profile", "decode") as (decode, request):
        assert decode["profile"] == "decode" and decode["cache"] == "stored", decode
        assert decode["batch_width"] == 2 and decode["probes"], decode
        best = None
        for probe in decode["probes"]:
            assert probe["phase"] == "threads" and probe["width"] == 1
            assert probe["cached_prefix_tokens"] == 0 and probe["decode_forwards"] == probe["outputs"] - 1
            assert probe["decode_tokens_per_second"] > 0
            if best is None or probe["decode_tokens_per_second"] > 1.03 * best["decode_tokens_per_second"]:
                best = probe
        assert decode["placement"]["name"] == best["placement"] and decode["threads"] == best["threads"]
        assert sampled_chat(request) == reference
    with server(binary, model, cache, *options, "--tune-profile", "prefill",
                "--prefix-cache", "off", "--tune-budget-ms", "12000") as (prefill, request):
        assert prefill["profile"] == "prefill" and prefill["probes"] and not prefill["placement_failed"]
        best = None
        for probe in prefill["probes"]:
            assert probe["width"] == 1 and probe["prompt_tokens"] == 512 and probe["outputs"] == 1
            assert probe["cached_prefix_tokens"] == 0 and probe["prefill_tokens_per_second"] > 0
            if best is None or probe["prefill_tokens_per_second"] > 1.03 * best["prefill_tokens_per_second"]:
                best = probe
        assert prefill["placement"]["name"] == best["placement"] and prefill["threads"] == best["threads"]
        assert sampled_chat(request) == reference
    with server(binary, model, cache, "--threads", "2", "--residents", "3", "--batch-width", "1",
                "--prefill-requests", "2", "--prefill-chunk", "64") as (manual, request):
        assert manual["threads"] == 2 and manual["residents"] == 3 and manual["batch_width"] == 1
        assert manual["prefill_requests"] == 2 and manual["prefill_chunk"] == 64
        assert not manual["probes"] and not manual["chunk_probes"] and not manual["placement"]["cpus"]
        assert sampled_chat(request) == reference
    print("Chat profiles, cache reuse, manual overrides and seeded sampling passed", flush=True)


def check_qev(binary, model):
    with server(binary, model, "off", "--threads", "8", "--residents", "2", "--tune-budget-ms", "8000",
                "--prefill-requests", "2", "--prefill-chunk", "128") as (tuning, request):
        assert tuning["profile"] == "decision" and tuning["cache"] == "off", tuning
        assert tuning["threads"] == 8 and tuning["prefill_requests"] == 2
        assert any(p["width"] == 2 and p["shared_prefill_ticks"] > 0
                   for p in tuning["probes"]), tuning
        fixtures = Path(__file__).resolve().parents[1] / "configs" / "qev-smoke.jsonl"
        cases = [json.loads(line) for line in fixtures.read_text(encoding="utf-8").splitlines()[:2]]

        def answer(case):
            body = {key: case[key] for key in ("state", "questions")}
            result = request("/v1/systemone", body)
            assert result["usage"]["output_tokens"] == 0
            return result["answers"]

        reference = list(map(answer, cases))
        with ThreadPoolExecutor(max_workers=2) as pool:
            assert list(pool.map(answer, cases)) == reference
    print("Decision profile, shared prefill and concurrent Qev answers passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--qev-model-dir", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as cache:
        check_chat(args.server, args.model_dir, cache)
    if args.qev_model_dir:
        check_qev(args.server, args.qev_model_dir)


if __name__ == "__main__":
    main()
