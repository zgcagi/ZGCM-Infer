"""Standalone serving benchmark harness for ZGCM-Infer vLLM servers.

Uses only the Python standard library. Measures:
  - Cold-prefix prefill TTFT & TPOT scaling (e.g. 2K -> 128K input tokens)
  - Closed-loop concurrent throughput, P50/P95 TTFT, and per-user TPOT interactivity
  - CoT long-output workloads with Prometheus /metrics preemption tracking
  - Optional continuous nvidia-smi peak VRAM verification
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import subprocess
from threading import Barrier, Event, Thread
import time
from urllib.request import ProxyHandler, Request, build_opener


OPENER = build_opener(ProxyHandler({}))

SUITES: dict[str, dict] = {
    "prefill": {
        "prefill_lengths": [2048, 8192, 16384, 32768, 65536, 131072],
        "prefill_osl": 32,
        "sweeps": [],
    },
    "single_80g": {
        "prefill_lengths": [2048, 8192, 16384, 32768, 65536, 131072],
        "prefill_osl": 32,
        "sweeps": [
            {"name": "short_128_256", "isl": 128, "osl": 256, "concurrencies": [1, 32, 64, 128, 192, 256]},
            {"name": "medium_1k_512", "isl": 1024, "osl": 512, "concurrencies": [32, 64, 128, 192, 256]},
            {"name": "cot_4k_1024", "isl": 4096, "osl": 1024, "concurrencies": [32, 64, 96]},
            {"name": "cot_8k_1024", "isl": 8192, "osl": 1024, "concurrencies": [32, 48]},
            {"name": "cot_16k_1024", "isl": 16384, "osl": 1024, "concurrencies": [16, 32]},
        ],
    },

}


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    ordered = sorted(vals)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * p))))
    return ordered[idx]


def http_json(url: str, headers: dict[str, str], payload: dict | None = None, timeout: float = 600.0):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def scrape_preemptions(base: str, headers: dict[str, str]) -> float:
    try:
        req = Request(f"{base}/metrics", headers=headers, method="GET")
        with OPENER.open(req, timeout=5) as resp:
            txt = resp.read().decode("utf-8", "replace")
        total = 0.0
        found = False
        for line in txt.splitlines():
            if line.startswith("#"):
                continue
            if "num_preemptions_total" in line:
                total += float(line.strip().split()[-1])
                found = True
        return total if found else -1.0
    except Exception:
        return -1.0


def get_vocab(base: str, model: str, headers: dict[str, str]) -> list[int]:
    words = (
        " blue green yellow red brown black white gray sky river house table"
        " bird stone cloud tree hill wind rain snow star moon sun lake"
    )
    res = http_json(
        f"{base}/tokenize",
        headers,
        {"model": model, "add_special_tokens": False, "prompt": words},
        timeout=30,
    )
    tokens = [int(t) for t in res.get("tokens", []) if int(t) > 10]
    if len(tokens) < 8:
        raise RuntimeError(f"Unexpected /tokenize output: {res}")
    return tokens


def build_unique_prompt(vocab: list[int], length: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    return [vocab[rng.randrange(len(vocab))] for _ in range(length)]


def stream_completion(
    base: str,
    model: str,
    headers: dict[str, str],
    prompt_ids: list[int],
    max_tokens: int,
    timeout: float = 600.0,
) -> dict:
    payload = {
        "model": model,
        "prompt": prompt_ids,
        "max_tokens": max_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = Request(
        f"{base}/v1/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    t_start = time.monotonic()
    t_first = None
    t_last = None
    usage = None
    done = False
    with OPENER.open(req, timeout=timeout) as resp:
        for line in resp:
            if not line.startswith(b"data: "):
                continue
            chunk = line[6:].strip()
            if chunk == b"[DONE]":
                done = True
                break
            ev = json.loads(chunk)
            now = time.monotonic()
            choices = ev.get("choices") or []
            if any(c.get("text") for c in choices):
                if t_first is None:
                    t_first = now
                t_last = now
            if ev.get("usage"):
                usage = ev["usage"]
    t_end = time.monotonic()
    if not (done and t_first is not None and usage):
        raise RuntimeError(f"Incomplete stream: done={done}, usage={usage}")
    pt = int(usage["prompt_tokens"])
    ct = int(usage["completion_tokens"])
    if pt != len(prompt_ids) or ct != max_tokens:
        raise RuntimeError(f"Token mismatch: got ({pt}, {ct}) expected ({len(prompt_ids)}, {max_tokens})")
    ttft_s = t_first - t_start
    decode_s = max(1e-6, t_last - t_first)
    tpot_ms = (decode_s * 1000.0) / max(1, ct - 1)
    return {
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "ttft_s": ttft_s,
        "tpot_ms": tpot_ms,
        "interactivity_tok_s": 1000.0 / tpot_ms if tpot_ms > 0 else 0.0,
        "e2e_s": t_end - t_start,
    }


def run_concurrent_batch(
    base: str,
    model: str,
    headers: dict[str, str],
    vocab: list[int],
    isl: int,
    osl: int,
    concurrency: int,
    seed_offset: int,
    timeout: float,
) -> dict:
    pre_before = scrape_preemptions(base, headers)
    prompts = [build_unique_prompt(vocab, isl, seed_offset + i) for i in range(concurrency)]
    barrier = Barrier(concurrency)
    results: list[dict] = []
    errors: list[str] = []

    def _worker(idx: int):
        barrier.wait()
        try:
            return stream_completion(base, model, headers, prompts[idx], osl, timeout=timeout), None
        except Exception as exc:
            return None, str(exc)

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for res, err in pool.map(_worker, range(concurrency)):
            if err is not None:
                errors.append(err)
            elif res is not None:
                results.append(res)
    wall_s = time.monotonic() - t0
    pre_after = scrape_preemptions(base, headers)

    out_tokens = sum(r["completion_tokens"] for r in results)
    in_tokens = sum(r["prompt_tokens"] for r in results)
    ttfts = [r["ttft_s"] for r in results]
    tpots = [r["tpot_ms"] for r in results]
    inter = [r["interactivity_tok_s"] for r in results]

    return {
        "isl": isl,
        "osl": osl,
        "concurrency": concurrency,
        "ok": len(results),
        "errors": len(errors),
        "sample_errors": errors[:5],
        "wall_s": round(wall_s, 4),
        "out_tok_s": round(out_tokens / max(1e-6, wall_s), 2),
        "total_tok_s": round((in_tokens + out_tokens) / max(1e-6, wall_s), 2),
        "ttft_p50_s": round(percentile(ttfts, 0.50), 4),
        "ttft_p95_s": round(percentile(ttfts, 0.95), 4),
        "tpot_p50_ms": round(percentile(tpots, 0.50), 3),
        "tpot_p95_ms": round(percentile(tpots, 0.95), 3),
        "interactivity_p50_tok_s": round(percentile(inter, 0.50), 2),
        "preemptions_delta": (
            round(pre_after - pre_before, 2) if pre_before >= 0 and pre_after >= 0 else None
        ),
    }


class VramMonitor:
    """Background nvidia-smi peak VRAM monitor (optional)."""

    def __init__(self, interval_s: float = 0.25):
        self.interval_s = interval_s
        self.stop_event = Event()
        self.peak_mib: list[int] = []
        self._thread: Thread | None = None

    def start(self) -> None:
        self._thread = Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=2,
                )
                vals = [int(x.strip()) for x in out.splitlines() if x.strip()]
                if not self.peak_mib:
                    self.peak_mib = vals
                else:
                    self.peak_mib = [max(a, b) for a, b in zip(self.peak_mib, vals)]
            except Exception:
                break
            self.stop_event.wait(self.interval_s)

    def stop(self) -> list[float]:
        self.stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        return [round(m / 1024.0, 2) for m in self.peak_mib]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Server base URL (without /v1)")
    parser.add_argument("--model", default="", help="Served model ID (auto-detected if omitted)")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    parser.add_argument("--suite", choices=sorted(SUITES), default="single_80g")
    parser.add_argument("--output", required=True, help="Output JSON report path")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--monitor-vram", action="store_true", help="Sample peak VRAM via nvidia-smi")
    args = parser.parse_args()

    base = args.base_url.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    headers = {"Content-Type": "application/json"}
    if args.api_key.strip():
        headers["Authorization"] = f"Bearer {args.api_key.strip()}"

    models_resp = http_json(f"{base}/v1/models", headers, timeout=30)
    model_ids = [m["id"] for m in models_resp.get("data", [])]
    if not model_ids:
        raise RuntimeError("No models returned by /v1/models")
    model = args.model or model_ids[0]
    vocab = get_vocab(base, model, headers)

    # Warmup with unique prompt to avoid prefix-cache artifacts.
    stream_completion(base, model, headers, build_unique_prompt(vocab, 256, 1), 32, timeout=args.timeout)

    vram_mon = VramMonitor() if args.monitor_vram else None
    if vram_mon:
        vram_mon.start()

    spec = SUITES[args.suite]
    report: dict = {
        "suite": args.suite,
        "model": model,
        "base_url": base,
        "prefill": [],
        "sweeps": {},
    }

    seed = 1000
    for isl in spec["prefill_lengths"]:
        res = stream_completion(
            base,
            model,
            headers,
            build_unique_prompt(vocab, isl, seed),
            spec["prefill_osl"],
            timeout=args.timeout,
        )
        seed += 10
        row = {
            "isl": isl,
            "osl": spec["prefill_osl"],
            "ttft_s": round(res["ttft_s"], 4),
            "tpot_ms": round(res["tpot_ms"], 3),
            "e2e_s": round(res["e2e_s"], 4),
        }
        report["prefill"].append(row)
        print(f"[prefill] isl={isl:6d} ttft={row['ttft_s']:7.3f}s tpot={row['tpot_ms']:6.2f}ms", flush=True)

    for sw in spec["sweeps"]:
        rows = []
        for conc in sw["concurrencies"]:
            row = run_concurrent_batch(
                base,
                model,
                headers,
                vocab,
                sw["isl"],
                sw["osl"],
                conc,
                seed_offset=seed,
                timeout=args.timeout,
            )
            seed += conc + 100
            rows.append(row)
            print(
                f"[{sw['name']}] C={conc:4d} out={row['out_tok_s']:8.1f} tok/s "
                f"ttft_p95={row['ttft_p95_s']:6.2f}s tpot_p50={row['tpot_p50_ms']:6.2f}ms "
                f"preempt={row['preemptions_delta']} err={row['errors']}",
                flush=True,
            )
        report["sweeps"][sw["name"]] = rows

    if vram_mon:
        report["peak_vram_gib_per_gpu"] = vram_mon.stop()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved benchmark report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
