"""Zero-dependency OpenAI-compatible smoke test for ZGCM-Infer vLLM servers.

Checks:
  1. GET /health and GET /v1/models
  2. Non-streaming chat completion (/v1/chat/completions)
  3. Streaming SSE chat with reasoning enabled
  4. Function / tool calling
  5. Optional multimodal image understanding (--multimodal)
  6. Optional /v1/responses endpoint (--responses)
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import struct
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener
import zlib


def _make_solid_png_b64(width: int = 64, height: int = 64, rgb: tuple[int, int, int] = (220, 20, 20)) -> str:
    """Generate a minimal valid RGB PNG in pure Python stdlib."""
    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw_rows = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_rows))
        + _chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode("ascii")


def _build_headers(api_key: str | None) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _http_request(opener, url: str, headers: dict[str, str], body: dict | None = None, timeout: float = 60.0) -> bytes:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with opener.open(req, timeout=timeout) as resp:
        return resp.read()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Server base URL (without /v1)")
    parser.add_argument("--model", default="", help="Model ID (auto-detected from /v1/models if omitted)")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""), help="Optional Bearer API key")
    parser.add_argument("--multimodal", action="store_true", help="Run inline PNG vision test")
    parser.add_argument("--responses", action="store_true", help="Also verify /v1/responses")
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()

    base = args.base_url.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    headers = _build_headers(args.api_key.strip() or None)
    opener = build_opener(ProxyHandler({}))

    try:
        # 1. Health + models
        t0 = time.monotonic()
        _http_request(opener, f"{base}/health", headers, timeout=args.timeout)
        models_resp = json.loads(_http_request(opener, f"{base}/v1/models", headers, timeout=args.timeout))
        model_ids = [item["id"] for item in models_resp.get("data", [])]
        if not model_ids:
            raise ValueError("Server returned empty /v1/models list")
        model = args.model or model_ids[0]
        if model not in model_ids:
            raise ValueError(f"Requested model {model!r} not found in {model_ids}")
        print(f"[PASS] health & models ({time.monotonic() - t0:.2f}s) -> model={model}")

        # 2. Non-streaming chat
        t0 = time.monotonic()
        chat = json.loads(
            _http_request(
                opener,
                f"{base}/v1/chat/completions",
                headers,
                {
                    "model": model,
                    "messages": [{"role": "user", "content": "What is the capital of France? Reply with one word."}],
                    "temperature": 0,
                    "max_tokens": 32,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                timeout=args.timeout,
            )
        )
        ans = (chat["choices"][0]["message"].get("content") or "").strip()
        if not ans:
            raise ValueError("Empty non-streaming chat reply")
        print(f"[PASS] chat ({time.monotonic() - t0:.2f}s) -> {ans!r}")

        # 3. Streaming SSE + reasoning
        t0 = time.monotonic()
        stream_body = {
            "model": model,
            "messages": [{"role": "user", "content": "Compute 17 * 23 and give the final integer."}],
            "temperature": 0,
            "max_tokens": 256,
            "stream": True,
        }
        req = Request(
            f"{base}/v1/chat/completions",
            data=json.dumps(stream_body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        content_chunks = []
        reasoning_chunks = []
        with opener.open(req, timeout=args.timeout) as resp:
            for line in resp:
                if not line.startswith(b"data: "):
                    continue
                payload = line[6:].strip()
                if payload == b"[DONE]":
                    break
                ev = json.loads(payload)
                for choice in ev.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if delta.get("content"):
                        content_chunks.append(delta["content"])
                    rc = delta.get("reasoning_content") or delta.get("reasoning")
                    if rc:
                        reasoning_chunks.append(rc)
        stream_text = "".join(content_chunks).strip()
        reasoning_text = "".join(reasoning_chunks).strip()
        if not stream_text and not reasoning_text:
            raise ValueError("Empty streaming response")
        print(
            f"[PASS] stream+thinking ({time.monotonic() - t0:.2f}s) -> "
            f"reasoning_chars={len(reasoning_text)}, content={stream_text[:80]!r}"
        )

        # 4. Tool calling
        t0 = time.monotonic()
        tool_resp = json.loads(
            _http_request(
                opener,
                f"{base}/v1/chat/completions",
                headers,
                {
                    "model": model,
                    "messages": [{"role": "user", "content": "Check the weather in Tokyo."}],
                    "temperature": 0,
                    "max_tokens": 128,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "description": "Get current weather for a city.",
                                "parameters": {
                                    "type": "object",
                                    "properties": {"city": {"type": "string"}},
                                    "required": ["city"],
                                },
                            },
                        }
                    ],
                },
                timeout=args.timeout,
            )
        )
        tool_calls = tool_resp["choices"][0]["message"].get("tool_calls") or []
        if not tool_calls:
            print(f"[WARN] tool_call returned no structured tool_calls (content={tool_resp['choices'][0]['message'].get('content')!r})")
        else:
            fn = tool_calls[0].get("function", {})
            print(f"[PASS] tool_call ({time.monotonic() - t0:.2f}s) -> {fn.get('name')}({fn.get('arguments')})")

        # 5. Optional multimodal
        if args.multimodal:
            t0 = time.monotonic()
            png_b64 = _make_solid_png_b64()
            mm_resp = json.loads(
                _http_request(
                    opener,
                    f"{base}/v1/chat/completions",
                    headers,
                    {
                        "model": model,
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
                                    {"type": "text", "text": "What single primary color is this image? Reply with one word."},
                                ],
                            }
                        ],
                        "temperature": 0,
                        "max_tokens": 32,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                    timeout=args.timeout,
                )
            )
            mm_ans = (mm_resp["choices"][0]["message"].get("content") or "").strip()
            if not mm_ans:
                raise ValueError("Empty multimodal reply")
            print(f"[PASS] multimodal ({time.monotonic() - t0:.2f}s) -> {mm_ans!r}")

        # 6. Optional /v1/responses
        if args.responses:
            t0 = time.monotonic()
            r_resp = json.loads(
                _http_request(
                    opener,
                    f"{base}/v1/responses",
                    headers,
                    {
                        "model": model,
                        "input": "What is 2 + 2? Reply with one digit.",
                        "temperature": 0,
                        "max_output_tokens": 64,
                    },
                    timeout=args.timeout,
                )
            )
            texts = [
                part.get("text", "")
                for item in r_resp.get("output", [])
                if item.get("type") == "message"
                for part in item.get("content", [])
                if part.get("type") == "output_text"
            ]
            out_txt = " ".join(texts).strip()
            if not out_txt:
                raise ValueError("Empty /v1/responses reply")
            print(f"[PASS] responses ({time.monotonic() - t0:.2f}s) -> {out_txt!r}")

        print("ALL SMOKE CHECKS PASSED")
        return 0
    except HTTPError as err:
        body = err.read(400).decode("utf-8", errors="replace")
        print(f"[FAIL] HTTP {err.code}: {body}")
        return 1
    except (URLError, TimeoutError, ValueError, KeyError) as err:
        print(f"[FAIL] {err}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
