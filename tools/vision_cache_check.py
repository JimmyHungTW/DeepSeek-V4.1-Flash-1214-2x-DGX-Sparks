#!/usr/bin/env python3
"""Cross-image prefix KV caching check (0077 / TF_DSV41_VISION_CACHE=1): verifies multi-turn conversations
containing images resume past image spans, survive interleaved requests, handle 2048-row segment boundaries,
and invalidate strictly when an image at the same dimensions is swapped.

Usage: tools/vision_cache_check.py [--require-counter]   (API_URL / PORT / MODEL / API_KEY as in client.py).
Stdlib only.
"""
import base64
import json
import os
import struct
import sys
import time
import urllib.request
import zlib

sys.dont_write_bytecode = True           # no tools/__pycache__ from importing client
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # python3 -I does not add the script's folder
from client import MODEL, URL, open_url, prose  # noqa: E402


def make_shape_png(bg: tuple[int, int, int], fg: tuple[int, int, int], shape: str, w: int = 256, h: int = 256) -> str:
    """Build a synthetic RGB PNG with distinct geometry (circle, triangle, or cross) without external deps."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    rows = bytearray()
    cx, cy = w // 2, h // 2
    for y in range(h):
        rows.append(0)
        for x in range(w):
            hit = False
            if shape == "CIRCLE":
                hit = (x - cx) ** 2 + (y - cy) ** 2 <= (w // 3) ** 2
            elif shape == "TRIANGLE":
                if 40 <= y <= 216:
                    hw = int((y - 40) * 0.55)
                    hit = abs(x - cx) <= hw
            elif shape == "CROSS":
                hit = (104 <= x <= 152 and 40 <= y <= 216) or (104 <= y <= 152 and 40 <= x <= 216)
            rows.extend(fg if hit else bg)
    raw = zlib.compress(bytes(rows), level=1)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", raw) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def chat(messages: list) -> tuple[str, int, int | None, float]:
    body = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": 96,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    reply = json.load(open_url(req, 1800))
    usage = reply["usage"]
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached is None:
        cached = next((v for k, v in (reply.get("tensorfold") or {}).items()
                       if "cached" in k.lower() and isinstance(v, int) and not isinstance(v, bool)), None)
    text = (reply["choices"][0]["message"].get("content") or "").strip()
    return text, int(usage["prompt_tokens"]), int(cached) if cached is not None else None, time.time() - t0


def main() -> None:
    if "-h" in sys.argv or "--help" in sys.argv:
        print(__doc__)
        return
    require = "--require-counter" in sys.argv

    img_a = make_shape_png((220, 30, 30), (255, 255, 255), "CIRCLE")
    img_b = make_shape_png((30, 60, 220), (255, 255, 0), "TRIANGLE")
    img_c = make_shape_png((20, 180, 40), (0, 0, 0), "CROSS")

    run_id = f"{os.getpid()}-{time.time_ns()}"
    sys_msg = {"role": "system", "content": f"Run {run_id}. You inspect images accurately and answer briefly. Background notes:\n" + prose(9500, 303)}
    u0 = {
        "role": "user",
        "content": [
            {"type": "text", "text": "Image 1:"},
            {"type": "image_url", "image_url": {"url": img_a}},
            {"type": "text", "text": "Image 2:"},
            {"type": "image_url", "image_url": {"url": img_b}},
            {"type": "text", "text": "What shapes are shown in Image 1 and Image 2 (circle, triangle, or cross)? Reply in order concisely."},
        ],
    }

    conv = [sys_msg, u0]
    ans0, p0, c0, t0 = chat(conv)
    print(f"T0 (cold A=CIRCLE, B=TRIANGLE): prompt={p0}, cached={c0}, {t0:.2f}s | ans={ans0!r}")
    if c0 is None and require:
        print("vision_cache_check: NO COUNTER")
        sys.exit(2)
    if c0 is not None and c0 != 0:
        print(f"vision_cache_check: FAILED: expected cold cached=0, got {c0}")
        sys.exit(1)
    if "circle" not in ans0.lower() or "triangle" not in ans0.lower():
        print(f"vision_cache_check: FAILED: T0 wrong shapes: {ans0!r}")
        sys.exit(1)

    conv.append({"role": "assistant", "content": ans0})
    conv.append({"role": "user", "content": "Repeat just the shape of Image 2 in one word."})
    ans1, p1, c1, t1 = chat(conv)
    print(f"T1 (warm text after A+B):       prompt={p1}, cached={c1} ({(c1 / p1):.1%} if c1 is not None else 'n/a'), {t1:.2f}s | ans={ans1!r}"
          if c1 is None else f"T1 (warm text after A+B):       prompt={p1}, cached={c1} ({c1 / p1:.1%}), {t1:.2f}s | ans={ans1!r}")
    if "triangle" not in ans1.lower():
        print(f"vision_cache_check: FAILED: T1 wrong answer: {ans1!r}")
        sys.exit(1)
    if c1 is not None and c1 / p1 < 0.95:
        print(f"vision_cache_check: FAILED: T1 cache hit too low: {c1}/{p1}")
        sys.exit(1)

    sub_ans, sub_p, sub_c, sub_t = chat([
        {"role": "system", "content": "Answer in one short phrase."},
        {"role": "user", "content": "Sub-task: name two sorting algorithms."},
    ])
    print(f"Interleaved sub-task:           prompt={sub_p}, cached={sub_c}, {sub_t:.2f}s | ans={sub_ans!r}")

    conv.append({"role": "assistant", "content": ans1})
    conv.append({
        "role": "user",
        "content": [
            {"type": "text", "text": "Image 3:"},
            {"type": "image_url", "image_url": {"url": img_c}},
            {"type": "text", "text": "What shape is shown in Image 3 (circle, triangle, or cross)? Reply in one word."},
        ],
    })
    ans2, p2, c2, t2 = chat(conv)
    print(f"T2 (warm append C=CROSS):       prompt={p2}, cached={c2}, {t2:.2f}s | ans={ans2!r}"
          if c2 is None else f"T2 (warm append C=CROSS):       prompt={p2}, cached={c2} ({c2 / p2:.1%}), {t2:.2f}s | ans={ans2!r}")
    if "cross" not in ans2.lower():
        print(f"vision_cache_check: FAILED: T2 wrong shape: {ans2!r}")
        sys.exit(1)
    if c2 is not None and (c2 < p1 - 256 or c2 / p2 < 0.90):
        print(f"vision_cache_check: FAILED: T2 did not resume past A+B: cached={c2} vs p1={p1}, p2={p2}")
        sys.exit(1)

    conv.append({"role": "assistant", "content": ans2})
    conv.append({"role": "user", "content": "Reply with OK and nothing else."})
    ans3, p3, c3, t3 = chat(conv)
    print(f"T3 (warm text after A+B+C):     prompt={p3}, cached={c3}, {t3:.2f}s | ans={ans3!r}"
          if c3 is None else f"T3 (warm text after A+B+C):     prompt={p3}, cached={c3} ({c3 / p3:.1%}), {t3:.2f}s | ans={ans3!r}")
    if c3 is not None and c3 / p3 < 0.95:
        print(f"vision_cache_check: FAILED: T3 cache hit too low: {c3}/{p3}")
        sys.exit(1)

    u4_swap = {
        "role": "user",
        "content": [
            {"type": "text", "text": "Image 1:"},
            {"type": "image_url", "image_url": {"url": img_c}},
            {"type": "text", "text": "Image 2:"},
            {"type": "image_url", "image_url": {"url": img_b}},
            {"type": "text", "text": "What shapes are shown in Image 1 and Image 2 (circle, triangle, or cross)? Reply in order concisely."},
        ],
    }
    ans4, p4, c4, t4 = chat([sys_msg, u4_swap])
    print(f"T4 (swap A: CIRCLE->CROSS):     prompt={p4}, cached={c4}, {t4:.2f}s | ans={ans4!r}"
          if c4 is None else f"T4 (swap A: CIRCLE->CROSS):     prompt={p4}, cached={c4} ({c4 / p4:.1%}), {t4:.2f}s | ans={ans4!r}")
    if c4 is not None and c4 >= p0 - 400:
        print(f"vision_cache_check: FAILED: T4 cached past swapped image A: cached={c4} vs p0={p0}")
        sys.exit(1)
    if "cross" not in ans4.lower() or "triangle" not in ans4.lower() or "circle" in ans4.lower():
        print(f"vision_cache_check: FAILED: T4 stale shape leak: {ans4!r}")
        sys.exit(1)

    b_sys = {"role": "system", "content": f"Run {run_id}. Inspect the image after the notes:\n" + prose(2380, 404)}
    b_conv = [
        b_sys,
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": img_c}},
                {"type": "text", "text": "What shape is in this image (circle, triangle, or cross)? One word."},
            ],
        },
    ]
    ans5, p5, c5, t5 = chat(b_conv)
    print(f"T5a (2048-straddle cold CROSS): prompt={p5}, cached={c5}, {t5:.2f}s | ans={ans5!r}")
    if "cross" not in ans5.lower():
        print(f"vision_cache_check: FAILED: T5a wrong shape across 2048 boundary: {ans5!r}")
        sys.exit(1)

    b_conv.append({"role": "assistant", "content": ans5})
    b_conv.append({"role": "user", "content": "Reply with DONE and nothing else."})
    ans5b, p5b, c5b, t5b = chat(b_conv)
    print(f"T5b (2048-straddle warm):       prompt={p5b}, cached={c5b}, {t5b:.2f}s | ans={ans5b!r}"
          if c5b is None else f"T5b (2048-straddle warm):       prompt={p5b}, cached={c5b} ({c5b / p5b:.1%}), {t5b:.2f}s | ans={ans5b!r}")
    if c5b is not None and c5b / p5b < 0.90:
        print(f"vision_cache_check: FAILED: T5b cache hit too low across 2048 boundary: {c5b}/{p5b}")
        sys.exit(1)

    print("vision_cache_check: OK")


if __name__ == "__main__":
    main()
