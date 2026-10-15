import argparse
import asyncio
import json
import time
from pathlib import Path

import httpx

from benchmarks.stream_bench import render, sampler

RESULTS = Path(__file__).parent / "results" / "ramp"


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, round(p / 100 * (len(xs) - 1)))] if xs else float("nan")


async def camera(client, stream_id, index, args, stop, frames, t0):
    n, start, sent = 0, time.perf_counter(), []

    async def send(data):
        began = time.perf_counter()
        try:
            response = await client.post(f"/streams/{stream_id}/frames", json={"data": data})
            if response.status_code == 503:
                outcome = "busy"
            elif response.status_code == 200:
                outcome = "kept" if response.json().get("kept") else "skipped"
            else:
                outcome = f"http{response.status_code}"
        except httpx.HTTPError:
            outcome = "failed"
        frames.append({"t": began - t0, "outcome": outcome, "ms": (time.perf_counter() - began) * 1000})

    while not stop.is_set():
        data = await asyncio.to_thread(render, index, n, args.size)
        sent.append(asyncio.create_task(send(data)))
        n += 1
        await asyncio.sleep(max(0.0, start + n / args.camera_fps - time.perf_counter()))
    await asyncio.gather(*sent)


async def asker(client, stream_id, args, stop, asks, t0):
    await asyncio.sleep(args.ask_every)
    while not stop.is_set():
        sent, first, error = time.perf_counter(), None, None
        body = {"prompt": "What is happening in these frames?", "max_tokens": args.max_tokens}
        try:
            async with client.stream("POST", f"/streams/{stream_id}/ask", json=body) as response:
                status = response.status_code
                async for line in response.aiter_lines():
                    if line.startswith("data: "):
                        event = json.loads(line[6:])
                        if "delta" in event and first is None:
                            first = time.perf_counter()
                        error = event.get("error", error)
        except httpx.HTTPError:
            status = "failed"
        asks.append({"t": sent - t0, "status": status, "error": error,
                     "ttft_ms": (first - sent) * 1000 if first else None})
        await asyncio.sleep(args.ask_every)


def summarize(step, start, end, frames, asks, samples, settle):
    window = lambda rows: [r for r in rows if start + settle <= r["t"] < end]
    fs, qs, ss = window(frames), window(asks), window(samples)
    seconds = end - start - settle
    count = lambda outcome: sum(f["outcome"] == outcome for f in fs)
    return {
        "streams": step,
        "frame_ms_p50": pct([f["ms"] for f in fs], 50), "frame_ms_p99": pct([f["ms"] for f in fs], 99),
        "kept_per_s": count("kept") / seconds, "busy_per_s": count("busy") / seconds,
        "failed": count("failed"),
        "max_waiting": max((s["waiting"] for s in ss), default=0),
        "max_backlog": max((s["prefetch_backlog"] for s in ss), default=0),
        "max_active_mb": max((s["active_mb"] for s in ss), default=0),
        "max_rss_mb": max((s["peak_rss_mb"] for s in ss), default=0),
        "stream_fps": ss[-1]["stream_fps"] if ss else None,
        "ask_ttft_p50": pct([q["ttft_ms"] for q in qs if q["ttft_ms"] is not None], 50),
        "asks": len(qs), "asks_busy": sum(q["status"] == 503 for q in qs),
        "asks_failed": sum(q["status"] == "failed" or q["error"] is not None for q in qs),
    }


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--steps", default="2,4,8,16")
    ap.add_argument("--hold", type=float, default=30)
    ap.add_argument("--settle", type=float, default=5)
    ap.add_argument("--camera-fps", type=float, default=30)
    ap.add_argument("--fps", type=float, default=10)
    ap.add_argument("--window", type=int, default=30)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--ask-every", type=float, default=5)
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--tag", default="ramp")
    args = ap.parse_args()

    steps = [int(s) for s in args.steps.split(",")]
    frames, asks, samples, stop, tasks, ids, bounds = [], [], [], asyncio.Event(), [], [], []
    limits = httpx.Limits(max_connections=1024)
    async with httpx.AsyncClient(base_url=args.url, timeout=30, limits=limits) as client:
        t0 = time.perf_counter()
        tasks.append(asyncio.create_task(sampler(client, stop, samples, t0, 0)))
        for step in steps:
            start = time.perf_counter() - t0
            while len(ids) < step:
                sid = (await client.post("/streams", json={"fps": args.fps, "window": args.window})).json()["stream_id"]
                tasks.append(asyncio.create_task(camera(client, sid, len(ids), args, stop, frames, t0)))
                tasks.append(asyncio.create_task(asker(client, sid, args, stop, asks, t0)))
                ids.append(sid)
            await asyncio.sleep(args.hold)
            bounds.append((step, start, time.perf_counter() - t0))
        stop.set()
        await asyncio.gather(*tasks)
        for sid in ids:
            await client.delete(f"/streams/{sid}")

    rows = [summarize(step, start, end, frames, asks, samples, args.settle) for step, start, end in bounds]
    print(f"\n{'streams':>7} {'frame p50/p99 ms':>17} {'kept/s':>7} {'503/s':>6} {'failed':>6} "
          f"{'wait':>5} {'backlog':>7} {'rss_mb':>7} {'fps':>5} {'ask ttft':>9} {'asks 503/err':>12}")
    for r in rows:
        print(f"{r['streams']:>7} {r['frame_ms_p50']:>8.0f}/{r['frame_ms_p99']:<8.0f} {r['kept_per_s']:>7.1f} "
              f"{r['busy_per_s']:>6.1f} {r['failed']:>6} {r['max_waiting']:>5} {r['max_backlog']:>7} "
              f"{r['max_rss_mb']:>7.0f} {r['stream_fps']:>5} {r['ask_ttft_p50']:>7.0f}ms "
              f"{r['asks_busy']:>5}/{r['asks_failed']:<6}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"{args.tag}.json"
    out.write_text(json.dumps({"config": vars(args), "steps": rows, "frames": frames, "asks": asks,
                               "samples": samples}, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    asyncio.run(main())
