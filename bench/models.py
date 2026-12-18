"""Pick the model: latency and pointing accuracy of each Gemini model on board screenshots."""
import asyncio
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import mss

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from skydive.commands import LineSplitter, parse  # noqa: E402
from skydive.frames import grab  # noqa: E402
from skydive.model import GeminiBackend  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def capture_boards(n):
    p = subprocess.Popen([sys.executable, str(ROOT / "bench" / "board.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    shots = []
    layout = None
    for line in p.stdout:
        ev = json.loads(line)
        if ev["ev"] == "layout":
            layout = ev["targets"]
        if ev["ev"] == "ready":
            break
    with mss.mss() as sct:
        for i in range(n):
            p.stdin.write(f"shuffle {500 + i}\n"); p.stdin.flush()
            while True:
                ev = json.loads(p.stdout.readline())
                if ev["ev"] == "layout":
                    layout = ev["targets"]
                    break
            time.sleep(0.5)
            shots.append((grab(sct, sct.monitors[1], i), layout))
    p.stdin.write("quit\n"); p.stdin.flush(); p.wait()
    return shots


async def trial(backend, frame, layout, label):
    image = frame.jpeg(backend.max_width)
    t0 = time.perf_counter(); first = None; text = ""
    split = LineSplitter()
    async for chunk in backend.stream(image, "image/jpeg", f"click the {label} button", [], frame):
        text += chunk
        if first is None and split.feed(chunk):
            first = time.perf_counter() - t0
    total = time.perf_counter() - t0
    cmd = next((c for c in (parse(l) for l in text.splitlines()) if c and c.kind == "CLICK"), None)
    hit = False
    if cmd:
        x = frame.left + cmd.point[0] * frame.width
        y = frame.top + cmd.point[1] * frame.height
        b = layout[label]
        hit = b[0] <= x <= b[2] and b[1] <= y <= b[3]
    return first or total, total, hit, text.strip().replace("\n", " | ")[:40]


async def main():
    models = sys.argv[1].split(",")
    resolutions = sys.argv[2].split(",") if len(sys.argv) > 2 else ["low"]
    shots = capture_boards(8)
    labels = "KDHBMJCE"
    for model in models:
        for res in resolutions:
            try:
                b = GeminiBackend(model, media_resolution=None if res == "default" else res)
                await b.warm()
                rows = []
                for (frame, layout), label in zip(shots, labels):
                    rows.append(await trial(b, frame, layout, label))
                    await asyncio.sleep(1.0)
                print(f"{model:24} res={res:7} first-line={statistics.median(r[0] for r in rows):.2f}s "
                      f"total={statistics.median(r[1] for r in rows):.2f}s hits={sum(r[2] for r in rows)}/{len(rows)} "
                      f"tokens_in/call={b.usage['input_tokens'] // max(b.usage['calls'], 1)}  e.g. {rows[0][3]!r}", flush=True)
            except Exception as e:
                print(f"{model:24} res={res:7} ERROR {str(e)[:160]}", flush=True)


asyncio.run(main())
