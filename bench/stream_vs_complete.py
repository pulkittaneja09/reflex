"""Is a streaming call slower to its first line than a plain call to its whole reply?

    python bench/stream_vs_complete.py <image.jpg> [rounds]
"""
import asyncio
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from skydive.model import GeminiBackend, load_env  # noqa: E402


async def main():
    load_env()
    image = Path(sys.argv[1]).read_bytes()
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    b = GeminiBackend(None)
    await b.warm()
    res = {"complete (whole reply)": [], "stream (first chunk)": [], "stream (whole reply)": []}
    for _ in range(rounds):
        t = time.perf_counter()
        await b.complete(image, "image/jpeg", "click the K button", [])
        res["complete (whole reply)"].append(time.perf_counter() - t)
        await asyncio.sleep(1.5)
        t = time.perf_counter()
        first = None
        async for _chunk in b.stream(image, "image/jpeg", "click the K button", []):
            first = first or time.perf_counter() - t
        res["stream (first chunk)"].append(first)
        res["stream (whole reply)"].append(time.perf_counter() - t)
        await asyncio.sleep(1.5)
    for k, xs in res.items():
        print(f"{k:24} median {statistics.median(xs):.2f}s  min {min(xs):.2f}s  max {max(xs):.2f}s")


asyncio.run(main())
