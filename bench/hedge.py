"""Does hedging cut the model's tail latency? One call vs. the first of two parallel calls
(on different API keys), on the same screenshot and instruction.

    python bench/hedge.py <image.jpg> [rounds]
"""
import asyncio
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from skydive.model import GeminiBackend, load_env  # noqa: E402


async def timed(backend, image):
    t = time.perf_counter()
    await backend.complete(image, "image/jpeg", "click the K button", [])
    return time.perf_counter() - t


async def main():
    load_env()
    image = Path(sys.argv[1]).read_bytes()
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    b = GeminiBackend(None)
    await b.warm()
    single, hedged = [], []
    for _ in range(rounds):
        single.append(await timed(b, image))
        await asyncio.sleep(1.5)
        tasks = [asyncio.create_task(timed(b, image)) for _ in range(2)]
        first, rest = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        hedged.append(first.pop().result())
        await asyncio.gather(*rest)
        await asyncio.sleep(1.5)
    q = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(p * len(xs)))]  # noqa: E731
    for name, xs in (("single", single), ("hedged x2", hedged)):
        print(f"{name:10} median {statistics.median(xs):.2f}s  p90 {q(xs, 0.9):.2f}s  max {max(xs):.2f}s  "
              f"all {' '.join(f'{x:.2f}' for x in xs)}")


asyncio.run(main())
