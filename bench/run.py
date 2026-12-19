"""Benchmark the concurrent agent against the sequential loop on the test board.

    python bench/run.py --backend simulated          # free, repeatable
    python bench/run.py --backend gemini --trials 5  # the real model

Every trial drives the real screen, mouse and board. Keep hands off the mouse.
Instructions arrive the way speech does: words every `--word-gap` seconds as
partial transcripts, then a final transcript `--final-delay` seconds after the
last word (end-of-speech silence plus transcription). Latency is measured from the
last spoken word to the click landing on the board. `--typed` delivers the whole
instruction at once instead.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import sys

import mss
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pynput import mouse  # noqa: E402

from skydive.agent import ConcurrentAgent  # noqa: E402
from skydive.baseline import SequentialAgent  # noqa: E402
from skydive.clock import now  # noqa: E402
from skydive.executor import Device, Executor  # noqa: E402
from skydive.frames import LatestFrame, ScreenObserver  # noqa: E402
from skydive.intent import IntentBus  # noqa: E402
from skydive.model import GeminiBackend, SimulatedBackend  # noqa: E402

LABELS = "ABCDEFGHJKLM"


class Board:
    def __init__(self):
        self.clicks: list[dict] = []
        self.layouts: list[dict] = []

    async def start(self):
        self.proc = await asyncio.create_subprocess_exec(
            sys.executable, str(ROOT / "bench" / "board.py"),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
        self.ready = asyncio.Event()
        asyncio.create_task(self._read())
        await self.ready.wait()

    async def _read(self):
        async for line in self.proc.stdout:
            ev = json.loads(line)
            if ev["ev"] == "ready":
                self.ready.set()
            elif ev["ev"] == "click":
                self.clicks.append(ev)
            elif ev["ev"] == "layout":
                self.layouts.append(ev)

    async def send(self, cmd: str):
        self.proc.stdin.write((cmd + "\n").encode())
        await self.proc.stdin.drain()

    async def stop(self):
        await self.send("quit")
        await self.proc.wait()


def scenarios(rng: random.Random, kinds: list[str]):
    """(kind, spoken words, expected clicks in order, board action during the trial)."""
    for kind in kinds:
        a, b, c = rng.sample(LABELS, 3)
        if kind == "single":
            yield kind, f"click the {a} button".split(), [a], None
        elif kind == "chain":
            yield kind, f"click {a} then {b} then {c}".split(), [a, b, c], None
        elif kind == "moved":
            # The button jumps elsewhere at a random moment while the agent works on it.
            yield kind, f"click the {a} button".split(), [a], ("move", a, rng.uniform(0.2, 1.2))
        elif kind == "appear":
            # The button is hidden and shows up 2-6 s later; a clock ticks meanwhile.
            yield kind, f"click {a} when it appears".split(), [a], ("show", a, rng.uniform(2.0, 6.0))
        elif kind == "longwait":
            # Same, but the agent has to stay alert for 20 s: what does watching cost?
            yield kind, f"click {a} when it appears".split(), [a], ("show", a, 20.0)
        elif kind == "correction":
            yield kind, f"click {a} no {b}".split(), [b], None


async def deliver(intents: IntentBus, words: list[str], gap: float, final_delay: float, typed: bool,
                  pause_delay: float = 0.2) -> float:
    if typed:
        t = now()
        intents.update(" ".join(words), True, t)
        return t
    for i in range(1, len(words) + 1):
        intents.update(" ".join(words[:i]), False)
        if i < len(words):
            await asyncio.sleep(gap)
    t_end = now()
    # Speech to text notices a short silence first, and only later decides the turn is over.
    await asyncio.sleep(pause_delay)
    intents.update(" ".join(words), False, paused=True)
    await asyncio.sleep(final_delay - pause_delay)
    intents.update(" ".join(words), True, t_end)
    return t_end


def screen_capturable() -> bool:
    try:
        with mss.MSS() as sct:
            sct.grab({"left": 0, "top": 0, "width": 8, "height": 8})
        return True
    except Exception:
        return False


async def wait_for_screen():
    """A locked or sleeping screen cannot be captured; such trials would be junk."""
    if screen_capturable():
        return
    print("  screen locked or off: waiting to resume...", flush=True)
    while not screen_capturable():
        await asyncio.sleep(2)
    print("  screen back, resuming", flush=True)
    await asyncio.sleep(2)


async def run_agent(kind: str, args, trials: list) -> dict:
    loop = asyncio.get_running_loop()
    backend = SimulatedBackend(seed=1) if args.backend == "simulated" else GeminiBackend(args.model, max_width=args.width)
    await backend.warm()
    board = Board()
    await board.start()
    await asyncio.sleep(1.0)
    latest = LatestFrame(loop)
    observer = ScreenObserver(latest, fps=args.fps)
    observer.start()
    intents = IntentBus()
    device = Device()
    events: list[tuple] = []
    def log(ev, **kw):
        events.append((now(), ev, kw))
        if args.verbose:
            detail = kw["cmd"].raw if kw.get("cmd") else {k: v for k, v in kw.items() if k not in ("frame", "intent")}
            print(f"    {now():.3f} {ev} {detail}", flush=True)
    tasks = []
    if kind == "concurrent":
        executor = Executor(latest, intents, device, on_event=log)
        agent = ConcurrentAgent(backend, latest, intents, executor, image_width=args.width,
                                speculative=args.speculation, hedge=args.hedge, on_event=log)
        tasks = [asyncio.create_task(executor.run()), asyncio.create_task(agent.run())]
        busy = lambda: (not intents.goal_done) or executor.pending or agent._inflight  # noqa: E731
    else:
        agent = SequentialAgent(backend, intents, device, image_width=args.width, png=args.png, on_event=log)
        tasks = [asyncio.create_task(agent.run())]
        busy = lambda: not intents.goal_done  # noqa: E731
    results = []
    for i, (scenario, words, expected, action) in enumerate(trials):
        if i and args.gap:
            await asyncio.sleep(args.gap)  # stay under a free-tier requests-per-minute limit
        await wait_for_screen()
        await board.send(f"shuffle {1000 + i}")
        if action and action[0] == "show":
            await board.send(f"hide {action[1]}")
            await board.send("ticker on")
        mouse.Controller().position = (5, 5)
        await asyncio.sleep(0.6)
        n_clicks, calls_before, n_events = len(board.clicks), backend.usage["calls"], len(events)
        goal_before = intents.current.goal
        speak = asyncio.create_task(deliver(intents, words, args.word_gap, args.final_delay, args.typed, args.pause_delay))
        if action:
            # The board changes `action[2]` seconds after the user stops speaking.
            while not (intents.current.goal > goal_before and len(intents.current.key.split()) == len(words)):
                await asyncio.sleep(0.002)
            await asyncio.sleep(action[2])
            await board.send(f"{action[0]} {action[1]}")
            t_change = now()
        t_end = await speak
        if action and action[0] == "show":
            t_end = t_change  # latency counts from when the button appeared
        deadline = now() + args.timeout
        await asyncio.sleep(0.05)
        while busy() and now() < deadline:
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.3)
        await board.send("ticker off")
        clicks = board.clicks[n_clicks:]
        labels = [c["label"] for c in clicks]
        good = [c for c in clicks if c["label"] in expected]
        ok = [l for l in labels if l in expected] == expected and len(labels) == len(expected)
        last_needed = None
        if all(l in labels for l in expected):
            last_needed = max(next(c["t"] for c in clicks if c["label"] == l) for l in expected)
        trial_events = events[n_events:]
        results.append({
            "scenario": scenario, "words": " ".join(words), "expected": expected, "clicked": labels,
            "ok": ok, "wrong_clicks": len(clicks) - len(good),
            "first_click_s": clicks[0]["t"] - t_end if clicks else None,
            "first_correct_s": good[0]["t"] - t_end if good else None,
            "complete_s": last_needed - t_end if last_needed else None,
            "calls": backend.usage["calls"] - calls_before,
            "dropped": [e[2].get("reason") for e in trial_events if e[1] == "dropped"],
            "cancelled": sum(1 for e in trial_events if e[1] == "cancelled"),
            "timed_out": bool(busy()),
            "errors": [e[2].get("error") for e in trial_events if e[1] == "error"],
            "screen_ok": screen_capturable(),  # False: screen locked mid-trial, excluded from summary
        })
        r = results[-1]
        print(f"  {kind:10} {scenario:10} ok={str(ok):5} first={fmt(r['first_correct_s'])} "
              f"done={fmt(r['complete_s'])} calls={r['calls']} clicked={labels} dropped={r['dropped']}", flush=True)
        if busy():  # give up on a stuck goal before the next trial
            intents.mark_done(intents.current.goal)
            await asyncio.sleep(1.0)
    observer.stop()
    for t in tasks:
        t.cancel()
    await board.stop()
    return {"agent": kind, "trials": results, "capture": dict(latest.stats), "usage": backend.usage}


def fmt(v):
    return f"{v:5.2f}s" if v is not None else "  -   "


def summarize(runs: list[dict]) -> str:
    lines = ["| agent | scenario | success | first correct click (median) | task done (median) | wrong clicks | model calls / task |",
             "|---|---|---|---|---|---|---|"]
    for run in runs:
        by = {}
        for r in run["trials"]:
            if not r.get("screen_ok", True):
                continue
            by.setdefault(r["scenario"], []).append(r)
        for scenario, rs in by.items():
            med = lambda k: statistics.median([r[k] for r in rs if r[k] is not None]) if any(r[k] is not None for r in rs) else None  # noqa: E731
            lines.append(f"| {run['agent']} | {scenario} | {sum(r['ok'] for r in rs)}/{len(rs)} | {fmt(med('first_correct_s'))} | "
                         f"{fmt(med('complete_s'))} | {sum(r['wrong_clicks'] for r in rs)} | {statistics.mean(r['calls'] for r in rs):.1f} |")
    return "\n".join(lines)


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["simulated", "gemini"], default="simulated")
    p.add_argument("--model")
    p.add_argument("--agents", default="sequential,concurrent")
    p.add_argument("--scenarios", default="single,chain,moved,correction")
    p.add_argument("--trials", type=int, default=5, help="trials per scenario")
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--fps", type=float, default=30)
    p.add_argument("--png", action="store_true", help="sequential agent sends full-size PNG")
    p.add_argument("--typed", action="store_true")
    p.add_argument("--speculation", choices=["pause", "eager", "off"], default="pause")
    p.add_argument("--pause-delay", type=float, default=0.22, help="measured: bench/speech.py")
    p.add_argument("--word-gap", type=float, default=0.25)
    p.add_argument("--final-delay", type=float, default=0.56, help="measured: bench/speech.py")
    p.add_argument("--timeout", type=float, default=30)
    p.add_argument("--out", default="results")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--hedge", type=int, default=1, help="concurrent agent: hedge urgent calls over N keys")
    p.add_argument("--gap", type=float, default=0.0, help="seconds between trials")
    args = p.parse_args()
    # Keep the display on: an idle lock screen makes screen capture fail.
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001 | 0x00000002)
    rng = random.Random(args.seed)
    kinds = [k for k in args.scenarios.split(",") for _ in range(args.trials)]
    rng.shuffle(kinds)
    trials = list(scenarios(rng, kinds))
    runs = []
    for kind in args.agents.split(","):
        print(f"== {kind} ({args.backend})", flush=True)
        runs.append(await run_agent(kind, args, trials))
    table = summarize(runs)
    print(table)
    out = ROOT / args.out
    out.mkdir(exist_ok=True)
    name = f"{args.backend}-{args.agents.replace(',', '+')}-{args.scenarios.replace(',', '+')}{'-typed' if args.typed else ''}{'-png' if args.png else ''}{'' if args.speculation == 'pause' else '-spec-' + args.speculation}{'-hedge' + str(args.hedge) if args.hedge > 1 else ''}"
    (out / f"{name}.json").write_text(json.dumps({"args": vars(args), "runs": runs}, indent=1, default=str))
    (out / f"{name}.md").write_text(table + "\n")


if __name__ == "__main__":
    asyncio.run(main())
