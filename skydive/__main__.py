"""Run the agent on your own screen.

    python -m skydive                 # speak instructions into the microphone
    python -m skydive --no-mic        # type instructions in this window instead
    python -m skydive --sequential    # the traditional loop, for comparison

Say "stop" at any time to cancel what the agent is doing.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import threading

from .agent import ConcurrentAgent
from .baseline import SequentialAgent
from .clock import now
from .executor import Device, Executor
from .frames import LatestFrame, ScreenObserver
from .intent import IntentBus
from .model import GeminiBackend


def printer(t0: float, hud=None):
    spoken = {}

    def log(kind, **kw):
        if hud:
            if kind == "infer":
                hud.show(f"looking   frame {kw['frame'].id}{' (before you finished)' if kw.get('speculative') else ''}", "#8ab4f8")
            elif kind == "executed":
                goal = kw["cmd"].goal
                extra = ""
                if goal not in spoken and kw.get("t_spoken"):
                    spoken[goal] = True
                    extra = f"   {(now() - kw['t_spoken']) * 1000:.0f} ms after you stopped"
                hud.show(f"did       {kw['cmd'].raw}{extra}", "#81c995")
            elif kind == "dropped":
                hud.show(f"skipped   {kw['cmd'].raw}: {kw['reason']}", "#f28b82")
            elif kind == "cancelled":
                hud.show(f"cancelled {kw.get('reason', '')}", "#fdd663")
            elif kind == "done":
                hud.show("done", "#81c995")
        t = f"{now() - t0:7.2f}s"
        if kind == "infer":
            spec = " (speculative)" if kw.get("speculative") else ""
            print(f"{t} infer   frame {kw['frame'].id} ({kw['frame_age'] * 1000:.0f} ms old){spec}: {kw['intent'].text!r}")
        elif kind == "command":
            print(f"{t} command {kw['cmd'].raw}  (+{kw['after'] * 1000:.0f} ms into reply)")
        elif kind == "executed":
            print(f"{t} ran     {kw['cmd'].raw}")
        elif kind == "dropped":
            print(f"{t} dropped {kw['cmd'].raw}: {kw['reason']}")
        elif kind in ("done", "stopped", "cancelled", "error", "reply"):
            print(f"{t} {kind}  {', '.join(f'{k}={v}' for k, v in kw.items() if k not in ('cmd', 'intent'))}")
        sys.stdout.flush()
    return log


def play_file(listener, path: str) -> None:
    """Feed WAV files to the listener in real time, as a microphone would. Separate files with commas."""
    import time
    import wave

    import numpy as np

    from .listen import BLOCK, RATE

    listener.start()
    time.sleep(2.0)
    for one in path.split(","):
        with wave.open(one) as w:
            audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
        audio = np.concatenate([audio, np.zeros(RATE * 3, dtype=np.float32)])
        t0 = time.perf_counter()
        for i in range(0, len(audio), BLOCK):
            listener.feed(audio[i : i + BLOCK] + np.random.normal(0, 0.001, len(audio[i : i + BLOCK])).astype(np.float32))
            time.sleep(max(0.0, t0 + (i + BLOCK) / RATE - time.perf_counter()))


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model")
    p.add_argument("--no-mic", action="store_true")
    p.add_argument("--sequential", action="store_true")
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--whisper", default="base.en")
    p.add_argument("--audio", help="play this WAV in as if spoken, instead of the microphone")
    p.add_argument("--hud", action="store_true", help="show an on-screen panel of what the agent does")
    p.add_argument("--hedge", type=int, default=1, help="send urgent calls on this many API keys, first answer wins")
    args = p.parse_args()

    loop = asyncio.get_running_loop()
    t0 = now()
    hud = None
    if args.hud:
        from .hud import Hud
        hud = Hud()
    log = printer(t0, hud)
    backend = GeminiBackend(args.model, max_width=args.width)
    print(f"model {backend.model}: warming the connection...")
    await backend.warm()
    intents = IntentBus()
    device = Device()
    latest = LatestFrame(loop)
    if args.sequential:
        tasks = [SequentialAgent(backend, intents, device, image_width=args.width, on_event=log).run()]
    else:
        ScreenObserver(latest).start()
        executor = Executor(latest, intents, device,
                            on_event=lambda kind, **kw: log(kind, t_spoken=intents.current.t_spoken, **kw))
        agent = ConcurrentAgent(backend, latest, intents, executor, image_width=args.width, hedge=args.hedge, on_event=log)
        tasks = [executor.run(), agent.run()]

    def heard(text, final, t_end, paused):
        state = "heard  " if final else "paused " if paused else "hearing"
        print(f"{now() - t0:7.2f}s {state} {text!r}")
        if hud:
            hud.show(f"{state.strip():9} {text}", "#ffffff" if final else "#aaaaaa")
        loop.call_soon_threadsafe(intents.update, text, final, t_end, paused)

    if args.no_mic:
        def typed():
            for line in sys.stdin:
                if line.strip():
                    loop.call_soon_threadsafe(intents.update, line.strip(), True, now())
        threading.Thread(target=typed, daemon=True).start()
        print("Type an instruction and press Enter.")
    else:
        from .listen import SpeechListener, Transcriber
        tr = Transcriber(args.whisper)
        listener = SpeechListener(heard, tr)
        if args.audio:
            threading.Thread(target=play_file, args=(listener, args.audio), daemon=True).start()
        else:
            listener.start_microphone()
        print(f"Listening (whisper {args.whisper} on {tr.device}). Speak an instruction.")
    await asyncio.gather(*tasks)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
