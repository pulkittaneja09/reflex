"""Scripted, recorded demo: the traditional loop and Skydive side by side on the same screens.

Real speech (recorded WAVs) goes through local Whisper, the real Gemini model plans,
and the real mouse clicks a test board. A caption bar at the top narrates. The screen
is recorded with ffmpeg; the spoken audio is mixed back in afterwards, in sync.

    .venv\\Scripts\\python demo\\demo.py            # records demo/skydive-demo.mp4
"""
from __future__ import annotations

import asyncio
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

import skydive  # noqa: E402,F401  (DPI awareness)
from skydive.agent import ConcurrentAgent  # noqa: E402
from skydive.baseline import SequentialAgent  # noqa: E402
from skydive.clock import now  # noqa: E402
from skydive.executor import Device, Executor  # noqa: E402
from skydive.frames import LatestFrame, ScreenObserver  # noqa: E402
from skydive.intent import IntentBus  # noqa: E402
from skydive.listen import BLOCK, RATE, SpeechListener, Transcriber  # noqa: E402
from skydive.model import GeminiBackend, load_env  # noqa: E402

TOP = 170  # caption bar height; the board sits below it
AUDIO = ROOT / "bench" / "audio"
OUT = ROOT / "demo"

SEQ = ("TRADITIONAL LOOP", "capture → send → wait for the whole reply → act", "#f29b38")
CON = ("SKYDIVE", "see, listen, think and act at the same time", "#3ccf7a")

# (agent, label, wav, board seed, move the target this long after speech ends, note)
SCENES = [
    ("sequential", "1. A simple click", "0", 11, None, ""),
    ("concurrent", "1. A simple click", "0", 11, None, ""),
    ("sequential", "2. The button moves while the model is thinking", "0", 12, 0.9, ""),
    ("concurrent", "2. The button moves while the model is thinking", "0", 12, 0.9, ""),
    ("concurrent", "3. Changing your mind mid-sentence", "3", 13, None, ""),
    ("concurrent", "4. Several steps in one sentence", "1", 14, None, ""),
]


def find_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    base = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
    for p in base.glob("Gyan.FFmpeg*/*/bin/ffmpeg.exe"):
        return str(p)
    raise SystemExit("ffmpeg not found")


class Caption:
    """Topmost bar across the top of the screen."""

    def __init__(self):
        self.q: queue.Queue = queue.Queue()
        ready = threading.Event()
        threading.Thread(target=self._run, args=(ready,), daemon=True).start()
        ready.wait()

    def set(self, **kw):
        self.q.put(kw)

    def _run(self, ready):
        root = tk.Tk()
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        sw = root.winfo_screenwidth()
        root.geometry(f"{sw}x{TOP}+0+0")
        root.configure(bg="#14161a")
        c = tk.Canvas(root, bg="#14161a", highlightthickness=0, width=sw, height=TOP)
        c.pack(fill="both", expand=True)
        items = {
            "title": c.create_text(28, 34, anchor="w", text="", fill="#ffffff", font=("Segoe UI", 26, "bold")),
            "sub": c.create_text(28, 72, anchor="w", text="", fill="#9aa0a6", font=("Segoe UI", 15)),
            "said": c.create_text(28, 112, anchor="w", text="", fill="#ffffff", font=("Segoe UI", 19)),
            "log": c.create_text(28, 148, anchor="w", text="", fill="#8ab4f8", font=("Consolas", 14)),
            "big": c.create_text(sw - 30, 60, anchor="e", text="", fill="#ffffff", font=("Segoe UI", 40, "bold")),
            "small": c.create_text(sw - 30, 118, anchor="e", text="", fill="#9aa0a6", font=("Segoe UI", 15)),
        }
        colours = {"title": "#ffffff", "big": "#ffffff", "log": "#8ab4f8"}

        def poll():
            while not self.q.empty():
                for k, v in self.q.get_nowait().items():
                    if k.endswith("_fg"):
                        c.itemconfigure(items[k[:-3]], fill=v)
                    else:
                        c.itemconfigure(items[k], text=v)
            root.lift()
            root.after(30, poll)

        poll()
        ready.set()
        root.mainloop()


class Voice:
    """Feeds the listener a microphone-like stream: silence, or a WAV when one is queued."""

    def __init__(self, listener: SpeechListener):
        self.listener = listener
        self.pending: queue.Queue = queue.Queue()
        self.played: list[dict] = []
        threading.Thread(target=self._run, daemon=True).start()

    def say(self, name: str):
        self.pending.put(name)

    def _run(self):
        t0 = time.perf_counter()
        sent = 0
        rng = np.random.default_rng(0)
        while True:
            audio = None
            if not self.pending.empty():
                name = self.pending.get()
                with wave.open(str(AUDIO / f"{name}.wav")) as w:
                    audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
                self.played.append({"wav": name, "t": time.time()})
            chunks = [audio[i:i + BLOCK] for i in range(0, len(audio), BLOCK)] if audio is not None else [np.zeros(BLOCK, np.float32)]
            for ch in chunks:
                if len(ch) < BLOCK:
                    ch = np.pad(ch, (0, BLOCK - len(ch)))
                self.listener.feed(ch + rng.normal(0, 0.001, BLOCK).astype(np.float32))
                sent += BLOCK
                time.sleep(max(0.0, t0 + sent / RATE - time.perf_counter()))


async def main():
    load_env()
    from run import Board  # bench/run.py

    loop = asyncio.get_running_loop()
    cap = Caption()
    cap.set(title="Skydive", sub="a voice-driven computer-use agent that acts in about a second",
            said="Loading local Whisper and warming up Gemini...", log="", big="", small="")
    backend = GeminiBackend(None)
    await backend.warm()

    current = {"intents": IntentBus(), "on_heard": None}

    def heard(text, final, t_end, paused):
        def deliver():
            current["intents"].update(text, final, t_end, paused)
            print(f"   heard final={final} paused={paused} t_end={'%.2f' % (now() - t_end) if t_end else None} {text!r}", flush=True)
            cap.set(said=f"You:  “{text}”" + ("" if final else "  …"))
            if current["on_heard"]:
                current["on_heard"](final, paused, t_end)
        loop.call_soon_threadsafe(deliver)

    listener = SpeechListener(heard, Transcriber("base.en"))
    listener.start()
    voice = Voice(listener)

    board = Board()
    board_proc_args = ["--top", str(TOP)]
    # Board.start launches bench/board.py; pass --top through.
    board.proc = await asyncio.create_subprocess_exec(
        sys.executable, str(ROOT / "bench" / "board.py"), *board_proc_args,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
    board.ready = asyncio.Event()
    asyncio.create_task(board._read())
    await board.ready.wait()
    await asyncio.sleep(2.5)  # let Whisper learn the noise floor

    ffmpeg = subprocess.Popen(
        [find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-use_wallclock_as_timestamps", "1",
         "-f", "gdigrab", "-framerate", "30", "-draw_mouse", "1", "-i", "desktop",
         "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-copyts", "-y", str(OUT / "raw.mkv")],
        stdin=subprocess.PIPE)
    await asyncio.sleep(1.5)

    cap.set(title="Skydive", title_fg="#ffffff",
            sub="Same model (Gemini 3.1 Flash-Lite), same prompt, same screens. Only the pipeline differs.",
            said="Speech: local Whisper on the GPU.   Clicks: the real mouse.   Nothing here is sped up.",
            log="", big="", small="")
    await asyncio.sleep(4.5)

    device = Device()
    for kind, label, wav, seed, move_after, _ in SCENES:
        name, sub, colour = SEQ if kind == "sequential" else CON
        await board.send(f"shuffle {seed}")
        await asyncio.sleep(0.3)
        cap.set(title=f"{name}   ·   {label}", title_fg=colour, sub=sub, said="", log="", big="", small="")
        intents = IntentBus()
        current["intents"] = intents
        events = []

        def log(ev, **kw):
            rel = f"{now() - target['t_end']:+.2f}" if target.get("t_end") else "  -  "
            extra = kw["cmd"].raw if kw.get("cmd") else kw.get("reason") or kw.get("seconds") or ("spec" if kw.get("speculative") else "")
            events.append(f"{rel} {ev} {extra}")
            if ev == "infer":
                cap.set(log="looking at the screen" + (" (before you finished speaking)" if kw.get("speculative") else ""),
                        log_fg="#8ab4f8")
            elif ev == "executed":
                cap.set(log=f"did  {kw['cmd'].raw}", log_fg="#81c995")
            elif ev == "dropped" and kw.get("reason") not in ("earlier step dropped",):
                cap.set(log=f"skipped  {kw['cmd'].raw}:  {kw['reason']}  →  looking again", log_fg="#f28b82")
            elif ev == "cancelled":
                cap.set(log=f"cancelled the plan: {kw.get('reason', 'instruction changed')}", log_fg="#fdd663")

        target = {"t_end": None, "moved": False}
        tasks, observer = [], None
        if kind == "sequential":
            agent = SequentialAgent(backend, intents, device, on_event=log)
            tasks.append(asyncio.create_task(agent.run()))
            busy = lambda: not intents.goal_done  # noqa: E731
        else:
            latest = LatestFrame(loop)
            observer = ScreenObserver(latest)
            observer.start()
            executor = Executor(latest, intents, device, on_event=log)
            agent = ConcurrentAgent(backend, latest, intents, executor, hedge=3, on_event=log)
            tasks += [asyncio.create_task(executor.run()), asyncio.create_task(agent.run())]
            busy = lambda: (not intents.goal_done) or executor.pending or agent._inflight  # noqa: E731
        await asyncio.sleep(1.2)

        expected = {"0": ["K"], "1": ["A", "F", "C"], "3": ["H"]}[wav]

        def on_heard(final, paused, t_end, move_after=move_after):
            if (final or paused) and t_end and target["t_end"] is None:
                target["t_end"] = t_end
                if move_after is not None:
                    async def mover():
                        await asyncio.sleep(max(0.0, t_end + move_after - now()))
                        await board.send(f"move {expected[0]}")
                        target["moved"] = True
                        cap.set(small=f"the {expected[0]} button just moved")
                    asyncio.create_task(mover())

        current["on_heard"] = on_heard
        n_clicks = len(board.clicks)
        voice.say(wav)
        t_start = now()
        while target["t_end"] is None and now() - t_start < 10:
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.8)
        deadline = now() + 15
        while busy() and now() < deadline:
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.4)
        clicks = board.clicks[n_clicks:]
        labels = [c["label"] for c in clicks]
        hits = [c for c in clicks if c["label"] in expected]
        ok = labels == expected
        if ok and target["t_end"]:
            dt = max(c["t"] for c in hits) - target["t_end"]
            cap.set(big=f"{dt:.2f} s", big_fg=colour,
                    small="from the end of your sentence to the last click" if len(expected) > 1
                    else "from the end of your sentence to the click")
        elif target["moved"] and not hits:
            cap.set(big="MISSED", big_fg="#f28b82", small="clicked where the button used to be")
        else:
            cap.set(big="no click", big_fg="#f28b82", small=f"clicked {labels}")
        print(f"{kind:10} {label:50} ok={ok} clicked={labels}", flush=True)
        for e in events:
            print("      ", e, flush=True)
        await asyncio.sleep(3.5)
        current["on_heard"] = None
        for t in tasks:
            t.cancel()
        if observer:
            observer.stop()

    cap.set(title="Benchmark: 6 trials per scenario, real Gemini", title_fg="#ffffff",
            sub="Traditional loop  →  Skydive with hedged calls      (median time from the end of the sentence)",
            said="click:  2.59 s → 1.38 s      appear:  4.50 s → 1.25 s      correction:  2.26 s → 1.48 s      3 steps:  2.80 s → 1.59 s",
            log="moving button:  0/6 → 5/6 succeed      idle screen: 0 model calls      github.com/pulkittaneja09/skydive",
            log_fg="#81c995", big="", small="")
    await asyncio.sleep(7)
    ffmpeg.stdin.write(b"q")
    ffmpeg.stdin.flush()
    ffmpeg.wait(timeout=30)
    (OUT / "audio_times.json").write_text(json.dumps(voice.played))
    await board.send("quit")
    os._exit(0)


if __name__ == "__main__":
    asyncio.run(main())
