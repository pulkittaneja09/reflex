"""The traditional loop, for comparison: capture, ask, wait for the whole reply, act, repeat.

It uses the same model, prompt, image size and mouse code as the concurrent agent,
so the difference between them is the pipeline alone.
"""
from __future__ import annotations

import asyncio

import mss

from .clock import now
from .commands import parse, valid
from .frames import grab
from .intent import IntentBus


class SequentialAgent:
    def __init__(self, backend, intents: IntentBus, device, *, settle: float = 0.12,
                 image_width: int = 1024, png: bool = False, max_steps: int = 40, on_event=None):
        self.backend = backend
        self.intents = intents
        self.device = device
        self.settle = settle
        self.image_width = image_width
        self.png = png
        self.max_steps = max_steps
        self.on_event = on_event or (lambda kind, **kw: None)
        self._queue: asyncio.Queue = asyncio.Queue()
        intents.subscribe(lambda old, new: new.final and self._queue.put_nowait(new))

    async def run(self) -> None:
        sct = mss.mss()
        monitor = sct.monitors[1]
        frame_id = 0
        while True:
            intent = await self._queue.get()
            done: list[str] = []
            for _ in range(self.max_steps):
                frame_id += 1
                frame = await asyncio.to_thread(grab, sct, monitor, frame_id)
                if self.png:
                    image, mime = await asyncio.to_thread(frame.png), "image/png"
                else:
                    image, mime = await asyncio.to_thread(frame.jpeg, self.image_width), "image/jpeg"
                t0 = now()
                self.on_event("infer", intent=intent, frame=frame, frame_age=t0 - frame.t, speculative=False)
                try:
                    text = await self.backend.complete(image, mime, intent.text, done, frame)
                except Exception as e:  # a failed call ends the task, as it would for the user
                    self.on_event("error", error=repr(e)[:200])
                    break
                cmds = [c for c in (parse(l) for l in text.splitlines()) if c and valid(c)]
                self.on_event("reply", commands=len(cmds), seconds=now() - t0)
                finished = False
                for cmd in cmds:
                    cmd.frame, cmd.goal = frame, intent.goal
                    if cmd.kind == "DONE":
                        finished = True
                        break
                    if cmd.kind == "WAIT":
                        continue
                    await asyncio.to_thread(self.device.run, cmd)
                    done.append(cmd.raw)
                    self.on_event("executed", cmd=cmd)
                if finished:
                    self.on_event("done", cmd=None)
                    break
                await asyncio.sleep(self.settle)
            self.intents.mark_done(intent.goal)
