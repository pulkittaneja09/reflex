"""The concurrent agent: perception, speech, inference and execution never wait on each other.

    observe  (thread, 30 FPS)  -> LatestFrame   one slot, overwritten, never queued
    listen   (thread)          -> IntentBus     partial and final transcripts
    infer    (asyncio)         -> Executor      commands pushed as each line completes
    execute  (asyncio)         -> mouse/keyboard, after a staleness check

Inference runs only when something it has not yet seen has happened: a new
instruction or wording, a changed screen while a goal is open, or the result of an
action. An idle screen with no open goal costs no calls at all.
"""
from __future__ import annotations

import asyncio
import itertools

from .clock import now
from .commands import LineSplitter, parse
from .executor import Executor
from .frames import Frame, LatestFrame, changed_area
from .intent import Intent, IntentBus


class ConcurrentAgent:
    def __init__(self, backend, latest: LatestFrame, intents: IntentBus, executor: Executor, *,
                 speculative: str = "pause", settle: float = 0.12, image_width: int = 1024,
                 min_words: int = 2, wait_area: float = 0.004, wait_backoff: tuple = (0.5, 4.0),
                 hedge: int = 1, on_event=None):
        self.backend = backend
        self.latest = latest
        self.intents = intents
        self.executor = executor
        self.speculative = speculative
        self.settle = settle
        self.image_width = image_width
        self.min_words = min_words
        # After the model says WAIT, small changes (a clock, a spinner) do not earn a new
        # call; a change covering `wait_area` of the screen does at once. Otherwise look
        # again after a delay that doubles each time, between the two `wait_backoff` bounds.
        self.wait_area = wait_area
        self.wait_backoff = wait_backoff
        # Calls someone is waiting on (a new instruction, a replan) can be hedged: sent on
        # `hedge` keys at once, first answer wins. Watching calls never are: no one waits.
        self.hedge = hedge
        self._waiting: tuple | None = None  # (thumb the model said WAIT to, time, delay)
        self.on_event = on_event or (lambda kind, **kw: None)
        self._wake = asyncio.Event()
        self._inflight: asyncio.Task | None = None
        self._inflight_intent: Intent | None = None
        self._inflight_watch = None  # thumb of the frame a watching call is looking at
        self._inflight_preempted = False
        self._last_seen: tuple | None = None
        self._batches = itertools.count(1)
        self._force = False
        latest.subscribe(self._on_frame)
        intents.subscribe(self._on_intent)
        executor.on_replan = self._replan
        executor.on_settled = self._wake.set

    # -- events --------------------------------------------------------------
    def _on_frame(self, frame: Frame) -> None:
        if self.intents.goal_done:
            return
        # While watching for something, a call in flight is about a screen that a big
        # change has just made obsolete: drop it and look at the new one instead.
        if self._inflight and self._inflight_watch is not None and not self._inflight_preempted:
            if changed_area(self._inflight_watch, frame.thumb) >= self.wait_area:
                self._inflight_preempted = True
                self._inflight.cancel()
                self._waiting = None
                self.on_event("cancelled", reason="screen changed while watching")
        self._wake.set()

    def _on_intent(self, old: Intent, new: Intent) -> None:
        if new.is_stop:
            # Handled locally: no model call stands between "stop" and stopping.
            if self._inflight:
                self._inflight.cancel()
            self.executor.flush()
            self.intents.mark_done(new.goal)
            self.on_event("stopped", intent=new)
            return
        self._waiting = None
        busy = self._inflight_intent
        if self._inflight and busy and (busy.goal != new.goal or busy.key != new.key):
            self._inflight.cancel()  # its plan is for words the user no longer means
            self.on_event("cancelled", intent=busy, reason="instruction changed")
        self._wake.set()

    def _replan(self) -> None:
        self._force = True
        self._wake.set()

    # -- inference loop ------------------------------------------------------
    def _ready(self) -> tuple[Intent, Frame] | None:
        intent, frame = self.intents.current, self.latest.frame
        if self.intents.goal_done or frame is None or not intent.key:
            return None
        if not intent.final:
            # "pause": plan once the user goes quiet. "eager": plan on every new word,
            # cancelling the last plan, for the lowest latency at several calls per task.
            # "off": wait for the final transcript.
            if self.speculative == "off" or len(intent.key.split()) < self.min_words:
                return None
            if self.speculative == "pause" and not intent.paused:
                return None
        if self._inflight or self.executor.pending:
            return None  # one reply at a time; the next one will see their effect
        settled_at = self.executor.last_action_t + self.settle
        if self.latest.checked_t < settled_at:
            asyncio.get_running_loop().call_later(settled_at - self.latest.checked_t + 0.01, self._wake.set)
            return None
        if self._waiting and not self._force:
            thumb, since, delay = self._waiting
            if changed_area(thumb, frame.thumb) < self.wait_area and now() - since < delay:
                asyncio.get_running_loop().call_later(since + delay - now() + 0.01, self._wake.set)
                return None  # only small changes since the model said WAIT: not worth a call
        seen = (frame.id, intent.goal, intent.key, len(self.executor.history.get(intent.goal, [])))
        if seen == self._last_seen and not self._force:
            return None  # nothing new to look at: spend nothing
        self._last_seen, self._force = seen, False
        return intent, frame

    async def run(self) -> None:
        while True:
            await self._wake.wait()
            self._wake.clear()
            ready = self._ready()
            if not ready:
                continue
            intent, frame = ready
            self._inflight_intent = intent
            self._inflight_watch = frame.thumb if self._waiting else None
            self._inflight_preempted = False
            self._inflight = asyncio.create_task(self._infer(intent, frame))
            self._inflight.add_done_callback(self._finished)

    def _finished(self, task: asyncio.Task) -> None:
        self._inflight = None
        self._inflight_intent = None
        self._inflight_watch = None
        if not task.cancelled() and task.exception():
            self.on_event("error", error=repr(task.exception()))
        self._wake.set()

    async def _infer(self, intent: Intent, frame: Frame) -> None:
        batch = next(self._batches)
        t0 = now()
        image = await asyncio.to_thread(frame.jpeg, self.image_width)
        done = list(self.executor.history.get(intent.goal, []))
        # The frame is accurate up to the last time the screen was checked, not just when it was taken.
        self.on_event("infer", batch=batch, intent=intent, frame=frame, frame_age=t0 - self.latest.checked_t,
                      speculative=not intent.final)
        splitter, n, kinds = LineSplitter(), 0, []
        hedge = {"hedge": self.hedge} if self.hedge > 1 and self._waiting is None else {}
        async for chunk in self.backend.stream(image, "image/jpeg", intent.text, done, frame, **hedge):
            for line in splitter.feed(chunk):
                n += self._emit(line, intent, frame, batch, t0, kinds)
        for line in splitter.flush():
            n += self._emit(line, intent, frame, batch, t0, kinds)
        if kinds and set(kinds) == {"WAIT"}:
            delay = self.wait_backoff[0] if not self._waiting else min(self._waiting[2] * 2, self.wait_backoff[1])
            self._waiting = (frame.thumb, now(), delay)
        else:
            self._waiting = None
        self.on_event("reply", batch=batch, commands=n, seconds=now() - t0)

    def _emit(self, line: str, intent: Intent, frame: Frame, batch: int, t0: float, kinds: list) -> int:
        cmd = parse(line)
        if cmd is None:
            return 0
        kinds.append(cmd.kind)
        cmd.frame, cmd.batch, cmd.goal = frame, batch, intent.goal
        cmd.intent_version, cmd.intent_key = intent.version, intent.key
        cmd.speculative = not intent.final
        self.on_event("command", cmd=cmd, after=now() - t0)
        self.executor.push(cmd)
        return 1
