"""Execution: run each command the moment it is complete, unless it is no longer valid."""
from __future__ import annotations

import asyncio
import time

from pynput import keyboard, mouse

from .clock import now
from .commands import POINTER, Command, valid
from .frames import LatestFrame, patch_change, patch_still_matches
from .intent import IntentBus

KEY_NAMES = {
    "enter": keyboard.Key.enter, "return": keyboard.Key.enter, "tab": keyboard.Key.tab,
    "esc": keyboard.Key.esc, "escape": keyboard.Key.esc, "backspace": keyboard.Key.backspace,
    "delete": keyboard.Key.delete, "space": keyboard.Key.space, "up": keyboard.Key.up,
    "down": keyboard.Key.down, "left": keyboard.Key.left, "right": keyboard.Key.right,
    "home": keyboard.Key.home, "end": keyboard.Key.end, "pageup": keyboard.Key.page_up,
    "pagedown": keyboard.Key.page_down, "ctrl": keyboard.Key.ctrl, "control": keyboard.Key.ctrl,
    "alt": keyboard.Key.alt, "shift": keyboard.Key.shift, "win": keyboard.Key.cmd,
    "cmd": keyboard.Key.cmd, **{f"f{i}": getattr(keyboard.Key, f"f{i}") for i in range(1, 13)},
}


class Device:
    """Moves the real mouse and keyboard. Coordinates are 0-1000 of the captured monitor."""

    def __init__(self) -> None:
        self.mouse = mouse.Controller()
        self.keys = keyboard.Controller()
        self._sct = None
        self.verify = True

    def target_unchanged(self, cmd: Command) -> bool:
        """Last check before a click: do the pixels under the target still match what the model saw?"""
        import mss

        if self._sct is None:
            self._sct = mss.mss()  # used only from the executor's worker thread
        ok, _ = patch_still_matches(self._sct, cmd.frame, *cmd.point)
        return ok

    def run(self, cmd: Command) -> bool:
        """Perform the command. Returns False, doing nothing, if a click's target just changed."""
        f = cmd.frame
        if cmd.kind in POINTER and self.verify and not self.target_unchanged(cmd):
            return False
        if cmd.kind in POINTER or cmd.kind == "SCROLL":
            fx, fy = cmd.point
            self.mouse.position = (f.left + round(fx * (f.width - 1)), f.top + round(fy * (f.height - 1)))
            if cmd.kind == "CLICK":
                self.mouse.click(mouse.Button.left)
            elif cmd.kind == "DOUBLE":
                self.mouse.click(mouse.Button.left, 2)
            elif cmd.kind == "RIGHT":
                self.mouse.click(mouse.Button.right)
            else:
                self.mouse.scroll(0, -cmd.args[2])
        elif cmd.kind == "TYPE":
            self.keys.type(cmd.args[0])
        elif cmd.kind == "KEY":
            names = [k.strip() for k in cmd.args[0].replace(" ", "+").split("+") if k.strip()]
            keys = [KEY_NAMES.get(n, n) for n in names]
            for k in keys:
                self.keys.press(k)
            for k in reversed(keys):
                self.keys.release(k)
        return True


class Executor:
    """Consumes commands in order and checks each one against the world as it is now.

    A command is dropped when the instruction it served has changed, when it is too
    old, or when the screen around its target no longer looks like what the model
    saw. A dropped command also drops the rest of its reply, since later steps
    assumed the earlier ones happened.
    """

    def __init__(self, latest: LatestFrame, intents: IntentBus, device=None, *,
                 max_age: float = 4.0, moved_threshold: float = 12.0, on_event=None):
        self.latest = latest
        self.intents = intents
        self.device = device or Device()
        self.max_age = max_age
        self.moved_threshold = moved_threshold
        self.queue: asyncio.Queue[Command] = asyncio.Queue()
        self.history: dict[int, list[str]] = {}
        self.last_action_t = 0.0
        self.pending = 0
        self._dead_batches: set[int] = set()
        self._intent_changed = asyncio.Event()
        self.on_event = on_event or (lambda kind, **kw: None)
        self.on_replan = lambda: None
        self.on_settled = lambda: None
        intents.subscribe(lambda old, new: self._intent_changed.set())

    def push(self, cmd: Command) -> None:
        self.pending += 1
        self.queue.put_nowait(cmd)

    def flush(self) -> None:
        """Drop everything queued, e.g. after "stop"."""
        while not self.queue.empty():
            cmd = self.queue.get_nowait()
            self.pending -= 1
            self.on_event("dropped", cmd=cmd, reason="stopped")

    def stale_reason(self, cmd: Command) -> str | None:
        intent = self.intents.current
        if cmd.batch in self._dead_batches:
            return "earlier step dropped"
        if cmd.goal != intent.goal:
            return "new instruction"
        if cmd.intent_version != intent.version:
            if not cmd.speculative or cmd.intent_key != intent.key:
                return "instruction changed"
        if not valid(cmd):
            return "invalid"
        # A frame is only published when the screen changes, so on a still screen
        # the newest frame can be seconds old and still exact. What matters is how
        # recently the observer confirmed it: the screen has not changed since
        # `checked_t`, and any change after the plan is caught by the patch check.
        latest = self.latest.frame
        if latest is None or now() - max(cmd.frame.t, self.latest.checked_t or 0.0) > self.max_age:
            return "too old"
        if cmd.kind in POINTER:
            latest = self.latest.frame
            if latest is not None and latest.id != cmd.frame.id:
                x, y = cmd.point
                if patch_change(cmd.frame.thumb, latest.thumb, x, y) > self.moved_threshold:
                    return "target moved"
        return None

    async def _wait_until_final(self, cmd: Command) -> None:
        """A command planned from half a sentence waits until the sentence ends."""
        while True:
            intent = self.intents.current
            if intent.final or intent.goal != cmd.goal or intent.key != cmd.intent_key:
                return
            self._intent_changed.clear()
            await self._intent_changed.wait()

    async def run(self) -> None:
        while True:
            cmd = await self.queue.get()
            try:
                if cmd.speculative:
                    await self._wait_until_final(cmd)
                reason = self.stale_reason(cmd)
                if reason:
                    self._dead_batches.add(cmd.batch)
                    self.on_event("dropped", cmd=cmd, reason=reason)
                    if reason in ("target moved", "too old"):
                        self.on_replan()
                    continue
                if cmd.kind == "DONE":
                    self.intents.mark_done(cmd.goal)
                    self.on_event("done", cmd=cmd)
                    continue
                if cmd.kind == "WAIT":
                    continue
                t0 = time.perf_counter()
                if await asyncio.to_thread(self.device.run, cmd) is False:
                    self._dead_batches.add(cmd.batch)
                    self.on_event("dropped", cmd=cmd, reason="target changed at click time")
                    self.on_replan()
                    continue
                self.last_action_t = now()
                self.history.setdefault(cmd.goal, []).append(cmd.raw)
                self.on_event("executed", cmd=cmd, run_ms=(time.perf_counter() - t0) * 1000)
            finally:
                self.pending -= 1
                self.on_settled()
