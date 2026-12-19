"""What the user currently wants, updated word by word as they speak.

`version` changes whenever the wording changes. Inference cancels work for an old
version and the executor drops commands planned for one. `goal` changes only when
a new instruction starts, so progress made on a goal survives refinements of it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .clock import now

STOP_WORDS = ("stop", "cancel", "never mind", "nevermind", "abort")
CORRECTIONS = ("no", "actually", "instead", "wait", "sorry")


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", text.lower())).strip()


@dataclass(frozen=True)
class Intent:
    version: int
    goal: int
    text: str
    final: bool  # the user finished the sentence
    t: float  # when this version arrived
    t_spoken: float  # when the user finished speaking or typing; 0 until final
    paused: bool = False  # the user has gone quiet, but not long enough to be sure they finished

    @property
    def key(self) -> str:
        return normalize(self.text)

    @property
    def is_stop(self) -> bool:
        return self.final and any(self.key == w or self.key.startswith(w + " ") for w in STOP_WORDS)


class IntentBus:
    def __init__(self) -> None:
        self.current = Intent(0, 0, "", True, 0.0, 0.0)
        self.goal_done = True
        self._listeners: list = []
        self._utterance_prefix = ""

    def subscribe(self, callback) -> None:
        """Call `callback(old, new)` whenever the intent changes."""
        self._listeners.append(callback)

    def update(self, text: str, final: bool, t_spoken: float | None = None, paused: bool = False) -> None:
        """Report the words of the utterance in progress (final=False) or finished (final=True).

        `paused` marks a partial taken after a short silence: probably the whole
        sentence, so it is worth planning for, but the user may still go on.
        """
        cur = self.current
        new_utterance = cur.final and (cur.key or cur.version == 0)
        if new_utterance:
            # "no, the blue one" only makes sense next to what it corrects.
            words = normalize(text).split()
            prev = cur.text if (words and words[0] in CORRECTIONS and not self.goal_done) else ""
            self._utterance_prefix = prev
        full = f"{self._utterance_prefix} {text}".strip() if self._utterance_prefix else text
        key = normalize(full)
        paused = paused or final
        if not normalize(text) or (key == cur.key and final == cur.final and paused == cur.paused and not new_utterance):
            return
        goal = cur.goal + 1 if new_utterance else cur.goal
        version = cur.version + 1 if (key != cur.key or new_utterance) else cur.version
        self.current = Intent(version, goal, full, final, now(), (t_spoken or now()) if final else 0.0, paused)
        self.goal_done = False
        for cb in self._listeners:
            cb(cur, self.current)

    def mark_done(self, goal: int) -> None:
        if goal == self.current.goal:
            self.goal_done = True
