"""The model's action language, parsed line by line while the model is still writing.

One command per line, coordinates normalised to 0-1000 as (y, x), which is how
Gemini is trained to point:

    CLICK y x | DOUBLE y x | RIGHT y x | TYPE text | KEY combo | SCROLL y x amount | WAIT | DONE
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .clock import now

POINTER = {"CLICK", "DOUBLE", "RIGHT"}
KINDS = POINTER | {"TYPE", "KEY", "SCROLL", "WAIT", "DONE"}


@dataclass
class Command:
    kind: str
    args: tuple
    raw: str
    frame_id: int = 0
    intent_version: int = 0
    intent_key: str = ""
    goal: int = 0
    batch: int = 0  # which model reply it came from
    frame: object = None  # the Frame the model was looking at
    speculative: bool = False  # planned from an unfinished sentence
    t_emitted: float = field(default_factory=now)

    @property
    def point(self) -> tuple[float, float] | None:
        """(x, y) as fractions of the screen, for pointer commands."""
        if self.kind in POINTER or self.kind == "SCROLL":
            y, x = self.args[0], self.args[1]
            return x / 1000.0, y / 1000.0
        return None


def parse(line: str) -> Command | None:
    line = line.strip().strip("`").strip()
    if not line:
        return None
    head, _, rest = line.partition(" ")
    kind = head.upper().rstrip(":")
    if kind not in KINDS:
        return None
    try:
        if kind in POINTER or kind == "SCROLL":
            # "CLICK Submit button | 512 300": the coordinates follow the last "|".
            rest = rest.rsplit("|", 1)[-1]
        if kind in POINTER:
            y, x = (float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", rest)[:2])
            return Command(kind, (y, x), line)
        if kind == "SCROLL":
            y, x, amount = (float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", rest)[:3])
            return Command(kind, (y, x, int(amount)), line)
        if kind == "TYPE":
            text = rest.strip()
            if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
                text = text[1:-1]
            return Command(kind, (text,), line)
        if kind == "KEY":
            return Command(kind, (rest.strip().lower(),), line)
        return Command(kind, (), line)
    except ValueError:
        return None


def valid(cmd: Command) -> bool:
    if cmd.kind in POINTER or cmd.kind == "SCROLL":
        return all(0 <= v <= 1000 for v in cmd.args[:2])
    if cmd.kind == "TYPE":
        return 0 < len(cmd.args[0]) <= 500
    if cmd.kind == "KEY":
        return bool(re.fullmatch(r"[a-z0-9+_ ]{1,40}", cmd.args[0]))
    return True


class LineSplitter:
    """Turns streamed text chunks into complete lines as soon as each newline arrives."""

    def __init__(self) -> None:
        self._buf = ""

    def feed(self, chunk: str) -> list[str]:
        self._buf += chunk
        *lines, self._buf = self._buf.split("\n")
        return lines

    def flush(self) -> list[str]:
        rest, self._buf = self._buf, ""
        return [rest] if rest.strip() else []
