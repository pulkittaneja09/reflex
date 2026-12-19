"""Model backends. Both stream text, so commands can run before the reply ends."""
from __future__ import annotations

import asyncio
import json
import os
import random
import re
from pathlib import Path
from typing import AsyncIterator

from .clock import now

SYSTEM_PROMPT = """You operate a Windows computer for the user by looking at screenshots.
Reply ONLY with commands, one per line, no prose, no code fences:
CLICK <target> | y x      left click; name the element first, then its centre
DOUBLE <target> | y x     double click
RIGHT <target> | y x      right click
TYPE text                 type text into the focused field
KEY combo                 press keys, e.g. enter, ctrl+a, alt+tab
SCROLL <target> | y x n   scroll at a point, n>0 scrolls down
WAIT                      what the user wants is not on screen yet
DONE                      the instruction is complete
y and x are 0-1000, normalised to the screenshot height and width.
Rules:
- Emit every action you can already see is needed, in order, then DONE if they finish the task.
- Find each target separately in the screenshot before giving its coordinates.
- "Already done" lists actions taken for this instruction. Never repeat them; continue from there.
- Speech has no punctuation. A correction word (no, actually, sorry, I mean, wait, instead)
  cancels the item just before it: obey only the corrected wording.
Examples:
"click A no K"            -> CLICK K button | y x, then DONE (A is cancelled)
"open settings actually open mail" -> act on mail only
"click A then F then C"   -> three CLICK lines in that order, then DONE
"click B when it appears" with no B on screen -> WAIT"""


def user_prompt(instruction: str, done: list[str]) -> str:
    history = "\n".join(done) if done else "(nothing)"
    return f"Instruction: {instruction}\nAlready done:\n{history}\nNext commands:"


def load_env() -> None:
    env = Path(__file__).resolve().parent.parent / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            k, _, v = line.partition("=")
            if k.strip() and v.strip() and k.strip() not in os.environ:
                os.environ[k.strip()] = v.strip().strip('"')


class GeminiBackend:
    """Gemini over one long-lived client, with thinking off and a fixed prompt prefix.

    The system prompt never changes, so it stays a cacheable prefix; only the image
    and the short instruction differ between calls.
    """

    name = "gemini"

    def __init__(self, model: str | None = None, max_width: int = 1024, quality: int = 70,
                 media_resolution: str | None = "low"):
        load_env()
        from google import genai
        from google.genai import types

        self.types = types
        # Every GEMINI_API_KEY* in the environment. Calls rotate across them and move on
        # when one is rate limited, so free-tier per-minute limits stretch further.
        keys = [v for k, v in sorted(os.environ.items()) if k.startswith("GEMINI_API_KEY") and v and "paste" not in v]
        self.clients = [genai.Client(api_key=k) for k in keys]
        self._next = 0
        self.model = model or os.environ.get("SKYDIVE_MODEL", "gemini-3.1-flash-lite")
        self.max_width = max_width
        self.quality = quality
        # Gemini 3 models take a thinking level ("minimal" is the least); 2.5 models a budget.
        level = os.environ.get("SKYDIVE_THINKING", "minimal")
        thinking = (types.ThinkingConfig(thinking_level=level) if "gemini-3" in self.model
                    else types.ThinkingConfig(thinking_budget=0))
        extra = {}
        if media_resolution:
            # Fewer image tokens means less prefill time per call: LOW is ~280 tokens per
            # image on Gemini 3, against ~1120 by default.
            extra["media_resolution"] = getattr(types.MediaResolution, f"MEDIA_RESOLUTION_{media_resolution.upper()}")
        self.config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0,
            max_output_tokens=200,
            thinking_config=thinking,
            **extra,
        )
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cached_tokens": 0}

    @property
    def client(self):
        return self.clients[self._next % len(self.clients)]

    def _rotate(self) -> None:
        self._next += 1

    async def warm(self) -> None:
        """Open a TLS connection per key before the user needs it."""
        for c in self.clients:
            try:
                await c.aio.models.generate_content(model=self.model, contents="Reply OK.", config=self.config)
            except Exception as e:
                if "429" not in str(e):
                    raise

    async def _with_retry(self, make):
        """Run a call, moving to the next key on a rate limit; wait if every key is limited."""
        for attempt in range(len(self.clients) * 4):
            try:
                return await make(self.client)
            except Exception as e:
                if "429" not in str(e) and "RESOURCE_EXHAUSTED" not in str(e):
                    raise
                self._rotate()
                if (attempt + 1) % len(self.clients) == 0:
                    await asyncio.sleep(15)  # all keys limited: wait for the minute to roll over
        raise RuntimeError("every API key is rate limited")

    def image_part(self, image: bytes, mime: str):
        return self.types.Part.from_bytes(data=image, mime_type=mime)

    async def stream(self, image: bytes, mime: str, instruction: str, done: list[str], frame=None,
                     hedge: int = 1) -> AsyncIterator[str]:
        """Stream the reply. With `hedge` > 1 the same request goes out on that many keys
        at once and the first to start answering wins; the others are cancelled. That
        trims the slow tail of the endpoint's latency at the cost of extra input tokens."""
        contents = [self.image_part(image, mime), user_prompt(instruction, done)]
        hedge = max(1, min(hedge, len(self.clients)))
        if hedge > 1:
            first = await self._race(contents, hedge)
            if first is not None:
                it, chunk = first
                last = chunk
                if chunk.text:
                    yield chunk.text
                async for chunk in it:
                    last = chunk
                    if chunk.text:
                        yield chunk.text
                self._count(last)
                return
        self.usage["calls"] += 1
        last = None
        self._rotate()  # spread calls over the keys
        stream = await self._with_retry(lambda c: c.aio.models.generate_content_stream(
            model=self.model, contents=contents, config=self.config))
        async for chunk in stream:
            last = chunk
            if chunk.text:
                yield chunk.text
        self._count(last)

    async def _race(self, contents, n: int):
        """Open `n` streams on different keys; return (iterator, first chunk) of the fastest."""
        async def open_one(client):
            stream = await client.aio.models.generate_content_stream(
                model=self.model, contents=contents, config=self.config)
            it = stream.__aiter__()
            return it, await it.__anext__()

        tasks = []
        for _ in range(n):
            self._rotate()
            tasks.append(asyncio.create_task(open_one(self.client)))
        self.usage["calls"] += n
        self.usage["hedged"] = self.usage.get("hedged", 0) + 1
        try:
            pending = set(tasks)
            while pending:
                finished, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                for t in finished:
                    if not t.cancelled() and t.exception() is None:
                        return t.result()
            return None  # every racer failed (e.g. rate limited): fall back to one call
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()

    async def complete(self, image: bytes, mime: str, instruction: str, done: list[str], frame=None) -> str:
        """One blocking call, the way a sequential agent uses the model."""
        self.usage["calls"] += 1
        self._rotate()
        r = await self._with_retry(lambda c: c.aio.models.generate_content(
            model=self.model,
            contents=[self.image_part(image, mime), user_prompt(instruction, done)],
            config=self.config,
        ))
        self._count(r)
        return r.text or ""

    def _count(self, r) -> None:
        m = getattr(r, "usage_metadata", None)
        if m:
            self.usage["input_tokens"] += m.prompt_token_count or 0
            self.usage["output_tokens"] += m.candidates_token_count or 0
            self.usage["cached_tokens"] += m.cached_content_token_count or 0


LAYOUT_FILE = Path(os.environ.get("TEMP", ".")) / "skydive-layout.jsonl"


class SimulatedBackend:
    """A stand-in model for benchmarks that cost nothing and repeat exactly.

    It "sees" the test board by reading the layout the board had when the frame was
    captured, so it is fooled by UI changes exactly as a real model would be. Its
    timing follows a real model: a delay before the first token, then a delay per
    line, plus a cost per image pixel. It understands the board's instructions only:
    "click A", "click A then B then C", "click A, no, B".
    """

    name = "simulated"

    def __init__(self, ttft: float = 0.55, per_line: float = 0.06, per_mpixel: float = 0.25, jitter: float = 0.1, seed: int = 0):
        self.ttft, self.per_line, self.per_mpixel, self.jitter = ttft, per_line, per_mpixel, jitter
        self.rng = random.Random(seed)
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cached_tokens": 0}

    async def warm(self) -> None:
        return None

    def _delay(self, base: float) -> float:
        return max(0.0, base * (1 + self.rng.uniform(-self.jitter, self.jitter)))

    def _image_cost(self, image: bytes, mime: str) -> float:
        # PNG of the full screen versus a 1024 px JPEG: cost grows with pixels sent.
        return self.per_mpixel * (2.07 if mime == "image/png" else 0.59)

    @staticmethod
    def layout_at(t: float) -> dict:
        best = {}
        if LAYOUT_FILE.exists():
            for line in LAYOUT_FILE.read_text().splitlines():
                rec = json.loads(line)
                if rec["t"] <= t:
                    best = rec
        return best

    @staticmethod
    def plan(instruction: str, done: list[str]) -> list[str]:
        words = re.findall(r"[a-z0-9]+", instruction.lower())
        # "no", "actually" and "instead" throw away what came before.
        for i in range(len(words) - 1, -1, -1):
            if words[i] in ("no", "actually", "instead", "wait"):
                words = words[i + 1 :]
                break
        return [w.upper() for w in words if len(w) == 1]

    def _lines(self, frame, instruction: str, done: list[str]) -> list[str]:
        layout = self.layout_at(frame.t).get("targets", {}) if frame else {}
        labels = self.plan(instruction, done)
        lines = []
        for label in labels[len([d for d in done if d.startswith("CLICK")]):]:
            box = layout.get(label)
            if not box:
                return lines + ["WAIT"]
            x, y = (box[0] + box[2]) / 2 - frame.left, (box[1] + box[3]) / 2 - frame.top
            lines.append(f"CLICK {label} button | {round(y / frame.height * 1000)} {round(x / frame.width * 1000)}")
        return lines + ["DONE"] if labels else ["WAIT"]

    async def stream(self, image: bytes, mime: str, instruction: str, done: list[str], frame=None) -> AsyncIterator[str]:
        self.usage["calls"] += 1
        await asyncio.sleep(self._delay(self.ttft + self._image_cost(image, mime)))
        for i, line in enumerate(self._lines(frame, instruction, done)):
            if i:
                await asyncio.sleep(self._delay(self.per_line))
            yield line + "\n"

    async def complete(self, image: bytes, mime: str, instruction: str, done: list[str], frame=None) -> str:
        out = ""
        async for chunk in self.stream(image, mime, instruction, done, frame):
            out += chunk
        return out
