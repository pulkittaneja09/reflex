"""Measure the speech front end on recorded instructions, played in at real-time speed.

Reports, from the end of speech: when the paused partial arrives (planning can
start) and when the final transcript arrives (a sequential agent can start).
"""
import sys
import time
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from skydive.clock import now  # noqa: E402
from skydive.intent import normalize  # noqa: E402
from skydive.listen import BLOCK, RATE, SpeechListener, Transcriber  # noqa: E402

AUDIO = Path(__file__).resolve().parent / "audio"


def load(path):
    with wave.open(str(path)) as w:
        a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    # Trailing silence long enough for end of turn, and a little leading room noise.
    rng = np.random.default_rng(0)
    pad = lambda n: rng.normal(0, 0.001, n).astype(np.float32)  # noqa: E731
    return np.concatenate([pad(RATE // 2), a, pad(RATE * 2)])


def speech_end(audio):
    level = np.sqrt(np.convolve(audio**2, np.ones(BLOCK) / BLOCK, mode="same"))
    return np.nonzero(level > 0.01)[0][-1] / RATE


def main(model="base.en"):
    tr = Transcriber(model)
    print(f"whisper {model} on {tr.device}")
    rows = []
    for wav in sorted(AUDIO.glob("*.wav")):
        expected = (wav.with_suffix(".txt")).read_text().strip()
        audio = load(wav)
        end_at = speech_end(audio)
        events = []
        listener = SpeechListener(lambda text, final, t_end, paused: events.append((now(), text, final, paused)), tr)
        listener.start()
        t0 = now()
        for i in range(0, len(audio), BLOCK):  # real time: one 30 ms block every 30 ms
            listener.feed(audio[i : i + BLOCK])
            time.sleep(max(0.0, t0 + (i + BLOCK) / RATE - now()))
        time.sleep(1.0)
        listener.stop()
        t_end = t0 + end_at
        paused = next((e for e in events if e[3]), None)
        final = next((e for e in events if e[2]), None)
        partials = sum(1 for e in events if not e[2] and not e[3])
        row = (expected, final[1] if final else "", normalize(final[1]) == normalize(expected) if final else False,
               paused[0] - t_end if paused else None, final[0] - t_end if final else None, partials,
               paused and final and normalize(paused[1]) == normalize(final[1]))
        rows.append(row)
        print(f"{expected!r:36} heard={row[1]!r:38} exact={row[2]!s:5} pause=+{row[3] or 0:.2f}s final=+{row[4] or 0:.2f}s partials={partials} pause==final={row[6]}")
    pauses = [r[3] for r in rows if r[3] is not None]
    finals = [r[4] for r in rows if r[4] is not None]
    print(f"median: paused partial +{np.median(pauses):.2f}s, final +{np.median(finals):.2f}s after speech ends; "
          f"paused partial matched the final in {sum(bool(r[6]) for r in rows)}/{len(rows)}")


if __name__ == "__main__":
    main(*sys.argv[1:])
