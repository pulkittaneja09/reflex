"""Speech: stream the microphone into partial and final transcripts.

Runs faster-whisper locally on the GPU, so there is no network round trip.
While the user is speaking, the utterance so far is re-transcribed every
`partial_every` seconds and reported as a partial; `end_silence` seconds of quiet
ends the utterance and produces the final transcript. Partials let inference start
before the user has finished, and corrections mid-sentence show up within one
partial.
"""
from __future__ import annotations

import os
import queue
import site
import threading
import time
from pathlib import Path

import numpy as np

from .clock import now

RATE = 16000
BLOCK = 480  # 30 ms


def add_cuda_dlls() -> None:
    """Make the pip-installed CUDA libraries visible to ctranslate2 on Windows."""
    for base in site.getsitepackages():
        for sub in ("nvidia/cublas/bin", "nvidia/cudnn/bin"):
            d = Path(base) / sub
            if d.is_dir():
                os.add_dll_directory(str(d))
                os.environ["PATH"] = str(d) + os.pathsep + os.environ["PATH"]


class Transcriber:
    # Primes Whisper for short computer commands: spelled-out single letters, "then", "no".
    PROMPT = "Click the K button. Click A, then F, then C. Click D, no, H. Open the Start menu. Type hello."

    def __init__(self, model: str = "base.en", prompt: str | None = PROMPT):
        self.prompt = prompt
        add_cuda_dlls()
        from faster_whisper import WhisperModel

        try:
            self.model = WhisperModel(model, device="cuda", compute_type="float16")
            self.device = "cuda"
        except Exception:
            self.model = WhisperModel(model, device="cpu", compute_type="int8")
            self.device = "cpu"
        self(np.zeros(RATE // 2, dtype=np.float32))  # load kernels now, not mid-sentence

    def __call__(self, audio: np.ndarray) -> str:
        segments, _ = self.model.transcribe(
            audio, language="en", beam_size=1, vad_filter=False, without_timestamps=True,
            condition_on_previous_text=False, temperature=0.0, initial_prompt=self.prompt,
        )
        return " ".join(s.text.strip() for s in segments).strip()


class SpeechListener:
    """Energy-gated utterance detector feeding a transcriber. `on_text(text, final, t_end, paused)`."""

    def __init__(self, on_text, transcriber: Transcriber | None = None, *,
                 partial_every: float = 0.35, pause_silence: float = 0.15, end_silence: float = 0.5,
                 threshold: float = 3.0):
        self.on_text = on_text
        self.transcribe = transcriber or Transcriber()
        self.partial_every = partial_every
        self.pause_silence = pause_silence
        self.end_silence = end_silence
        self.threshold = threshold  # speech is this many times louder than the noise floor
        self.blocks: queue.Queue[np.ndarray] = queue.Queue()
        self.latency: list[float] = []  # end of speech -> final transcript, seconds
        self._stop = threading.Event()

    def feed(self, block: np.ndarray) -> None:
        self.blocks.put(block.astype(np.float32).reshape(-1))

    def start_microphone(self) -> None:
        import sounddevice as sd

        self._stream = sd.InputStream(samplerate=RATE, channels=1, blocksize=BLOCK, dtype="float32",
                                      callback=lambda data, *_: self.feed(data[:, 0].copy()))
        self._stream.start()
        self.start()

    def start(self) -> None:
        threading.Thread(target=self._run, name="listen", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        noise = 0.003
        speech: list[np.ndarray] = []
        quiet = 0.0
        last_partial = 0.0
        last_voice_t = 0.0
        paused = False
        while not self._stop.is_set():
            try:
                block = self.blocks.get(timeout=0.1)
            except queue.Empty:
                continue
            level = float(np.sqrt(np.mean(block**2)))
            voiced = level > noise * self.threshold
            if not speech:
                noise = 0.95 * noise + 0.05 * min(level, 0.05) if not voiced else noise
                if voiced:
                    speech, quiet, last_partial, paused = [block], 0.0, time.perf_counter(), False
                continue
            speech.append(block)
            if voiced:
                quiet = 0.0
                paused = False
                last_voice_t = now()
            else:
                quiet += len(block) / RATE
            if not voiced and not paused and quiet >= self.pause_silence:
                # Probably the end: transcribe now so planning can start while we
                # wait to be sure.
                paused = True
                text = self.transcribe(np.concatenate(speech))
                if text:
                    self.on_text(text, False, None, True)
                continue
            if quiet >= self.end_silence:
                audio = np.concatenate(speech)[: -int(quiet * RATE) or None]
                speech = []
                if len(audio) > RATE * 0.25:
                    text = self.transcribe(audio)
                    if text:
                        self.latency.append(now() - last_voice_t)
                        self.on_text(text, True, last_voice_t, False)
            elif not paused and time.perf_counter() - last_partial >= self.partial_every and self.blocks.qsize() < 3:
                last_partial = time.perf_counter()
                text = self.transcribe(np.concatenate(speech))
                if text:
                    self.on_text(text, False, None, False)
