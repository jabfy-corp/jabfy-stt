"""STT engine: audio bytes in, transcript out.

faster-whisper is the decided engine (ADR-0008). The class is behind a
protocol so another backend (Kyutai, Parakeet) can be swapped in later.
Input is raw int16 mono PCM at 16 kHz (sttd.capture.SAMPLE_RATE).
"""

import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass
class Transcript:
    text: str
    stt_ms: float  # transcription time, for Performance > Latence (t_stt)


class SttEngine(Protocol):
    def warmup(self) -> None: ...
    def transcribe(self, pcm: bytes) -> Transcript: ...


class FasterWhisperEngine:
    def __init__(self, model: str = "base", language: str = "fr",
                 device: str = "cpu", compute_type: str = "int8"):
        self.model_name = model
        self.language = language
        self.device = device
        self.compute_type = compute_type
        self._model = None

    def warmup(self) -> None:
        """Load the model eagerly so the first utterance doesn't pay the
        load time (would otherwise inflate t_stt)."""
        self._get_model()

    def _get_model(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self.model_name, device=self.device, compute_type=self.compute_type
            )
        return self._model

    def transcribe(self, pcm: bytes) -> Transcript:
        if not pcm:
            return Transcript(text="", stt_ms=0.0)
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        t0 = time.perf_counter()
        segments, _info = self._get_model().transcribe(
            audio, language=self.language, vad_filter=True, beam_size=5
        )
        text = " ".join(s.text.strip() for s in segments).strip()
        return Transcript(text=text, stt_ms=(time.perf_counter() - t0) * 1000)
