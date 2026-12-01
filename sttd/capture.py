"""Microphone capture and utterance boundary detection.

`UtteranceDetector` is a pure state machine over int16 PCM chunks, so the
speech/silence logic is testable without audio hardware. `SoundDeviceCapture`
feeds it live microphone chunks.
"""

import math
import struct
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

INT16_MAX = 32768


def rms(chunk: bytes) -> float:
    """Root-mean-square of a 16-bit PCM chunk (replaces the removed `audioop`)."""
    samples = np.frombuffer(chunk, dtype=np.int16)
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))


@dataclass
class UtteranceDetector:
    """Emits utterance boundaries from a stream of PCM chunks.

    States: idle -> speech starts when RMS exceeds `silence_threshold`;
    speech ends after `silence_ms` of quiet, or at `max_utterance_s`.
    """

    sample_rate: int = 16000
    chunk_ms: int = 64
    silence_threshold: int = 500
    silence_ms: int = 1500
    max_utterance_s: float = 30.0

    _in_speech: bool = field(default=False, init=False)
    _buffer: list[bytes] = field(default_factory=list, init=False)
    _quiet_ms: int = field(default=0, init=False)

    def process(self, chunk: bytes) -> list[str]:
        """Feed one chunk. Returns boundary events: 'start' and/or 'end'."""
        events = []
        level = rms(chunk)

        if not self._in_speech:
            if level > self.silence_threshold:
                self._in_speech = True
                self._buffer = [chunk]
                self._quiet_ms = 0
                events.append("start")
            return events

        self._buffer.append(chunk)
        if level > self.silence_threshold:
            self._quiet_ms = 0
        else:
            self._quiet_ms += self.chunk_ms

        if self._quiet_ms >= self.silence_ms or self.duration_s >= self.max_utterance_s:
            events.append("end")
            self._in_speech = False

        return events

    @property
    def duration_s(self) -> float:
        bytes_per_s = self.sample_rate * 2  # int16 mono
        return sum(len(b) for b in self._buffer) / bytes_per_s

    def take_utterance(self) -> bytes:
        """Return the buffered utterance PCM and reset the buffer."""
        pcm = b"".join(self._buffer)
        self._buffer = []
        self._quiet_ms = 0
        return pcm


def pcm_to_wav(pcm: bytes, sample_rate: int = 16000) -> bytes:
    """Wrap raw int16 mono PCM in a WAV header (for WAV-consuming tools)."""
    data_size = len(pcm)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_size,
        b"WAVE",
        b"fmt ",
        16,
        1,  # PCM
        1,  # mono
        sample_rate,
        sample_rate * 2,
        2,
        16,
        b"data",
        data_size,
    )
    return header + pcm


class SoundDeviceCapture:
    """Yields utterance PCM bytes as the detector finds them on the mic."""

    def __init__(self, detector: UtteranceDetector):
        self.detector = detector

    def utterances(self) -> Iterator[tuple[str, bytes | None]]:
        """Yield ("start", None) then ("end", pcm_bytes) for each utterance."""
        import sounddevice as sd

        detector = self.detector
        frames_per_chunk = int(detector.sample_rate * detector.chunk_ms / 1000)

        with sd.InputStream(
            samplerate=detector.sample_rate,
            channels=1,
            dtype="int16",
            blocksize=frames_per_chunk,
        ) as stream:
            while True:
                data, _overflowed = stream.read(frames_per_chunk)
                for event in detector.process(data.tobytes()):
                    if event == "start":
                        yield ("start", None)
                    elif event == "end":
                        yield ("end", detector.take_utterance())
