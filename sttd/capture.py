"""Microphone capture and utterance boundary detection.

`UtteranceDetector` is a pure state machine over int16 PCM chunks, so the
speech/silence logic is testable without audio hardware. `SoundDeviceCapture`
feeds it live microphone chunks, and `CaptureThread` runs the whole thing off
the main loop so inference and HTTP emission can't starve PortAudio.
"""

import logging
import queue
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000  # faster-whisper expects 16 kHz input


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

    sample_rate: int = SAMPLE_RATE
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
            self._trim_trailing_silence()
            events.append("end")
            self._in_speech = False

        return events

    def _trim_trailing_silence(self) -> None:
        """Drop the quiet chunks at the end of the buffer so the utterance
        duration and the audio sent to the engine only cover real speech."""
        trailing = min(self._quiet_ms // self.chunk_ms, len(self._buffer))
        if trailing:
            del self._buffer[-trailing:]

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


def pcm_to_wav(pcm: bytes, sample_rate: int = SAMPLE_RATE) -> bytes:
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
                data, overflowed = stream.read(frames_per_chunk)
                if overflowed:
                    logger.warning("Audio input overflowed; samples dropped")
                for event in detector.process(data.tobytes()):
                    if event == "start":
                        yield ("start", None)
                    elif event == "end":
                        yield ("end", detector.take_utterance())


class CaptureThread(threading.Thread):
    """Feeds utterances to a queue from a dedicated thread.

    Without this, the main loop stops reading the mic for the whole duration
    of each transcription/Core call and PortAudio's buffer overruns.
    Items put on the queue: ("start", None), ("end", pcm_bytes),
    ("error", message).
    """

    def __init__(self, capture: SoundDeviceCapture, out: "queue.Queue",
                 retry_delay_s: float = 2.0):
        super().__init__(daemon=True, name="sttd-capture")
        self._capture = capture
        self._out = out
        self._retry_delay_s = retry_delay_s

    def run(self) -> None:
        while True:
            try:
                for item in self._capture.utterances():
                    self._out.put(item)
            except Exception as exc:
                logger.exception("Audio capture failed; retrying in %.1fs", self._retry_delay_s)
                self._out.put(("error", str(exc)))
                time.sleep(self._retry_delay_s)
