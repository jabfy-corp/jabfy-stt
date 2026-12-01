"""UtteranceDetector boundary logic, tested with synthesized PCM."""

import numpy as np

from sttd.capture import UtteranceDetector, pcm_to_wav, rms


def tone_chunk(n_samples: int = 1024, amp: int = 5000) -> bytes:
    return (np.sin(np.linspace(0, 6.28, n_samples)) * amp).astype(np.int16).tobytes()


def silence_chunk(n_samples: int = 1024) -> bytes:
    return np.zeros(n_samples, dtype=np.int16).tobytes()


def make_detector() -> UtteranceDetector:
    return UtteranceDetector(sample_rate=16000, chunk_ms=64, silence_threshold=500,
                             silence_ms=192, max_utterance_s=30.0)


def test_rms():
    assert rms(silence_chunk()) == 0.0
    assert 3000 < rms(tone_chunk(amp=5000)) < 4000
    assert rms(b"") == 0.0


def test_no_speech_no_events():
    det = make_detector()
    assert det.process(silence_chunk()) == []


def test_speech_start_and_end():
    det = make_detector()
    assert det.process(silence_chunk()) == []
    assert det.process(tone_chunk()) == ["start"]
    assert det.process(tone_chunk()) == []
    # 3 chunks * 64ms = 192ms of silence -> end
    assert det.process(silence_chunk()) == []
    assert det.process(silence_chunk()) == []
    assert det.process(silence_chunk()) == ["end"]
    pcm = det.take_utterance()
    assert len(pcm) > 0


def test_trailing_silence_trimmed():
    det = make_detector()  # silence_ms=192 -> 3 quiet chunks
    det.process(tone_chunk())
    det.process(tone_chunk())
    for _ in range(3):
        det.process(silence_chunk())
    pcm = det.take_utterance()
    assert len(pcm) == 2 * 2048  # only the 2 speech chunks, silence dropped


def test_max_utterance_caps():
    det = make_detector()
    det.max_utterance_s = 0.128  # exactly 2 chunks of 64ms
    assert det.process(tone_chunk()) == ["start"]
    assert det.process(tone_chunk()) == ["end"]


def test_pcm_to_wav_header():
    wav = pcm_to_wav(tone_chunk(), 16000)
    assert wav[:4] == b"RIFF" and wav[8:12] == b"WAVE"
    assert len(wav) == 44 + 2048
