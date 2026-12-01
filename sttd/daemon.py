"""The listener loop: capture -> transcribe -> emit events -> Core."""

import logging
import threading

from sttd import events, state
from sttd.capture import SoundDeviceCapture, UtteranceDetector
from sttd.config import Config, load
from sttd.emit import CompositeEmitter, CoreHttpEmitter, JsonlEmitter
from sttd.engine import FasterWhisperEngine

logger = logging.getLogger(__name__)


def build_emitter(cfg: Config) -> CompositeEmitter:
    emitters = []
    if cfg.stdout_events:
        emitters.append(JsonlEmitter())
    if cfg.core_url:
        emitters.append(
            CoreHttpEmitter(cfg.core_url, cfg.core_path, cfg.core_model, cfg.core_timeout_s)
        )
    return CompositeEmitter(emitters)


def run(cfg: Config) -> None:
    detector = UtteranceDetector(
        sample_rate=cfg.sample_rate,
        chunk_ms=cfg.chunk_ms,
        silence_threshold=cfg.silence_threshold,
        silence_ms=cfg.silence_ms,
        max_utterance_s=cfg.max_utterance_s,
    )
    capture = SoundDeviceCapture(detector)
    engine = FasterWhisperEngine(cfg.model, cfg.language, cfg.device, cfg.compute_type)
    emitter = build_emitter(cfg)

    if cfg.http_enabled:
        from sttd.server import start_in_thread

        start_in_thread(cfg.http_host, cfg.http_port)

    logger.info(
        "jabfy-stt listening (model=%s, lang=%s, device=%s/%s)",
        cfg.model, cfg.language, cfg.device, cfg.compute_type,
    )

    for kind, pcm in capture.utterances():
        if kind == "start":
            cid = events.new_correlation_id()
            state.set_status("listening")
            emitter.emit(events.speech_start(cid))
            continue

        duration = len(pcm) / (cfg.sample_rate * 2)
        emitter.emit(events.speech_end(cid, duration))
        state.set_status("transcribing")

        try:
            result = engine.transcribe(pcm, cfg.sample_rate)
        except Exception as exc:  # keep listening on engine failure
            logger.exception("Transcription failed")
            emitter.emit(events.error(cid, str(exc)))
            state.set_status("idle")
            continue

        if result.text:
            state.add_message("user", result.text)
            emitter.emit(events.transcript(cid, result.text, duration, result.stt_ms))

        state.set_status("idle")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    run(load())
