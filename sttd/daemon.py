"""The listener loop: capture -> transcribe -> emit events -> Core."""

import logging
import queue

from sttd import events, state
from sttd.capture import SAMPLE_RATE, CaptureThread, SoundDeviceCapture, UtteranceDetector
from sttd.config import Config, load
from sttd.emit import CompositeEmitter, CoreHttpEmitter, JsonlEmitter
from sttd.engine import FasterWhisperEngine

logger = logging.getLogger(__name__)


def build_emitter(cfg: Config) -> CompositeEmitter:
    emitters = []
    if cfg.stdout_events:
        emitters.append(JsonlEmitter())
    if cfg.core_enabled and cfg.core_url:
        emitters.append(
            CoreHttpEmitter(cfg.core_url, cfg.core_path, cfg.core_model, cfg.core_timeout_s)
        )
    return CompositeEmitter(emitters)


def run(cfg: Config) -> None:
    detector = UtteranceDetector(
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
        "jabfy-stt starting (model=%s, lang=%s, device=%s/%s)",
        cfg.model, cfg.language, cfg.device, cfg.compute_type,
    )
    engine.warmup()
    logger.info("STT engine ready, listening")

    items: "queue.Queue[tuple[str, bytes | str | None]]" = queue.Queue()
    CaptureThread(capture, items).start()

    cid = ""
    for kind, payload in iter(items.get, None):
        if kind == "start":
            cid = events.new_correlation_id()
            state.set_status("listening")
            emitter.emit(events.speech_start(cid))
            continue

        if kind == "error":
            emitter.emit(events.error(cid, payload if isinstance(payload, str) else "capture error"))
            state.set_status("idle")
            continue

        duration = len(payload) / (SAMPLE_RATE * 2)
        emitter.emit(events.speech_end(cid, duration))
        state.set_status("transcribing")

        try:
            result = engine.transcribe(payload)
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
