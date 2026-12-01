"""Environment-based configuration for the listener daemon."""

import os
from dataclasses import dataclass, field


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


def _float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).lower() in ("1", "true", "yes")


@dataclass
class Config:
    # Audio capture (sample rate is fixed at 16 kHz — faster-whisper's input)
    chunk_ms: int = field(default_factory=lambda: _int("JABFY_STT_CHUNK_MS", 64))
    silence_threshold: int = field(default_factory=lambda: _int("JABFY_STT_SILENCE_THRESHOLD", 500))
    silence_ms: int = field(default_factory=lambda: _int("JABFY_STT_SILENCE_MS", 1500))
    max_utterance_s: float = field(default_factory=lambda: _float("JABFY_STT_MAX_UTTERANCE_S", 30.0))

    # STT engine (ADR-0008: faster-whisper; size pending WER measurement)
    model: str = field(default_factory=lambda: os.getenv("JABFY_STT_MODEL", "base"))
    language: str = field(default_factory=lambda: os.getenv("JABFY_STT_LANGUAGE", "fr"))
    device: str = field(default_factory=lambda: os.getenv("JABFY_STT_DEVICE", "cpu"))
    compute_type: str = field(default_factory=lambda: os.getenv("JABFY_STT_COMPUTE_TYPE", "int8"))

    # Emitters
    stdout_events: bool = field(default_factory=lambda: _bool("JABFY_STT_STDOUT_EVENTS", True))
    core_enabled: bool = field(default_factory=lambda: _bool("JABFY_STT_CORE_ENABLED", False))
    core_url: str = field(default_factory=lambda: os.getenv("JABFY_STT_CORE_URL", "http://localhost:8000"))
    core_path: str = field(default_factory=lambda: os.getenv("JABFY_STT_CORE_PATH", "/act"))
    core_model: str = field(default_factory=lambda: os.getenv("JABFY_STT_CORE_MODEL", "llama3.2"))
    core_timeout_s: float = field(default_factory=lambda: _float("JABFY_STT_CORE_TIMEOUT_S", 5.0))

    # Monitoring UI (GET /state contract)
    http_enabled: bool = field(default_factory=lambda: _bool("JABFY_STT_HTTP_ENABLED", False))
    http_host: str = field(default_factory=lambda: os.getenv("JABFY_STT_HTTP_HOST", "127.0.0.1"))
    http_port: int = field(default_factory=lambda: _int("JABFY_STT_HTTP_PORT", 5000))


def load() -> Config:
    return Config()
