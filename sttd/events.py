"""Events emitted by the listener. Serialized as JSONL to consumers."""

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

SOURCE = "jabfy-stt"


@dataclass
class Event:
    """One event on the listener's output stream.

    `correlation_id` follows a demand across components so end-to-end
    latency (Performance > Latence) can be measured per stage.
    """

    type: str  # speech_start | partial | transcript | speech_end | error
    payload: dict[str, Any] = field(default_factory=dict)
    correlation_id: str = ""
    timestamp: float = field(default_factory=time.time)
    source: str = SOURCE

    def to_json(self) -> str:
        return json.dumps(
            {
                "type": self.type,
                "payload": self.payload,
                "correlation_id": self.correlation_id,
                "timestamp": self.timestamp,
                "source": self.source,
            },
            ensure_ascii=False,
        )


def speech_start(correlation_id: str) -> Event:
    return Event("speech_start", correlation_id=correlation_id)


def transcript(correlation_id: str, text: str, duration_s: float, stt_ms: float) -> Event:
    return Event(
        "transcript",
        payload={"text": text, "duration_s": round(duration_s, 3), "stt_ms": round(stt_ms, 1)},
        correlation_id=correlation_id,
    )


def partial(correlation_id: str, text: str) -> Event:
    return Event("partial", payload={"text": text}, correlation_id=correlation_id)


def speech_end(correlation_id: str, duration_s: float) -> Event:
    return Event("speech_end", payload={"duration_s": round(duration_s, 3)}, correlation_id=correlation_id)


def error(correlation_id: str, message: str) -> Event:
    return Event("error", payload={"message": message}, correlation_id=correlation_id)


def new_correlation_id() -> str:
    return uuid.uuid4().hex[:12]
