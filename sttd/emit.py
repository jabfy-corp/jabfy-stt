"""Emitters: where listener events go.

- JsonlEmitter: JSONL on stdout (pipeable into other tools / the bus).
- CoreHttpEmitter: forwards final transcripts to jabfy-core's POST /act
  contract, carrying the correlation_id in a header.
"""

import logging
import sys
from typing import Protocol

import requests

from sttd import events

logger = logging.getLogger(__name__)


class Emitter(Protocol):
    def emit(self, event: events.Event) -> None: ...


class JsonlEmitter:
    def __init__(self, stream=None):
        self.stream = stream or sys.stdout

    def emit(self, event: events.Event) -> None:
        print(event.to_json(), file=self.stream, flush=True)


class CoreHttpEmitter:
    """POSTs transcripts to Core's ActionRequest contract ({model, prompt,
    device_state}). Failures are logged, never raised: the listener keeps
    listening."""

    def __init__(self, url: str, path: str, model: str, timeout_s: float = 5.0):
        self.endpoint = url.rstrip("/") + path
        self.model = model
        self.timeout_s = timeout_s

    def emit(self, event: events.Event) -> None:
        if event.type != "transcript":
            return
        try:
            requests.post(
                self.endpoint,
                json={
                    "model": self.model,
                    "prompt": event.payload["text"],
                    "device_state": {},
                },
                headers={"X-Correlation-ID": event.correlation_id},
                timeout=self.timeout_s,
            ).raise_for_status()
        except requests.RequestException as exc:
            logger.warning("Core call failed: %s", exc)


class CompositeEmitter:
    def __init__(self, emitters: list[Emitter]):
        self.emitters = emitters

    def emit(self, event: events.Event) -> None:
        for e in self.emitters:
            e.emit(event)
