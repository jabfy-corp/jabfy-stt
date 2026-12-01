"""Shared daemon state, exposed read-only via GET /state."""

import threading

MAX_MESSAGES = 100  # cap so a long-running daemon doesn't grow forever

_lock = threading.Lock()
_state = {"status": "idle", "messages": []}
_counter = 0


def set_status(status: str) -> None:
    with _lock:
        _state["status"] = status


def add_message(role: str, text: str) -> None:
    global _counter
    with _lock:
        _counter += 1
        _state["messages"].append({"id": _counter, "role": role, "text": text})
        del _state["messages"][:-MAX_MESSAGES]


def snapshot() -> dict:
    with _lock:
        return {"status": _state["status"], "messages": list(_state["messages"])}
