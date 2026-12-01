"""Shared daemon state, exposed read-only via GET /state."""

import threading

_lock = threading.Lock()
_state = {"status": "idle", "messages": []}


def set_status(status: str) -> None:
    with _lock:
        _state["status"] = status


def add_message(role: str, text: str) -> None:
    with _lock:
        _state["messages"].append({"role": role, "text": text})


def snapshot() -> dict:
    with _lock:
        return {"status": _state["status"], "messages": list(_state["messages"])}
