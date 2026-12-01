import io
import json
from unittest.mock import MagicMock, patch

from sttd import events
from sttd.emit import CoreHttpEmitter, JsonlEmitter


def test_jsonl_emitter():
    buf = io.StringIO()
    JsonlEmitter(stream=buf).emit(events.speech_start("c1"))
    line = json.loads(buf.getvalue())
    assert line["type"] == "speech_start" and line["correlation_id"] == "c1"


def test_core_emitter_posts_action_request():
    emitter = CoreHttpEmitter("http://core:8000/", "/act", "llama3.2")
    with patch("sttd.emit.requests.post") as mock_post:
        emitter.emit(events.transcript("cid1", "allume le salon", 1.0, 100.0))
        mock_post.assert_called_once_with(
            "http://core:8000/act",
            json={"model": "llama3.2", "prompt": "allume le salon", "device_state": {}},
            headers={"X-Correlation-ID": "cid1"},
            timeout=5.0,
        )


def test_core_emitter_ignores_non_transcript():
    emitter = CoreHttpEmitter("http://core:8000", "/act", "llama3.2")
    with patch("sttd.emit.requests.post") as mock_post:
        emitter.emit(events.speech_start("cid1"))
        mock_post.assert_not_called()


def test_core_emitter_swallows_failures():
    import requests as req

    emitter = CoreHttpEmitter("http://core:8000", "/act", "llama3.2")
    with patch("sttd.emit.requests.post", side_effect=req.ConnectionError("down")):
        emitter.emit(events.transcript("cid1", "test", 1.0, 1.0))  # must not raise
