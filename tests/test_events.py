import json

from sttd import events


def test_event_serialization():
    e = events.transcript("abc123", "allume le salon", 2.3456, 512.34)
    data = json.loads(e.to_json())
    assert data["type"] == "transcript"
    assert data["source"] == "jabfy-stt"
    assert data["correlation_id"] == "abc123"
    assert data["payload"]["text"] == "allume le salon"
    assert data["payload"]["duration_s"] == 2.346
    assert data["payload"]["stt_ms"] == 512.3
    assert "timestamp" in data


def test_event_types():
    assert json.loads(events.speech_start("c1").to_json())["type"] == "speech_start"
    assert json.loads(events.speech_end("c1", 1.0).to_json())["type"] == "speech_end"
    assert json.loads(events.partial("c1", "allu").to_json())["type"] == "partial"
    assert json.loads(events.error("c1", "boom").to_json())["type"] == "error"
