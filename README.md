# jabfy-stt

Speech-to-text listener for Jabfy. Captures the microphone, detects utterance boundaries, transcribes French speech locally with faster-whisper (ADR-0008), and emits text events to jabfy-core.

Scope: **listener only**. Reasoning lives in jabfy-core, voice output in jabfy-tts.

---

## Pipeline

```
microphone
    │
    ▼
sttd/capture.py — capture thread + UtteranceDetector (speech/silence boundaries)
    │
    ▼
sttd/engine.py  — faster-whisper transcription (local, CPU/int8)
    │
    ▼
sttd/events.py  — speech_start · transcript · speech_end (+ correlation_id)
    │
    ├──► stdout JSONL   — pipeable event stream
    └──► jabfy-core     — POST /act {model, prompt, device_state}
```

Each demand carries a `correlation_id` so end-to-end latency can be measured per stage (see jabfy-docs › Performance › Latence).

---

## Requirements

- Python 3.10+
- A working microphone

## Installation

```bash
pip install -r requirements.txt
```

## Run

```bash
python -m sttd
```

The daemon listens continuously — audio capture runs on a dedicated thread so transcription and Core calls never starve the microphone. Every utterance produces a `speech_start` / `transcript` / `speech_end` event sequence on stdout (JSONL). Set `JABFY_STT_CORE_ENABLED=true` to also post transcripts to jabfy-core.

### Monitoring UI (optional)

```bash
JABFY_STT_HTTP_ENABLED=true python -m sttd
```

Serves `GET /` and `GET /state` on `127.0.0.1:5000` (the documented "Suivi de la voix" contract). Read-only.

---

## Configuration

| Variable | Default | Role |
|---|---|---|
| `JABFY_STT_MODEL` | `base` | Whisper size — `base` or `small` pending the WER measurement (ADR-0008) |
| `JABFY_STT_LANGUAGE` | `fr` | Forced transcription language |
| `JABFY_STT_DEVICE` / `JABFY_STT_COMPUTE_TYPE` | `cpu` / `int8` | Inference backend |
| `JABFY_STT_SILENCE_THRESHOLD` | `500` | RMS level that counts as speech |
| `JABFY_STT_SILENCE_MS` | `1500` | Quiet time that ends an utterance |
| `JABFY_STT_MAX_UTTERANCE_S` | `30` | Hard cap per utterance |
| `JABFY_STT_STDOUT_EVENTS` | `true` | Emit JSONL events on stdout |
| `JABFY_STT_CORE_ENABLED` | `false` | POST transcripts to jabfy-core |
| `JABFY_STT_CORE_URL` | `http://localhost:8000` | jabfy-core base URL (HTTP; use HTTPS on a network) |
| `JABFY_STT_CORE_PATH` | `/act` | Core endpoint receiving transcripts |
| `JABFY_STT_CORE_MODEL` | `llama3.2` | Model name sent in Core's ActionRequest |
| `JABFY_STT_HTTP_ENABLED` | `false` | Enable the monitoring UI |
| `JABFY_STT_HTTP_HOST` / `JABFY_STT_HTTP_PORT` | `127.0.0.1` / `5000` | UI bind address |

## Events

```json
{"type": "speech_start", "correlation_id": "f2a1...", "timestamp": 1733..., "source": "jabfy-stt", "payload": {}}
{"type": "transcript", "correlation_id": "f2a1...", "payload": {"text": "Allume le salon", "duration_s": 1.92, "stt_ms": 480.2}}
{"type": "speech_end",  "correlation_id": "f2a1...", "payload": {"duration_s": 1.92}}
```

`stt_ms` is the `t_stt` measurement point from jabfy-docs › Performance › Latence.

---

## Tests and WER

```bash
pip install -r requirements-dev.txt
pytest
```

The WER harness implements the protocol from jabfy-docs › Performance › WER: record the WAVs listed in `tests/data/phrases.json`, then:

```bash
python scripts/wer.py --model base
python scripts/wer.py --model small
```

## File Reference

| File | Role |
|---|---|
| `sttd/daemon.py` | Listener loop tying capture → engine → emitters |
| `sttd/capture.py` | `UtteranceDetector` (pure logic) + `SoundDeviceCapture` + `CaptureThread` |
| `sttd/engine.py` | `SttEngine` protocol + `FasterWhisperEngine` |
| `sttd/events.py` | Event schema + correlation ids |
| `sttd/emit.py` | JSONL stdout + Core HTTP emitters |
| `sttd/state.py` | Shared daemon state |
| `sttd/server.py` | Monitoring UI (`GET /state` contract) |
| `sttd/config.py` | Environment configuration |
| `scripts/wer.py` | WER measurement harness |

## Responsibilities in the Jabfy ecosystem

- Wake word detection *(planned — openWakeWord, per veille › wake-word)*
- Microphone stream capture and utterance boundary detection
- Speech-to-text transcription
- Feeding transcribed text to jabfy-core

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).
