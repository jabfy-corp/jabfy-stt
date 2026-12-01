import os
from unittest.mock import patch

from sttd.config import load


def test_defaults():
    with patch.dict(os.environ, {}, clear=True):
        cfg = load()
        assert cfg.model == "base"
        assert cfg.language == "fr"
        assert cfg.compute_type == "int8"
        assert cfg.core_path == "/act"
        assert cfg.stdout_events is True
        assert cfg.core_enabled is False


def test_env_overrides():
    with patch.dict(os.environ, {
        "JABFY_STT_MODEL": "small",
        "JABFY_STT_CORE_URL": "http://core:9000",
        "JABFY_STT_HTTP_ENABLED": "true",
    }):
        cfg = load()
        assert cfg.model == "small"
        assert cfg.core_url == "http://core:9000"
        assert cfg.http_enabled is True
