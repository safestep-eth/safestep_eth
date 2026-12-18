"""Tests for DetectorConfig validation and CLI behavior."""

from __future__ import annotations

import json
import pytest
from pydantic import ValidationError

from descam import DetectorConfig, cli


def test_config_rejects_max_chars_smaller_than_min_chars() -> None:
    with pytest.raises(ValidationError, match="max_chars"):
        DetectorConfig(min_chars=50, max_chars=49)


def test_config_normalizes_base_url_and_reads_nvidia_api_key(monkeypatch) -> None:
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-from-env")
    cfg = DetectorConfig(base_url="https://integrate.api.nvidia.com/v1///")
    assert cfg.base_url == "https://integrate.api.nvidia.com/v1"
    assert cfg.resolve_api_key() == "nvapi-from-env"


def test_cli_check_returns_nonzero_json_error_on_short_input(capsys) -> None:
    exit_code = cli.main(["check", "hi"])
    captured = capsys.readouterr()
    assert exit_code == 1
    err = json.loads(captured.err)
    assert err["code"] == "INPUT_TOO_SHORT"
