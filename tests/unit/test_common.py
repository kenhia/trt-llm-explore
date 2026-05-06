"""Tests for src/common.py — shared utilities."""

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from src.common import (
    CONVERTER_PATHS,
    format_error,
    resolve_trtllm_home,
)


class TestResolveTrtllmHome:
    """Tests for $TRTLLM_HOME resolution."""

    def test_returns_path_when_set_and_exists(self, tmp_path):
        with patch.dict(os.environ, {"TRTLLM_HOME": str(tmp_path)}):
            result = resolve_trtllm_home()
            assert result == tmp_path

    def test_raises_when_not_set(self):
        with patch.dict(os.environ, {}, clear=True):
            os.environ.pop("TRTLLM_HOME", None)
            with pytest.raises(SystemExit) as exc_info:
                resolve_trtllm_home()
            assert exc_info.value.code != 0

    def test_raises_when_path_does_not_exist(self):
        with patch.dict(os.environ, {"TRTLLM_HOME": "/nonexistent/path/abc123"}):
            with pytest.raises(SystemExit) as exc_info:
                resolve_trtllm_home()
            assert exc_info.value.code != 0

    def test_returns_pathlib_path(self, tmp_path):
        with patch.dict(os.environ, {"TRTLLM_HOME": str(tmp_path)}):
            result = resolve_trtllm_home()
            assert isinstance(result, Path)


class TestFormatError:
    """Tests for error formatting."""

    def test_basic_error(self):
        msg = format_error("something went wrong")
        assert "ERROR" in msg
        assert "something went wrong" in msg

    def test_error_with_hint(self):
        msg = format_error("not found", hint="check $TRTLLM_HOME")
        assert "not found" in msg
        assert "check $TRTLLM_HOME" in msg


class TestConverterPaths:
    """Tests for architecture-to-converter mapping."""

    def test_llama_converter_exists(self):
        assert "llama" in CONVERTER_PATHS
        assert "convert_checkpoint.py" in CONVERTER_PATHS["llama"]

    def test_qwen_converter_exists(self):
        assert "qwen" in CONVERTER_PATHS
        assert "convert_checkpoint.py" in CONVERTER_PATHS["qwen"]

    def test_all_converters_are_absolute_container_paths(self):
        for arch, path in CONVERTER_PATHS.items():
            assert path.startswith("/app/examples/"), (
                f"{arch} converter path should start with /app/examples/"
            )
