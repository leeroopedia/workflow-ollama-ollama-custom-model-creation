"""Tests for the model builder module."""

import io
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.builder.model_builder import ModelBuilder
from src.builder.model_resolver import ModelResolver, ResolvedModel
from src.utils.ollama_client import OllamaClient, OllamaClientError


@pytest.fixture
def mock_client():
    client = MagicMock(spec=OllamaClient)
    client.host = "http://127.0.0.1:11434"
    client.check_health.return_value = True
    return client


@pytest.fixture
def mock_resolver(mock_client):
    resolver = ModelResolver(mock_client)
    return resolver


class TestModelResolver:
    """Tests for ModelResolver."""

    def test_resolve_local_model(self, mock_client):
        mock_client.show_model.return_value = {
            "system": "You are helpful.",
            "template": "{{ .Prompt }}",
            "parameters": "temperature    0.7\nnum_ctx    4096",
            "details": {
                "family": "llama",
                "parameter_size": "8B",
            },
        }
        resolver = ModelResolver(mock_client)
        result = resolver.resolve("llama3")

        assert result.source == "local"
        assert result.available is True
        assert result.system_prompt == "You are helpful."
        assert result.parameters["temperature"] == 0.7

    def test_resolve_remote_model(self, mock_client):
        mock_client.show_model.side_effect = OllamaClientError("not found", 404)
        resolver = ModelResolver(mock_client)
        result = resolver.resolve("llama3")

        assert result.source == "remote"
        assert result.available is False

    def test_resolve_file_nonexistent(self, mock_client):
        resolver = ModelResolver(mock_client)
        mock_client.show_model.side_effect = OllamaClientError("not found", 404)
        result = resolver.resolve("/nonexistent/model.gguf")
        assert result.source == "remote"
        assert result.available is False

    def test_list_available_models(self, mock_client):
        mock_client.list_models.return_value = [
            {"name": "llama3:latest"},
            {"name": "codellama:latest"},
        ]
        resolver = ModelResolver(mock_client)
        models = resolver.list_available_models()
        assert len(models) == 2


class TestModelBuilder:
    """Tests for ModelBuilder."""

    def test_build_missing_modelfile(self, mock_client, mock_resolver):
        builder = ModelBuilder(mock_client, mock_resolver)
        result = builder.build("test-model", "/nonexistent/Modelfile")
        assert result.success is False
        assert "not found" in result.message.lower() or "parse" in result.message.lower()

    def test_validate_modelfile(self, tmp_path, mock_client, mock_resolver):
        modelfile = tmp_path / "Modelfile"
        modelfile.write_text("FROM llama3\nPARAMETER temperature 0.5\n")

        mock_client.show_model.return_value = {
            "details": {"family": "llama"},
        }

        builder = ModelBuilder(mock_client, mock_resolver)
        issues = builder.validate_modelfile(str(modelfile))
        assert len(issues) == 0

    def test_validate_modelfile_bad_temperature(self, tmp_path, mock_client, mock_resolver):
        modelfile = tmp_path / "Modelfile"
        modelfile.write_text("FROM llama3\nPARAMETER temperature 5.0\n")

        mock_client.show_model.return_value = {
            "details": {"family": "llama"},
        }

        builder = ModelBuilder(mock_client, mock_resolver)
        issues = builder.validate_modelfile(str(modelfile))
        assert any("temperature" in i for i in issues)

    def test_validate_modelfile_bad_syntax(self, tmp_path, mock_client, mock_resolver):
        modelfile = tmp_path / "Modelfile"
        modelfile.write_text("INVALID directive\n")

        builder = ModelBuilder(mock_client, mock_resolver)
        issues = builder.validate_modelfile(str(modelfile))
        assert len(issues) > 0
        assert any("parse" in i.lower() or "error" in i.lower() for i in issues)
