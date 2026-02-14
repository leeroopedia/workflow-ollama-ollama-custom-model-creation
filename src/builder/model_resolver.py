"""
Model resolver for base model lookup and validation.

Handles resolving FROM references to local models, remote models,
or local GGUF files. Mirrors the logic in Ollama's server/model.go
(parseFromModel) and server/images.go (GetModel).

Reference: Ollama server/model.go, server/images.go
"""

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from src.utils.ollama_client import OllamaClient, OllamaClientError

logger = logging.getLogger(__name__)

# Media types used in Ollama manifests
MEDIA_TYPE_MODEL = "application/vnd.ollama.image.model"
MEDIA_TYPE_ADAPTER = "application/vnd.ollama.image.adapter"
MEDIA_TYPE_PROJECTOR = "application/vnd.ollama.image.projector"
MEDIA_TYPE_TEMPLATE = "application/vnd.ollama.image.template"
MEDIA_TYPE_SYSTEM = "application/vnd.ollama.image.system"
MEDIA_TYPE_PARAMS = "application/vnd.ollama.image.params"
MEDIA_TYPE_LICENSE = "application/vnd.ollama.image.license"
MEDIA_TYPE_MESSAGES = "application/vnd.ollama.image.messages"

# GGUF magic bytes
GGUF_MAGIC = b"GGUF"


@dataclass
class ResolvedModel:
    """Result of resolving a base model reference.

    Attributes:
        name: Model name as specified in FROM.
        source: How the model was resolved ("local", "remote", "file").
        model_path: Path to the model weights file (if local).
        adapter_paths: Paths to any adapter files.
        system_prompt: Default system prompt from the base model.
        template: Chat template from the base model.
        parameters: Default parameters from the base model.
        license_text: License from the base model.
        available: Whether the model is available for use.
    """
    name: str
    source: str = "unknown"
    model_path: Optional[str] = None
    adapter_paths: list[str] = field(default_factory=list)
    system_prompt: Optional[str] = None
    template: Optional[str] = None
    parameters: dict = field(default_factory=dict)
    license_text: Optional[str] = None
    available: bool = False


class ModelResolver:
    """Resolves FROM references to model metadata.

    Checks local Ollama models first, falls back to treating the reference
    as a file path if it points to a GGUF file.

    Args:
        client: OllamaClient instance for API communication.

    Example:
        >>> resolver = ModelResolver(OllamaClient())
        >>> resolved = resolver.resolve("llama3:latest")
        >>> print(resolved.source)
        'local'
    """

    def __init__(self, client: OllamaClient):
        self.client = client

    def resolve(self, from_ref: str) -> ResolvedModel:
        """Resolve a FROM reference to model metadata.

        Tries resolution in order:
        1. Local GGUF file path
        2. Local Ollama model (via /api/show)
        3. Mark as needing pull from registry

        Args:
            from_ref: The FROM directive value (model name or file path).

        Returns:
            ResolvedModel with available information.
        """
        # 1. Check if it's a local GGUF file
        resolved = self._resolve_as_file(from_ref)
        if resolved:
            return resolved

        # 2. Check if it's a local Ollama model
        resolved = self._resolve_as_local_model(from_ref)
        if resolved:
            return resolved

        # 3. Model needs to be pulled
        logger.info(
            "Model %r not found locally; it will be pulled during creation",
            from_ref,
        )
        return ResolvedModel(
            name=from_ref,
            source="remote",
            available=False,
        )

    def _resolve_as_file(self, from_ref: str) -> Optional[ResolvedModel]:
        """Try to resolve the reference as a local GGUF file."""
        path = os.path.expanduser(from_ref)
        if not os.path.isfile(path):
            return None

        # Validate GGUF magic bytes
        if not self._is_gguf_file(path):
            logger.warning(
                "File %s exists but does not appear to be a valid GGUF file",
                path,
            )
            return None

        logger.info("Resolved FROM as local GGUF file: %s", path)
        return ResolvedModel(
            name=from_ref,
            source="file",
            model_path=os.path.abspath(path),
            available=True,
        )

    def _resolve_as_local_model(self, from_ref: str) -> Optional[ResolvedModel]:
        """Try to resolve the reference as a local Ollama model."""
        try:
            info = self.client.show_model(from_ref)
        except OllamaClientError:
            return None

        resolved = ResolvedModel(
            name=from_ref,
            source="local",
            available=True,
        )

        # Extract details from the show response
        if "system" in info:
            resolved.system_prompt = info["system"]
        if "template" in info:
            resolved.template = info["template"]
        if "parameters" in info:
            resolved.parameters = _parse_parameters_string(info["parameters"])
        if "license" in info:
            resolved.license_text = info["license"]

        details = info.get("details", {})
        logger.info(
            "Resolved FROM as local model: %s (family: %s, params: %s)",
            from_ref,
            details.get("family", "unknown"),
            details.get("parameter_size", "unknown"),
        )
        return resolved

    def _is_gguf_file(self, path: str) -> bool:
        """Check if a file has the GGUF magic bytes."""
        try:
            with open(path, "rb") as f:
                magic = f.read(4)
                return magic == GGUF_MAGIC
        except (IOError, OSError):
            return False

    def list_available_models(self) -> list[dict]:
        """List all locally available models.

        Returns:
            List of model metadata dictionaries.
        """
        try:
            return self.client.list_models()
        except OllamaClientError as e:
            logger.error("Failed to list models: %s", e)
            return []


def _parse_parameters_string(params_str: str) -> dict:
    """Parse a parameters string from the show API response.

    The show API returns parameters as a multi-line string like:
        temperature    0.7
        num_ctx        4096

    Args:
        params_str: Multi-line parameter string.

    Returns:
        Dictionary of parameter names to values.
    """
    params = {}
    for line in params_str.strip().splitlines():
        parts = line.split()
        if len(parts) >= 2:
            key = parts[0].strip()
            value = parts[-1].strip()
            # Try numeric conversion
            try:
                if "." in value:
                    params[key] = float(value)
                else:
                    params[key] = int(value)
            except ValueError:
                params[key] = value
    return params
