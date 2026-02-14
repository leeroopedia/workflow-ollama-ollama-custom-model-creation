"""
Model builder that orchestrates the custom model creation pipeline.

Coordinates the end-to-end process: parse Modelfile, resolve base model,
validate adapters, upload blobs, and issue the create request to Ollama.

Reference: Ollama server/create.go (CreateHandler), cmd/cmd.go (CreateHandler)
"""

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Optional

from src.parser.modelfile_parser import Modelfile, ModelfileParser
from src.builder.model_resolver import ModelResolver, ResolvedModel
from src.utils.ollama_client import OllamaClient, OllamaClientError
from src.utils.digest import compute_file_sha256

logger = logging.getLogger(__name__)

# Supported adapter file extensions
ADAPTER_EXTENSIONS = {".gguf", ".safetensors"}


@dataclass
class BuildResult:
    """Result of a model build operation.

    Attributes:
        success: Whether the build succeeded.
        model_name: Name of the created model.
        message: Human-readable result message.
        base_model: Resolved base model info.
    """
    success: bool
    model_name: str
    message: str
    base_model: Optional[ResolvedModel] = None


class ModelBuilder:
    """Orchestrates the Ollama custom model creation workflow.

    Implements the five-step pipeline:
    1. Parse the Modelfile
    2. Resolve the base model
    3. Validate and prepare adapters
    4. Upload blobs to the Ollama server
    5. Issue the create request

    Args:
        client: OllamaClient for API communication.
        resolver: ModelResolver for base model lookup.

    Example:
        >>> client = OllamaClient()
        >>> resolver = ModelResolver(client)
        >>> builder = ModelBuilder(client, resolver)
        >>> result = builder.build("my-assistant", "path/to/Modelfile")
        >>> print(result.message)
    """

    def __init__(self, client: OllamaClient, resolver: ModelResolver):
        self.client = client
        self.resolver = resolver
        self.parser = ModelfileParser()

    def build(
        self,
        model_name: str,
        modelfile_path: str,
        quantize: Optional[str] = None,
        progress_fn: Optional[Callable[[str, float], None]] = None,
    ) -> BuildResult:
        """Build a custom model from a Modelfile.

        Args:
            model_name: Name for the new model (e.g., "my-assistant").
            modelfile_path: Path to the Modelfile.
            quantize: Optional quantization level (e.g., "q4_0", "q4_K_M").
            progress_fn: Optional callback(status, percent) for progress updates.

        Returns:
            BuildResult with success status and details.
        """
        def _progress(status: str, pct: float = 0.0) -> None:
            logger.info("[%.0f%%] %s", pct * 100, status)
            if progress_fn:
                progress_fn(status, pct)

        # Step 1: Parse the Modelfile
        _progress("Parsing Modelfile", 0.0)
        try:
            modelfile = self._parse_modelfile(modelfile_path)
        except Exception as e:
            return BuildResult(
                success=False,
                model_name=model_name,
                message=f"Failed to parse Modelfile: {e}",
            )

        # Step 2: Resolve the base model
        _progress("Resolving base model", 0.15)
        base_model = self.resolver.resolve(modelfile.from_model)
        logger.info(
            "Base model: %s (source=%s, available=%s)",
            base_model.name, base_model.source, base_model.available,
        )

        # Step 3: Validate adapter if present
        _progress("Validating configuration", 0.30)
        adapter_path = modelfile.adapter
        if adapter_path:
            try:
                self._validate_adapter(adapter_path, modelfile_path)
            except ValueError as e:
                return BuildResult(
                    success=False,
                    model_name=model_name,
                    message=f"Adapter validation failed: {e}",
                    base_model=base_model,
                )

        # Step 4: Upload blobs if needed
        _progress("Preparing files", 0.45)
        modelfile_dir = str(Path(modelfile_path).parent)
        create_request = modelfile.to_create_request(modelfile_dir)

        files_to_upload = self._collect_files_for_upload(create_request)
        if files_to_upload:
            _progress(f"Uploading {len(files_to_upload)} file(s)", 0.50)
            try:
                self._upload_blobs(files_to_upload, _progress)
            except OllamaClientError as e:
                return BuildResult(
                    success=False,
                    model_name=model_name,
                    message=f"Blob upload failed: {e}",
                    base_model=base_model,
                )

        # Add quantization if specified
        if quantize:
            create_request["quantize"] = quantize

        # Step 5: Create the model
        _progress("Creating model", 0.75)
        try:
            last_status = ""
            for progress in self.client.create_model(model_name, create_request):
                status = progress.get("status", "")
                if status != last_status:
                    _progress(status, 0.80)
                    last_status = status

                if "error" in progress:
                    return BuildResult(
                        success=False,
                        model_name=model_name,
                        message=f"Server error: {progress['error']}",
                        base_model=base_model,
                    )
        except OllamaClientError as e:
            return BuildResult(
                success=False,
                model_name=model_name,
                message=f"Model creation failed: {e}",
                base_model=base_model,
            )

        _progress("Model created successfully", 1.0)
        return BuildResult(
            success=True,
            model_name=model_name,
            message=f"Successfully created model '{model_name}' from {base_model.name}",
            base_model=base_model,
        )

    def build_from_string(
        self,
        model_name: str,
        modelfile_content: str,
        quantize: Optional[str] = None,
        progress_fn: Optional[Callable[[str, float], None]] = None,
    ) -> BuildResult:
        """Build a custom model from a Modelfile string.

        Args:
            model_name: Name for the new model.
            modelfile_content: Modelfile content as a string.
            quantize: Optional quantization level.
            progress_fn: Optional progress callback.

        Returns:
            BuildResult with success status and details.
        """
        import io
        import tempfile

        # Write content to a temp file for path resolution
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".modelfile", delete=False
        ) as tmp:
            tmp.write(modelfile_content)
            tmp_path = tmp.name

        try:
            return self.build(model_name, tmp_path, quantize, progress_fn)
        finally:
            os.unlink(tmp_path)

    def validate_modelfile(self, modelfile_path: str) -> list[str]:
        """Validate a Modelfile without building.

        Args:
            modelfile_path: Path to the Modelfile.

        Returns:
            List of validation issues (empty if valid).
        """
        issues = []

        # Parse
        try:
            modelfile = self._parse_modelfile(modelfile_path)
        except Exception as e:
            issues.append(f"Parse error: {e}")
            return issues

        # Check FROM
        if not modelfile.from_model:
            issues.append("Missing required FROM directive")
            return issues

        # Check base model availability
        base_model = self.resolver.resolve(modelfile.from_model)
        if not base_model.available and base_model.source != "remote":
            issues.append(
                f"Base model '{modelfile.from_model}' not found locally "
                "and does not appear to be a valid remote model name"
            )

        # Check adapter
        adapter_path = modelfile.adapter
        if adapter_path:
            modelfile_dir = str(Path(modelfile_path).parent)
            try:
                self._validate_adapter(adapter_path, modelfile_path)
            except ValueError as e:
                issues.append(str(e))

        # Check parameters
        params = modelfile.parameters
        for key, value in params.items():
            if key == "temperature":
                try:
                    temp = float(value) if isinstance(value, str) else value
                    if not 0.0 <= temp <= 2.0:
                        issues.append(
                            f"temperature {temp} outside typical range [0.0, 2.0]"
                        )
                except (ValueError, TypeError):
                    issues.append(f"Invalid temperature value: {value!r}")

            if key == "num_ctx":
                try:
                    ctx = int(value) if isinstance(value, str) else value
                    if ctx < 128:
                        issues.append(f"num_ctx {ctx} is unusually small (< 128)")
                except (ValueError, TypeError):
                    issues.append(f"Invalid num_ctx value: {value!r}")

        return issues

    def _parse_modelfile(self, modelfile_path: str) -> Modelfile:
        """Parse a Modelfile from path."""
        modelfile_path = os.path.expanduser(modelfile_path)
        if not os.path.isfile(modelfile_path):
            raise FileNotFoundError(f"Modelfile not found: {modelfile_path}")
        return self.parser.parse_file(modelfile_path)

    def _validate_adapter(self, adapter_ref: str, modelfile_path: str) -> None:
        """Validate an adapter file reference.

        Args:
            adapter_ref: Adapter path from the Modelfile.
            modelfile_path: Path to the Modelfile (for relative resolution).

        Raises:
            ValueError: If the adapter is invalid.
        """
        modelfile_dir = str(Path(modelfile_path).parent)

        # Resolve path
        path = os.path.expanduser(adapter_ref)
        if not os.path.isabs(path):
            path = os.path.join(modelfile_dir, path)

        if not os.path.exists(path):
            raise ValueError(f"Adapter path does not exist: {adapter_ref}")

        if os.path.isfile(path):
            ext = Path(path).suffix.lower()
            if ext not in ADAPTER_EXTENSIONS:
                raise ValueError(
                    f"Unsupported adapter format: {ext} "
                    f"(expected one of {ADAPTER_EXTENSIONS})"
                )

    def _collect_files_for_upload(self, request: dict) -> dict[str, str]:
        """Collect files that need to be uploaded as blobs.

        Args:
            request: Create request dictionary.

        Returns:
            Dictionary mapping file paths to their SHA-256 digests.
        """
        files = {}

        # Check FROM if it's a file path
        from_ref = request.get("from", "")
        if os.path.isfile(from_ref):
            digest = compute_file_sha256(from_ref)
            files[from_ref] = digest
            request["files"] = {from_ref: digest}

        # Check adapters
        adapters = request.get("adapters", {})
        for adapter_path in list(adapters.keys()):
            if os.path.isfile(adapter_path):
                digest = compute_file_sha256(adapter_path)
                files[adapter_path] = digest
                adapters[adapter_path] = digest

        return files

    def _upload_blobs(
        self,
        files: dict[str, str],
        progress_fn: Callable[[str, float], None],
    ) -> None:
        """Upload file blobs to the Ollama server.

        Args:
            files: Mapping of file paths to digests.
            progress_fn: Progress callback.
        """
        total = len(files)
        for i, (path, digest) in enumerate(files.items()):
            progress_fn(
                f"Uploading {Path(path).name} ({i + 1}/{total})",
                0.50 + (0.20 * (i / total)),
            )
            self.client.create_blob(digest, path)
