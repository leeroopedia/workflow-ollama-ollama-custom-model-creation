"""
HTTP client for interacting with the Ollama API.

Provides methods for model creation, listing, and blob management
against a running Ollama server instance.

Reference: Ollama api/client.go
"""

import hashlib
import json
import logging
import os
from typing import Callable, Iterator, Optional
from urllib.parse import urljoin

import requests

logger = logging.getLogger(__name__)

DEFAULT_HOST = "http://127.0.0.1:11434"


class OllamaClientError(Exception):
    """Error communicating with the Ollama API."""

    def __init__(self, message: str, status_code: Optional[int] = None):
        self.status_code = status_code
        super().__init__(message)


class OllamaClient:
    """Client for the Ollama REST API.

    Args:
        host: Ollama server URL (default: http://127.0.0.1:11434).
        timeout: Request timeout in seconds.

    Example:
        >>> client = OllamaClient()
        >>> for progress in client.create_model("mymodel", request):
        ...     print(progress["status"])
    """

    def __init__(
        self,
        host: Optional[str] = None,
        timeout: int = 300,
    ):
        self.host = (host or os.environ.get("OLLAMA_HOST", DEFAULT_HOST)).rstrip("/")
        self.timeout = timeout
        self._session = requests.Session()

    def create_model(
        self,
        name: str,
        request: dict,
        stream: bool = True,
    ) -> Iterator[dict]:
        """Create a model via the Ollama API.

        Sends a POST request to /api/create and yields progress updates.

        Args:
            name: Name for the new model (e.g., "my-assistant").
            request: Create request body from Modelfile.to_create_request().
            stream: Whether to stream progress responses.

        Yields:
            Progress response dictionaries with "status" field.

        Raises:
            OllamaClientError: If the request fails.
        """
        request["name"] = name
        request["stream"] = stream

        url = f"{self.host}/api/create"
        logger.info("Creating model %r via %s", name, url)

        try:
            response = self._session.post(
                url,
                json=request,
                stream=stream,
                timeout=self.timeout,
            )
            response.raise_for_status()
        except requests.ConnectionError as e:
            raise OllamaClientError(
                f"Cannot connect to Ollama at {self.host}. "
                "Is the Ollama server running? Start it with: ollama serve"
            ) from e
        except requests.HTTPError as e:
            body = e.response.text if e.response else ""
            raise OllamaClientError(
                f"Create request failed: {body}",
                status_code=e.response.status_code if e.response else None,
            ) from e

        if stream:
            for line in response.iter_lines(decode_unicode=True):
                if line:
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        logger.warning("Skipping non-JSON line: %s", line)
        else:
            yield response.json()

    def create_blob(self, digest: str, file_path: str) -> None:
        """Upload a blob to the Ollama server.

        Args:
            digest: SHA256 digest of the file (sha256:<hex>).
            file_path: Path to the file to upload.

        Raises:
            OllamaClientError: If the upload fails.
        """
        url = f"{self.host}/api/blobs/{digest}"

        # Check if blob already exists
        try:
            head_resp = self._session.head(url, timeout=self.timeout)
            if head_resp.status_code == 200:
                logger.info("Blob %s already exists, skipping upload", digest[:20])
                return
        except requests.RequestException:
            pass

        file_size = os.path.getsize(file_path)
        logger.info(
            "Uploading blob %s (%d bytes) from %s",
            digest[:20], file_size, file_path,
        )

        with open(file_path, "rb") as f:
            try:
                response = self._session.post(
                    url,
                    data=f,
                    headers={"Content-Type": "application/octet-stream"},
                    timeout=self.timeout,
                )
                response.raise_for_status()
            except requests.HTTPError as e:
                raise OllamaClientError(
                    f"Blob upload failed for {digest}: {e.response.text}",
                    status_code=e.response.status_code,
                ) from e

    def list_models(self) -> list[dict]:
        """List all locally available models.

        Returns:
            List of model info dictionaries.

        Raises:
            OllamaClientError: If the request fails.
        """
        url = f"{self.host}/api/tags"
        try:
            response = self._session.get(url, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
            return data.get("models", [])
        except requests.ConnectionError as e:
            raise OllamaClientError(
                f"Cannot connect to Ollama at {self.host}. "
                "Is the Ollama server running?"
            ) from e
        except requests.HTTPError as e:
            raise OllamaClientError(
                f"List request failed: {e.response.text}",
                status_code=e.response.status_code,
            ) from e

    def show_model(self, name: str) -> dict:
        """Show details of a specific model.

        Args:
            name: Model name (e.g., "llama3:latest").

        Returns:
            Model details dictionary.

        Raises:
            OllamaClientError: If the request fails.
        """
        url = f"{self.host}/api/show"
        try:
            response = self._session.post(
                url,
                json={"name": name},
                timeout=self.timeout,
            )
            response.raise_for_status()
            return response.json()
        except requests.HTTPError as e:
            raise OllamaClientError(
                f"Show request failed for {name}: {e.response.text}",
                status_code=e.response.status_code,
            ) from e

    def check_health(self) -> bool:
        """Check if the Ollama server is reachable.

        Returns:
            True if the server responds, False otherwise.
        """
        try:
            response = self._session.get(
                self.host, timeout=5
            )
            return response.status_code == 200
        except requests.RequestException:
            return False
