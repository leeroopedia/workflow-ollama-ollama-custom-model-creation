"""
SHA-256 digest utilities for content-addressable storage.

Ollama uses SHA-256 digests to identify model blobs. This module provides
helpers for computing digests in the same format used by Ollama.

Reference: Ollama server/images.go (GetSHA256Digest)
"""

import hashlib
import logging
import os
from pathlib import Path
from typing import BinaryIO

logger = logging.getLogger(__name__)


def compute_sha256(data: bytes) -> str:
    """Compute SHA-256 digest of bytes in Ollama's format.

    Args:
        data: Raw bytes to hash.

    Returns:
        Digest string in "sha256:<hex>" format.
    """
    h = hashlib.sha256(data).hexdigest()
    return f"sha256:{h}"


def compute_file_sha256(file_path: str, chunk_size: int = 8192) -> str:
    """Compute SHA-256 digest of a file in Ollama's format.

    Reads the file in chunks to handle large model files efficiently.

    Args:
        file_path: Path to the file.
        chunk_size: Read buffer size in bytes.

    Returns:
        Digest string in "sha256:<hex>" format.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    sha256 = hashlib.sha256()
    total_bytes = 0

    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            sha256.update(chunk)
            total_bytes += len(chunk)

    digest = f"sha256:{sha256.hexdigest()}"
    logger.debug(
        "Computed digest for %s (%d bytes): %s",
        file_path, total_bytes, digest[:30],
    )
    return digest


def compute_stream_sha256(stream: BinaryIO, chunk_size: int = 8192) -> tuple[str, int]:
    """Compute SHA-256 digest from a binary stream.

    Args:
        stream: Binary stream to hash.
        chunk_size: Read buffer size in bytes.

    Returns:
        Tuple of (digest string, total bytes read).
    """
    sha256 = hashlib.sha256()
    total_bytes = 0

    while True:
        chunk = stream.read(chunk_size)
        if not chunk:
            break
        sha256.update(chunk)
        total_bytes += len(chunk)

    return f"sha256:{sha256.hexdigest()}", total_bytes


def build_file_digest_map(directory: str) -> dict[str, str]:
    """Build a mapping of file paths to their SHA-256 digests.

    Recursively walks a directory and computes digests for all files.

    Args:
        directory: Root directory to scan.

    Returns:
        Dictionary mapping file paths to digest strings.
    """
    digest_map = {}
    root = Path(directory)

    for file_path in root.rglob("*"):
        if file_path.is_file():
            digest = compute_file_sha256(str(file_path))
            digest_map[str(file_path)] = digest

    logger.info(
        "Built digest map for %d files in %s", len(digest_map), directory
    )
    return digest_map
