#!/usr/bin/env python3
"""
List locally available Ollama models.

Queries the Ollama server and displays all installed models with
their sizes, families, and parameter counts.

Usage:
    python scripts/list_models.py
    python scripts/list_models.py --host http://localhost:11434
    python scripts/list_models.py --json
    python scripts/list_models.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.ollama_client import OllamaClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def format_size(size_bytes: int) -> str:
    """Format byte count as human-readable size."""
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if abs(size_bytes) < 1024.0:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.1f} PB"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--host",
        default=None,
        help="Ollama server URL (default: http://127.0.0.1:11434)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Output in JSON format",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    client = OllamaClient(host=args.host)

    if not client.check_health():
        logger.error(
            "Cannot connect to Ollama at %s. Is it running?", client.host
        )
        return 1

    try:
        models = client.list_models()
    except Exception as e:
        logger.error("Failed to list models: %s", e)
        return 1

    if args.json_output:
        print(json.dumps(models, indent=2))
        return 0

    if not models:
        print("No models installed.")
        print("Pull a model with: ollama pull llama3")
        return 0

    # Table header
    print(f"{'NAME':<35} {'SIZE':<12} {'FAMILY':<15} {'PARAMS':<12} {'QUANT':<10}")
    print("-" * 84)

    for model in models:
        name = model.get("name", "unknown")
        size = format_size(model.get("size", 0))
        details = model.get("details", {})
        family = details.get("family", "-")
        params = details.get("parameter_size", "-")
        quant = details.get("quantization_level", "-")
        print(f"{name:<35} {size:<12} {family:<15} {params:<12} {quant:<10}")

    print(f"\n{len(models)} model(s) installed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
