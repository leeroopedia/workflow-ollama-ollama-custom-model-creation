#!/usr/bin/env python3
"""
Create a custom Ollama model from a Modelfile.

This is the main entry point for the Custom Model Creation workflow.
It parses a Modelfile, resolves the base model, uploads any required
files, and issues the create request to the Ollama server.

Usage:
    python scripts/create_model.py --name my-assistant --file Modelfile
    python scripts/create_model.py --name my-assistant --file Modelfile --quantize q4_K_M
    python scripts/create_model.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.parser.modelfile_parser import ModelfileParser
from src.builder.model_builder import ModelBuilder
from src.builder.model_resolver import ModelResolver
from src.utils.ollama_client import OllamaClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

VALID_QUANTIZE_LEVELS = [
    "q4_0", "q4_1", "q4_K_S", "q4_K_M",
    "q5_0", "q5_1", "q5_K_S", "q5_K_M",
    "q8_0", "q2_K", "q3_K_S", "q3_K_M", "q3_K_L",
    "q6_K", "f16", "f32",
]


def print_progress(status: str, percent: float) -> None:
    """Print a progress update to stderr."""
    bar_width = 30
    filled = int(bar_width * percent)
    bar = "=" * filled + "-" * (bar_width - filled)
    print(f"\r[{bar}] {percent:5.1%} {status}", end="", flush=True, file=sys.stderr)
    if percent >= 1.0:
        print(file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--name", "-n",
        required=True,
        help="Name for the new model (e.g., 'my-assistant', 'code-helper:v2')",
    )
    parser.add_argument(
        "--file", "-f",
        required=True,
        help="Path to the Modelfile",
    )
    parser.add_argument(
        "--quantize", "-q",
        choices=VALID_QUANTIZE_LEVELS,
        default=None,
        help="Quantization level to apply (e.g., q4_K_M)",
    )
    parser.add_argument(
        "--host",
        default=None,
        help="Ollama server URL (default: http://127.0.0.1:11434)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="Request timeout in seconds (default: 600)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Validate Modelfile exists
    modelfile_path = Path(args.file)
    if not modelfile_path.is_file():
        logger.error("Modelfile not found: %s", modelfile_path)
        return 1

    # Initialize components
    client = OllamaClient(host=args.host, timeout=args.timeout)
    resolver = ModelResolver(client)
    builder = ModelBuilder(client, resolver)

    # Check Ollama server connectivity
    if not client.check_health():
        logger.error(
            "Cannot connect to Ollama server at %s. "
            "Is it running? Start with: ollama serve",
            client.host,
        )
        return 1

    logger.info("Connected to Ollama at %s", client.host)

    # Build the model
    result = builder.build(
        model_name=args.name,
        modelfile_path=str(modelfile_path.resolve()),
        quantize=args.quantize,
        progress_fn=print_progress,
    )

    if result.success:
        logger.info("Model '%s' created successfully", result.model_name)
        print(f"\nModel '{result.model_name}' is ready to use!")
        print(f"  Run it with: ollama run {result.model_name}")
        return 0
    else:
        logger.error("Build failed: %s", result.message)
        return 1


if __name__ == "__main__":
    sys.exit(main())
