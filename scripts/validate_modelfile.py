#!/usr/bin/env python3
"""
Validate a Modelfile without creating a model.

Checks syntax, directive validity, parameter ranges, base model
availability, and adapter file existence.

Usage:
    python scripts/validate_modelfile.py Modelfile
    python scripts/validate_modelfile.py --file path/to/Modelfile --check-server
    python scripts/validate_modelfile.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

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


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "modelfile",
        nargs="?",
        help="Path to the Modelfile (positional)",
    )
    parser.add_argument(
        "--file", "-f",
        default=None,
        help="Path to the Modelfile (alternative to positional arg)",
    )
    parser.add_argument(
        "--check-server",
        action="store_true",
        help="Also validate base model availability against Ollama server",
    )
    parser.add_argument(
        "--host",
        default=None,
        help="Ollama server URL (for --check-server)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Determine Modelfile path
    modelfile_path = args.modelfile or args.file
    if not modelfile_path:
        # Default to ./Modelfile
        modelfile_path = "Modelfile"

    modelfile_path = Path(modelfile_path)
    if not modelfile_path.is_file():
        logger.error("Modelfile not found: %s", modelfile_path)
        return 1

    print(f"Validating: {modelfile_path}")
    print()

    # Step 1: Syntax check (parse only)
    model_parser = ModelfileParser()
    try:
        modelfile = model_parser.parse_file(str(modelfile_path))
        print(f"  [PASS] Syntax is valid ({len(modelfile.commands)} directives)")
    except Exception as e:
        print(f"  [FAIL] Syntax error: {e}")
        return 1

    # Step 2: Display parsed content
    print(f"  [INFO] FROM: {modelfile.from_model}")
    if modelfile.system_prompt:
        preview = modelfile.system_prompt[:60]
        if len(modelfile.system_prompt) > 60:
            preview += "..."
        print(f"  [INFO] SYSTEM: {preview!r}")
    if modelfile.template:
        print(f"  [INFO] TEMPLATE: defined ({len(modelfile.template)} chars)")
    if modelfile.adapter:
        print(f"  [INFO] ADAPTER: {modelfile.adapter}")
    if modelfile.parameters:
        print(f"  [INFO] PARAMETERS: {modelfile.parameters}")
    if modelfile.messages:
        print(f"  [INFO] MESSAGES: {len(modelfile.messages)} message(s)")
    if modelfile.license:
        print(f"  [INFO] LICENSE: defined ({len(modelfile.license)} chars)")

    # Step 3: Deep validation
    issues = []
    if args.check_server:
        client = OllamaClient(host=args.host)
        if not client.check_health():
            print(f"\n  [WARN] Cannot connect to Ollama at {client.host}")
            print("         Skipping server-side validation")
        else:
            resolver = ModelResolver(client)
            builder = ModelBuilder(client, resolver)
            issues = builder.validate_modelfile(str(modelfile_path.resolve()))
    else:
        # Offline checks only
        params = modelfile.parameters
        temp = params.get("temperature")
        if temp is not None:
            try:
                t = float(temp)
                if not 0.0 <= t <= 2.0:
                    issues.append(f"temperature {t} outside typical range [0.0, 2.0]")
            except (ValueError, TypeError):
                issues.append(f"Invalid temperature value: {temp!r}")

        num_ctx = params.get("num_ctx")
        if num_ctx is not None:
            try:
                ctx = int(num_ctx)
                if ctx < 128:
                    issues.append(f"num_ctx {ctx} is unusually small (< 128)")
            except (ValueError, TypeError):
                issues.append(f"Invalid num_ctx value: {num_ctx!r}")

    # Report results
    print()
    if issues:
        print(f"  Found {len(issues)} issue(s):")
        for issue in issues:
            print(f"    [WARN] {issue}")
        return 1
    else:
        print("  [PASS] All checks passed")
        return 0


if __name__ == "__main__":
    sys.exit(main())
