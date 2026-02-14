"""
Modelfile parser for Ollama custom model definitions.

Parses Modelfile directives (FROM, SYSTEM, PARAMETER, TEMPLATE, ADAPTER,
LICENSE, MESSAGE) into a structured representation that can be used to
build an Ollama model creation request.

Reference: Ollama parser/parser.go
"""

import logging
import os
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional, TextIO

logger = logging.getLogger(__name__)

# Valid Modelfile directives (case-insensitive)
VALID_DIRECTIVES = {
    "from", "system", "parameter", "template",
    "adapter", "license", "message",
}

# Valid parameter names for generation options
VALID_PARAMETERS = {
    "temperature", "top_k", "top_p", "min_p",
    "num_ctx", "num_predict", "num_gpu", "num_thread",
    "repeat_last_n", "repeat_penalty", "presence_penalty",
    "frequency_penalty", "seed", "stop", "tfs_z",
    "mirostat", "mirostat_eta", "mirostat_tau",
    "num_keep", "num_batch", "typical_p",
}

# Deprecated parameters that should trigger warnings
DEPRECATED_PARAMETERS = {
    "penalize_newline", "low_vram", "numa",
    "use_mmap", "use_mlock", "main_gpu",
}

# Valid message roles
VALID_ROLES = {"system", "user", "assistant"}


class ParserError(Exception):
    """Error during Modelfile parsing with line number context."""

    def __init__(self, message: str, line_number: int):
        self.line_number = line_number
        super().__init__(f"line {line_number}: {message}")


class _State(Enum):
    """Parser state machine states."""
    NIL = "nil"
    NAME = "name"
    VALUE = "value"
    PARAMETER = "parameter"
    MESSAGE = "message"
    COMMENT = "comment"


@dataclass
class Command:
    """A single parsed Modelfile directive.

    Attributes:
        name: Directive name in lowercase (e.g., "from", "system").
        args: Directive argument string.
    """
    name: str
    args: str

    def __repr__(self) -> str:
        truncated = self.args[:50] + "..." if len(self.args) > 50 else self.args
        return f"Command(name={self.name!r}, args={truncated!r})"


@dataclass
class Modelfile:
    """Parsed Modelfile representation.

    Attributes:
        commands: List of parsed directives.
    """
    commands: list[Command] = field(default_factory=list)

    @property
    def from_model(self) -> Optional[str]:
        """Return the FROM directive value, or None if not set."""
        for cmd in self.commands:
            if cmd.name == "from":
                return cmd.args
        return None

    @property
    def system_prompt(self) -> Optional[str]:
        """Return the SYSTEM directive value, or None if not set."""
        for cmd in self.commands:
            if cmd.name == "system":
                return cmd.args
        return None

    @property
    def template(self) -> Optional[str]:
        """Return the TEMPLATE directive value, or None if not set."""
        for cmd in self.commands:
            if cmd.name == "template":
                return cmd.args
        return None

    @property
    def adapter(self) -> Optional[str]:
        """Return the ADAPTER directive value, or None if not set."""
        for cmd in self.commands:
            if cmd.name == "adapter":
                return cmd.args
        return None

    @property
    def license(self) -> Optional[str]:
        """Return the LICENSE directive value, or None if not set."""
        for cmd in self.commands:
            if cmd.name == "license":
                return cmd.args
        return None

    @property
    def parameters(self) -> dict[str, str]:
        """Return all PARAMETER directives as a dict."""
        params = {}
        for cmd in self.commands:
            if cmd.name == "parameter":
                parts = cmd.args.split(None, 1)
                if len(parts) == 2:
                    params[parts[0]] = parts[1]
        return params

    @property
    def messages(self) -> list[dict[str, str]]:
        """Return all MESSAGE directives as a list of role/content dicts."""
        msgs = []
        for cmd in self.commands:
            if cmd.name == "message":
                parts = cmd.args.split(None, 1)
                if len(parts) == 2:
                    msgs.append({"role": parts[0], "content": parts[1]})
        return msgs

    def to_create_request(self, relative_dir: str = ".") -> dict:
        """Convert parsed Modelfile to an Ollama API create request body.

        Args:
            relative_dir: Base directory for resolving relative file paths.

        Returns:
            Dictionary suitable for the Ollama /api/create endpoint.
        """
        request: dict = {"name": ""}

        from_value = self.from_model
        if not from_value:
            raise ValueError("Modelfile must contain a FROM directive")

        # Determine if FROM references a file or a model name
        from_path = _resolve_path(from_value, relative_dir)
        if from_path and os.path.exists(from_path):
            request["from"] = from_path
        else:
            request["from"] = from_value

        if self.system_prompt:
            request["system"] = self.system_prompt

        if self.template:
            request["template"] = self.template

        if self.license:
            request["license"] = self.license

        params = self.parameters
        if params:
            request["parameters"] = _convert_parameter_types(params)

        adapter = self.adapter
        if adapter:
            adapter_path = _resolve_path(adapter, relative_dir)
            if adapter_path:
                request["adapters"] = {adapter_path: ""}
            else:
                request["adapters"] = {adapter: ""}

        messages = self.messages
        if messages:
            request["messages"] = messages

        return request


class ModelfileParser:
    """Parser for Ollama Modelfile format.

    Implements a state-machine parser that processes Modelfile directives
    line by line, handling quoting styles (single, double, heredoc),
    multi-line values, and comments.

    Example:
        >>> parser = ModelfileParser()
        >>> with open("Modelfile") as f:
        ...     modelfile = parser.parse(f)
        >>> print(modelfile.from_model)
        'llama3'
    """

    def parse(self, reader: TextIO) -> Modelfile:
        """Parse a Modelfile from a text stream.

        Args:
            reader: Text stream containing Modelfile content.

        Returns:
            Parsed Modelfile instance.

        Raises:
            ParserError: If the Modelfile contains syntax errors.
        """
        modelfile = Modelfile()
        lines = reader.read().splitlines()

        # Strip UTF-8 BOM if present
        if lines and lines[0].startswith("\ufeff"):
            lines[0] = lines[0][1:]

        i = 0
        while i < len(lines):
            line = lines[i]
            stripped = line.strip()

            # Skip empty lines and comments
            if not stripped or stripped.startswith("#"):
                i += 1
                continue

            # Extract directive name
            parts = stripped.split(None, 1)
            directive = parts[0].lower()

            if directive not in VALID_DIRECTIVES:
                raise ParserError(
                    f"unknown directive: {parts[0]!r}", i + 1
                )

            if len(parts) < 2:
                raise ParserError(
                    f"directive {directive!r} requires an argument", i + 1
                )

            value_part = parts[1]

            # Handle heredoc syntax: """...""" or <<EOF...EOF
            if value_part.startswith('"""'):
                value, consumed = self._parse_heredoc_triple(
                    lines, i, value_part
                )
                i += consumed
            elif value_part.startswith("<<"):
                value, consumed = self._parse_heredoc_tag(
                    lines, i, value_part
                )
                i += consumed
            else:
                value = self._unquote(value_part)
                i += 1

            # Validate specific directives
            if directive == "parameter":
                self._validate_parameter(value, i)
            elif directive == "message":
                self._validate_message(value, i)

            modelfile.commands.append(Command(name=directive, args=value))

        # Validate that FROM is present
        if not modelfile.from_model:
            raise ParserError("Modelfile must contain a FROM directive", 0)

        logger.info(
            "Parsed Modelfile with %d commands (base: %s)",
            len(modelfile.commands),
            modelfile.from_model,
        )
        return modelfile

    def parse_file(self, path: str) -> Modelfile:
        """Parse a Modelfile from a file path.

        Args:
            path: Path to the Modelfile.

        Returns:
            Parsed Modelfile instance.
        """
        with open(path, "r", encoding="utf-8") as f:
            return self.parse(f)

    def _parse_heredoc_triple(
        self, lines: list[str], start: int, first_value: str
    ) -> tuple[str, int]:
        """Parse a triple-quoted heredoc value (\"\"\"...\"\"\".)"""
        content = first_value[3:]  # Strip opening """

        # Check for single-line triple-quoted string
        if content.endswith('"""'):
            return content[:-3], 1

        parts = [content]
        i = start + 1
        while i < len(lines):
            line = lines[i]
            if line.strip().endswith('"""'):
                # Remove trailing """
                end_part = line.rstrip()
                if end_part.endswith('"""'):
                    end_part = end_part[:-3]
                parts.append(end_part)
                return "\n".join(parts), i - start + 1
            parts.append(line)
            i += 1

        raise ParserError("unterminated triple-quoted string", start + 1)

    def _parse_heredoc_tag(
        self, lines: list[str], start: int, first_value: str
    ) -> tuple[str, int]:
        """Parse a heredoc tag (<<TAG...TAG)."""
        tag = first_value[2:].strip()
        if not tag:
            raise ParserError("heredoc requires a tag name", start + 1)

        parts = []
        i = start + 1
        while i < len(lines):
            line = lines[i]
            if line.strip() == tag:
                return "\n".join(parts), i - start + 1
            parts.append(line)
            i += 1

        raise ParserError(f"unterminated heredoc (missing {tag})", start + 1)

    def _unquote(self, value: str) -> str:
        """Remove surrounding quotes from a value string."""
        value = value.strip()
        if len(value) >= 2:
            if (value[0] == '"' and value[-1] == '"') or (
                value[0] == "'" and value[-1] == "'"
            ):
                return value[1:-1]
        return value

    def _validate_parameter(self, value: str, line_number: int) -> None:
        """Validate a PARAMETER directive value."""
        parts = value.split(None, 1)
        if not parts:
            raise ParserError("PARAMETER requires a key and value", line_number)

        param_name = parts[0].lower()
        if param_name in DEPRECATED_PARAMETERS:
            logger.warning(
                "line %d: parameter %r is deprecated and will be ignored",
                line_number,
                param_name,
            )
        elif param_name not in VALID_PARAMETERS:
            logger.warning(
                "line %d: unknown parameter %r", line_number, param_name
            )

    def _validate_message(self, value: str, line_number: int) -> None:
        """Validate a MESSAGE directive value."""
        parts = value.split(None, 1)
        if not parts or len(parts) < 2:
            raise ParserError(
                "MESSAGE requires a role and content", line_number
            )
        role = parts[0].lower()
        if role not in VALID_ROLES:
            raise ParserError(
                f"invalid message role: {role!r} "
                f"(expected one of {VALID_ROLES})",
                line_number,
            )


def _resolve_path(value: str, relative_dir: str) -> Optional[str]:
    """Resolve a path value relative to the given directory.

    Handles tilde expansion and relative paths.

    Args:
        value: Path string to resolve.
        relative_dir: Base directory for relative paths.

    Returns:
        Resolved absolute path, or None if the value doesn't look like a path.
    """
    expanded = os.path.expanduser(value)
    if os.path.isabs(expanded):
        return expanded
    # Check if it looks like a file path (contains / or .)
    if "/" in value or value.endswith(".gguf"):
        return str(Path(relative_dir) / expanded)
    return None


def _convert_parameter_types(params: dict[str, str]) -> dict:
    """Convert string parameter values to appropriate Python types.

    Args:
        params: Dictionary of parameter name to string value.

    Returns:
        Dictionary with values converted to int, float, or kept as str.
    """
    int_params = {
        "num_ctx", "num_predict", "num_gpu", "num_thread",
        "repeat_last_n", "seed", "top_k", "num_keep",
        "num_batch", "mirostat",
    }
    float_params = {
        "temperature", "top_p", "min_p", "repeat_penalty",
        "presence_penalty", "frequency_penalty", "tfs_z",
        "mirostat_eta", "mirostat_tau", "typical_p",
    }

    converted = {}
    for key, value in params.items():
        key_lower = key.lower()
        if key_lower in int_params:
            try:
                converted[key_lower] = int(value)
            except ValueError:
                converted[key_lower] = value
        elif key_lower in float_params:
            try:
                converted[key_lower] = float(value)
            except ValueError:
                converted[key_lower] = value
        else:
            converted[key_lower] = value
    return converted
