"""Tests for the Modelfile parser."""

import io
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.parser.modelfile_parser import ModelfileParser, ParserError


@pytest.fixture
def parser():
    return ModelfileParser()


class TestModelfileParser:
    """Tests for ModelfileParser.parse()."""

    def test_basic_modelfile(self, parser):
        content = "FROM llama3\nSYSTEM You are a helpful assistant.\n"
        modelfile = parser.parse(io.StringIO(content))
        assert modelfile.from_model == "llama3"
        assert modelfile.system_prompt == "You are a helpful assistant."

    def test_all_directives(self, parser):
        content = (
            "FROM llama3\n"
            "SYSTEM Be helpful.\n"
            "PARAMETER temperature 0.7\n"
            "PARAMETER num_ctx 4096\n"
            'TEMPLATE "{{ .System }}\\n{{ .Prompt }}"\n'
            "LICENSE MIT\n"
            "MESSAGE user Hello\n"
            "MESSAGE assistant Hi there!\n"
        )
        modelfile = parser.parse(io.StringIO(content))
        assert modelfile.from_model == "llama3"
        assert modelfile.system_prompt == "Be helpful."
        assert modelfile.parameters == {"temperature": "0.7", "num_ctx": "4096"}
        assert modelfile.template == "{{ .System }}\\n{{ .Prompt }}"
        assert modelfile.license == "MIT"
        assert len(modelfile.messages) == 2
        assert modelfile.messages[0] == {"role": "user", "content": "Hello"}

    def test_case_insensitive_directives(self, parser):
        content = "from llama3\nsystem Be helpful.\n"
        modelfile = parser.parse(io.StringIO(content))
        assert modelfile.from_model == "llama3"

    def test_comments_and_blank_lines(self, parser):
        content = (
            "# This is a comment\n"
            "\n"
            "FROM llama3\n"
            "# Another comment\n"
            "\n"
            "SYSTEM Test\n"
        )
        modelfile = parser.parse(io.StringIO(content))
        assert modelfile.from_model == "llama3"
        assert len(modelfile.commands) == 2

    def test_triple_quoted_heredoc(self, parser):
        content = 'FROM llama3\nSYSTEM """This is a\nmulti-line\nsystem prompt."""\n'
        modelfile = parser.parse(io.StringIO(content))
        assert "multi-line" in modelfile.system_prompt

    def test_tag_heredoc(self, parser):
        content = "FROM llama3\nSYSTEM <<EOF\nLine 1\nLine 2\nEOF\n"
        modelfile = parser.parse(io.StringIO(content))
        assert modelfile.system_prompt == "Line 1\nLine 2"

    def test_missing_from_raises_error(self, parser):
        content = "SYSTEM Be helpful.\n"
        with pytest.raises(ParserError, match="FROM"):
            parser.parse(io.StringIO(content))

    def test_unknown_directive_raises_error(self, parser):
        content = "FROM llama3\nINVALID something\n"
        with pytest.raises(ParserError, match="unknown directive"):
            parser.parse(io.StringIO(content))

    def test_unterminated_heredoc_raises_error(self, parser):
        content = "FROM llama3\nSYSTEM <<EOF\nThis never ends\n"
        with pytest.raises(ParserError, match="unterminated"):
            parser.parse(io.StringIO(content))

    def test_quoted_values(self, parser):
        content = 'FROM llama3\nSYSTEM "Hello world"\n'
        modelfile = parser.parse(io.StringIO(content))
        assert modelfile.system_prompt == "Hello world"

    def test_invalid_message_role(self, parser):
        content = "FROM llama3\nMESSAGE invalid_role Hello\n"
        with pytest.raises(ParserError, match="invalid message role"):
            parser.parse(io.StringIO(content))

    def test_to_create_request(self, parser):
        content = (
            "FROM llama3\n"
            "SYSTEM Be helpful.\n"
            "PARAMETER temperature 0.5\n"
        )
        modelfile = parser.parse(io.StringIO(content))
        request = modelfile.to_create_request()
        assert request["from"] == "llama3"
        assert request["system"] == "Be helpful."
        assert request["parameters"]["temperature"] == 0.5

    def test_utf8_bom(self, parser):
        content = "\ufeffFROM llama3\n"
        modelfile = parser.parse(io.StringIO(content))
        assert modelfile.from_model == "llama3"

    def test_multiple_parameters(self, parser):
        content = (
            "FROM llama3\n"
            "PARAMETER temperature 0.8\n"
            "PARAMETER top_p 0.95\n"
            "PARAMETER num_ctx 2048\n"
        )
        modelfile = parser.parse(io.StringIO(content))
        params = modelfile.parameters
        assert params["temperature"] == "0.8"
        assert params["top_p"] == "0.95"
        assert params["num_ctx"] == "2048"
