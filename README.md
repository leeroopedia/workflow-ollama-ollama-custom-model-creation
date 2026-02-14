# Ollama Custom Model Creation

> Create customized Ollama models from Modelfiles — define a base model, system prompt, parameters, adapters, and templates in a single declarative file.

## Overview

### What is this?

This project implements the end-to-end workflow for creating custom models with [Ollama](https://github.com/ollama/ollama). A Modelfile (similar to a Dockerfile, but for LLMs) declares how a model should behave: which base model to start from, what system prompt to use, which generation parameters to apply, and optionally which LoRA adapter to integrate. This toolkit parses the Modelfile, validates it, resolves the base model, and orchestrates the creation request against an Ollama server.

### Why use this?

Without this workflow, customizing an Ollama model requires manually issuing API calls, uploading blobs, and assembling manifests. This toolkit automates the entire pipeline, adding validation, progress reporting, and clear error messages. It's especially useful when managing multiple model variants or integrating model creation into automated pipelines.

### When to use this?

Use this workflow when you want to:

- Set a persistent system prompt on an existing model (e.g., a customer support bot)
- Adjust default generation parameters (temperature, context length, sampling)
- Apply a LoRA adapter for fine-tuned behavior on a specific domain
- Create a model variant with a custom chat template
- Validate Modelfiles before committing them to a pipeline

**Example use cases:**
- Creating a low-temperature coding assistant based on CodeLlama
- Building a creative writing model with high temperature and long context
- Packaging a fine-tuned LoRA adapter with a base model for deployment
- Validating Modelfile syntax in CI before production deployment

---

## Quick Start

### Prerequisites

- Python 3.10+
- A running [Ollama](https://ollama.com/) server (`ollama serve`)
- A base model pulled locally (e.g., `ollama pull llama3`)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-ollama-ollama-custom-model-creation.git
cd workflow-ollama-ollama-custom-model-creation
pip install -r requirements.txt
```

### Basic Usage

```bash
# Create a model from an example Modelfile
python scripts/create_model.py --name my-assistant --file config/examples/basic_assistant.modelfile

# Run the created model
ollama run my-assistant
```

---

## Project Structure

```
workflow-ollama-ollama-custom-model-creation/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── examples/                  # Example Modelfiles for common use cases
│       ├── basic_assistant.modelfile
│       ├── code_assistant.modelfile
│       └── creative_writer.modelfile
├── src/
│   ├── __init__.py
│   ├── parser/                    # Modelfile parsing (Step 1-2)
│   │   ├── __init__.py
│   │   └── modelfile_parser.py    # State-machine parser for Modelfile syntax
│   ├── builder/                   # Model building pipeline (Steps 3-5)
│   │   ├── __init__.py
│   │   ├── model_resolver.py      # Base model resolution and validation
│   │   └── model_builder.py       # Orchestrates the full creation pipeline
│   └── utils/                     # Shared utilities
│       ├── __init__.py
│       ├── ollama_client.py       # HTTP client for the Ollama API
│       └── digest.py              # SHA-256 digest computation
├── scripts/                       # CLI entry points
│   ├── create_model.py            # Main: create a model from a Modelfile
│   ├── validate_modelfile.py      # Validate a Modelfile without building
│   └── list_models.py             # List locally available models
└── tests/
    ├── __init__.py
    ├── test_parser.py             # Parser unit tests
    └── test_builder.py            # Builder unit tests
```

**Why this structure?** The workflow has three distinct responsibilities — parsing Modelfiles, resolving/validating base models, and orchestrating the creation pipeline — which map to `parser/`, `builder/`, and `utils/` respectively. Example Modelfiles live in `config/examples/` so users can start immediately. Entry-point scripts in `scripts/` keep the interface simple.

---

## Configuration

### Modelfile Directives

A Modelfile uses these directives to define a custom model:

| Directive | Required | Description | Example |
|-----------|----------|-------------|---------|
| `FROM` | Yes | Base model name or path to GGUF file | `FROM llama3` |
| `SYSTEM` | No | Default system prompt | `SYSTEM You are a helpful assistant.` |
| `PARAMETER` | No | Generation parameter override | `PARAMETER temperature 0.7` |
| `TEMPLATE` | No | Go template for chat prompt formatting | `TEMPLATE "{{ .System }}\n{{ .Prompt }}"` |
| `ADAPTER` | No | Path to a LoRA adapter (GGUF format) | `ADAPTER ./my-adapter.gguf` |
| `LICENSE` | No | License text for the model | `LICENSE MIT` |
| `MESSAGE` | No | Example conversation message | `MESSAGE user Hello` |

### Supported Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `temperature` | float | 0.8 | Controls randomness (0.0 = deterministic, 2.0 = very random) |
| `top_k` | int | 40 | Limits token selection to top K candidates |
| `top_p` | float | 0.9 | Nucleus sampling threshold |
| `min_p` | float | 0.0 | Minimum probability threshold |
| `num_ctx` | int | 2048 | Context window size in tokens |
| `num_predict` | int | -1 | Max tokens to generate (-1 = unlimited) |
| `repeat_penalty` | float | 1.1 | Penalty for repeating tokens |
| `seed` | int | 0 | Random seed (0 = random) |
| `stop` | string | — | Stop sequence to end generation |

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `OLLAMA_HOST` | Ollama server URL | `http://127.0.0.1:11434` |

---

## Detailed Usage

### Step-by-Step Guide

**1. Write a Modelfile**

Create a file named `Modelfile` (or any name) with your model configuration:

```dockerfile
FROM llama3

SYSTEM """You are a technical documentation assistant. You write clear,
accurate, and well-structured documentation for software projects."""

PARAMETER temperature 0.3
PARAMETER num_ctx 8192
```

**2. Validate the Modelfile (optional)**

```bash
python scripts/validate_modelfile.py Modelfile

# With server-side validation (checks if base model exists)
python scripts/validate_modelfile.py Modelfile --check-server
```

**3. Create the model**

```bash
python scripts/create_model.py --name docs-writer --file Modelfile
```

**4. Use the model**

```bash
ollama run docs-writer "Write a README section for error handling"
```

### Advanced Options

**Quantization:** Reduce model size during creation:

```bash
python scripts/create_model.py --name my-model-q4 --file Modelfile --quantize q4_K_M
```

**Custom Ollama host:**

```bash
python scripts/create_model.py --name my-model --file Modelfile --host http://gpu-server:11434
```

**Verbose logging:**

```bash
python scripts/create_model.py --name my-model --file Modelfile --verbose
```

**Multi-line values:** Use triple quotes or heredoc syntax in Modelfiles:

```dockerfile
SYSTEM """
You are a specialized assistant.
You follow these rules:
1. Be concise
2. Use examples
3. Cite sources
"""

TEMPLATE <<EOF
{{ .System }}
{{ range .Messages }}
{{ .Role }}: {{ .Content }}
{{ end }}
EOF
```

**LoRA adapters:** Apply a fine-tuned adapter to a base model:

```dockerfile
FROM llama3
ADAPTER ./my-lora-adapter.gguf
SYSTEM You are a domain expert.
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The project uses standard Python conventions with type hints throughout. Run type checking with:

```bash
pip install mypy
mypy src/
```

---

## Workflow Pipeline

The creation process follows five steps, mirroring Ollama's internal pipeline:

```
Modelfile Authoring → Modelfile Parsing → Base Model Resolution → Adapter Integration → Manifest Creation
```

1. **Modelfile Authoring** — Write the declarative model configuration
2. **Modelfile Parsing** — Parse directives, validate syntax, resolve file paths
3. **Base Model Resolution** — Locate the base model (local, remote, or GGUF file)
4. **Adapter Integration** — Validate and prepare LoRA adapter layers if specified
5. **Configuration Assembly** — Merge overrides with base defaults, upload blobs, write manifest

---

## References

- [Ollama GitHub Repository](https://github.com/ollama/ollama)
- [Ollama Modelfile Reference](https://github.com/ollama/ollama/blob/main/docs/modelfile.md)
- [Ollama API Documentation](https://github.com/ollama/ollama/blob/main/docs/api.md)

---

## License

This project is provided under the MIT License.
