# mm — AI Model Manager

A command-line tool for managing locally cached AI models downloaded via [llama.cpp](https://github.com/ggml-org/llama.cpp) and the [HuggingFace Hub](https://huggingface.co).

Lists models, shows disk usage, and lets you delete or download models — across both caches in one place.

## Installation

Requires Python 3.11+.

```bash
git clone https://github.com/yourusername/model-manager.git
cd model-manager
pip install -e .
```

This installs the `mm` command into your PATH.

## Cache locations

| Cache | Path |
|---|---|
| llama.cpp | `~/.cache/llama.cpp/` |
| HuggingFace | `~/.cache/huggingface/hub/` |

## Usage

### List all models

```
mm list
```

```
llama.cpp cache  ~/.cache/llama.cpp
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━┳━━━━━━━┳━━━━━━━━━━━┓
┃ Model                                     ┃ Variants /   ┃ Files ┃      Size ┃
┃                                           ┃ Quants       ┃       ┃           ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━╇━━━━━━━╇━━━━━━━━━━━┩
│ unsloth/Qwen3-Coder-Next-GGUF             │ Q6_K,        │     6 │  129.1 GB │
│                                           │ Q6_K_XL      │       │           │
│ unsloth/Qwen3.5-122B-A10B-GGUF            │ Q6_K,        │     9 │  167.7 GB │
│                                           │ UD-Q4_K_XL   │       │           │
│                                           │ +2 extra     │       │           │
└───────────────────────────────────────────┴──────────────┴───────┴───────────┘
  Total: 513.5 GB

HuggingFace cache  ~/.cache/huggingface/hub
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━┓
┃ Model                            ┃     Size ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━┩
│ cyankiwi/Qwen3-Coder-Next-AWQ    │  45.0 GB │
│ RunDiffusion/Juggernaut-XI-v11   │   6.6 GB │
└──────────────────────────────────┴──────────┘
  Total: 122.6 GB
```

Filter by cache with `--source`:

```bash
mm list --source llama
mm list --source hf
```

### Inspect a specific model

Pass `owner/repo` to see a per-variant breakdown:

```
mm list unsloth/Qwen3.5-122B-A10B-GGUF
```

```
llama.cpp  unsloth/Qwen3.5-122B-A10B-GGUF
┏━━━━━━━━━━━━━━━━━━┳━━━━━━━┳━━━━━━━━━━━┓
┃ Variant / File   ┃ Files ┃      Size ┃
┡━━━━━━━━━━━━━━━━━━╇━━━━━━━╇━━━━━━━━━━━┩
│ Q6_K             │     4 │   94.3 GB │
│ UD-Q4_K_XL       │     3 │   71.7 GB │
│ mmproj-BF16.gguf │     1 │  870.0 MB │
│ mmproj-F16.gguf  │     1 │  866.6 MB │
└──────────────────┴───────┴───────────┘
```

### Delete a model

```bash
# Delete from both caches (prompts for confirmation)
mm delete unsloth/Qwen3-Coder-Next-GGUF

# Delete only a specific quantization
mm delete unsloth/Qwen3-Coder-Next-GGUF --variant Q6_K

# Delete only from one cache
mm delete Qwen/Qwen2.5-Coder-7B-Instruct-AWQ --source hf

# Skip confirmation prompt
mm delete unsloth/Qwen3-Next-80B-A3B-Instruct-GGUF --yes
```

### Download a model

Downloads from HuggingFace Hub. Uses `requests` directly — no `huggingface-cli` required.

```bash
# Download a specific quantization to the llama.cpp cache (default)
mm download unsloth/Qwen3-Coder-Next-GGUF --quant Q6_K

# Download a specific file by name (glob patterns supported)
mm download unsloth/GLM-4.7-Flash-GGUF --file 'GLM-4.7-Flash-UD-Q8_K_XL.gguf'

# Download a full model repo to the HuggingFace cache
mm download Qwen/Qwen2.5-Coder-7B-Instruct-AWQ --dest hf

# Browse available files before downloading
mm download unsloth/Qwen3-Coder-Next-GGUF --list-files

# Download a specific branch or commit
mm download myorg/mymodel --quant Q4_K_M --revision dev
```

**`--dest llama` (default for GGUF repos):** saves files to `~/.cache/llama.cpp/` using llama.cpp's naming convention (`owner_repo_filename.gguf`), so they're immediately usable with `llama-cli --hf-repo`.

**`--dest hf`:** saves to `~/.cache/huggingface/hub/models--owner--repo/snapshots/main/`.

## Dependencies

- [click](https://click.palletsprojects.com/) — CLI framework
- [rich](https://github.com/Textualize/rich) — terminal tables and progress bars
- [requests](https://docs.python-requests.org/) — HuggingFace Hub downloads
