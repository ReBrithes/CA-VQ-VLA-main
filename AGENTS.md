# Copilot Agent Workspace Instructions for VQ-VLA

## Overview
This workspace is for the VQ-VLA project, which focuses on improving Vision-Language-Action models via scalable vector-quantized action tokenizers. The codebase is primarily Python, with dependencies managed via `conda` and `pip`. The project uses PyTorch 2.2.0 and Python 3.10, and supports training, fine-tuning, and evaluation workflows.

## Key Conventions
- **Environment Setup:**
  - Use the provided conda environment and install dependencies as described in the README.
  - Flash Attention 2 must be installed *after* the editable install of the repo.
- **Formatting & Linting:**
  - Use `make check` to lint (black, ruff) without changing files.
  - Use `make autoformat` to auto-format code (black, ruff).
  - Clean up pyc/pycache files with `make clean`.
- **Editable Install:**
  - Install the repo in editable mode: `pip install -e .`
- **Training & Evaluation:**
  - Training scripts are in `scripts/` and `vla-scripts/`.
  - Example training: `bash scripts/train_action_vqvae.sh ...`
  - Fine-tuning: `torchrun ... vla-scripts/finetune_vqvla.py ...`
  - Evaluation: `python experiments/robot/libero/run_libero_eval_vq_vla.py ...`
- **Data:**
  - Datasets are downloaded via `huggingface-cli`.
  - Custom datasets should be converted to RLDS format.

## Project Structure
- `prismatic/` — Core library code (models, utils, conf, etc.)
- `experiments/` — Experiment scripts, logs, and configs
- `outputs/` — Output logs, checkpoints, and results
- `scripts/`, `vla-scripts/` — Training and fine-tuning scripts
- `train_vae/` — VAE training scripts

## Best Practices
- Follow the README for environment and dependency setup.
- Use the Makefile for code quality and cleanup tasks.
- Link to external documentation (e.g., Hugging Face, RLDS) rather than duplicating instructions.
- For new scripts or modules, mimic the structure and style of existing files in `prismatic/` and `vla-scripts/`.

## Example Prompts
- "How do I train a new action tokenizer on my dataset?"
- "Show me how to fine-tune VQ-VLA with LoRA."
- "What is the recommended way to format code in this repo?"
- "How do I evaluate a model on LIBERO-90?"

## Next Steps
- Consider adding agent instructions for specific workflows (e.g., data conversion, distributed training).
- Propose hooks for automated environment validation or dependency checks.
- Suggest prompt templates for common tasks (training, evaluation, troubleshooting).

---
For more details, see the [README.md](README.md).
