# llm-lab

A learning project for building a GPT-style language model from scratch in PyTorch,
measuring improvements, and later fine-tuning small open models. Core code is written
by the learner.

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and make sure the
NVIDIA driver is available to WSL. Then run:

```sh
make setup
uv run pre-commit install
make check-gpu
make lint
make test-fast
```

The Linux PyTorch dependency uses CUDA 12.8 wheels. `make setup` installs the `dev`,
`hf`, and `finetune` dependency groups. The project uses Python 3.12 and `.venv`.

## Layout

- `src/llmlab/`: package, organized by data, model, training, evaluation, and utilities.
- `tests/llmlab/`: tests mirroring the package.
- `configs/`, `scripts/`: experiment configuration and CLI entry points.
- `experiments/`: local run output, ignored by Git.
- `docs/structure-plan.md`: planned modules and milestones.
- `results.md`: experiment outcomes.
