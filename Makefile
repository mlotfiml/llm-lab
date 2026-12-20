.PHONY: setup lint format test test-fast check-gpu

setup:
	uv sync --all-groups --extra cuda

lint:
	uv run --extra cuda ruff check .

format:
	uv run --extra cuda ruff format .

test:
	uv run --extra cuda pytest || { status=$$?; [ $$status -eq 5 ]; }

test-fast:
	uv run --extra cuda pytest -m "not gpu and not slow" || { status=$$?; [ $$status -eq 5 ]; }

check-gpu:
	uv run --extra cuda python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
