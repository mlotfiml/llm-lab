.PHONY: setup lint format test test-fast check-gpu

setup:
	uv sync --all-groups

lint:
	uv run ruff check .

format:
	uv run ruff format .

test:
	uv run pytest || { status=$$?; [ $$status -eq 5 ]; }

test-fast:
	uv run pytest -m "not gpu and not slow" || { status=$$?; [ $$status -eq 5 ]; }

check-gpu:
	uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
