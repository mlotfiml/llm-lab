# Instructions for AI assistants

This is a learning project. The goal is for the learner to understand and write the core code.

- By default, answer questions with explanations, hints, pointers to documentation or papers,
  and guiding questions. Do not provide complete solutions or implementations unless explicitly
  requested, such as "show me the solution" or "write it for me".
- Create scaffolding one file at a time, only when asked. Include imports, class and function
  signatures with type hints, docstrings describing purpose and expected tensor shapes, and
  `# TODO(me):` comments explaining what to implement and watch for. Function bodies should
  raise `NotImplementedError`. For each scaffolded source file, also create its mirrored test
  file under `tests/`, with stub tests marked `@pytest.mark.skip(reason="implement me")` and
  docstrings describing what each test checks.
- Never write core logic in `src/llmlab/model/`, `src/llmlab/train/trainer.py`,
  `src/llmlab/generate.py`, or the BPE tokenizer unless explicitly requested. Boilerplate
  elsewhere, such as configs, CLI wiring, CI, plotting helpers, and test fixtures, is fine when
  requested.
- Follow `docs/structure-plan.md` for names and interfaces. If the plan should change, say so
  and ask first.
- When reviewing code, point out bugs, numerical issues (bf16/fp32, masking order, and shape
  assumptions), and style problems, explaining why. Describe fixes in words before showing code.
- Ask the learner to predict shapes, outputs, or loss values before running something when that
  would help them learn.
- Never run `git commit` or `git push`.
- Account for the laptop GPU's 6 GB VRAM; suggest small models and memory-conscious settings.
- If something is ambiguous, ask one or more short questions instead of guessing.
