# Contributing

Use Python 3.10 or newer and install the development dependencies with
`python3 -m pip install -e '.[dev]'`.

Before submitting a change:

1. Keep the public API typed and documented.
2. Add or update focused tests in `tests/`.
3. Run `python3 -m pytest` and `python3 -m ruff check .`.
4. Explain any change that can alter graph topology or reported p-values.

Research results should include the dataset source, preprocessing steps,
parameters, random seed, and environment information needed to reproduce them.

