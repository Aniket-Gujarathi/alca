# ALCA — Amortized Local Credit Assignment

Research code for the experiment specified in `PLAN.md` (working rules in `CLAUDE.md`).

## Usage
Use the project venv (`.venv/`, Python 3.14, torch 2.11 + CUDA 12.8). Nothing is pip-installed;
scripts put `src/` on `sys.path`, and pytest does the same via `pyproject.toml`.

```
.venv/bin/python scripts/00_env_check.py
.venv/bin/python -m pytest -q
```

Run outputs go to `results/runs/<run_name>/` (gitignored): `config.json` + `metrics.jsonl`.
