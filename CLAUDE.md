# CLAUDE.md — working rules for the ALCA repo

The scientific specification is in `PLAN.md`. Read it before any work. This file only holds working rules.

## Process
- Work one milestone at a time, in order. At the end of each milestone: run the tests, show the actual output, write a short report (what was built, what was decided, what's uncertain), then **stop and wait for review**.
- Before writing code for a milestone, inspect the relevant existing files and state a short plan.
- If something in `PLAN.md` is ambiguous, choose the simplest option, state it in your report, and continue. Ask only when the choice would change the conclusions.
- Any deviation from the definitions in `PLAN.md` §3 or §5b must be reported. Never change a definition to make a result look better.

## Hard restrictions (ask first)
- Don't install packages, download files, or change system or driver configuration.
- Never `git push`, never rewrite history (no rebase, amend, or force), and never change git config.
- Never commit without approval. At the end of each milestone, run `git status` and `git diff --stat`, propose a commit message, and wait. Commit only after I reply "approved".
- Don't launch any run expected to take more than about 2 hours; estimate the runtime first and report it.
- Don't delete files outside `results/`.

## Honesty
- Never claim a test passed, a run finished, or a number was measured unless you ran it and show the output.
- If something fails, show the error. Don't silently work around it.
- Report negative results plainly.

## Code style
- Plain PyTorch, numpy, matplotlib, pytest. Configs are dataclasses plus argparse; logs are JSON/JSONL.
- No Lightning, Hydra, W&B, or new abstraction layers unless asked. Small, readable files.
- Seed everything. Each run writes `results/runs/<run_name>/config.json` and `metrics.jsonl`.
- Hardware: RTX 5060 Ti (16 GB VRAM), 14 GiB usable system RAM, Ubuntu. Keep tensors on the GPU and models small.

## Git conventions
- One commit per approved milestone, plus separate small commits for fixes I request during review.
- Message format: `M<k>: <what was built>`, with a short body listing tests run (with pass/fail counts), deviations from PLAN.md, and open issues.
- Once a milestone is approved, tag it: `git tag m<k>-done`.
- Changes to `PLAN.md` get their own commit: `plan: <what changed and why>`.
- Commit code, tests, configs, and small result summaries (`results/summaries/*.json`, `results/plots/*.png`). Never commit raw runs, checkpoints, or anything over about 5 MB; those stay under the gitignored `results/runs/` and `checkpoints/`.

## Scope
- Out of scope: structural plasticity, metaplasticity, multi-agent setups, robotics simulators, LLMs or foundation models. Don't add them.
