"""Config dataclasses (PLAN.md §3). Only defaults that PLAN.md states are filled in here.

Parameters PLAN.md leaves unspecified (teacher hidden widths, init scales, k_max, lr grids, ...)
are added in the milestone that needs them, after review.
"""
from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass, fields


@dataclass
class TaskConfig:  # §3.3
    rung: int = 3                 # 2 additive, 3 compositional, 4 deep compositional
    d_in: int = 16                # per-component input dim
    m: int = 16                   # component-teacher output dim
    d_out: int = 16               # in {1, 16, 64}
    n_components: int = 3         # K; 3 = {A, B, C}. R2 sweep uses {3, 6, 12}
    overlap: float = 0.0          # rung 3: fraction of x_B dims shared with x_A
    rho_shift: float = 1.0        # fraction of f_B weights re-sampled (PLAN's ρ for the shift)
    batch_size: int = 16          # online batch n
    T_pre: int = 500
    T_max: int = 5000
    buffer_size: int = 1024       # replay buffer M (FIFO)
    n_val: int = 2048
    n_test: int = 4096
    n_retention_pairs: int = 2048 # per unshifted component; reporting only (like the test set)
    teacher_hidden_f: int = 32    # hidden width of f_k (§7 #12)
    teacher_hidden_gh: int = 64   # hidden width of g and h (§7 #12)
    teacher_gain: float = 1.0     # tanh(gain·(W1 z + b1)) in every teacher MLP (§7 #35); 1 = original
    seed: int = 0


@dataclass
class ModelConfig:  # §3.1, Milestone 2
    n_layers: int = 6             # L = number of linear layers incl. the linear head (L-1 hidden)
    width: int = 512              # w


@dataclass
class PretrainConfig:  # Milestone 2 (choices from the approved M2 plan)
    batch_size: int = 256
    lr: float = 1e-3
    eval_every: int = 250
    plateau_window: int = 2000    # stop if val MSE improved < plateau_tol (relative) over this many steps
    plateau_tol: float = 0.01
    max_steps: int = 30_000
    chunk_batches: int = 100      # batches generated per CPU chunk
    decay_frac: float = 0.0       # >0: cosine lr decay to lr_final over the final decay_frac of max_steps (§7 #36)
    lr_final: float = 1e-5
    use_plateau: int = 1          # 0: fixed-length schedule (plateau rule off)


@dataclass
class RecoveryConfig:  # §3.4
    eval_every: int = 25
    sustain_evals: int = 3
    tau_factor: float = 1.2
    ref_steps: int = 20_000


def add_dataclass_args(parser: argparse.ArgumentParser, cls, prefix: str = "") -> None:
    """Add one --<prefix><field> flag per dataclass field (bools not used yet)."""
    for f in fields(cls):
        parser.add_argument(f"--{prefix}{f.name}", type=type(f.default), default=f.default)


def from_args(cls, args: argparse.Namespace, prefix: str = ""):
    return cls(**{f.name: getattr(args, f"{prefix}{f.name}") for f in fields(cls)})


def to_dict(obj) -> dict:
    return dataclasses.asdict(obj)
