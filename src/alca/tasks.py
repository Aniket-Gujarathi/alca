"""Teacher tasks, concept shift, stream, eval sets and retention pairs (PLAN.md §3.3, §7).

Conventions: batch-first tensors, linear layers as `z @ W.T + b`. Everything is generated on the
CPU in float32 from named RNG sub-streams (alca.utils.make_generator) and moved with Task.to().
Input layout: component k occupies columns [k*d_in, (k+1)*d_in). Component B (index 1) shifts.

Run `PYTHONPATH=src python -m alca.tasks` for the M1 teacher-statistics report.
"""
from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field, replace

import torch

from alca.config import TaskConfig, to_dict
from alca.utils import REPO_ROOT, make_generator

SHIFTED = 1  # index of component B
NAMES = "ABCDEFGHIJKL"


# ---------------------------------------------------------------- teacher MLPs
def _normal(shape, fan_in: int, gen: torch.Generator) -> torch.Tensor:
    return torch.randn(*shape, generator=gen) / math.sqrt(fan_in)


def init_mlp2(d_in: int, d_hidden: int, d_out: int, gen: torch.Generator) -> dict:
    """W2 tanh(W1 z + b1) + b2; weights N(0, 1/fan_in), zero biases (§7 #12)."""
    return {"W1": _normal((d_hidden, d_in), d_in, gen), "b1": torch.zeros(d_hidden),
            "W2": _normal((d_out, d_hidden), d_hidden, gen), "b2": torch.zeros(d_out)}


def mlp2(p: dict, z: torch.Tensor, gain: float = 1.0) -> torch.Tensor:
    """W2 tanh(gain·(W1 z + b1)) + b2. gain == 1 skips the multiply (bit-identical to the original)."""
    pre = z @ p["W1"].T + p["b1"]
    if gain != 1.0:
        pre = gain * pre
    return torch.tanh(pre) @ p["W2"].T + p["b2"]


@dataclass
class Teacher:
    rung: int
    d_in: int
    f: list            # K component MLPs, R^{d_in} -> R^{m}
    U: list | None     # rung 2: K matrices (d_out, m)
    g: dict | None     # rungs 3, 4
    h: dict | None     # rung 4
    gain: float = 1.0  # teacher_gain (§7 #35)


def make_teacher(cfg: TaskConfig) -> Teacher:
    """Each part has its own generator, so f_k are identical across rungs and d_out (§7 choice)."""
    if cfg.overlap != 0:
        raise NotImplementedError("overlap > 0 is not implemented (PLAN.md §7 #13: default p = 0)")
    if cfg.rung not in (2, 3, 4):
        raise ValueError(f"rung must be 2, 3 or 4, got {cfg.rung}")
    K, m = cfg.n_components, cfg.m
    gen = lambda name: make_generator(cfg.seed, f"teacher/{name}")  # noqa: E731
    f = [init_mlp2(cfg.d_in, cfg.teacher_hidden_f, m, gen(f"f{k}")) for k in range(K)]
    U = g = h = None
    if cfg.rung == 2:
        U = [_normal((cfg.d_out, m), m, gen(f"U{k}")) for k in range(K)]  # N(0, 1/m)
    elif cfg.rung == 3:
        g = init_mlp2(K * m, cfg.teacher_hidden_gh, cfg.d_out, gen("g3"))
    else:
        g = init_mlp2(K * m, cfg.teacher_hidden_gh, m, gen("g4"))
        h = init_mlp2(m, cfg.teacher_hidden_gh, cfg.d_out, gen("h4"))
    return Teacher(cfg.rung, cfg.d_in, f, U, g, h, cfg.teacher_gain)


def split_components(x: torch.Tensor, d_in: int) -> list[torch.Tensor]:
    return list(x.split(d_in, dim=-1))


def component_contributions(t: Teacher, x: torch.Tensor) -> list[torch.Tensor]:
    """Rung 2 only: the K additive terms U_k f_k(x_k)."""
    assert t.rung == 2
    return [mlp2(fk, xk, t.gain) @ Uk.T for fk, Uk, xk in zip(t.f, t.U, split_components(x, t.d_in))]


def teacher_forward(t: Teacher, x: torch.Tensor) -> torch.Tensor:
    if t.rung == 2:
        return torch.stack(component_contributions(t, x)).sum(0)
    z = torch.cat([mlp2(fk, xk, t.gain) for fk, xk in zip(t.f, split_components(x, t.d_in))], dim=-1)
    y = mlp2(t.g, z, t.gain)
    return y if t.rung == 3 else mlp2(t.h, y, t.gain)


def shift_teacher(t: Teacher, cfg: TaskConfig) -> Teacher:
    """f_B -> f_B': in each f_B weight matrix, re-draw exactly round(rho_shift * numel) entries
    from N(0, 1/fan_in). Biases and every other part are unchanged (copied). (§7 #14)"""
    gen = make_generator(cfg.seed, "shift")
    new = copy.deepcopy(t)
    fB = new.f[SHIFTED]
    for name in ("W1", "W2"):
        W = fB[name]
        k = round(cfg.rho_shift * W.numel())
        idx = torch.randperm(W.numel(), generator=gen)[:k]
        flat = W.reshape(-1).clone()
        flat[idx] = torch.randn(k, generator=gen) / math.sqrt(W.shape[1])
        fB[name] = flat.reshape(W.shape)
    return new


# ---------------------------------------------------------------- data
def sample_inputs(n: int, cfg: TaskConfig, gen: torch.Generator) -> torch.Tensor:
    return torch.randn(n, cfg.n_components * cfg.d_in, generator=gen)


def make_stream(cfg: TaskConfig, pre: Teacher, post: Teacher) -> tuple[torch.Tensor, torch.Tensor]:
    """Pre-generated stream: x (T, n, D); y from `pre` for t < t0 = T_pre, from `post` after."""
    T, n = cfg.T_pre + cfg.T_max, cfg.batch_size
    x = sample_inputs(T * n, cfg, make_generator(cfg.seed, "stream")).reshape(T, n, -1)
    y = torch.cat([teacher_forward(pre, x[:cfg.T_pre]), teacher_forward(post, x[cfg.T_pre:])])
    return x, y


@dataclass
class EvalSet:
    x: torch.Tensor
    y_pre: torch.Tensor
    y_post: torch.Tensor


def make_eval_set(cfg: TaskConfig, pre: Teacher, post: Teacher, n: int, name: str) -> EvalSet:
    x = sample_inputs(n, cfg, make_generator(cfg.seed, name))
    return EvalSet(x, teacher_forward(pre, x), teacher_forward(post, x))


def make_retention_pairs(cfg: TaskConfig, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Pairs that differ only in component k's columns."""
    gen = make_generator(cfg.seed, f"retention/{k}")
    x1 = sample_inputs(cfg.n_retention_pairs, cfg, gen)
    x2 = x1.clone()
    sl = slice(k * cfg.d_in, (k + 1) * cfg.d_in)
    x2[:, sl] = torch.randn(cfg.n_retention_pairs, cfg.d_in, generator=gen)
    return x1, x2


def fresh_batches(cfg: TaskConfig, teacher: Teacher, name: str, batch_size: int,
                  chunk_batches: int, device):
    """Endless fresh (x, y) batches from sub-stream `name`; generated on CPU in chunks of
    `chunk_batches` batches, then moved to `device`. Used for offline training (M2 pretraining,
    §3.4 reference run), never by the adaptation arms."""
    gen = make_generator(cfg.seed, name)
    while True:
        x = sample_inputs(chunk_batches * batch_size, cfg, gen)
        y = teacher_forward(teacher, x)
        x = x.reshape(chunk_batches, batch_size, -1).to(device)
        y = y.reshape(chunk_batches, batch_size, -1).to(device)
        for i in range(chunk_batches):
            yield x[i], y[i]


def fd_response(fn, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
    return fn(x1) - fn(x2)


@dataclass
class Task:
    cfg: TaskConfig
    pre: Teacher
    post: Teacher
    stream_x: torch.Tensor
    stream_y: torch.Tensor
    val: EvalSet
    test: EvalSet
    retention: dict = field(default_factory=dict)  # k -> (x1, x2), for every k != SHIFTED

    @property
    def t0(self) -> int:
        return self.cfg.T_pre

    def to(self, device) -> "Task":
        """Move data tensors (not teachers) to `device`."""
        mv = lambda e: EvalSet(e.x.to(device), e.y_pre.to(device), e.y_post.to(device))  # noqa: E731
        return replace(self, stream_x=self.stream_x.to(device), stream_y=self.stream_y.to(device),
                       val=mv(self.val), test=mv(self.test),
                       retention={k: (a.to(device), b.to(device)) for k, (a, b) in self.retention.items()})


def make_task(cfg: TaskConfig) -> Task:
    pre = make_teacher(cfg)
    post = shift_teacher(pre, cfg)
    sx, sy = make_stream(cfg, pre, post)
    return Task(cfg, pre, post, sx, sy,
                val=make_eval_set(cfg, pre, post, cfg.n_val, "val"),
                test=make_eval_set(cfg, pre, post, cfg.n_test, "test"),
                retention={k: make_retention_pairs(cfg, k)
                           for k in range(cfg.n_components) if k != SHIFTED})


# ---------------------------------------------------------------- M1 report
def teacher_stats(cfg: TaskConfig) -> dict:
    """Output-scale statistics on the validation set (and the retention pairs)."""
    task = make_task(cfg)
    v = task.val
    out = {"rung": cfg.rung, "d_out": cfg.d_out, "seed": cfg.seed,
           "var_y_pre": v.y_pre.var(0).mean().item(),       # per-dim variance, averaged over dims
           "var_y_post": v.y_post.var(0).mean().item(),
           "shift_mse": (v.y_pre - v.y_post).pow(2).mean().item()}  # MSE of pre-teacher on post task
    for k, (x1, x2) in task.retention.items():  # E||Δy||^2 per pair (sum over dims), per component
        for tag, t in (("pre", task.pre), ("post", task.post)):
            d = fd_response(lambda x: teacher_forward(t, x), x1, x2)
            out[f"fd_energy_{NAMES[k]}_{tag}"] = d.pow(2).sum(1).mean().item()
    return out


def main() -> None:
    rows = [teacher_stats(TaskConfig(rung=r, d_out=d, seed=s))
            for r in (2, 3, 4) for d in (1, 16, 64) for s in (0, 1)]
    hdr = f"{'rung':>4} {'d_out':>5} {'seed':>4} {'var_y_pre':>10} {'var_y_post':>10} {'shift_mse':>10}" \
          f" {'E|dy_A|2 pre':>13} {'post':>9} {'E|dy_C|2 pre':>13} {'post':>9}"
    print(hdr)
    for r in rows:
        print(f"{r['rung']:>4} {r['d_out']:>5} {r['seed']:>4} {r['var_y_pre']:>10.4f} "
              f"{r['var_y_post']:>10.4f} {r['shift_mse']:>10.4f} {r['fd_energy_A_pre']:>13.4f} "
              f"{r['fd_energy_A_post']:>9.4f} {r['fd_energy_C_pre']:>13.4f} {r['fd_energy_C_post']:>9.4f}")
    path = REPO_ROOT / "results" / "summaries" / "m1_teacher_stats.json"
    path.write_text(json.dumps({"config_defaults": to_dict(TaskConfig()), "rows": rows}, indent=2) + "\n")
    print(f"wrote {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
