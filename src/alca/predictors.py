"""Credit predictors (h_l, e) -> δ̂_l (PLAN.md M3, §7 #8, #10, #11).

DFA and ridge: δ̂ = e B. Gated-linear: δ̂ = (e B) ⊙ σ(m_φ(h̃)). MLP: δ̂ = M_φ([h̃, ẽ]).
h̃, ẽ are standardized with fixed per-feature stats from the fit split (elementwise cost only).
"""
from __future__ import annotations

import copy
import math

import torch
from torch import nn

from alca.credit import safe_cos
from alca.flops import adam_fit, pred_forward, ridge_fit

BETA = 0.1


# ---------------------------------------------------------------- sizing / FLOPs
def flops_linear_pred(d_l: int, d_out: int) -> int:
    return pred_forward("ridge", d_l, d_out)


def flops_gated(d_l: int, d_out: int, H: int) -> int:
    return pred_forward("gated", d_l, d_out, H)


def flops_mlp(d_l: int, d_out: int, H: int) -> int:
    return pred_forward("mlp", d_l, d_out, H)


def size_under_cap(kind: str, d_l: int, d_out: int, cap: float) -> int:
    """Largest hidden size H with forward FLOPs ≤ cap (0 if none fits)."""
    if kind == "gated":
        H = (cap - 2 * d_out * d_l) // (4 * d_l)
    elif kind == "mlp":
        H = cap // (2 * (d_l + d_out) + 2 * d_l)
    else:
        raise ValueError(kind)
    return max(0, int(H))


# ---------------------------------------------------------------- modules
def _he(shape, fan_in, gen, gain=2.0):
    return torch.randn(*shape, generator=gen) * math.sqrt(gain / fan_in)


class LinearCredit(nn.Module):
    """DFA (fixed random B) or ridge (fit B): δ̂ = e B."""

    def __init__(self, B: torch.Tensor, kind: str):
        super().__init__()
        self.kind = kind
        self.register_buffer("B", B)

    def forward(self, h, e):
        return e @ self.B

    def flops(self) -> int:
        return flops_linear_pred(self.B.shape[1], self.B.shape[0])


class GatedLinear(nn.Module):
    """δ̂ = (e B) ⊙ σ(V2 relu(V1 h̃ + c1) + c2). V2, c2 start at zero, so gates start at 0.5;
    B starts at 2·B_ridge so the initial prediction equals ridge's (§7 #10)."""

    def __init__(self, B_ridge, h_mean, h_std, H: int, gen: torch.Generator):
        super().__init__()
        d_out, d_l = B_ridge.shape
        self.H = H
        self.B = nn.Parameter(2.0 * B_ridge.clone())
        self.register_buffer("h_mean", h_mean)
        self.register_buffer("h_std", h_std)
        self.V1 = nn.Linear(d_l, H)
        self.V2 = nn.Linear(H, d_l)
        with torch.no_grad():
            self.V1.weight.copy_(_he((H, d_l), d_l, gen))
            self.V1.bias.zero_()
            self.V2.weight.zero_()
            self.V2.bias.zero_()

    def forward(self, h, e):
        z = (h - self.h_mean) / self.h_std
        return (e @ self.B) * torch.sigmoid(self.V2(torch.relu(self.V1(z))))

    def flops(self) -> int:
        return flops_gated(self.B.shape[1], self.B.shape[0], self.H)


class MLPCredit(nn.Module):
    """δ̂ = s · (V2 relu(V1 [h̃, ẽ] + c1) + c2), s = RMS of δ on the fit split (fixed; output
    standardization, elementwise cost only). Output layer N(0, 1/fan_in): a zero output would make
    the cosine term of the fit loss singular at init."""

    def __init__(self, z_mean, z_std, d_l: int, d_out: int, H: int, gen: torch.Generator,
                 out_scale: float = 1.0):
        super().__init__()
        self.H, self.d_l, self.d_out = H, d_l, d_out
        self.register_buffer("z_mean", z_mean)
        self.register_buffer("z_std", z_std)
        self.register_buffer("out_scale", torch.tensor(float(out_scale)))
        self.V1 = nn.Linear(d_l + d_out, H)
        self.V2 = nn.Linear(H, d_l)
        with torch.no_grad():
            self.V1.weight.copy_(_he((H, d_l + d_out), d_l + d_out, gen))
            self.V1.bias.zero_()
            self.V2.weight.copy_(_he((d_l, H), H, gen, gain=1.0))
            self.V2.bias.zero_()

    def forward(self, h, e):
        z = (torch.cat([h, e], dim=-1) - self.z_mean) / self.z_std
        return self.out_scale * self.V2(torch.relu(self.V1(z)))

    def flops(self) -> int:
        return flops_mlp(self.d_l, self.d_out, self.H)


def standardize_stats(x: torch.Tensor, dead: float = 1e-6):
    """Per-feature mean/std on the fit split. Features with std < `dead` (e.g. ReLU units that are
    inactive on every fit sample) get the mean std of the live features instead; a tiny clamp would
    blow up held-out inputs where such a unit fires."""
    sd = x.std(0)
    live = sd >= dead
    fill = sd[live].mean() if live.any() else torch.ones((), dtype=sd.dtype, device=sd.device)
    return x.mean(0), torch.where(live, sd, fill)


# ---------------------------------------------------------------- fitting
def fit_loss(pred, target, mask, beta: float = BETA) -> torch.Tensor:
    """mean over non-excluded samples of (1 − cos) + β‖δ̂ − δ‖²/‖δ‖²."""
    p, t = pred[mask], target[mask]
    cos = safe_cos(p, t)
    nmse = (p - t).pow(2).sum(-1) / t.pow(2).sum(-1).clamp_min(1e-24)
    return ((1 - cos) + beta * nmse).mean()


def fit_ridge(E_tr, D_tr, E_ho, D_ho, mask_ho, alphas):
    """B = (EᵀE + λI)⁻¹ EᵀD, λ = α·tr(EᵀE)/d_out; α chosen by held-out fit loss.
    Solved in float64. Returns (B, info) with analytic FLOPs."""
    n, d_out = E_tr.shape
    d_l = D_tr.shape[1]
    E64, D64 = E_tr.double(), D_tr.double()
    G, R = E64.T @ E64, E64.T @ D64
    scale = torch.trace(G).item() / d_out
    best = None
    for a in alphas:
        B = torch.linalg.solve(G + a * scale * torch.eye(d_out, dtype=G.dtype, device=G.device), R).float()
        loss = fit_loss(E_ho @ B, D_ho, mask_ho).item()
        if best is None or loss < best[1]:
            best = (B, loss, a)
    cost = ridge_fit(n, E_ho.shape[0], d_out, d_l, len(alphas))
    flops = cost["total"]
    return best[0], {"alpha": best[2], "ho_loss": best[1], "fit_flops": flops,
                     "fit_flops_grid": flops, "fit_elementwise": cost["elementwise"]}


def fit_adam(module: nn.Module, tr, ho, lr: float, max_steps: int = 1000, eval_every: int = 25,
             patience: int = 200):
    """Full-batch Adam on the fit loss; early stopping on held-out loss (step 0 included).
    tr/ho = (h, e, delta, mask). Returns (best module copy, info). fit_flops: exact matmul count
    (flops.adam_fit, M4); M3 summaries used the older 3·fwd-per-sample-step rule."""
    h, e, d, m = tr
    hh, eh, dh, mh = ho
    opt = torch.optim.Adam([p for p in module.parameters() if p.requires_grad], lr=lr)
    best_loss, best_state, best_step, step, n_evals = math.inf, None, 0, 0, 0
    while True:
        if step % eval_every == 0:
            with torch.no_grad():
                hl = fit_loss(module(hh, eh), dh, mh).item()
            n_evals += 1
            if hl < best_loss:
                best_loss, best_state, best_step = hl, copy.deepcopy(module.state_dict()), step
            if step >= max_steps or step - best_step >= patience or not math.isfinite(hl):
                break
        loss = fit_loss(module(h, e), d, m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step += 1
    module.load_state_dict(best_state)
    kind = "gated" if isinstance(module, GatedLinear) else "mlp"
    cost = adam_fit(kind, h.shape[1], e.shape[1], module.H, h.shape[0], hh.shape[0], step, n_evals)
    return module, {"lr": lr, "ho_loss": best_loss, "best_step": best_step, "steps_run": step,
                    "n_evals": n_evals, "fit_flops": cost["matmul"], "adam_flops": cost["optimizer"],
                    "fit_elementwise": cost["elementwise"]}
