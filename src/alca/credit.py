"""Exact per-sample credit and the §3.2 local update (PLAN.md §3.1–3.2, Milestone 3).

Indexing is 1-based to match PLAN: a[l], h[l], delta[l] for l = 1..L (a[L] = ŷ); h[0] = x.
"""
from __future__ import annotations

import torch

from alca.models import MLP


def exact_credit(model: MLP, x: torch.Tensor, y: torch.Tensor) -> dict:
    """One forward with capture and one autograd.grad of L_sum w.r.t. h_1..h_{L-1}.
    Returns detached e, a (1-based, a[0]=None), h (h[0]=x), delta (1-based, delta[0]=None,
    delta[L] = e, the head's credit)."""
    y_hat, a, h = model(x, capture=True)
    e = y_hat - y
    L_sum = 0.5 * e.pow(2).sum()
    deltas = torch.autograd.grad(L_sum, h[1:])
    L = model.n_layers
    return {"y_hat": y_hat.detach(), "e": e.detach(),
            "a": [None] + [t.detach() for t in a],
            "h": [t.detach() for t in h],
            "delta": [None] + [d.detach() for d in deltas] + [e.detach()],
            "L": L}


def tail_forward(model: MLP, l: int, h_l: torch.Tensor) -> torch.Tensor:
    """ŷ as a function of h_l (layers l+1..L)."""
    h = h_l
    L = model.n_layers
    for j in range(l, L):          # model.layers[j] is layer j+1
        a = model.layers[j](h)
        h = torch.relu(a) if j < L - 1 else a
    return h


def local_grad(delta: torch.Tensor, a_l: torch.Tensor, h_prev: torch.Tensor, head: bool = False):
    """§3.2: g_a = δ ⊙ relu'(a_l) (g_a = e for the head), g_W = g_aᵀ h_{l-1} / n, g_b = mean(g_a).
    Works batched over a leading batch-of-batches dim: delta (..., n, d_l)."""
    g_a = delta if head else delta * (a_l > 0).to(delta.dtype)
    n = delta.shape[-2]
    gW = g_a.transpose(-1, -2) @ h_prev / n
    gb = g_a.mean(-2)
    return gW, gb


def flat_grad(gW: torch.Tensor, gb: torch.Tensor) -> torch.Tensor:
    """[W, b] flattened per (leading) batch."""
    return torch.cat([gW.flatten(-2), gb], dim=-1)


def safe_cos(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Row-wise cosine with the denominator clamped at eps (§5b.7)."""
    return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(eps)


def nonzero_mask(delta: torch.Tensor, rel: float = 1e-6) -> torch.Tensor:
    """Samples whose ‖δ‖ is not near zero (≥ rel × median ‖δ‖). Excluded samples are logged."""
    nrm = delta.norm(dim=-1)
    return nrm >= rel * nrm.median().clamp_min(1e-30)
