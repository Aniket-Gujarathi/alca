"""Student MLP with activation capture (PLAN.md §3.1, Milestone 2).

h_0 = x, a_l = W_l h_{l-1} + b_l, h_l = relu(a_l) for l = 1..L-1, ŷ = a_L (linear head).
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn

from alca.utils import derive_seed


class MLP(nn.Module):
    def __init__(self, d_in: int, width: int, d_out: int, n_layers: int, seed: int | None = None):
        super().__init__()
        if n_layers < 2:
            raise ValueError("n_layers counts linear layers incl. the head; need >= 2")
        dims = [d_in] + [width] * (n_layers - 1) + [d_out]
        self.dims = dims
        self.layers = nn.ModuleList(nn.Linear(dims[i], dims[i + 1]) for i in range(n_layers))
        self.reset_parameters(seed)

    @property
    def n_layers(self) -> int:
        return len(self.layers)

    @torch.no_grad()
    def reset_parameters(self, seed: int | None = None) -> None:
        """He-normal N(0, 2/fan_in) for ReLU layers, N(0, 1/fan_in) for the head, zero biases.
        Drawn on CPU from the `student_init` sub-seed, so init doesn't depend on the device."""
        gen = torch.Generator(device="cpu")
        if seed is not None:
            gen.manual_seed(derive_seed(seed, "student_init"))
        else:
            gen.seed()
        for i, layer in enumerate(self.layers):
            fan_in = layer.in_features
            gain = 1.0 if i == self.n_layers - 1 else 2.0
            w = torch.randn(layer.weight.shape, generator=gen) * math.sqrt(gain / fan_in)
            layer.weight.copy_(w)
            layer.bias.zero_()

    def forward(self, x: torch.Tensor, capture: bool = False):
        """capture=True returns (ŷ, a, h) with a = [a_1..a_L], h = [h_0..h_{L-1}] (a_L is ŷ).
        The captured tensors stay in the autograd graph."""
        h = x
        a_list, h_list = [], [x]
        for i, layer in enumerate(self.layers):
            a = layer(h)
            a_list.append(a)
            if i < self.n_layers - 1:
                h = torch.relu(a)
                h_list.append(h)
        y = a_list[-1]
        return (y, a_list, h_list) if capture else y


def l_mean(y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """L_mean = (1/n) Σ_i ½‖ŷ_i − y_i‖² (§3.1)."""
    return 0.5 * (y_hat - y).pow(2).sum(-1).mean()


@torch.no_grad()
def mse(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    """MSE = mean over samples and output dims (§3.1, §7 #6)."""
    return (model(x) - y).pow(2).mean().item()


def train_adam_plateau(model: nn.Module, batches, val_x, val_y, pcfg, logger=None) -> dict:
    """Adam on L_mean with fresh batches until val MSE plateaus (§7 #17 rule).

    Every `eval_every` steps (and at step 0), evaluate val MSE. At an eval step s >= plateau_window,
    stop if best val MSE over (s - window, s] improved on the best up to s - window by less than
    `plateau_tol` (relative). Cap at `max_steps`. Returns a summary dict.
    """
    opt = torch.optim.Adam(model.parameters(), lr=pcfg.lr)
    decay_frac = getattr(pcfg, "decay_frac", 0.0)
    use_plateau = getattr(pcfg, "use_plateau", 1)
    decay_start = int(round((1 - decay_frac) * pcfg.max_steps))
    hist = []          # (step, val_mse)
    train_acc, n_acc = None, 0  # summed on device; read only at eval steps (no per-step sync)
    stop_reason = "max_steps"
    step = 0
    while True:
        if step % pcfg.eval_every == 0:
            v = mse(model, val_x, val_y)
            hist.append((step, v))
            rec = {"step": step, "val_mse": v,
                   "train_mse": (train_acc.item() / n_acc) if n_acc else None}
            if logger is not None:
                logger.log(rec)
            train_acc, n_acc = None, 0
            if not math.isfinite(v):
                stop_reason = "non_finite"
                break
            if use_plateau and step >= pcfg.plateau_window:
                cut = step - pcfg.plateau_window
                best_before = min(m for s, m in hist if s <= cut)
                best_recent = min(m for s, m in hist if s > cut)
                if (best_before - best_recent) / best_before < pcfg.plateau_tol:
                    stop_reason = "plateau"
                    break
            if step >= pcfg.max_steps:
                break
        if decay_frac > 0 and step >= decay_start:   # cosine decay lr -> lr_final over the final steps
            frac = (step - decay_start) / max(pcfg.max_steps - decay_start, 1)
            for grp in opt.param_groups:
                grp["lr"] = pcfg.lr_final + 0.5 * (pcfg.lr - pcfg.lr_final) * (1 + math.cos(math.pi * frac))
        x, y = next(batches)
        y_hat = model(x)
        loss = l_mean(y_hat, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        b = (y_hat.detach() - y).pow(2).mean()
        train_acc = b if train_acc is None else train_acc + b
        n_acc += 1
        step += 1
    return {"steps": step, "stop_reason": stop_reason, "final_val_mse": hist[-1][1],
            "best_val_mse": min(m for _, m in hist)}


def save_checkpoint(path: str | Path, model: MLP, meta: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "dims": model.dims, "meta": meta}, path)


def load_checkpoint(path: str | Path, device="cpu") -> tuple[MLP, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    d = ckpt["dims"]
    model = MLP(d[0], d[1], d[-1], len(d) - 1, seed=0).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return model, ckpt["meta"]
