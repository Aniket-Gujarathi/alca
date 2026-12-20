"""FLOP and cost accounting (PLAN.md M4).

Analytic counts. `dims` = [d_0, ..., d_L]; layer j maps d_{j-1} -> d_j. Unless stated otherwise,
counts are matmul FLOPs *per sample* (multiply by the batch size). Elementwise work (bias, ReLU,
masks, loss, sigmoid) is counted separately by the `ew_*` functions, which are approximations
(about one FLOP per element touched). Validated against torch.utils.flop_counter.FlopCounterMode
by `python -m alca.flops` (writes results/summaries/m4_flops_validation.json) and tests/test_flops.py.
"""
from __future__ import annotations

import math
import re

# ======================================================================== network matmuls
def linear(d_in: int, d_out: int) -> int:
    """Forward, input-gradient, or weight-gradient of one linear layer: 2·d_in·d_out."""
    return 2 * d_in * d_out


def weight_grad(dims, l: int) -> int:
    return linear(dims[l - 1], dims[l])


def input_grad(dims, j: int) -> int:
    """Gradient w.r.t. layer j's input h_{j-1}."""
    return linear(dims[j - 1], dims[j])


def downstream_backward(dims, l: int) -> int:
    """Input-gradient chain from the output down to h_l: Σ_{j=l+1}^{L} 2·d_{j-1}·d_j (§7 #8)."""
    return sum(input_grad(dims, j) for j in range(l + 1, len(dims)))


def forward(dims) -> int:
    return sum(linear(dims[j - 1], dims[j]) for j in range(1, len(dims)))


def n_layers(dims) -> int:
    return len(dims) - 1


def partial_backward(dims, S) -> int:
    """Backward with weight-gradients only for the layers in S (1-based) and the input not
    requiring a gradient: input-gradients for layers s+1..L (s = min S) + weight-gradients for S."""
    S = sorted(set(S))
    if not S or S[0] < 1 or S[-1] > n_layers(dims):
        raise ValueError(f"bad layer set {S} for L={n_layers(dims)}")
    return downstream_backward(dims, S[0]) + sum(weight_grad(dims, l) for l in S)


def full_backward(dims) -> int:
    """All weight-gradients + input-gradients of layers 2..L (the input needs no gradient)."""
    return partial_backward(dims, range(1, n_layers(dims) + 1))


def backward_mm_calls(dims, S) -> int:
    """Number of matmul kernels in a truncated backward: (L − s) input-grads + |S| weight-grads."""
    S = sorted(set(S))
    return (n_layers(dims) - S[0]) + len(S)


def local_update(dims, l: int) -> int:
    """§3.2 local update of layer l given δ̂: one weight-gradient matmul."""
    return weight_grad(dims, l)


def probe(dims, n_p: int) -> int:
    """Probe of n_p buffer samples: forward + full backward each (δ_l are the input-grads)."""
    return n_p * (forward(dims) + full_backward(dims))


def n_params(dims, S=None) -> int:
    S = range(1, n_layers(dims) + 1) if S is None else S
    return sum(dims[l - 1] * dims[l] + dims[l] for l in S)


SGD_FLOPS_PER_PARAM = 2    # p -= lr·g
ADAM_FLOPS_PER_PARAM = 10  # moments, bias correction, sqrt, divide, update (approximation)


def sgd_step(dims, S) -> int:
    """Optimizer FLOPs per step (not per sample)."""
    return SGD_FLOPS_PER_PARAM * n_params(dims, S)


def selection(dims) -> int:
    """Layer scoring after a probe: squared gradient norm of every parameter (per probe, not per
    sample). The greedy sort over ≤ L scores is negligible."""
    return 2 * n_params(dims)


FIT_LOSS_EW_PER_DIM = 8    # fit loss (cosine + normalized MSE) per element of δ (approximation)


# ======================================================================== predictors
PRED_KINDS = ("dfa", "ridge", "gated", "mlp")


def pred_forward(kind: str, d_l: int, d_out: int, H: int = 0) -> int:
    """Predictor inference per sample (matmuls)."""
    if kind in ("dfa", "ridge"):
        return 2 * d_out * d_l
    if kind == "gated":   # eB, V1 (d_l→H), V2 (H→d_l)
        return 2 * d_out * d_l + 4 * d_l * H
    if kind == "mlp":     # V1 (d_l+d_out→H), V2 (H→d_l)
        return 2 * H * (d_l + d_out) + 2 * H * d_l
    raise ValueError(kind)


def pred_train_step(kind: str, d_l: int, d_out: int, H: int) -> int:
    """Forward + backward of one fit step per sample. Inputs (h, e) need no gradient, so the
    backward is the weight-grads of every trainable matrix plus V2's input-grad."""
    if kind == "gated":   # bwd: B 2·d_out·d_l, V2 weight+input 4·H·d_l, V1 weight 2·d_l·H
        return pred_forward(kind, d_l, d_out, H) + 2 * d_out * d_l + 6 * d_l * H
    if kind == "mlp":     # bwd: V2 weight+input 4·H·d_l, V1 weight 2·H·(d_l+d_out)
        return pred_forward(kind, d_l, d_out, H) + 4 * H * d_l + 2 * H * (d_l + d_out)
    raise ValueError(kind)


def pred_params(kind: str, d_l: int, d_out: int, H: int) -> int:
    if kind == "gated":
        return d_out * d_l + (d_l * H + H) + (H * d_l + d_l)
    if kind == "mlp":
        return ((d_l + d_out) * H + H) + (H * d_l + d_l)
    raise ValueError(kind)


def adam_fit(kind: str, d_l: int, d_out: int, H: int, n_tr: int, n_ho: int, steps: int,
             n_evals: int) -> dict:
    """One full-batch Adam fit run (predictors.fit_adam): `steps` train steps on n_tr samples
    and `n_evals` held-out forwards on n_ho samples. Replaces M3's 3·fwd rule."""
    mm = (steps * n_tr * pred_train_step(kind, d_l, d_out, H)
          + n_evals * n_ho * pred_forward(kind, d_l, d_out, H))
    opt = steps * ADAM_FLOPS_PER_PARAM * pred_params(kind, d_l, d_out, H)
    ew_loss = FIT_LOSS_EW_PER_DIM * d_l
    ew = (steps * n_tr * (2 * ew_pred(kind, d_l, d_out, H) + 2 * ew_loss)
          + n_evals * n_ho * (ew_pred(kind, d_l, d_out, H) + ew_loss))
    return {"matmul": mm, "optimizer": opt, "elementwise": ew + opt}


def ridge_fit(n_tr: int, n_ho: int, d_out: int, d_l: int, n_alpha: int) -> dict:
    """predictors.fit_ridge: Gram EᵀE and cross term EᵀD once; per α one solve and one held-out
    prediction. FlopCounterMode does not count linalg.solve, so `solve` is analytic and unverified
    (LU 2/3·d_out³ + two triangular solves with d_l right-hand sides 2·d_out²·d_l)."""
    mm = 2 * n_tr * d_out * d_out + 2 * n_tr * d_out * d_l + n_alpha * 2 * n_ho * d_out * d_l
    solve = n_alpha * (round(2 / 3 * d_out ** 3) + 2 * d_out * d_out * d_l)
    ew = n_alpha * (d_out + n_ho * FIT_LOSS_EW_PER_DIM * d_l)   # + λI, held-out fit loss
    return {"matmul": mm, "solve": solve, "total": mm + solve, "elementwise": ew}


# ======================================================================== elementwise (approx.)
def ew_forward(dims) -> int:
    """Bias adds on every layer + ReLU on hidden layers, per sample."""
    L = n_layers(dims)
    return sum(dims[1:]) + sum(dims[1:L])


def ew_backward(dims, S) -> int:
    """Loss gradient (2·d_out), ReLU-mask multiply for hidden layers s..L−1, bias grads for S."""
    S = sorted(set(S))
    L = n_layers(dims)
    return 2 * dims[L] + sum(dims[j] for j in range(S[0], L)) + sum(dims[l] for l in S)


def ew_local_update(dims, l: int) -> int:
    """ReLU-mask multiply (none for the head) + bias-gradient mean."""
    return (0 if l == n_layers(dims) else dims[l]) + dims[l]


def ew_pred(kind: str, d_l: int, d_out: int, H: int = 0) -> int:
    if kind in ("dfa", "ridge"):
        return 0
    if kind == "gated":   # standardize 2·d_l, V1 bias+ReLU 2H, V2 bias d_l, sigmoid ~4·d_l, product d_l
        return 2 * d_l + 2 * H + 6 * d_l
    if kind == "mlp":     # standardize 2(d_l+d_out), V1 bias+ReLU 2H, V2 bias d_l, output scale d_l
        return 2 * (d_l + d_out) + 2 * H + 2 * d_l
    raise ValueError(kind)


# PLAN.md M4: elementwise work may be left out of totals only if < 1%. The M4 validation found
# shares ≥ 1% for several primitives (local update ~2%, gated inference up to ~12%, small MLP
# predictors up to ~50%), so it is included in every total. Elementwise counts are approximate and
# cannot be checked by FlopCounterMode. The SGD optimizer is a separate operating component.
ELEMENTWISE_THRESHOLD = 0.01
INCLUDE_ELEMENTWISE = True


# ======================================================================== cost ledger
OPERATING = ("forward_extra", "backward_full", "backward_partial", "probe", "selection", "fit",
             "pred_inference", "local_update", "optimizer")
EXCLUDED = ("inference_forward", "diag_exact_delta", "evaluation", "oracle_search", "lr_tuning")
DATA_COUNTERS = ("observations", "unique_samples", "buffer_reuses", "optimizer_steps")


class CostLedger:
    """Fully amortized learning-cost ledger: every operating cost is charged in full when it is
    incurred. `refresh=True` marks charges belonging to a re-probe/refit after the first; they
    count in the total as usual and are also tallied in `refresh_total`. Excluded components
    (the shared inference forward, diagnostics, evaluation, offline search, lr tuning) are logged
    and never enter the total."""

    def __init__(self, include_elementwise: bool = INCLUDE_ELEMENTWISE):
        self.include_elementwise = include_elementwise
        self.matmul = {c: 0 for c in OPERATING}
        self.elementwise = {c: 0 for c in OPERATING}
        self.excluded = {c: 0 for c in EXCLUDED}
        self.refresh = 0
        self.data = {c: 0 for c in DATA_COUNTERS}
        self.marks = {}

    def charge(self, component: str, matmul: float, elementwise: float = 0, refresh: bool = False):
        if component not in OPERATING:
            raise KeyError(f"unknown operating component {component!r}")
        if matmul < 0 or elementwise < 0:
            raise ValueError("negative cost")
        self.matmul[component] += matmul
        self.elementwise[component] += elementwise
        if refresh:
            self.refresh += matmul + (elementwise if self.include_elementwise else 0)

    def exclude(self, component: str, flops: float):
        if component not in EXCLUDED:
            raise KeyError(f"unknown excluded component {component!r}")
        self.excluded[component] += flops

    def count(self, **kw):
        for k, v in kw.items():
            if k not in DATA_COUNTERS:
                raise KeyError(k)
            self.data[k] += v

    def by_component(self) -> dict:
        return {c: self.matmul[c] + (self.elementwise[c] if self.include_elementwise else 0)
                for c in OPERATING}

    def total(self) -> float:
        return sum(self.by_component().values())

    def elementwise_share(self) -> float:
        ew, mm = sum(self.elementwise.values()), sum(self.matmul.values())
        return ew / (mm + ew) if mm + ew > 0 else 0.0

    def mark(self, label: str) -> dict:
        """Snapshot, e.g. mark('recover') at the recovery step (FLOPs-to-recover)."""
        self.marks[label] = {"total": self.total(), "by_component": self.by_component(),
                             "refresh_total": self.refresh, **{k: v for k, v in self.data.items()}}
        return self.marks[label]

    def summary(self) -> dict:
        steps = self.data["optimizer_steps"]
        return {"total": self.total(), "by_component": self.by_component(),
                "refresh_total": self.refresh,
                "per_optimizer_step": self.total() / steps if steps else None,
                "elementwise": dict(self.elementwise), "elementwise_share": self.elementwise_share(),
                "elementwise_included": self.include_elementwise,
                "excluded": dict(self.excluded), "data": dict(self.data), "marks": dict(self.marks)}


# ======================================================================== validation harness
def count_matmuls(fn):
    """Run fn() under FlopCounterMode and a call counter. Returns (flops, mm_calls, result)."""
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    from torch.utils._python_dispatch import TorchDispatchMode

    mm_ops = {torch.ops.aten.mm.default, torch.ops.aten.addmm.default, torch.ops.aten.bmm.default,
              torch.ops.aten.baddbmm.default}

    class Calls(TorchDispatchMode):
        n = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func in mm_ops:
                Calls.n += 1
            return func(*args, **(kwargs or {}))

    fc = FlopCounterMode(display=False)
    with fc, Calls():
        out = fn()
    return fc.get_total_flops(), Calls.n, out


def _model(L, w, d_out, dev, seed=0, d_in=48):
    from alca.models import MLP
    return MLP(d_in, w, d_out, L, seed=seed).to(dev)


def check_backward(L, w, d_out, n, S, dev):
    """Truncated backward: counted vs analytic FLOPs and matmul calls; grads exist only for S."""
    import torch
    m = _model(L, w, d_out, dev)
    for j, layer in enumerate(m.layers, start=1):
        layer.requires_grad_(j in S)
    x = torch.randn(n, m.dims[0], device=dev)
    y = torch.randn(n, d_out, device=dev)
    yhat = m(x)[0]
    loss = 0.5 * (yhat - y).pow(2).sum() / n
    got, calls, _ = count_matmuls(loss.backward)
    grads_ok = all((layer.weight.grad is not None) == (j in S) for j, layer in enumerate(m.layers, 1))
    below_none = all(m.layers[j - 1].weight.grad is None for j in range(1, min(S)))
    return {"analytic": n * partial_backward(m.dims, S), "counted": got,
            "mm_calls": calls, "mm_calls_expected": backward_mm_calls(m.dims, S),
            "grads_only_on_S": grads_ok, "none_below_s": below_none}


def check_forward(L, w, d_out, n, dev):
    import torch
    m = _model(L, w, d_out, dev)
    x = torch.randn(n, m.dims[0], device=dev)
    with torch.no_grad():
        got, _, _ = count_matmuls(lambda: m(x))
    return {"analytic": n * forward(m.dims), "counted": got}


def check_probe(L, w, d_out, n_p, dev):
    """Probe = forward + one autograd.grad w.r.t. all parameters and all hidden h_l."""
    import torch
    m = _model(L, w, d_out, dev)
    x = torch.randn(n_p, m.dims[0], device=dev)
    y = torch.randn(n_p, d_out, device=dev)

    def run():
        yhat, _, hs = m(x, capture=True)
        loss = 0.5 * (yhat - y).pow(2).sum()
        return torch.autograd.grad(loss, list(m.parameters()) + hs[1:])

    got, _, _ = count_matmuls(run)
    return {"analytic": probe(m.dims, n_p), "counted": got}


def _pred_modules(dims, l, d_out, dev, n_fit=256):
    """One module per predictor kind at layer l, sized under the 25% cap as in M3."""
    import torch
    from alca.predictors import GatedLinear, LinearCredit, MLPCredit, size_under_cap
    from alca.utils import make_generator
    d_l, cap = dims[l], 0.25 * downstream_backward(dims, l)
    B = torch.randn(d_out, d_l) / math.sqrt(d_out)
    hm, hs = torch.zeros(d_l), torch.ones(d_l)
    out = {"dfa": (LinearCredit(B.clone(), "dfa"), 0), "ridge": (LinearCredit(B.clone(), "ridge"), 0)}
    for kind in ("gated", "mlp"):
        H = size_under_cap(kind, d_l, d_out, cap)
        if H < 1:
            continue
        gen = make_generator(0, f"m4/{kind}/{l}")
        mod = (GatedLinear(B, hm, hs, H, gen) if kind == "gated"
               else MLPCredit(torch.zeros(d_l + d_out), torch.ones(d_l + d_out), d_l, d_out, H, gen))
        out[kind] = (mod, H)
    return {k: (v[0].to(dev), v[1]) for k, v in out.items()}


def check_predictors(L, w, d_out, n, l, dev):
    """Inference of every feasible predictor, and the E step (no_grad forward, inference, local
    update): counted must equal predictor + one weight-grad matmul, with no backward and no .grad."""
    import torch
    from alca.credit import local_grad
    m = _model(L, w, d_out, dev)
    x = torch.randn(n, m.dims[0], device=dev)
    y = torch.randn(n, d_out, device=dev)
    rows = []
    for kind, (mod, H) in _pred_modules(m.dims, l, d_out, dev).items():
        with torch.no_grad():
            yhat, a, h = m(x, capture=True)
            e = yhat - y
            inf, _, _ = count_matmuls(lambda: mod(h[l], e))

            def e_step():
                d = mod(h[l], e)
                return local_grad(d, a[l - 1], h[l - 1], head=False)

            got, calls, _ = count_matmuls(e_step)
        rows.append({"pred": kind, "H": H, "inference_analytic": n * pred_forward(kind, m.dims[l], d_out, H),
                     "inference_counted": inf,
                     "e_step_analytic": n * (pred_forward(kind, m.dims[l], d_out, H) + local_update(m.dims, l)),
                     "e_step_counted": got,
                     "no_param_grads": all(p.grad is None for p in m.parameters())})
    return rows


def check_fits(L, w, d_out, l, dev, n_p=256, steps=50):
    """A short full fit_adam run (max_steps=steps, eval every 25) and fit_ridge, counted vs analytic."""
    import torch
    from alca.predictors import fit_adam, fit_ridge
    dims = _model(L, w, d_out, dev).dims
    d_l, n_tr = dims[l], round(0.8 * n_p)
    g = torch.Generator().manual_seed(1)
    h = torch.relu(torch.randn(n_p, d_l, generator=g)).to(dev)
    e = torch.randn(n_p, d_out, generator=g).to(dev)
    d = torch.randn(n_p, d_l, generator=g).to(dev)
    msk = torch.ones(n_p, dtype=torch.bool, device=dev)
    tr = (h[:n_tr], e[:n_tr], d[:n_tr], msk[:n_tr])
    ho = (h[n_tr:], e[n_tr:], d[n_tr:], msk[n_tr:])
    rows = []
    alphas = [10.0 ** k for k in range(-6, 2)]
    got, _, _ = count_matmuls(lambda: fit_ridge(tr[1], tr[2], ho[1], ho[2], ho[3], alphas))
    rf = ridge_fit(n_tr, n_p - n_tr, d_out, d_l, len(alphas))
    rows.append({"pred": "ridge", "analytic_matmul": rf["matmul"], "counted": got,
                 "solve_unverified": rf["solve"]})
    for kind, (mod, H) in _pred_modules(dims, l, d_out, dev).items():
        if kind not in ("gated", "mlp"):
            continue
        res = {}

        def run():
            res["info"] = fit_adam(mod, tr, ho, lr=1e-3, max_steps=steps, patience=10 ** 9)[1]

        got, _, _ = count_matmuls(run)
        info = res["info"]
        rows.append({"pred": kind, "H": H, "steps": info["steps_run"], "n_evals": info["n_evals"],
                     "analytic_matmul": adam_fit(kind, d_l, d_out, H, n_tr, n_p - n_tr,
                                                 info["steps_run"], info["n_evals"])["matmul"],
                     "fit_flops_reported": info["fit_flops"], "counted": got})
    return rows


def rel_err(a, b):
    return abs(a - b) / max(abs(a), 1)


def validate(dev, Ls=(4, 6, 8), ws=(128, 512), d_outs=(1, 16), ns=(16, 256)):
    rows = []
    for L in Ls:
        for w in ws:
            for d_out in d_outs:
                for n in ns:
                    cfg = {"L": L, "w": w, "d_out": d_out, "n": n}
                    rows.append({**cfg, "op": "forward", **check_forward(L, w, d_out, n, dev)})
                    sets = {"full": tuple(range(1, L + 1)), "{L}": (L,), "{L-1,L}": (L - 1, L),
                            "{3}": (3,), "{2,5}": (2, 5), "{1}": (1,)}
                    for name, S in sets.items():
                        if max(S) > L:
                            continue
                        rows.append({**cfg, "op": f"backward {name}", "S": list(S),
                                     **check_backward(L, w, d_out, n, S, dev)})
                    for l in range(1, L):
                        for r in check_predictors(L, w, d_out, n, l, dev):
                            rows.append({**cfg, "op": "predictor", "layer": l, **r})
                rows.append({"L": L, "w": w, "d_out": d_out, "n": 256, "op": "probe",
                             **check_probe(L, w, d_out, 256, dev)})
                for l in range(1, L):
                    for r in check_fits(L, w, d_out, l, dev):
                        rows.append({"L": L, "w": w, "d_out": d_out, "op": "fit", "layer": l, **r})
    return rows


def max_errors(rows) -> dict:
    """Largest relative error per check and the boolean structural checks."""
    out = {"forward": 0.0, "backward": 0.0, "probe": 0.0, "inference": 0.0, "e_step": 0.0,
           "fit_adam": 0.0, "ridge_matmul": 0.0, "fit_flops_reported": 0.0}
    flags = {"mm_calls": True, "grads_only_on_S": True, "none_below_s": True, "e_no_param_grads": True}
    for r in rows:
        op = r["op"]
        if op == "forward":
            out["forward"] = max(out["forward"], rel_err(r["analytic"], r["counted"]))
        elif op.startswith("backward"):
            out["backward"] = max(out["backward"], rel_err(r["analytic"], r["counted"]))
            flags["mm_calls"] &= r["mm_calls"] == r["mm_calls_expected"]
            flags["grads_only_on_S"] &= r["grads_only_on_S"]
            flags["none_below_s"] &= r["none_below_s"]
        elif op == "probe":
            out["probe"] = max(out["probe"], rel_err(r["analytic"], r["counted"]))
        elif op == "predictor":
            out["inference"] = max(out["inference"], rel_err(r["inference_analytic"], r["inference_counted"]))
            out["e_step"] = max(out["e_step"], rel_err(r["e_step_analytic"], r["e_step_counted"]))
            flags["e_no_param_grads"] &= r["no_param_grads"]
        elif op == "fit":
            key = "ridge_matmul" if r["pred"] == "ridge" else "fit_adam"
            out[key] = max(out[key], rel_err(r["analytic_matmul"], r["counted"]))
            if r["pred"] != "ridge":
                out["fit_flops_reported"] = max(out["fit_flops_reported"],
                                                rel_err(r["analytic_matmul"], r["fit_flops_reported"]))
    return {"max_rel_err": out, "flags": flags}


def elementwise_shares(Ls=(4, 6, 8), ws=(128, 512), d_outs=(1, 16), n=16) -> dict:
    """Analytic elementwise share of each primitive (elementwise / (matmul + elementwise))."""
    from alca.predictors import size_under_cap
    worst = {}

    def upd(k, mm, ew):
        s = ew / (mm + ew)
        worst[k] = max(worst.get(k, 0.0), s)

    for L in Ls:
        for w in ws:
            for d_out in d_outs:
                dims = [48] + [w] * (L - 1) + [d_out]
                upd("forward", forward(dims), ew_forward(dims))
                upd("full_backward", full_backward(dims), ew_backward(dims, range(1, L + 1)))
                for S in ((L,), (L - 1, L), (1,)):
                    upd("partial_backward", partial_backward(dims, S), ew_backward(dims, S))
                for l in range(1, L):
                    cap = 0.25 * downstream_backward(dims, l)
                    upd("local_update", local_update(dims, l), ew_local_update(dims, l))
                    for kind in PRED_KINDS:
                        H = size_under_cap(kind, dims[l], d_out, cap) if kind in ("gated", "mlp") else 0
                        if kind in ("gated", "mlp") and H < 1:
                            continue
                        upd(f"pred_{kind}", pred_forward(kind, dims[l], d_out, H),
                            ew_pred(kind, dims[l], d_out, H))
                # optimizer, for reference: SGD per step vs the step's matmuls at batch n
                upd("sgd_vs_full_step", n * (forward(dims) + full_backward(dims)), sgd_step(dims, range(1, L + 1)))
    return worst


def m3_breakeven_recount(paths) -> list:
    """Recompute M3/M3b break-even with exact Adam fit counts (from logged steps_run; fit_adam
    evaluates at step 0 and every 25 steps and stops only at an evaluation, so n_evals =
    steps_run/25 + 1). Fits in M3 used n_p = 256 → n_tr = 205, n_ho = 51."""
    import json
    out = []
    for path in paths:
        rows = json.load(open(path))["rows"]
        fits = {(r["config"], r["layer"], r["pred"]): r for r in rows
                if r.get("kind") == "fit" and r.get("n_p") == 256 and r["pred"] in ("gated", "mlp")
                and r.get("status") == "ok"}
        ridge = {(r["config"], r["layer"]): r for r in rows
                 if r.get("kind") == "fit" and r.get("n_p") == 256 and r["pred"] == "ridge"}
        for r in rows:
            if r.get("kind") != "breakeven" or r["pred"] not in ("gated", "mlp"):
                continue
            f = fits.get((r["config"], r["layer"], r["pred"]))
            if f is None:
                continue
            cfg = r["config"]
            mt = re.match(r"r\d+_L\d+_w(\d+)_d(\d+)_", cfg)
            d_l, d_out = int(mt.group(1)), int(mt.group(2))   # hidden layers all have width w
            n_tr, n_ho = 205, 51

            def exact(run):
                assert run["steps_run"] % 25 == 0
                return adam_fit(r["pred"], d_l, d_out, f["H"], n_tr, n_ho, run["steps_run"],
                                run["steps_run"] // 25 + 1)["matmul"]

            runs = f["lr_runs"]
            best = next(x for x in runs if x["lr"] == f["lr"])
            ff = exact(best) if r["basis"] == "fit_flops" else sum(exact(x) for x in runs)
            ridge_ff = ridge[(cfg, r["layer"])]["fit_flops"] if r["pred"] == "gated" else 0
            sav = r["saving_per_update"]
            out.append({"source": path.split("/")[-1], "config": cfg, "layer": r["layer"],
                        "pred": r["pred"], "basis": r["basis"], "fit_flops_3x": r["fit_flops"],
                        "fit_flops_exact": ff, "ratio": ff / r["fit_flops"],
                        "n_be_3x": r["n_be"], "n_be_exact": ff / sav if sav > 0 else math.inf,
                        "n_be_exact_incl_ridge_init": (ff + ridge_ff) / sav if sav > 0 else math.inf})
    return out


def time_primitives(dev, L, w, d_out, n=16, n_p=256, warmup=20, reps=200):
    """CUDA-synchronized wall-clock (median of reps after warmup) and peak memory per primitive."""
    import statistics

    import torch
    from alca.credit import local_grad
    from alca.predictors import GatedLinear, LinearCredit, fit_ridge, fit_loss, size_under_cap
    from alca.utils import CudaTimer, make_generator, peak_memory_mb, reset_peak_memory

    m = _model(L, w, d_out, dev)
    dims = m.dims
    x = torch.randn(n, dims[0], device=dev)
    y = torch.randn(n, d_out, device=dev)
    xp = torch.randn(n_p, dims[0], device=dev)
    yp = torch.randn(n_p, d_out, device=dev)
    lr = 1e-4
    l_e = 2

    def set_trainable(S):
        for j, layer in enumerate(m.layers, 1):
            layer.requires_grad_(j in S)

    def step(S):
        def f():
            set_trainable(S)
            loss = 0.5 * (m(x)[0] - y).pow(2).sum() / n
            loss.backward()
            with torch.no_grad():
                for j in S:
                    for p in m.layers[j - 1].parameters():
                        p -= lr * p.grad
                        p.grad = None
        return f

    def infer():
        with torch.no_grad():
            m(x)

    B = torch.randn(d_out, dims[l_e], device=dev) * 0.01
    ridge = LinearCredit(B, "ridge")

    def e_lin():
        with torch.no_grad():
            yhat, a, h = m(x, capture=True)   # shared forward (excluded from learning FLOPs)
            gW, gb = local_grad(ridge(h[l_e], yhat - y), a[l_e - 1], h[l_e - 1])
            m.layers[l_e - 1].weight -= lr * gW
            m.layers[l_e - 1].bias -= lr * gb

    def probe_fn():
        set_trainable(range(1, L + 1))
        yhat, _, hs = m(xp, capture=True)
        torch.autograd.grad(0.5 * (yhat - yp).pow(2).sum(), list(m.parameters()) + hs[1:])

    n_tr = round(0.8 * n_p)
    hh = torch.relu(torch.randn(n_p, dims[l_e], device=dev))
    ee = torch.randn(n_p, d_out, device=dev)
    dd = torch.randn(n_p, dims[l_e], device=dev)
    mk = torch.ones(n_p, dtype=torch.bool, device=dev)
    alphas = [10.0 ** k for k in range(-6, 2)]

    def ridge_fn():
        fit_ridge(ee[:n_tr], dd[:n_tr], ee[n_tr:], dd[n_tr:], mk[n_tr:], alphas)

    H = size_under_cap("gated", dims[l_e], d_out, 0.25 * downstream_backward(dims, l_e))
    gated = GatedLinear(B.cpu(), torch.zeros(dims[l_e]), torch.ones(dims[l_e]), max(H, 1),
                        make_generator(0, "m4/time")).to(dev)
    opt = torch.optim.Adam(gated.parameters(), lr=1e-3)

    def gated_step():
        loss = fit_loss(gated(hh[:n_tr], ee[:n_tr]), dd[:n_tr], mk[:n_tr])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    prims = {"inference_forward": infer, "full_step": step(tuple(range(1, L + 1))),
             "partial_step_{L}": step((L,)), "partial_step_{L-1,L}": step((L - 1, L)),
             f"partial_step_{{{l_e}}}": step((l_e,)), f"e_lin_step_l{l_e}": e_lin,
             f"probe_np{n_p}": probe_fn, "ridge_fit_np256": ridge_fn,
             f"gated_fit_adam_step_H{H}": gated_step}
    out = {}
    for name, fn in prims.items():
        for _ in range(warmup):
            fn()
        ts = []
        reset_peak_memory()
        for _ in range(reps):
            with CudaTimer(dev) as t:
                fn()
            ts.append(t.elapsed)
        out[name] = {"median_ms": 1e3 * statistics.median(ts), "peak_mb": peak_memory_mb()}
    set_trainable(range(1, L + 1))
    return out


def main():
    import json
    import time
    from pathlib import Path

    import torch
    from alca.utils import configure_determinism, env_info, get_device, git_info

    configure_determinism()
    dev = get_device()
    t0 = time.perf_counter()
    rows = validate(dev)
    errs = max_errors(rows)
    t_val = time.perf_counter() - t0
    shares = elementwise_shares()
    nbe = m3_breakeven_recount(["results/summaries/m3_credit.json", "results/summaries/m3b_credit.json"])
    timing = {}
    for name, (L, w, d_out) in {"r3_L6_w512_d16": (6, 512, 16), "r4_L8_w512_d16": (8, 512, 16),
                                "r3_L6_w128_d1": (6, 128, 1)}.items():
        timing[name] = time_primitives(dev, L, w, d_out)
    out = {"device": str(dev), "torch": torch.__version__, "git": git_info(), "env": env_info(),
           "validation_s": t_val, "summary": errs, "elementwise_worst_share": shares,
           "include_elementwise": INCLUDE_ELEMENTWISE, "m3_breakeven_recount": nbe,
           "timing": timing, "rows": rows,
           "notes": ["matmul FLOPs only in totals; elementwise reported separately (approximate)",
                     "ridge solve FLOPs analytic, not verified (FlopCounterMode does not count linalg.solve)",
                     "wall-clock at these sizes is dominated by kernel launch / Python overhead"]}
    Path("results/summaries").mkdir(parents=True, exist_ok=True)
    json.dump(out, open("results/summaries/m4_flops_validation.json", "w"), indent=1, default=str)
    print(json.dumps({"validation_s": round(t_val, 1), "n_rows": len(rows), **errs}, indent=1))
    print("elementwise worst share:", json.dumps({k: round(v, 5) for k, v in shares.items()}))
    for name, t in timing.items():
        print(name, json.dumps({k: (round(v["median_ms"], 3), round(v["peak_mb"], 1)) for k, v in t.items()}))


if __name__ == "__main__":
    main()
