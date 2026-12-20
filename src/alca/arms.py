"""Adaptation arms, per-step ledger charges and the run loop (PLAN.md §M5, §7 #43).

One shared forward per online batch (its FLOPs are excluded: `inference_forward`). Arms with exact
gradients build that forward with every parameter requiring grad and take
`autograd.grad(L_mean, params of S)`, which runs only the truncated backward down to min S
(input-grads of layers s+1..L + weight-grads of S; verified with FlopCounterMode in M4/M5 tests).
Local-credit arms run the forward under no_grad. Updates use the online batch only (no replay);
the buffer (most recent M samples) feeds probes and fits only.
Layer indices are 1-based (layer l = model.layers[l-1]); model returns a[0] = a_1, h[0] = x.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import torch

from alca import flops as F
from alca.controller import Gate, GateConfig, ProbeTrigger
from alca.credit import flat_grad, local_grad, nonzero_mask, safe_cos
from alca.models import l_mean
from alca.predictors import (GatedLinear, LinearCredit, fit_adam, fit_ridge, size_under_cap,
                             standardize_stats)
from alca.utils import make_generator

ALPHAS = [10.0 ** k for k in range(-6, 2)]   # ridge λ grid (as M3)
GATED_FIT_LRS = (3e-4, 1e-3, 3e-3)           # E-gate: every fit run is charged (conservative)
C_H = 0.7                                    # E-hybrid qualification threshold (§7 #41)
HYBRID_BATCHES = 32                          # held-out scoring: 32 batches of 16 from the 20% split


@dataclass(frozen=True)
class ArmSpec:
    name: str
    update: str                 # 'none' | 'exact_fixed' | 'probe'
    gated: bool = True
    layers: tuple = ()          # exact_fixed: () = all layers
    credit: str = "exact"       # probe arms: 'exact' (D) | 'ridge' | 'dfa' | 'hybrid' | 'gated'
    k_max: int = 2
    refresh: str = "adaptive"   # 'adaptive' | 'fixed' | 'once'
    interval: int = 0


def arm_specs(L: int) -> dict[str, ArmSpec]:
    P = lambda name, **kw: ArmSpec(name, "probe", **kw)  # noqa: E731
    specs = [ArmSpec("none", "none", gated=False), ArmSpec("A", "exact_fixed", gated=False),
             ArmSpec("B", "exact_fixed"), ArmSpec("F1", "exact_fixed", layers=(L,)),
             ArmSpec("F2", "exact_fixed", layers=(L - 1, L)),
             P("D"), P("D-once", refresh="once"), P("D-k3", k_max=3),
             P("E-lin", credit="ridge"), P("E-lin-once", credit="ridge", refresh="once"),
             P("E-lin-k3", credit="ridge", k_max=3),
             *[P(f"E-lin-I{i}", credit="ridge", refresh="fixed", interval=i) for i in (50, 150, 500, 1500)],
             P("E-dfa", credit="dfa"), P("E-hybrid", credit="hybrid"), P("E-gate", credit="gated")]
    return {s.name: s for s in specs}


def oracle_spec(S) -> ArmSpec:
    S = tuple(sorted(S))
    return ArmSpec("C[" + ",".join(map(str, S)) + "]", "exact_fixed", layers=S)


def oracle_subsets(L: int) -> list[tuple]:
    """All non-empty subsets for L ≤ 6; contiguous blocks (incl. single layers) otherwise (§7 #25)."""
    if L <= 6:
        return [tuple(l for l in range(1, L + 1) if m >> (l - 1) & 1) for m in range(1, 2 ** L)]
    return [tuple(range(i, j + 1)) for i in range(1, L + 1) for j in range(i, L + 1)]


# ---------------------------------------------------------------- selection
def select_layers(norms: dict, cost, L: int, rho: float, k_max: int) -> list[int]:
    """Greedy: highest ‖∇L_mean‖²_l / c_l(S) first, until the picked layers cover ρ of the total
    squared gradient norm or k_max layers are picked (§M5, §7 #9). cost(l, S) is arm-specific."""
    total, S, cum = sum(norms.values()), [], 0.0
    while len(S) < k_max and cum < rho * total:
        cand = [l for l in range(1, L + 1) if l not in S]
        best = max(cand, key=lambda l: (norms[l] / cost(l, S), -l))
        S.append(best)
        cum += norms[best]
    return sorted(S)


def d_cost(dims, l: int, S) -> int:
    """D: marginal cost of extending the partial backward to cover l, given S; s = min(S ∪ {L})."""
    s = min(list(S) + [F.n_layers(dims)])
    return F.weight_grad(dims, l) + (sum(F.input_grad(dims, j) for j in range(l + 1, s + 1)) if l < s else 0)


def e_cost(dims, l: int, kind: str, H: int = 0) -> int:
    """E: predictor inference + local update; the head's credit is e (predictor cost 0)."""
    L = F.n_layers(dims)
    pred = 0 if l == L else F.pred_forward(kind if kind == "gated" else "ridge", dims[l], dims[-1], H)
    return pred + F.local_update(dims, l)


def hybrid_split(S, cos: dict, L: int, c_h: float = C_H):
    """§7 #41: s_exact = lowest selected layer that does not qualify (cos < c_h; the head always
    qualifies). Layers ≥ s_exact get exact credit; qualifying layers below it get ridge."""
    fails = [l for l in S if l != L and cos[l] < c_h]
    if not fails:
        return [], sorted(S)
    s = min(fails)
    return sorted(l for l in S if l >= s), sorted(l for l in S if l < s)


# ---------------------------------------------------------------- runner
@dataclass
class StepInfo:
    gate_event: str | None = None
    updated: bool = False
    probed: bool = False
    waiting: bool = False


class Runner:
    """One arm on one stream. step(t, operating) does the shared forward, the gate, probes and the
    update, and charges the ledger. Diagnostics run through `on_probe` (excluded cost)."""

    def __init__(self, spec: ArmSpec, model, stream_x, stream_y, lr: float, tau: float, seed: int,
                 n_p: int = 256, rho_sel: float = 0.8, buffer_size: int = 1024,
                 gate_cfg: GateConfig | None = None, W: int = 100, max_interval: int = 500):
        self.spec, self.model, self.sx, self.sy = spec, model, stream_x, stream_y
        self.lr, self.tau, self.seed, self.n_p, self.rho_sel = lr, tau, seed, n_p, rho_sel
        self.buffer_size = buffer_size
        self.dims = model.dims
        self.L = F.n_layers(self.dims)
        self.n = stream_x.shape[1]
        self.ledger = F.CostLedger()
        self.gate = Gate(tau, gate_cfg)
        self.trigger = (ProbeTrigger(spec.refresh, tau, spec.interval, W, max_interval, n_p, self.n)
                        if spec.update == "probe" else None)
        if spec.update == "exact_fixed":
            self.exact = list(spec.layers) or list(range(1, self.L + 1))
        else:
            self.exact = []
        self.local: list[int] = []
        self.preds: dict[int, torch.nn.Module] = {}
        self.probe_log: list[dict] = []
        self.unverified_solve = 0          # ridge-solve FLOPs (analytic only; FlopCounterMode skips them)
        self.used = torch.zeros(stream_x.shape[0] * self.n, dtype=torch.bool)
        self.on_probe = None               # callback(runner, t) for fresh-fit diagnostics
        self.false_trigger_cost = []
        self.hybrid_last: dict[int, str] = {}    # E-hybrid: last assignment per layer (when selected)
        self.hybrid_flips: dict[int, int] = {}   # E-hybrid: assignment changes between probes
        for p in model.parameters():
            p.requires_grad_(True)

    # ---- helpers
    def _layer_params(self, S):
        return [p for l in S for p in (self.model.layers[l - 1].weight, self.model.layers[l - 1].bias)]

    def _mark_used(self, t0: int, t1: int):
        self.used[t0 * self.n:(t1 + 1) * self.n] = True

    def episode_start_cost(self) -> float:
        """Would-be cost of a gate-on (logged for pre-shift false triggers): one probe for probe
        arms, one update step for the others."""
        d = self.dims
        if self.spec.update == "probe":
            return F.probe(d, self.n_p)
        return self.n * F.partial_backward(d, self.exact) if self.exact else 0

    # ---- step
    def step(self, t: int, operating: bool) -> StepInfo:
        info = StepInfo()
        spec, n = self.spec, self.n
        x, y = self.sx[t], self.sy[t]
        self.ledger.count(observations=n)
        needs_graph = operating and spec.update != "none" and (
            spec.update == "exact_fixed" or spec.credit in ("exact", "hybrid"))
        with torch.set_grad_enabled(needs_graph):
            y_hat, a, h = self.model(x, capture=True)
        self.ledger.exclude("inference_forward", n * F.forward(self.dims))
        e = (y_hat - y).detach()
        batch_mse = e.pow(2).mean().item()
        info.gate_event = self.gate.observe(t, batch_mse, operating)
        if info.gate_event == "false_trigger":
            self.false_trigger_cost.append((t, self.episode_start_cost()))
        if not operating or spec.update == "none":
            return info
        if spec.gated and not self.gate.on:
            return info
        if spec.update == "probe":
            if info.gate_event == "on":
                self.trigger.start_episode(t)
            dec = self.trigger.decide(t, self.gate.ema)
            if dec == "wait":
                info.waiting = True
                return info
            if dec == "probe":
                self._probe(t)
                info.probed = True
                if self.on_probe is not None:
                    self.on_probe(self, t)
        self._update(t, y_hat, y, e, a, h)
        info.updated = True
        return info

    def _update(self, t, y_hat, y, e, a, h):
        d, n, L = self.dims, self.n, self.L
        grads = {}
        if self.exact:
            ps = self._layer_params(self.exact)
            gs = torch.autograd.grad(l_mean(y_hat, y), ps)
            for i, l in enumerate(self.exact):
                grads[l] = (gs[2 * i], gs[2 * i + 1])
            comp = "backward_full" if len(self.exact) == L else "backward_partial"
            self.ledger.charge(comp, n * F.partial_backward(d, self.exact),
                               n * F.ew_backward(d, self.exact))
        with torch.no_grad():
            for l in self.local:
                if l == L:
                    delta = e
                else:
                    pred = self.preds[l]
                    delta = pred(h[l].detach(), e)
                    self.ledger.charge("pred_inference", n * pred.flops(),
                                       n * F.ew_pred("gated" if isinstance(pred, GatedLinear) else "ridge",
                                                     d[l], d[-1], getattr(pred, "H", 0)))
                grads[l] = local_grad(delta, a[l - 1].detach(), h[l - 1].detach(), head=(l == L))
                self.ledger.charge("local_update", n * F.local_update(d, l), n * F.ew_local_update(d, l))
            S = sorted(grads)
            for l in S:
                layer = self.model.layers[l - 1]
                layer.weight -= self.lr * grads[l][0]
                layer.bias -= self.lr * grads[l][1]
            self.ledger.charge("optimizer", 0, F.sgd_step(d, S))
        self.ledger.count(optimizer_steps=1)
        if not self.used[t * n]:
            self._mark_used(t, t)

    def _e_cost(self, l: int) -> int:
        """E selection cost; E-gate uses the gated size where it fits, ridge otherwise (H = 0)."""
        d = self.dims
        if self.spec.credit == "gated" and l < self.L:
            H = size_under_cap("gated", d[l], d[-1], 0.25 * F.downstream_backward(d, l))
            if H >= 1:
                return e_cost(d, l, "gated", H)
        return e_cost(d, l, self.spec.credit)

    # ---- probe, selection, fit
    def _probe(self, t: int):
        spec, d, L, n_p = self.spec, self.dims, self.L, self.n_p
        refresh = self.trigger.n_probes > 0
        steps = n_p // self.n
        t_first = t - steps + 1
        if self.trigger.pending_initial and t_first < self.gate.on_since:
            raise RuntimeError("probe would use samples from before gate-on")
        xs = self.sx[t_first:t + 1].reshape(n_p, -1)
        ys = self.sy[t_first:t + 1].reshape(n_p, -1)
        y_hat, a, h = self.model(xs, capture=True)
        e_all = y_hat - ys
        params = self._layer_params(range(1, L + 1))
        g = torch.autograd.grad(0.5 * e_all.pow(2).sum(), params + h[1:])
        self.ledger.charge("probe", F.probe(d, n_p),
                           n_p * (F.ew_forward(d) + F.ew_backward(d, range(1, L + 1))), refresh=refresh)
        e_all = e_all.detach()
        a = [x.detach() for x in a]
        h = [x.detach() for x in h]
        delta = {l: g[2 * L + l - 1] for l in range(1, L)}           # ∂L_sum/∂h_l, l = 1..L−1
        delta[L] = e_all
        norms = {l: (g[2 * (l - 1)].pow(2).sum() + g[2 * (l - 1) + 1].pow(2).sum()).item() / n_p ** 2
                 for l in range(1, L + 1)}
        self.ledger.charge("selection", 0, F.selection(d), refresh=refresh)
        self.ledger.count(buffer_reuses=n_p)
        self._mark_used(t_first, t)
        if spec.credit == "exact":
            S = select_layers(norms, lambda l, S: d_cost(d, l, S), L, self.rho_sel, spec.k_max)
        else:
            S = select_layers(norms, lambda l, S: self._e_cost(l), L, self.rho_sel, spec.k_max)
        rec = {"t": t, "refresh": refresh, "S": S, "norms": norms}
        if spec.credit == "exact":
            self.exact, self.local = S, []
        else:
            rec.update(self._fit(S, a, h, e_all, delta, t, refresh))
        self.trigger.probed(t)
        self.probe_log.append(rec)

    def _fit(self, S, a, h, e, delta, t, refresh) -> dict:
        spec, d, L, n_p = self.spec, self.dims, self.L, self.n_p
        n_tr = round(0.8 * n_p)
        out = {"fit": {}}
        self.preds = {}
        cos = {}
        for l in S:
            if l == L:
                continue
            dl = delta[l]
            if spec.credit == "dfa":
                gen = make_generator(self.seed, f"m5/dfa/{l}")
                B = (torch.randn(d[-1], d[l], generator=gen) / math.sqrt(d[-1])).to(e.device)
                self.preds[l] = LinearCredit(B, "dfa")
                continue
            mtr, mho = nonzero_mask(dl[:n_tr]), nonzero_mask(dl[n_tr:])
            B, info = fit_ridge(e[:n_tr], dl[:n_tr], e[n_tr:], dl[n_tr:], mho, ALPHAS)
            rf = F.ridge_fit(n_tr, n_p - n_tr, d[-1], d[l], len(ALPHAS))
            self.ledger.charge("fit", rf["total"], rf["elementwise"], refresh=refresh)
            self.unverified_solve += rf["solve"]
            out["fit"][l] = {"alpha": info["alpha"], "ho_loss": info["ho_loss"]}
            self.preds[l] = LinearCredit(B, "ridge")
            if spec.credit == "hybrid":
                cos[l] = self._hybrid_score(l, B, a, h, e, dl, n_tr, t, refresh)
            elif spec.credit == "gated":
                H = size_under_cap("gated", d[l], d[-1], 0.25 * F.downstream_backward(d, l))
                if H < 1:
                    out["fit"][l]["gated"] = "infeasible (H=0): ridge used"
                    continue
                hm, hs = standardize_stats(h[l][:n_tr])
                tr = (h[l][:n_tr], e[:n_tr], dl[:n_tr], mtr)
                ho = (h[l][n_tr:], e[n_tr:], dl[n_tr:], mho)
                best, runs = None, []
                for glr in GATED_FIT_LRS:
                    gen = make_generator(self.seed, f"m5/gated/{t}/{l}/{glr}")
                    mod = GatedLinear(B.cpu(), hm.cpu(), hs.cpu(), H, gen).to(e.device)
                    with torch.enable_grad():
                        mod, inf = fit_adam(mod, tr, ho, glr)
                    self.ledger.charge("fit", inf["fit_flops"], inf["fit_elementwise"], refresh=refresh)
                    runs.append({k: inf[k] for k in ("lr", "ho_loss", "steps_run")})
                    if best is None or inf["ho_loss"] < best[1]:
                        best = (mod.eval(), inf["ho_loss"])
                for p in best[0].parameters():
                    p.requires_grad_(False)
                self.preds[l] = best[0]
                out["fit"][l]["gated"] = {"H": H, "runs": runs}
        if spec.credit == "hybrid":
            self.exact, self.local = hybrid_split(S, cos, L)
            dec = {}
            for l in S:
                assign = "exact" if l in self.exact else ("head" if l == L else "ridge")   # head: credit e
                dec[l] = {"cos": cos.get(l), "qualifies": l == L or cos[l] >= C_H, "assign": assign}
                if l in self.hybrid_last and self.hybrid_last[l] != assign:
                    self.hybrid_flips[l] = self.hybrid_flips.get(l, 0) + 1
                self.hybrid_last[l] = assign
            out["hybrid_cos"] = cos
            out["hybrid_decisions"] = dec
            out["s_exact"] = self.exact[0] if self.exact else None
        else:
            self.exact, self.local = [], list(S)
        return out

    def _hybrid_score(self, l, B, a, h, e, dl, n_tr, t, refresh) -> float:
        """Median gradient cosine (ridge vs exact) over 32 batches of 16 drawn from the held-out
        20% of the probe (§7 #41). All matmuls are charged to `fit`."""
        d, n = self.dims, self.n
        n_ho = e.shape[0] - n_tr
        with torch.no_grad():
            pred_ho = e[n_tr:] @ B
            gen = make_generator(self.seed, f"m5/hybrid/{t}/{l}")
            idx = torch.stack([torch.randperm(n_ho, generator=gen)[:n] for _ in range(HYBRID_BATCHES)]).to(e.device)
            A_, Hp = a[l - 1][n_tr:][idx], h[l - 1][n_tr:][idx]
            gp = flat_grad(*local_grad(pred_ho[idx], A_, Hp))
            ge = flat_grad(*local_grad(dl[n_tr:][idx], A_, Hp))
            c = safe_cos(gp, ge).median().item()
        mm = 2 * n_ho * d[-1] * d[l] + 2 * HYBRID_BATCHES * n * F.weight_grad(d, l)
        self.ledger.charge("fit", mm, 2 * HYBRID_BATCHES * n * F.ew_local_update(d, l), refresh=refresh)
        return c


# ---------------------------------------------------------------- diagnostics (excluded cost)
def credit_quality(runner: Runner, xv, yv, n_batch: int = 16) -> dict:
    """Credit and gradient cosine of each local predictor vs exact credit on a fixed diagnostic set
    (validation inputs, post-shift targets). Never read by the algorithm; cost excluded."""
    from alca.credit import exact_credit
    m, d = runner.model, runner.dims
    layers = [l for l in runner.local if l != runner.L]
    if not layers:
        return {}
    C = exact_credit(m, xv, yv)
    runner.ledger.exclude("diag_exact_delta", xv.shape[0] * (F.forward(d) + F.downstream_backward(d, 1)))
    out = {}
    with torch.no_grad():
        for l in layers:
            de = C["delta"][l]
            dp = runner.preds[l](C["h"][l], C["e"])
            mask = nonzero_mask(de)
            ccos = safe_cos(dp[mask], de[mask]).median().item()
            nb = xv.shape[0] // n_batch
            sl = lambda z: z[:nb * n_batch].reshape(nb, n_batch, -1)  # noqa: E731
            A_, Hp = sl(C["a"][l]), sl(C["h"][l - 1])
            gc = safe_cos(flat_grad(*local_grad(sl(dp), A_, Hp)), flat_grad(*local_grad(sl(de), A_, Hp)))
            out[l] = {"credit_cos": ccos, "grad_cos16": gc.median().item()}
    return out


# ---------------------------------------------------------------- run loop
@dataclass
class EvalData:
    val_x: torch.Tensor
    val_y: torch.Tensor          # post-shift targets
    test_x: torch.Tensor
    test_y: torch.Tensor
    ret: dict = field(default_factory=dict)   # k -> (x1, x2, teacher response y'(x1) − y'(x2))
    diag_x: torch.Tensor | None = None
    diag_y: torch.Tensor | None = None


@torch.no_grad()
def evaluate(model, ev: EvalData) -> dict:
    out = {"val_mse": (model(ev.val_x) - ev.val_y).pow(2).mean().item(),
           "test_mse": (model(ev.test_x) - ev.test_y).pow(2).mean().item()}
    for k, (x1, x2, r) in ev.ret.items():
        diff = (model(x1) - model(x2)) - r
        raw = diff.pow(2).sum(-1).mean().item()
        out[f"R_{'ABC'[k]}"] = raw
        out[f"R_{'ABC'[k]}_norm"] = raw / r.pow(2).sum(-1).mean().item()
    return out


def eval_flops(dims, ev: EvalData) -> int:
    n = ev.val_x.shape[0] + ev.test_x.shape[0] + sum(2 * v[0].shape[0] for v in ev.ret.values())
    return n * F.forward(dims)


def recovery(evals: list[dict], tau: float, sustain: int = 3) -> dict:
    """First post-shift eval step whose val MSE ≤ τ for `sustain` consecutive evals (§3.4)."""
    for i in range(len(evals) - sustain + 1):
        if all(evals[i + j]["val_mse"] <= tau for j in range(sustain)):
            return {"recovered": True, "index": i, "step": evals[i]["k"]}
    return {"recovered": False, "index": len(evals) - 1, "step": None}


QS = (0.5, 0.8, 0.9)


def gap_level(q: float, mse_ref: float, mse_t0: float) -> float:
    """§7 #44: val MSE target for closing a fraction q of the shift damage."""
    return mse_ref + (1 - q) * (mse_t0 - mse_ref)


def run_arm(spec: ArmSpec, model, stream_x, stream_y, t0: int, T_max: int, lr: float, tau: float,
            seed: int, ev: EvalData, logger=None, eval_every: int = 25, trace_every: int = 25,
            runner_kw: dict | None = None, mse_ref: float | None = None, qs=QS) -> dict:
    """Run one arm from the pretrained checkpoint through the stream. `tau` is the controller's
    threshold. With `mse_ref`, recovery is reported at every gap-closure level q (§7 #44, MSE_t0 =
    val MSE at the k = 0 evaluation); without it, at τ only. Stops early if val MSE is non-finite
    (diverged: censored at every level)."""
    r = Runner(spec, model, stream_x, stream_y, lr, tau, seed, **(runner_kw or {}))
    log = logger.log if logger is not None else (lambda rec: None)
    local_arm = spec.update == "probe" and spec.credit != "exact"
    if local_arm and ev.diag_x is not None:
        def on_probe(run, t):
            q = credit_quality(run, ev.diag_x, ev.diag_y)
            log({"type": "fresh_fit", "t": t, "k": t - t0, "probe": run.trigger.n_probes,
                 "refresh": run.probe_log[-1]["refresh"], "quality": q})
        r.on_probe = on_probe
    evals, n_updates, diverged = [], 0, None
    tw = time.perf_counter()
    for t in range(t0 + T_max + 1):
        if t >= t0 and (t - t0) % eval_every == 0:
            rec = {"type": "eval", "k": t - t0, **evaluate(model, ev), "ledger_total": r.ledger.total(),
                   "by_component": r.ledger.by_component(), "refresh_total": r.ledger.refresh,
                   "optimizer_steps": r.ledger.data["optimizer_steps"], "gate_on": r.gate.on}
            r.ledger.exclude("evaluation", eval_flops(r.dims, ev))
            evals.append(rec)
            log(rec)
            if not math.isfinite(rec["val_mse"]):
                diverged = t - t0
                log({"type": "diverged", "k": diverged})
                break
            if (local_arm and ev.diag_x is not None and (t - t0) % trace_every == 0
                    and r.local and r.trigger.n_probes > 0):
                log({"type": "trace", "k": t - t0, "steps_since_probe": t - r.trigger.last,
                     "probe": r.trigger.n_probes, "layers_local": r.local, "layers_exact": r.exact,
                     "quality": credit_quality(r, ev.diag_x, ev.diag_y)})
        if t == t0 + T_max:
            break
        info = r.step(t, operating=t >= t0)
        if info.gate_event:
            log({"type": "gate", "t": t, "k": t - t0, "event": info.gate_event})
        if info.probed:
            log({"type": "probe", "k": t - t0, **r.probe_log[-1]})
        n_updates += info.updated
    wall = time.perf_counter() - tw
    mse_t0 = evals[0]["val_mse"]
    levels = ({q: gap_level(q, mse_ref, mse_t0) for q in qs} if mse_ref is not None else {"tau": tau})
    per_q = {}
    for q, lvl in levels.items():
        rc = recovery(evals, lvl)
        at = evals[rc["index"]]
        ok = rc["recovered"] and diverged is None          # diverged runs are censored at every q (§7 #44)
        per_q[str(q)] = {"level": lvl, "recovered": bool(ok), "steps": rc["step"] if ok else None,
                         "flops": at["ledger_total"] if ok else None,
                         "breakdown": at["by_component"] if ok else None,
                         "refresh": at["refresh_total"] if ok else None,
                         "test_mse": at["test_mse"] if ok else None,
                         "retention": {k: v for k, v in at.items() if k.startswith("R_")} if ok else None}
    on_events = [tt for ev_, tt in r.gate.events if ev_ == "on"]
    used = int(r.used.sum())
    last = evals[-1]
    summ = {"arm": spec.name, "lr": lr, "seed": seed, "tau_controller": tau, "mse_ref": mse_ref,
            "mse_t0": mse_t0, "q": per_q, "diverged_at": diverged,
            "final": {k: (v if diverged is None else math.inf if k == "val_mse" else v)
                      for k, v in last.items() if k not in ("type", "by_component")},
            "total_at_end": r.ledger.total(), "ledger": r.ledger.summary(),
            "optimizer_steps": r.ledger.data["optimizer_steps"], "n_updates": n_updates,
            "n_probes": r.trigger.n_probes if r.trigger else 0,
            "probes": [{k: v for k, v in p.items() if k != "norms"} for p in r.probe_log],
            "hybrid_flips": r.hybrid_flips if spec.credit == "hybrid" else None,
            "unique_samples_used": used, "observations": r.ledger.data["observations"],
            "false_triggers": [tt for ev_, tt in r.gate.events if ev_ == "false_trigger"],
            "false_trigger_would_be_cost": sum(c for _, c in r.false_trigger_cost),
            "gate_events": r.gate.events,
            "detection_delay": (on_events[0] - t0) if on_events else None,
            "unverified_solve_flops": r.unverified_solve, "wall_s": wall}
    summ["ledger"]["data"]["unique_samples"] = used
    return summ


# ---------------------------------------------------------------- lr grid rule (§7 #26)
def grid_rule(evaluate, start, factor: float = 10 ** 0.5, max_n: int = 5) -> dict:
    """Evaluate `start` (3 log-spaced values); while the best is at an edge and the grid has fewer
    than max_n values, add one value beyond that edge (× or ÷ factor). evaluate(lr) returns
    (score, payload) with score a tuple, lower = better."""
    res = {}
    grid = sorted(start)
    for lr in grid:
        res[lr] = evaluate(lr)
    while True:
        best = min(grid, key=lambda v: res[v][0])
        if best not in (grid[0], grid[-1]) or len(grid) >= max_n:
            break
        new = grid[0] / factor if best == grid[0] else grid[-1] * factor
        new = float(f"{new:.4g}")
        grid = sorted(grid + [new])
        res[new] = evaluate(new)
    return {"grid": grid, "best": best, "best_at_edge": best in (grid[0], grid[-1]),
            "scores": {lr: list(res[lr][0]) for lr in grid}, "payloads": {lr: res[lr][1] for lr in grid}}


def grid_rule_multi(evaluate, start, keys, factor: float = 10 ** 0.5, max_n: int = 5) -> dict:
    """§7 #26 with per-q scoring (§7 #44): evaluate(lr) returns ({key: score tuple}, payload).
    While the best lr for any key is at an edge and the grid has < max_n values, add one value
    beyond each such edge. The best lr is chosen per key."""
    res, grid = {}, sorted(start)
    for lr in grid:
        res[lr] = evaluate(lr)
    while True:
        best = {k: min(grid, key=lambda v: res[v][0][k]) for k in keys}
        dirs = {"down" for b in best.values() if b == grid[0]} | {"up" for b in best.values() if b == grid[-1]}
        if not dirs or len(grid) >= max_n:
            break
        for dname in sorted(dirs):
            if len(grid) >= max_n:
                break
            new = float(f"{(grid[0] / factor if dname == 'down' else grid[-1] * factor):.4g}")
            grid = sorted(grid + [new])
            res[new] = evaluate(new)
    return {"grid": grid, "best": best,
            "best_at_edge": {k: b in (grid[0], grid[-1]) for k, b in best.items()},
            "scores": {lr: {k: list(res[lr][0][k]) for k in keys} for lr in grid},
            "payloads": {lr: res[lr][1] for lr in grid}}
