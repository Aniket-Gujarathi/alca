"""Milestone 3: credit diagnostic (PLAN.md M3; §7 #8, #10, #11, #29–#31).

For each pretrained checkpoint: fit DFA / ridge / gated-linear / MLP credit predictors per hidden
layer on a post-shift probe batch, then measure credit cosine, parameter-gradient quality,
one-step validation-MSE change (same-η, best-η), loss reduction per learning FLOP, staleness
(variants i, ii), and break-even counts. Probe-size sweep on w512/d16/s0. Gate 1 criteria (a)–(d).

Outputs: results/runs/m3_<name>/{config.json, metrics.jsonl}, results/summaries/m3_credit.json,
results/plots/m3_*.png. `--configs` limits the run (used for the timing check); `--tag` names
the summary file.
"""
import argparse
import copy
import json
import math
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alca.utils import configure_determinism  # noqa: E402

configure_determinism()

import torch  # noqa: E402
from torch.func import jacrev  # noqa: E402

from alca.config import TaskConfig  # noqa: E402
from alca.credit import (exact_credit, flat_grad, local_grad, nonzero_mask, safe_cos,  # noqa: E402
                         tail_forward)
from alca.flops import downstream_backward, weight_grad  # noqa: E402
from alca.models import l_mean, load_checkpoint  # noqa: E402
from alca.predictors import (GatedLinear, LinearCredit, MLPCredit, fit_adam, fit_ridge,  # noqa: E402
                             size_under_cap, standardize_stats)
from alca.tasks import make_task, sample_inputs, teacher_forward  # noqa: E402
from alca.utils import (REPO_ROOT, CudaTimer, JsonlLogger, derive_seed, make_generator,  # noqa: E402
                        make_run_dir, save_config)

CONFIGS = [f"r3_L6_w{w}_d{d}_s{s}" for w in (128, 512) for d in (1, 16) for s in (0, 1)]
SWEEP_CONFIG, SWEEP_NP = "r3_L6_w512_d16_s0", (256, 1024, 4096)
PREDS = ("dfa", "ridge", "gated", "mlp")
ALPHAS = [10.0 ** k for k in range(-6, 2)]             # ridge λ = α·tr(EᵀE)/d_out
FIT_LRS = (3e-4, 1e-3, 3e-3)
ETAS = [10.0 ** (k / 2) for k in range(-6, 5)]         # 1e-3 .. 1e2, half-decades
STALE_KS = (0, 25, 100, 400)
STALE_LR0 = (1e-3, 1e-2, 1e-1)
N_PROBE_MAX, N_HELDOUT, N_JAC = 4096, 2048, 8
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def q(t: torch.Tensor) -> dict:
    t = t.float()
    return {"median": t.median().item(), "q25": t.quantile(0.25).item(),
            "q75": t.quantile(0.75).item(), "mean": t.mean().item()}


NAME_RE = re.compile(r"r(?P<rung>\d)_L(?P<L>\d+)_w(?P<w>\d+)_d(?P<d>\d+)(?:_g(?P<g>[\d.]+))?_s(?P<s>\d+)")


def parse_name(name: str) -> dict:
    d = NAME_RE.fullmatch(name).groupdict()
    return {"rung": int(d["rung"]), "L": int(d["L"]), "width": int(d["w"]), "d_out": int(d["d"]),
            "gain": float(d["g"]) if d["g"] else 1.0, "seed": int(d["s"])}


def group_of(name: str) -> str:
    """Config name without the seed: the unit that Gate 1 averages over."""
    return name.rsplit("_s", 1)[0]


def groups_in(rows) -> list:
    gs = {group_of(r["config"]) for r in rows if "config" in r}
    return sorted(gs, key=lambda g: tuple(parse_name(g + "_s0")[k] for k in ("rung", "L", "width", "d_out", "gain")))


def gate_layers(group: str) -> range:
    return range(1, parse_name(group + "_s0")["L"] - 1)      # layers 1..L−2 (§7 #8)


def draw(cfg, teacher, name, n):
    x = sample_inputs(n, cfg, make_generator(cfg.seed, name))
    return x.to(DEV), teacher_forward(teacher, x).to(DEV)


# ---------------------------------------------------------------- jacrev check on checkpoint
def jacrev_check(model, x, y) -> dict:
    m64 = copy.deepcopy(model).double()
    x, y = x[:N_JAC].double(), y[:N_JAC].double()
    C = exact_credit(m64, x, y)
    worst_abs, worst_rel = 0.0, 0.0
    for l in range(1, m64.n_layers):
        J = torch.stack([jacrev(lambda v: tail_forward(m64, l, v))(C["h"][l][i]) for i in range(N_JAC)])
        ref = torch.einsum("nod,no->nd", J, C["e"])
        err = (C["delta"][l] - ref).abs().max().item()
        worst_abs = max(worst_abs, err)
        worst_rel = max(worst_rel, err / ref.abs().max().clamp_min(1e-30).item())
    return {"max_abs_err": worst_abs, "max_rel_err": worst_rel, "pass_1e-5": worst_abs <= 1e-5}


# ---------------------------------------------------------------- predictor fitting
def fit_predictors(C, l, dims, d_out, n_p, seed):
    """Fit all predictors for hidden layer l on the first n_p probe samples (80/20 split)."""
    n_tr = round(0.8 * n_p)
    h, e, d = C["h"][l][:n_p], C["e"][:n_p], C["delta"][l][:n_p]
    tr = (h[:n_tr], e[:n_tr], d[:n_tr], nonzero_mask(d[:n_tr]))
    ho = (h[n_tr:], e[n_tr:], d[n_tr:], nonzero_mask(d[n_tr:]))
    d_l = dims[l]
    cap = 0.25 * downstream_backward(dims, l)
    out = {}
    gen_dfa = make_generator(seed, f"m3/dfa/{l}")
    out["dfa"] = (LinearCredit((torch.randn(d_out, d_l, generator=gen_dfa) / math.sqrt(d_out)).to(DEV), "dfa"),
                  {"fit_flops": 0, "fit_flops_grid": 0, "status": "ok"})
    B, info = fit_ridge(tr[1], tr[2], ho[1], ho[2], ho[3], ALPHAS)
    out["ridge"] = (LinearCredit(B, "ridge"), {**info, "status": "ok"})
    hm, hs = standardize_stats(tr[0])
    zm, zs = standardize_stats(torch.cat([tr[0], tr[1]], dim=-1))
    for kind in ("gated", "mlp"):
        H = size_under_cap(kind, d_l, d_out, cap)
        if H == 0:
            out[kind] = (None, {"H": 0, "status": "infeasible", "fit_flops": None, "fit_flops_grid": None})
            continue
        best, runs = None, []
        for lr in FIT_LRS:
            gen = make_generator(seed, f"m3/{kind}/{l}/{n_p}/{lr}")
            mod = (GatedLinear(B.cpu(), hm.cpu(), hs.cpu(), H, gen) if kind == "gated"
                   else MLPCredit(zm.cpu(), zs.cpu(), d_l, d_out, H, gen,
                                  out_scale=tr[2].pow(2).mean().sqrt().item())).to(DEV)
            mod, inf = fit_adam(mod, tr, ho, lr)
            runs.append(inf)
            if best is None or inf["ho_loss"] < best[1]["ho_loss"]:
                best = (mod, inf)
        info = {"H": H, "status": "degenerate" if H <= 1 else "ok", **best[1],
                "fit_flops_grid": sum(r["fit_flops"] for r in runs), "lr_runs": runs}
        out[kind] = (best[0].eval(), info)
    return out


# ---------------------------------------------------------------- metrics
@torch.no_grad()
def val_mse_after(model, l, hprev_val, yval, W, b):
    a = hprev_val @ W.T + b
    y = tail_forward(model, l, torch.relu(a))
    return (y - yval).pow(2).mean().item()


def credit_and_grad_metrics(model, l, dims, preds, C_ho, val, mean_dir, one_step=True, ns=(16, 256)):
    """Rows of credit cosine, gradient cos/magnitude, one-step ΔMSE, per-FLOP for each predictor."""
    rows = []
    h, e, d = C_ho["h"][l], C_ho["e"], C_ho["delta"][l]
    a_l, hprev = C_ho["a"][l], C_ho["h"][l - 1]
    mask = nonzero_mask(d)
    n_excl = int((~mask).sum())
    with torch.no_grad():
        dhat = {k: p(h, e) for k, (p, _) in preds.items() if p is not None}
    for k, dh in dhat.items():
        rows.append({"kind": "credit", "pred": k, **q(safe_cos(dh[mask], d[mask])), "n_excluded": n_excl})
    rows.append({"kind": "credit", "pred": "mean_dir",
                 **q(safe_cos(mean_dir.expand_as(d[mask]), d[mask])), "n_excluded": n_excl})
    W, b = model.layers[l - 1].weight.detach(), model.layers[l - 1].bias.detach()
    with torch.no_grad():
        _, _, hv = model(val.x, capture=True)
    hprev_val, base = hv[l - 1], None
    with torch.no_grad():
        base = (model(val.x) - val.y_post).pow(2).mean().item()
    down, wg = downstream_backward(dims, l), weight_grad(dims, l)
    for n in ns:
        nb = d.shape[0] // n
        sh = lambda t: t[:nb * n].reshape(nb, n, -1)  # noqa: E731
        g = flat_grad(*local_grad(sh(d), sh(a_l), sh(hprev)))
        ghat = {k: flat_grad(*local_grad(sh(dh), sh(a_l), sh(hprev))) for k, dh in dhat.items()}
        for k, gh in ghat.items():
            rows.append({"kind": "grad", "pred": k, "n": n, "n_batches": nb,
                         "cos": q(safe_cos(gh, g)),
                         "mag_err": q(gh.norm(dim=-1) / g.norm(dim=-1).clamp_min(1e-30) - 1)})
        if not one_step:
            continue
        n_ls = 32 if n == 16 else nb
        dW = {"exact": g[:n_ls]} | {k: gh[:n_ls] for k, gh in ghat.items()}
        curve = {}
        for k, G in dW.items():
            gW, gb = G[:, :-dims[l]].reshape(n_ls, dims[l], dims[l - 1]), G[:, -dims[l]:]
            curve[k] = [sum(val_mse_after(model, l, hprev_val, val.y_post, W - eta * gW[i], b - eta * gb[i])
                            for i in range(n_ls)) / n_ls - base for eta in ETAS]
        ib = min(range(len(ETAS)), key=lambda i: curve["exact"][i])
        for k, c in curve.items():
            jb = min(range(len(ETAS)), key=lambda i: c[i])
            cost = down + wg if k == "exact" else preds[k][0].flops() + wg
            rows.append({"kind": "onestep", "pred": k, "n": n, "n_batches": n_ls, "base_val_mse": base,
                         "eta_same": ETAS[ib], "dmse_same": c[ib],
                         "eta_best": ETAS[jb], "dmse_best": c[jb],
                         "eta_best_at_edge": jb in (0, len(ETAS) - 1),
                         "update_flops": n * cost,
                         "red_per_flop_best": -c[jb] / (n * cost)})
    return rows


# ---------------------------------------------------------------- staleness
def staleness(model, l, dims, preds, xs, ys, xh, yh, val, variant):
    """Adapt with exact SGD (variant i: layer l only; ii: layers l..L), measure fixed predictors."""
    trainable = [l - 1] if variant == "i" else list(range(l - 1, model.n_layers))

    def run(lr):
        m = copy.deepcopy(model)
        params = [p for j in trainable for p in m.layers[j].parameters()]
        meas, diverged = {}, False
        for step in range(STALE_KS[-1] + 1):
            if step in STALE_KS:
                C = exact_credit(m, xh, yh)
                dd, mask = C["delta"][l], nonzero_mask(C["delta"][l])
                with torch.no_grad():
                    vm = (m(val.x) - val.y_post).pow(2).mean().item()
                    rec = {"val_mse": vm if math.isfinite(vm) else math.inf}
                    sh = lambda t: t[:8 * 256].reshape(8, 256, -1)  # noqa: E731
                    g = flat_grad(*local_grad(sh(dd), sh(C["a"][l]), sh(C["h"][l - 1])))
                    for k, (p, _) in preds.items():
                        if p is None:
                            continue
                        dh = p(C["h"][l], C["e"])
                        rec[f"cos_{k}"] = safe_cos(dh[mask], dd[mask]).median().item()
                        gh = flat_grad(*local_grad(sh(dh), sh(C["a"][l]), sh(C["h"][l - 1])))
                        rec[f"gcos_{k}"] = safe_cos(gh, g).median().item()
                meas[step] = rec
                if not math.isfinite(vm):
                    diverged = True
                    break
            if step == STALE_KS[-1]:
                break
            loss = l_mean(m(xs[step]), ys[step])
            grads = torch.autograd.grad(loss, params)
            with torch.no_grad():
                for p, gp in zip(params, grads):
                    p -= lr * gp
        final = meas[max(meas)]["val_mse"] if not diverged else math.inf
        return final, meas

    results = {lr: run(lr) for lr in STALE_LR0}
    while True:   # §7 #26 grid rule
        lrs = sorted(results)
        best = min(lrs, key=lambda r: results[r][0])
        if len(lrs) >= 5 or best not in (lrs[0], lrs[-1]):
            break
        new = lrs[0] / 10 if best == lrs[0] else lrs[-1] * 10
        results[new] = run(new)
    lrs = sorted(results)
    best = min(lrs, key=lambda r: results[r][0])
    return {"variant": variant, "lr": best, "lr_grid": lrs, "best_at_edge": best in (lrs[0], lrs[-1]),
            "curve": {str(k): v for k, v in results[best][1].items()}}


def horizon(curve: dict, pred: str):
    """Last measured k before median credit cosine first drops below 90% of k=0 (§7 #31)."""
    c0 = curve["0"].get(f"cos_{pred}")
    if c0 is None or c0 <= 0:
        return None
    last = 0
    for k in STALE_KS:
        v = curve.get(str(k), {}).get(f"cos_{pred}")
        if v is None or v < 0.9 * c0:
            return {"horizon": last, "censored": False}
        last = k
    return {"horizon": last, "censored": True}


# ---------------------------------------------------------------- per config
def run_config(name: str, log_sweep: bool):
    model, meta = load_checkpoint(REPO_ROOT / "checkpoints" / f"{name}.pt", DEV)
    tcfg = TaskConfig(**meta["task"])
    task = make_task(tcfg).to(DEV)
    post = task.post
    dims, d_out, L = model.dims, tcfg.d_out, model.n_layers
    xp, yp = draw(tcfg, post, "m3_probe", N_PROBE_MAX)
    xh, yh = draw(tcfg, post, "m3_heldout", N_HELDOUT)
    xs, ys = draw(tcfg, post, "m3_stale", STALE_KS[-1] * 16)
    xs, ys = xs.reshape(STALE_KS[-1], 16, -1), ys.reshape(STALE_KS[-1], 16, -1)
    run_dir = make_run_dir(f"m3_{name}")
    (run_dir / "metrics.jsonl").unlink(missing_ok=True)
    save_config(run_dir, {"checkpoint": name, "task": meta["task"], "alphas": ALPHAS, "fit_lrs": FIT_LRS,
                          "etas": ETAS, "stale_ks": STALE_KS, "stale_lr0": STALE_LR0,
                          "n_probe": 256, "n_heldout": N_HELDOUT, "sweep_np": SWEEP_NP})
    base = {"config": name, "width": dims[1], "d_out": d_out, "seed": tcfg.seed}
    rows = []
    with JsonlLogger(run_dir / "metrics.jsonl") as log:
        def emit(r):
            r = {**base, **r}
            rows.append(r)
            log.log(r)

        emit({"kind": "jacrev", **jacrev_check(model, xh, yh)})
        Cp = exact_credit(model, xp, yp)
        Ch = exact_credit(model, xh, yh)
        nps = SWEEP_NP if log_sweep else (256,)
        for n_p in nps:
            for l in range(1, L):
                t0 = time.perf_counter()
                preds = fit_predictors(Cp, l, dims, d_out, n_p, tcfg.seed)
                down = downstream_backward(dims, l)
                n_tr = round(0.8 * n_p)
                md = Cp["delta"][l][:n_tr].mean(0, keepdim=True)
                md = md / md.norm().clamp_min(1e-30)
                for k, (p, info) in preds.items():
                    pf = p.flops() if p is not None else None
                    emit({"kind": "fit", "n_p": n_p, "layer": l, "pred": k,
                          **{kk: vv for kk, vv in info.items() if kk != "lr_runs"},
                          "lr_runs": info.get("lr_runs"),
                          "pred_flops": pf, "downstream_bwd": down,
                          "cost_ratio": (pf / down) if pf is not None else None})
                    if p is not None and n_p == 256:
                        sav = 16 * (down - pf)
                        for which in ("fit_flops", "fit_flops_grid"):
                            ff = info[which]
                            emit({"kind": "breakeven", "layer": l, "pred": k, "basis": which,
                                  "fit_flops": ff, "saving_per_update": sav,
                                  "n_be": (ff / sav) if sav > 0 else math.inf})
                for r in credit_and_grad_metrics(model, l, dims, preds, Ch, task.val, md,
                                                 one_step=True, ns=(16, 256) if n_p == 256 else (16,)):
                    emit({"n_p": n_p, "layer": l, **r})
                if n_p == 256:
                    for variant in ("i", "ii"):
                        st = staleness(model, l, dims, preds, xs, ys, xh, yh, task.val, variant)
                        hz = {k: horizon(st["curve"], k) for k in PREDS if preds[k][0] is not None}
                        emit({"kind": "stale", "layer": l, **st, "horizon": hz})
                print(f"  {name} n_p={n_p} layer {l}: {time.perf_counter() - t0:.1f}s", flush=True)
    return rows


# ---------------------------------------------------------------- plots and tables
COL = {"dfa": "#257de0", "ridge": "#f47230", "gated": "#00b894", "mlp": "#f2a600"}   # slots 1–4
MRK = {"dfa": "o", "ridge": "s", "gated": "^", "mlp": "D"}
REF_GRAY, INK, INK2 = "#8a8a8a", "#1a1a1a", "#5c5c5c"


def _style(ax):
    ax.grid(True, color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#bdbdbd")
    ax.tick_params(colors=INK2, labelsize=8)


def _seed_stats(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return sum(vals) / len(vals), min(vals), max(vals)


def plot_vs_layer(rows, kind, n, path, ylabel):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    grps = groups_in(rows)
    ncol = 2 if len(grps) > 1 else 1
    nrow = math.ceil(len(grps) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(max(5 * ncol, 8), 3.5 * nrow + 0.5), sharey=True, squeeze=False)
    for idx, grp in enumerate(grps):
        ax = axes[idx // ncol][idx % ncol]
        _style(ax)
        Lm1 = parse_name(grp + "_s0")["L"] - 1
        ax.axvspan(Lm1 - 0.5, Lm1 + 0.5, color="#f2f2f2", zorder=0)
        ax.text(Lm1, -0.17, "L−1\n(trivial)", ha="center", fontsize=7, color=INK2)
        series = list(PREDS) + (["mean_dir"] if kind == "credit" else [])
        for p in series:
            xs, ms, lo, hi = [], [], [], []
            for l in range(1, Lm1 + 1):
                sel = [r for r in rows if r["kind"] == kind and r["pred"] == p and group_of(r["config"]) == grp
                       and r["layer"] == l and r["n_p"] == 256 and (n is None or r.get("n") == n)]
                st = _seed_stats([(r["median"] if kind == "credit" else r["cos"]["median"]) for r in sel])
                if st:
                    xs.append(l); ms.append(st[0]); lo.append(st[0] - st[1]); hi.append(st[2] - st[0])
            if not xs:
                continue
            if p == "mean_dir":
                ax.plot(xs, ms, color=REF_GRAY, linestyle="--", linewidth=1.5, label="mean direction (ref.)")
            else:
                ax.errorbar(xs, ms, yerr=[lo, hi], color=COL[p], marker=MRK[p], markersize=6,
                            linewidth=2, capsize=3, label=p)
        ax.set_title(grp, fontsize=10, color=INK)
        ax.set_ylim(-0.2, 1.02)
        ax.set_xticks(range(1, Lm1 + 1))
        ax.set_xlabel("hidden layer l", fontsize=9, color=INK2)
        ax.set_ylabel(ylabel, fontsize=9, color=INK2)
    for idx in range(len(grps), nrow * ncol):
        axes[idx // ncol][idx % ncol].axis("off")
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=5, frameon=False, fontsize=9)
    fig.text(0.5, 0.005, "Markers: mean over seeds 0, 1; bars: seed min–max. Layer L−1 is excluded from "
             "Gate 1 (§7 #8).", ha="center", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_staleness(rows, gate, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    grps = groups_in(rows)
    ncol = max(len(gate_layers(g)) for g in grps)
    fig, axes = plt.subplots(len(grps), ncol, figsize=(3.5 * ncol, 3 * len(grps) + 0.8), sharey=True, squeeze=False)
    xpos = {k: i for i, k in enumerate(STALE_KS)}
    for i, grp in enumerate(grps):
        for j in range(ncol):
            ax = axes[i][j]
            l = j + 1
            if l not in gate_layers(grp):
                ax.axis("off")
                continue
            _style(ax)
            for p in ("ridge", "gated", "mlp"):
                for variant, ls in (("i", "-"), ("ii", ":")):
                    st = [r for r in rows if r["kind"] == "stale" and r["variant"] == variant
                          and group_of(r["config"]) == grp and r["layer"] == l]
                    ys = []
                    for k in STALE_KS:
                        v = _seed_stats([s["curve"].get(str(k), {}).get(f"cos_{p}") for s in st])
                        ys.append(v[0] if v else float("nan"))
                    ax.plot([xpos[k] for k in STALE_KS], ys, color=COL[p], linestyle=ls, marker=MRK[p],
                            markersize=5, linewidth=2 if ls == "-" else 1.5,
                            label=f"{p} ({'(i) layer l only' if variant == 'i' else '(ii) layers l..L'})")
            txt = []
            for p in ("gated", "mlp"):
                g = [r for r in gate if r["group"] == grp and r["layer"] == l and r["pred"] == p]
                if g and g[0].get("n_be") is not None:
                    hz = g[0]["horizon"]
                    hzs = ("n/a" if hz is None else
                           ("not stale by 400 (censored)" if hz["censored"] else f"{hz['horizon']}"))
                    txt.append(f"{p}: N_be {g[0]['n_be']:.0f} (grid {g[0]['n_be_grid']:.0f}), horizon {hzs}")
            ax.text(0.02, 0.03, "\n".join(txt), transform=ax.transAxes, fontsize=6.5, color=INK, va="bottom")
            ax.set_ylim(-0.1, 1.02)
            ax.set_xticks(range(len(STALE_KS)))
            ax.set_xticklabels([str(k) for k in STALE_KS])
            ax.set_title(f"layer {l}", fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel(f"{grp}\nmedian credit cos", fontsize=8, color=INK2)
            ax.set_xlabel("exact-SGD steps since fit (k)", fontsize=8, color=INK2)
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, fontsize=8)
    fig.text(0.5, 0.005, "Seed-mean median credit cosine of fixed (not refit) predictors. N_be: n=16 updates to "
             "repay chosen-lr fit FLOPs (grid: full lr grid). Horizon: last k with cos ≥ 90% of k=0, variant (i); "
             "'censored' = still ≥ 90% at k=400, not a failure.", ha="center", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 1 - 0.6 / (3 * len(grps) + 0.8)))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_sweep(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
    for j, l in enumerate((1, 2, 3, 4)):
        ax = axes[j]
        _style(ax)
        for p in ("ridge", "gated", "mlp"):
            xs, ys = [], []
            for n_p in SWEEP_NP:
                sel = [r for r in rows if r["kind"] == "grad" and r["config"] == SWEEP_CONFIG and r["n_p"] == n_p
                       and r["layer"] == l and r["pred"] == p and r["n"] == 16]
                if sel:
                    xs.append(n_p); ys.append(sel[0]["cos"]["median"])
            ax.plot(xs, ys, color=COL[p], marker=MRK[p], markersize=6, linewidth=2, label=p)
        ax.set_xscale("log", base=2)
        ax.set_xticks(SWEEP_NP)
        ax.set_xticklabels([str(n) for n in SWEEP_NP])
        ax.set_title(f"layer {l}", fontsize=10, color=INK)
        ax.set_xlabel("probe size n_p", fontsize=8, color=INK2)
        if j == 0:
            ax.set_ylabel("median grad cos (n=16)", fontsize=8, color=INK2)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, fontsize=9)
    fig.text(0.5, 0.01, f"Probe-size sweep on {SWEEP_CONFIG} (§7 #29); 80/20 fit/held-out split at each n_p.",
             ha="center", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.9))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def print_tables(summary):
    rows, gate = summary["rows"], summary["gate1"]
    jac = [r for r in rows if r["kind"] == "jacrev"]
    print(f"jacrev float64: max abs err over configs {max(r['max_abs_err'] for r in jac):.2e}, "
          f"all pass 1e-5: {all(r['pass_1e-5'] for r in jac)}")
    fmt = lambda v: "  —  " if v is None else (f"{v}" if isinstance(v, (bool, str)) else f"{v:.3g}")  # noqa: E731
    print("\nGate 1 (seed-averaged, n_p=256, n=16):")
    print(f"{'group':<20} {'l':>2} {'pred':>6} | {'gcos':>6} {'ridge':>6} {'dfa':>6} {'(a)':>5} | "
          f"{'red':>8} {'exact':>8} {'(b)':>5} | {'rpf':>8} {'exact':>8} {'(c)':>5} | "
          f"{'N_be':>6} {'grid':>7} {'hzn':>5} {'(d)':>5} {'d_grid':>6}")
    for g in gate:
        if g.get("status") == "infeasible":
            print(f"{g['group']:<20} {g['layer']:>2} {g['pred']:>6} | infeasible")
            continue
        hz = g["horizon"]
        hzs = "n/a" if hz is None else (f"{hz['horizon']}c" if hz["censored"] else str(hz["horizon"]))
        print(f"{g['group']:<20} {g['layer']:>2} {g['pred']:>6} | {g['gcos16']:>6.3f} "
              f"{g['gcos16_ridge']:>6.3f} {g['gcos16_dfa']:>6.3f} {fmt(g['a']):>5} | {g['red_best']:>8.2e} "
              f"{g['red_best_exact']:>8.2e} {fmt(g['b']):>5} | {g['rpf']:>8.2e} {g['rpf_exact']:>8.2e} "
              f"{fmt(g['c']):>5} | {g['n_be']:>6.1f} {g['n_be_grid']:>7.1f} {hzs:>5} {fmt(g['d']):>5} {fmt(g['d_grid']):>6}")
    if not any(r.get("config") == SWEEP_CONFIG for r in rows):
        return
    print(f"\nProbe-size sweep ({SWEEP_CONFIG}): median credit cos / grad cos (n=16) / best-η ΔMSE (n=16)")
    for l in (1, 2, 3, 4):
        for p in ("ridge", "gated", "mlp"):
            cells = []
            for n_p in SWEEP_NP:
                c = [r for r in rows if r["kind"] == "credit" and r["config"] == SWEEP_CONFIG and r["n_p"] == n_p
                     and r["layer"] == l and r["pred"] == p]
                gq = [r for r in rows if r["kind"] == "grad" and r["config"] == SWEEP_CONFIG and r["n_p"] == n_p
                      and r["layer"] == l and r["pred"] == p and r["n"] == 16]
                o = [r for r in rows if r["kind"] == "onestep" and r["config"] == SWEEP_CONFIG and r["n_p"] == n_p
                     and r["layer"] == l and r["pred"] == p and r["n"] == 16]
                if c and gq and o:
                    cells.append(f"n_p={n_p}: {c[0]['median']:.3f}/{gq[0]['cos']['median']:.3f}/{o[0]['dmse_best']:.2e}")
            print(f"  l{l} {p:>6}  " + "   ".join(cells))


# ---------------------------------------------------------------- linearizability check (M3 review)
N_JAC_VAR = 512


def linearizability(name: str) -> list:
    """Per layer 1–4: Jacobian variability ‖J_l(x) − E[J_l]‖_F / ‖E[J_l]‖_F over the first 512
    held-out samples (jacrev on the tail, vmapped), and the mean-direction baseline's gradient
    cosine (n=16) on the same 2048 held-out samples as the main metrics."""
    from torch.func import vmap
    model, meta = load_checkpoint(REPO_ROOT / "checkpoints" / f"{name}.pt", DEV)
    tcfg = TaskConfig(**meta["task"])
    task = make_task(tcfg).to(DEV)
    xp, yp = draw(tcfg, task.post, "m3_probe", N_PROBE_MAX)
    xh, yh = draw(tcfg, task.post, "m3_heldout", N_HELDOUT)
    Cp, Ch = exact_credit(model, xp, yp), exact_credit(model, xh, yh)
    out = []
    for l in range(1, model.n_layers - 1):          # layers 1..L−2
        with torch.no_grad():
            J = vmap(jacrev(lambda v: tail_forward(model, l, v)))(Ch["h"][l][:N_JAC_VAR])  # (N, d_out, d_l)
        Jbar = J.mean(0)
        ratio = (J - Jbar).flatten(1).norm(dim=1) / Jbar.norm().clamp_min(1e-30)
        u = Cp["delta"][l][:round(0.8 * 256)].mean(0, keepdim=True)
        u = u / u.norm().clamp_min(1e-30)
        d, a, hp = Ch["delta"][l], Ch["a"][l], Ch["h"][l - 1]
        nb = d.shape[0] // 16
        sh = lambda t: t[:nb * 16].reshape(nb, 16, -1)  # noqa: E731
        g = flat_grad(*local_grad(sh(d), sh(a), sh(hp)))
        gu = flat_grad(*local_grad(sh(u.expand_as(d)), sh(a), sh(hp)))
        out.append({"config": name, "width": model.dims[1], "d_out": tcfg.d_out, "seed": tcfg.seed,
                    "layer": l, "jac_var": q(ratio), "n_samples": N_JAC_VAR,
                    "gcos16_mean_dir": q(safe_cos(gu, g))})
    return out


def linear_r2(rungs=(3, 4), d_outs=(1, 16), seeds=(0, 1), n_fit=8192, gain: float = 1.0) -> list:
    """R² of the best affine fit y ≈ xW + b of the teacher (pre and post shift), fit by least squares
    on n_fit fresh samples (stream `m3_linr2`), scored on the validation set (sum over output dims).
    New in the M3 review (M1 did not compute it). Rung 4 is context for the 'hard config' proposal."""
    rows = []
    for r in rungs:
        for d in d_outs:
            for s in seeds:
                cfg = TaskConfig(rung=r, d_out=d, seed=s, T_pre=1, T_max=1, teacher_gain=gain)
                task = make_task(cfg)
                x = sample_inputs(n_fit, cfg, make_generator(s, "m3_linr2"))
                X = torch.cat([x, torch.ones(n_fit, 1)], 1).double()
                Xv = torch.cat([task.val.x, torch.ones(task.val.x.shape[0], 1)], 1).double()
                row = {"rung": r, "d_out": d, "seed": s, "teacher_gain": gain}
                for tag, t, yv in (("pre", task.pre, task.val.y_pre), ("post", task.post, task.val.y_post)):
                    W = torch.linalg.lstsq(X, teacher_forward(t, x).double()).solution
                    yv = yv.double()
                    row[f"r2_{tag}"] = (1 - (Xv @ W - yv).pow(2).sum() / (yv - yv.mean(0)).pow(2).sum()).item()
                rows.append(row)
    return rows


def update_with_linearizability(path: Path) -> dict:
    summary = json.loads(path.read_text())
    rows = summary["rows"]
    lin = []
    names = sorted({r["config"] for r in rows if "config" in r})
    for name in names:
        lin += linearizability(name)
    for r in lin:  # attach existing ridge/mean-dir numbers for side-by-side reporting
        sel = lambda kind, p, **kw: [x for x in rows if x["kind"] == kind and x["config"] == r["config"]  # noqa: E731
                                     and x["layer"] == r["layer"] and x["pred"] == p and x["n_p"] == 256
                                     and all(x.get(k) == v for k, v in kw.items())]
        r["gcos16_ridge"] = sel("grad", "ridge", n=16)[0]["cos"]["median"]
        r["credit_cos_ridge"] = sel("credit", "ridge")[0]["median"]
        r["credit_cos_mean_dir"] = sel("credit", "mean_dir")[0]["median"]
    summary["linearizability"] = lin
    keys = sorted({(parse_name(nm)["rung"], parse_name(nm)["d_out"], parse_name(nm)["gain"]) for nm in names})
    summary["linear_r2"] = [r for (rg, d, g) in keys for r in linear_r2(rungs=(rg,), d_outs=(d,), gain=g)]
    summary["gate1"] = gate1(rows)          # recomputed: censored-horizon wording
    path.write_text(json.dumps(summary, indent=1, default=float) + "\n")
    return summary


def print_linearizability(summary):
    print("\nLinearizability (layers 1..L−2): Jacobian variability ‖J−E[J]‖_F/‖E[J]‖_F (median [IQR], 512 "
          "held-out), ridge vs mean-direction (credit cos | grad cos n=16)")
    print(f"{'config':<20} {'l':>2} {'jac_var med':>11} {'IQR':>15} | {'cred ridge':>10} {'cred mdir':>9} | "
          f"{'gcos ridge':>10} {'gcos mdir':>9}")
    for r in summary["linearizability"]:
        jv = r["jac_var"]
        iqr = f"[{jv['q25']:.3f}, {jv['q75']:.3f}]"
        print(f"{r['config']:<20} {r['layer']:>2} {jv['median']:>11.3f} {iqr:>15} | "
              f"{r['credit_cos_ridge']:>10.3f} {r['credit_cos_mean_dir']:>9.3f} | {r['gcos16_ridge']:>10.3f} "
              f"{r['gcos16_mean_dir']['median']:>9.3f}")
    print("\nLinear R² of the teacher (affine least squares, scored on val): rung, d_out, seed -> pre / post")
    for r in summary["linear_r2"]:
        print(f"  rung {r['rung']} d_out {r['d_out']:>2} seed {r['seed']}: {r['r2_pre']:.3f} / {r['r2_post']:.3f}")


# ---------------------------------------------------------------- M3b review additions
def onestep_table(rows, group):
    """Item 1: per gate layer, seed-avg one-step ΔMSE as a fraction of exact (same-η, best-η) and
    loss reduction per learning FLOP (best η), for ridge, gated, MLP and exact."""
    out = []
    for l in gate_layers(group):
        rec = {"group": group, "layer": l}
        def get(p):
            return [r for r in rows if r["kind"] == "onestep" and group_of(r["config"]) == group
                    and r["layer"] == l and r["pred"] == p and r["n"] == 16 and r["n_p"] == 256]
        ex = get("exact")
        ex_same = sum(-r["dmse_same"] for r in ex) / len(ex)
        ex_best = sum(-r["dmse_best"] for r in ex) / len(ex)
        rec["exact_red_best"] = ex_best
        rec["exact_rpf"] = sum(r["red_per_flop_best"] for r in ex) / len(ex)
        for p in ("ridge", "gated", "mlp"):
            rs = get(p)
            if not rs:
                continue
            rec[f"{p}_frac_same"] = (sum(-r["dmse_same"] for r in rs) / len(rs)) / ex_same
            rec[f"{p}_frac_best"] = (sum(-r["dmse_best"] for r in rs) / len(rs)) / ex_best
            rec[f"{p}_rpf"] = sum(r["red_per_flop_best"] for r in rs) / len(rs)
        out.append(rec)
    return out


def popgrad_check(name: str) -> list:
    """Item 3: cosine of each batch-16 update direction (exact, ridge, gated, MLP) with the full
    2,048-sample exact gradient (L_mean over all held-out samples). Predictors are refit exactly as
    in the diagnostic (deterministic)."""
    model, meta = load_checkpoint(REPO_ROOT / "checkpoints" / f"{name}.pt", DEV)
    tcfg = TaskConfig(**meta["task"])
    task = make_task(tcfg).to(DEV)
    dims, L = model.dims, model.n_layers
    xp, yp = draw(tcfg, task.post, "m3_probe", N_PROBE_MAX)
    xh, yh = draw(tcfg, task.post, "m3_heldout", N_HELDOUT)
    Cp, Ch = exact_credit(model, xp, yp), exact_credit(model, xh, yh)
    out = []
    for l in range(1, L - 1):
        preds = fit_predictors(Cp, l, dims, tcfg.d_out, 256, tcfg.seed)
        d, a, hp, h, e = Ch["delta"][l], Ch["a"][l], Ch["h"][l - 1], Ch["h"][l], Ch["e"]
        g_pop = flat_grad(*local_grad(d, a, hp))                      # full 2,048-sample gradient
        nb = d.shape[0] // 16
        sh = lambda t: t[:nb * 16].reshape(nb, 16, -1)  # noqa: E731
        rec = {"config": name, "layer": l}
        g_b = flat_grad(*local_grad(sh(d), sh(a), sh(hp)))
        rec["exact_batch16"] = q(safe_cos(g_b, g_pop.expand_as(g_b)))
        with torch.no_grad():
            for k in ("ridge", "gated", "mlp"):
                pm = preds[k][0]
                if pm is None:
                    continue
                dh = pm(h, e)
                gh = flat_grad(*local_grad(sh(dh), sh(a), sh(hp)))
                rec[k] = q(safe_cos(gh, g_pop.expand_as(gh)))
                rec[f"{k}_vs_batch"] = q(safe_cos(gh, g_b))
                rec[f"{k}_pop_from_all"] = safe_cos(flat_grad(*local_grad(dh, a, hp))[None], g_pop[None]).item()
        out.append(rec)
    return out


def fit_vs_stale(rows) -> list:
    """Item 4: per group × gate layer × predictor × variant: cos right after a fresh fit (k=0; fit
    error = 1 − cos0) and staleness = decline cos0 − cos_k for k = 25, 100, 400 (seed-avg)."""
    out = []
    for grp in groups_in(rows):
        for l in gate_layers(grp):
            for variant in ("i", "ii"):
                st = [r for r in rows if r["kind"] == "stale" and r["variant"] == variant
                      and group_of(r["config"]) == grp and r["layer"] == l]
                for p in ("ridge", "gated", "mlp"):
                    vals = {k: [s["curve"].get(str(k), {}).get(f"cos_{p}") for s in st] for k in STALE_KS}
                    if not st or any(v is None for v in vals[0]):
                        continue
                    c = {k: (sum(v) / len(v) if v and all(x is not None for x in v) else None) for k, v in vals.items()}
                    out.append({"group": grp, "layer": l, "pred": p, "variant": variant, "cos0": c[0],
                                "fit_error": 1 - c[0],
                                **{f"decline_{k}": (c[0] - c[k]) if c[k] is not None else None
                                   for k in STALE_KS[1:]}})
    return out


def additions(hard: str, hard_ext: str, control: str, m3: str):
    S = {k: json.loads(Path(v).read_text()) for k, v in
         {"hard": hard, "hard_ext": hard_ext, "control": control, "m3": m3}.items()}
    res = {"onestep_hard": onestep_table(S["hard"]["rows"], groups_in(S["hard"]["rows"])[0]),
           "onestep_hard_ext_grid": onestep_table(S["hard_ext"]["rows"], groups_in(S["hard_ext"]["rows"])[0]),
           "onestep_control": onestep_table(S["control"]["rows"], groups_in(S["control"]["rows"])[0]),
           "popgrad_hard": [r for nm in sorted({r["config"] for r in S["hard"]["rows"] if "config" in r})
                            for r in popgrad_check(nm)],
           "fit_vs_stale": fit_vs_stale(S["m3"]["rows"]) + fit_vs_stale(S["hard"]["rows"])
           + fit_vs_stale(S["control"]["rows"])}
    out = REPO_ROOT / "results" / "summaries" / "m3b_additions.json"
    out.write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(f"wrote {out.relative_to(REPO_ROOT)}")
    return res



# ---------------------------------------------------------------- Gate 1 criteria (§7 #31)
def gate1(rows):
    def avg(vals):
        vals = [v for v in vals if v is not None]
        return sum(vals) / len(vals) if vals else None

    out = []
    for grp in groups_in(rows):
        G = [r for r in rows if group_of(r.get("config", "")) == grp]
        info = parse_name(grp + "_s0")
        for l in gate_layers(grp):
            def get(kind, **kw):
                return [r for r in G if r["kind"] == kind and r.get("layer") == l
                        and all(r.get(k) == v for k, v in kw.items())]
            if not get("grad", n_p=256):
                continue
            gcos = {p: avg([r["cos"]["median"] for r in get("grad", n=16, pred=p, n_p=256)]) for p in PREDS}
            one = {p: get("onestep", n=16, pred=p, n_p=256) for p in PREDS + ("exact",)}
            red = {p: avg([-r["dmse_best"] for r in v]) for p, v in one.items()}
            rpf = {p: avg([r["red_per_flop_best"] for r in v]) for p, v in one.items()}
            st = get("stale", variant="i")
            for p in ("gated", "mlp"):
                base = {"group": grp, "width": info["width"], "d_out": info["d_out"], "layer": l, "pred": p}
                if gcos[p] is None:
                    out.append({**base, "status": "infeasible"})
                    continue
                curve = {}
                for k in STALE_KS:   # seed-averaged staleness curve -> horizon
                    vals = [s["curve"].get(str(k), {}).get(f"cos_{p}") for s in st]
                    if vals and all(v is not None for v in vals):
                        curve[str(k)] = {f"cos_{p}": sum(vals) / len(vals)}
                hz = horizon(curve, p) if "0" in curve else None
                nbe = {b: avg([r["n_be"] for r in get("breakeven", pred=p, basis=b)])
                       for b in ("fit_flops", "fit_flops_grid")}

                def crit_d(nb):
                    # horizon censored at 400 (cosine never fell below 90%) is NOT a failure:
                    # if N_be > 400 the outcome is unknown ("censored"), not False.
                    if hz is None or nb is None:
                        return None
                    if hz["censored"]:
                        return True if nb <= STALE_KS[-1] else "censored"
                    return nb < hz["horizon"]
                out.append({**base,
                            "gcos16": gcos[p], "gcos16_ridge": gcos["ridge"], "gcos16_dfa": gcos["dfa"],
                            "a": gcos[p] >= max(gcos["ridge"], gcos["dfa"]) + 0.1,
                            "red_best": red[p], "red_best_exact": red["exact"],
                            "b": red[p] is not None and red["exact"] > 0 and red[p] >= 0.5 * red["exact"],
                            "rpf": rpf[p], "rpf_exact": rpf["exact"], "c": rpf[p] > rpf["exact"],
                            "n_be": nbe["fit_flops"], "n_be_grid": nbe["fit_flops_grid"],
                            "horizon": hz, "d": crit_d(nbe["fit_flops"]), "d_grid": crit_d(nbe["fit_flops_grid"])})
    return out


def compare(paths):
    """Side-by-side per group and layer: ridge vs gated vs MLP gradient cosine (n=16), gated−ridge margin,
    Jacobian variability, and Gate 1 (a)–(d) counts."""
    print(f"{'group':<22} {'l':>2} | {'ridge':>6} {'gated':>6} {'g−r':>6} {'mlp':>6} | {'jac_var':>7} | "
          f"gated a b c d       | mlp a b c d")
    for path in paths:
        summ = json.loads(Path(path).read_text())
        rows = summ["rows"]
        gate = gate1(rows)
        jv = summ.get("linearizability", [])
        for grp in groups_in(rows):
            margins, ridges = [], []
            for l in gate_layers(grp):
                gg = {r["pred"]: r for r in gate if r["group"] == grp and r["layer"] == l}
                if "gated" not in gg or "gcos16" not in gg["gated"]:
                    continue
                j = [r["jac_var"]["median"] for r in jv if group_of(r["config"]) == grp and r["layer"] == l]
                jvs = f"{sum(j) / len(j):7.3f}" if j else "    n/a"
                ga, m = gg["gated"], gg["mlp"]
                margins.append(ga["gcos16"] - ga["gcos16_ridge"]); ridges.append(ga["gcos16_ridge"])
                f = lambda g: " ".join(("Y" if g[c] is True else "c" if g[c] == "censored" else "n")  # noqa: E731
                                       for c in ("a", "b", "c", "d"))
                print(f"{grp:<22} {l:>2} | {ga['gcos16_ridge']:6.3f} {ga['gcos16']:6.3f} "
                      f"{ga['gcos16'] - ga['gcos16_ridge']:+6.3f} {m.get('gcos16', float('nan')):6.3f} | {jvs} | "
                      f"gated {f(ga)}  | mlp {f(m) if 'gcos16' in m else 'infeasible'}")
            if ridges:
                print(f"{'  mean over layers':<22}    | {sum(ridges) / len(ridges):6.3f} {'':>6} "
                      f"{sum(margins) / len(margins):+6.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--configs", nargs="+", default=CONFIGS)
    ap.add_argument("--tag", default="m3_credit")
    ap.add_argument("--plot_from", default=None, help="only make plots/tables from a summary JSON")
    ap.add_argument("--eta_min_exp", type=float, default=-3.0,
                    help="one-step η grid lower bound 10^x (default −3 = pre-registered; sensitivity only)")
    ap.add_argument("--compare", nargs="+", default=None, help="side-by-side Gate 1 summary of JSONs")
    ap.add_argument("--additions", nargs=4, default=None, metavar=("HARD", "HARD_EXT", "CONTROL", "M3"),
                    help="M3b review additions (items 1, 3, 4) -> results/summaries/m3b_additions.json")
    ap.add_argument("--select_gain", action="store_true", help="M3b: apply the §7 #35 gain rule, then exit")
    ap.add_argument("--linearizability", default=None,
                    help="add the linearizability check to this summary JSON (in place), then exit")
    args = ap.parse_args()
    if args.additions:
        additions(*args.additions)
        return
    if args.compare:
        compare(args.compare)
        return
    if args.select_gain:   # §7 #35 pre-registered rule
        rows = [r for g in (1.0, 2.0, 3.0, 4.0, 6.0) for r in linear_r2(rungs=(4,), d_outs=(16,), gain=g)]
        chosen = next((g for g in (2.0, 3.0, 4.0, 6.0)
                       if all(r["r2_pre"] <= 0.6 and r["r2_post"] <= 0.6 for r in rows if r["teacher_gain"] == g)),
                      None)
        for r in rows:
            print(f"  gain {r['teacher_gain']:g} seed {r['seed']}: R² pre {r['r2_pre']:.3f}  post {r['r2_post']:.3f}")
        print(f"chosen gain (smallest in {{2,3,4,6}} with R² ≤ 0.6 pre and post, both seeds): {chosen}")
        out = REPO_ROOT / "results" / "summaries" / "m3b_gain_selection.json"
        out.write_text(json.dumps({"rule": "§7 #35", "rows": rows, "chosen_gain": chosen}, indent=1) + "\n")
        return
    if args.linearizability:
        summary = update_with_linearizability(Path(args.linearizability))
        print_linearizability(summary)
        return
    if args.plot_from:
        summary = json.loads(Path(args.plot_from).read_text())
        rows, plots = summary["rows"], REPO_ROOT / "results" / "plots"
        summary["gate1"] = gate1(rows)
        pre = Path(args.plot_from).stem.replace("_credit", "")          # m3 or m3b
        plot_vs_layer(rows, "credit", None, plots / f"{pre}_credit_cos_vs_layer.png", "median credit cosine")
        plot_vs_layer(rows, "grad", 16, plots / f"{pre}_grad_cos_vs_layer_n16.png", "median grad cosine (n=16)")
        plot_vs_layer(rows, "grad", 256, plots / f"{pre}_grad_cos_vs_layer_n256.png", "median grad cosine (n=256)")
        plot_staleness(rows, summary["gate1"], plots / f"{pre}_staleness.png")
        if any(r.get("config") == SWEEP_CONFIG for r in rows):
            plot_sweep(rows, plots / f"{pre}_probe_sweep.png")
        print_tables(summary)
        if "linearizability" in summary:
            print_linearizability(summary)
        return
    global ETAS
    if args.eta_min_exp != -3.0:   # sensitivity check: extend the one-step η grid downward
        ETAS = [10.0 ** (k / 2) for k in range(int(2 * args.eta_min_exp), 5)]
        print(f"one-step η grid (sensitivity): {ETAS[0]:.0e} .. {ETAS[-1]:.0e}, {len(ETAS)} values")
    all_rows, timing = [], {}
    for name in args.configs:
        with CudaTimer(DEV) as t:
            all_rows += run_config(name, log_sweep=(name == SWEEP_CONFIG))
        timing[name] = t.elapsed
        print(f"{name}: {t.elapsed:.1f}s", flush=True)
    summary = {"timing_s": timing, "gate1": gate1(all_rows), "rows": all_rows}
    out = REPO_ROOT / "results" / "summaries" / f"{args.tag}.json"
    out.write_text(json.dumps(summary, indent=1, default=float) + "\n")
    print(f"wrote {out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
