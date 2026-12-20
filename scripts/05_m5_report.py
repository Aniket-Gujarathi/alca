"""Milestone 5 report for one setting, from the tuning summary results/summaries/m5_<setting>_main.json.

Per q (§7 #44): each arm's best lr, censored seeds, median and per-seed FLOPs-to-reach, steps, test MSE,
normalised retention; X* (best of B, D, D-once, F1, F2); the pre-registered criteria (§7 #43) for the
primary E arms (adaptive E-lin, E-hybrid; §7 #45) and the verdict; spatial-sparsity plateau flag.
Also: gate statistics, E-hybrid decisions and flips, fit error vs staleness (E-lin), and the secondary
view: validation MSE against cumulative learning FLOPs (seed median, min–max band), per q-tuned lr.
With the oracle in the summary: C's subset, recovery, retention, FLOPs relative to B, D, E-lin and the
failure classification. Cost breakdown at reach for D, E-lin, E-hybrid. Confirmation seeds (3–4) from
m5_<setting>_confirm.json, reported separately. d1 is the E-gate ablation: tables only, no verdict.
Writes results/summaries/m5_<setting>_report.json and results/plots/m5_<setting>_mse_vs_flops.png.
"""
import argparse
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from alca.utils import REPO_ROOT, read_jsonl  # noqa: E402

QS = ("0.5", "0.8", "0.9")
XSTAR_POOL = ("B", "D", "D-once", "F1", "F2")
PRIMARY = ("E-lin", "E-hybrid")
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]   # dataviz categorical order
GREY = "#9c9c9c"
INK, INK2 = "#191919", "#666666"


def med(xs):
    return statistics.median(xs) if xs else None


def arm_at_q(entry: dict, q: str) -> dict:
    lr = entry["best"][q]
    key = lr if lr in entry["payloads"] else str(lr)
    runs = sorted(entry["payloads"][key], key=lambda r: r["seed"])
    flops = [r["q"][q]["flops"] if r["q"][q]["recovered"] else math.inf for r in runs]
    rec = [r for r in runs if r["q"][q]["recovered"]]
    ret = lambda k: med([r["q"][q]["retention"][k] for r in rec]) if rec else None  # noqa: E731
    return {"lr": float(lr), "at_edge": entry["best_at_edge"][q], "grid": entry["grid"],
            "censored": len(runs) - len(rec), "seeds": [r["seed"] for r in runs],
            "flops": flops, "median_flops": statistics.median(flops),
            "median_steps": med([r["q"][q]["steps"] for r in rec]),
            "test_mse": med([r["q"][q]["test_mse"] for r in rec]),
            "R_A_norm": ret("R_A_norm"), "R_C_norm": ret("R_C_norm"),
            "diverged": sum(r["diverged_at"] is not None for r in runs),
            "run_dirs": [r["run_dir"] for r in runs]}


def ridge_used_seeds(run_dirs, L) -> int:
    """E-hybrid: seeds in which some probe assigned ridge to a non-head layer."""
    n = 0
    for d in run_dirs:
        s = json.loads((REPO_ROOT / d / "summary.json").read_text())
        n += any(dec["assign"] == "ridge" for p in s["probes"]
                 for l, dec in (p.get("hybrid_decisions") or {}).items() if int(l) != L)
    return n


def verdict(tab: dict, q: str, L: int) -> dict:
    pool = {a: tab[a] for a in XSTAR_POOL if a in tab}
    xs_name = min(pool, key=lambda a: (pool[a]["censored"], pool[a]["median_flops"]))
    xs = pool[xs_name]
    out = {"X*": xs_name, "X*_median_flops": xs["median_flops"], "arms": {}}
    for a in PRIMARY:
        if a not in tab:
            continue
        e = tab[a]
        c1 = e["censored"] == 0
        c2 = (e["median_flops"] <= 0.5 * xs["median_flops"]
              and all(f < g for f, g in zip(e["flops"], xs["flops"])))
        c3 = None
        if c1 and xs["R_A_norm"] is not None:
            c3 = all(e[k] <= max(1.25 * xs[k], xs[k] + 0.02) for k in ("R_A_norm", "R_C_norm"))
        if a == "E-lin":
            dfa = tab.get("E-dfa")
            c4 = dfa is not None and (dfa["censored"] >= 2 or e["median_flops"] <= dfa["median_flops"] / 1.5)
        else:
            c4 = ridge_used_seeds(e["run_dirs"], L) >= 2
        out["arms"][a] = {"c1_recovers_all": c1, "c2_half_cost_every_seed": c2, "c3_retention": c3,
                          "c4": c4, "support": bool(c1 and c2 and c3 and c4)}
    prim = [tab[a] for a in PRIMARY if a in tab]
    beats = any(e["median_flops"] < xs["median_flops"] for e in prim)
    xs_rec = {s for s, f in zip(xs["seeds"], xs["flops"]) if math.isfinite(f)}
    fail_both = all(sum(1 for s, f in zip(e["seeds"], e["flops"]) if s in xs_rec and not math.isfinite(f)) >= 2
                    for e in prim)
    against = (not beats) or fail_both
    support = any(v["support"] for v in out["arms"].values())
    out["verdict"] = "support" if support else ("against" if against else "inconclusive")
    if xs["censored"] > 0:      # any verdict at q needs X* to recover on all seeds (review of the M5 tuning)
        out["verdict"] = "uninformative (budget-limited)"
    sel = [a for a in ("D", "D-once", "F1", "F2") if a in tab]
    out["spatial_sparsity_plateau"] = all(tab[a]["censored"] == len(tab[a]["seeds"]) for a in sel)
    out["plateau_status"] = "provisional until the oracle (C) is in"
    return out


def beats(x: dict, y: dict) -> bool:
    return x["censored"] == 0 and x["median_flops"] < y["median_flops"]


def classify(o: dict, tab: dict) -> dict:
    """Oracle-based failure classification at one q (rules fixed before the oracle results; §7 #46).
    beats = recovers on all seeds and lower median FLOPs-to-reach (censored = inf); ≈ = within 1.5×."""
    B, D, E, H = tab["B"], tab["D"], tab["E-lin"], tab.get("E-hybrid")
    ratio = lambda x, y: x["median_flops"] / y["median_flops"] if math.isfinite(x["median_flops"]) else math.inf  # noqa: E731
    parts = {"C_beats_B": beats(o, B), "D_beats_B": beats(D, B), "Elin_beats_B": beats(E, B),
             "Ehyb_beats_B": bool(H and beats(H, B)),
             "D_over_C": ratio(D, o), "Elin_over_C": ratio(E, o), "B_over_C": ratio(B, o),
             "Elin_worse_than_D": (E["censored"], E["median_flops"]) > (D["censored"], D["median_flops"])}
    parts["C_approx_D"] = D["censored"] == 0 and o["censored"] == 0 and 1 / 1.5 <= parts["D_over_C"] <= 1.5
    if B["censored"] > 0:
        cls = "uninformative (budget-limited)"
    elif not parts["C_beats_B"]:
        cls = "capacity limit"
    elif not (parts["D_beats_B"] or parts["Elin_beats_B"] or parts["Ehyb_beats_B"]):
        cls = "selection failure"
    elif parts["C_approx_D"] and parts["Elin_worse_than_D"]:
        cls = "credit failure"
    else:
        cls = "other (see components)"
    return {"class": cls, **parts}


def oracle_section(tuned: dict, tabs: dict) -> dict:
    srch, rr = tuned["oracle_search"], tuned["oracle_rerun"]
    out = {"search_space": (f"{srch['n_subsets']} "
                            + ("contiguous blocks incl. single layers (restricted oracle)" if srch["restricted"]
                               else "non-empty layer subsets (full oracle)")
                            + f", searched on seed {srch['seed']}"),
           "search_runs": srch["n_runs"], "search_flops_total": srch["search_flops_total"],
           "search_wall_s": srch["wall_s"], "rerun_subsets": list(rr["subsets"]), "rerun_wall_s": rr["wall_s"],
           "per_q": {}}
    print(f"\n=== oracle C: {out['search_space']}; {srch['n_runs']} search runs, "
          f"search cost {srch['search_flops_total']:.3g} FLOPs (not an operating cost); "
          f"reran {out['rerun_subsets']} on all seeds")
    for q in QS:
        name = rr["per_q"][q]["oracle"]
        o = arm_at_q(rr["subsets"][name], q)
        c = classify(o, tabs[q])
        out["per_q"][q] = {"oracle": name, "table": o, "mean_flops_top3": rr["per_q"][q]["mean_flops_to_reach"],
                           "classification": c}
        fm = lambda v: "-" if v is None or not math.isfinite(v) else f"{v:.3g}"  # noqa: E731
        print(f"q={q}: C = {name} lr {o['lr']:.3g}, censored {o['censored']}, median {fm(o['median_flops'])}, "
              f"per seed {[fm(f) for f in o['flops']]}, R_A {fm(o['R_A_norm'])} R_C {fm(o['R_C_norm'])}; "
              f"B/C {fm(c['B_over_C'])} D/C {fm(c['D_over_C'])} E-lin/C {fm(c['Elin_over_C'])} -> {c['class']}")
    return out


UPDATE_COMPONENTS = ("forward_extra", "backward_full", "backward_partial", "pred_inference", "local_update",
                     "optimizer")
PROBE_COMPONENTS = ("probe", "selection", "fit")


def cost_breakdown(t: dict, q: str) -> dict:
    """FLOPs-to-reach split: first probe+selection+fit, refresh probes+fits, per-step updates; probes by then."""
    rows = []
    for d in t["run_dirs"]:
        s = json.loads((REPO_ROOT / d / "summary.json").read_text())
        t0 = json.loads((REPO_ROOT / d / "config.json").read_text())["config"]["T_pre"]
        r = s["q"][q]
        if not r["recovered"]:
            continue
        b = r["breakdown"]
        probe_all = sum(b.get(k, 0) for k in PROBE_COMPONENTS)
        row = {"seed": s["seed"], "total": r["flops"], "first_probe_fit": probe_all - r["refresh"],
               "refresh_probe_fit": r["refresh"], "updates": sum(b.get(k, 0) for k in UPDATE_COMPONENTS),
               "n_probes": sum(1 for p in s["probes"] if p["t"] - t0 < r["steps"])}
        assert set(b) <= set(UPDATE_COMPONENTS) | set(PROBE_COMPONENTS), b
        assert abs(row["first_probe_fit"] + row["refresh_probe_fit"] + row["updates"] - r["flops"]) <= 1e-6 * r["flops"]
        rows.append(row)
    keys = ("total", "first_probe_fit", "refresh_probe_fit", "updates", "n_probes")
    return {"n_recovered": len(rows), "seed_median": {k: med([r[k] for r in rows]) for k in keys}, "per_seed": rows}


def confirm_section(setting: str, verdicts: dict):
    p = REPO_ROOT / "results" / "summaries" / f"m5_{setting}_confirm.json"
    if not p.exists():
        return None
    conf = json.loads(p.read_text())
    ent = lambda e: {"best": e["lrs_by_q"], "best_at_edge": {q: False for q in QS}, "grid": [],  # noqa: E731
                     "payloads": e["runs"]}
    out = {}
    print("\n=== confirmation seeds (frozen per-q lrs), reported separately from seeds 0–2")
    for q in QS:
        xs = verdicts[q]["X*"]
        tab = {a: arm_at_q(ent(e), q) for a, e in conf.items()}
        x = tab[xs]
        crit = {}
        for a in PRIMARY:
            e = tab[a]
            crit[a] = {"c1_recovers_all": e["censored"] == 0,
                       "c2_half_cost_every_seed": (e["median_flops"] <= 0.5 * x["median_flops"]
                                                   and all(f < g for f, g in zip(e["flops"], x["flops"])))}
        out[q] = {"X*": xs, "X*_recovers_all": x["censored"] == 0, "table": tab, "criteria": crit}
        fm = lambda v: "-" if not math.isfinite(v) else f"{v:.2g}"  # noqa: E731
        print(f"q={q} (X* = {xs}): " + "; ".join(f"{a} lr {t['lr']:.3g} cens {t['censored']} "
                                                  f"[{' '.join(fm(f) for f in t['flops'])}]" for a, t in tab.items()))
        print(f"   criteria on seeds {tab[xs]['seeds']}: {crit}")
    return out


def curve(run_dir):
    ev = [r for r in read_jsonl(REPO_ROOT / run_dir / "metrics.jsonl") if r["type"] == "eval"]
    return np.array([r["ledger_total"] for r in ev]), np.array([r["val_mse"] for r in ev])


def band(run_dirs, grid):
    ys = []
    for d in run_dirs:
        f, v = curve(d)
        idx = np.searchsorted(f, grid, side="right") - 1
        y = np.where(idx >= 0, v[np.clip(idx, 0, None)], np.nan)
        y[grid > f[-1]] = np.nan                  # beyond the run's end (T_max or divergence)
        ys.append(np.where(np.isfinite(y), y, np.nan))
    ys = np.array(ys)
    ok = np.isfinite(ys).all(0)
    return np.where(ok, np.median(ys, 0), np.nan), np.where(ok, ys.min(0), np.nan), np.where(ok, ys.max(0), np.nan)


def plot(setting, tabs, levels, path, oracle=None):
    groups = [("Exact-gradient arms", ["A", "B", "D", "D-once", "F1", "F2"]),
              ("Local-credit arms (A in grey for reference)", ["E-lin", "E-hybrid", "E-dfa", "E-gate"])]
    fig, axes = plt.subplots(len(QS), 2, figsize=(11, 3.3 * len(QS)), sharex=True, sharey=True,
                             constrained_layout=True)
    allf = [f for q in QS for a in tabs[q] for d in tabs[q][a]["run_dirs"] for f in curve(d)[0] if f > 0]
    grid = np.logspace(math.log10(min(allf)), math.log10(max(allf)), 300)
    for i, q in enumerate(QS):
        for j, (title, arms) in enumerate(groups):
            ax = axes[i, j]
            series = [a for a in arms if a in tabs[q]]
            if j == 0 and oracle:
                o = oracle[q]
                m, lo, hi = band(o["table"]["run_dirs"], grid)
                ax.plot(grid, m, color=INK, lw=1.5, ls="--", label=f"C oracle {o['oracle'][1:]} (lr {o['table']['lr']:.3g})")
            if j == 1 and "A" in tabs[q]:
                m, lo, hi = band(tabs[q]["A"]["run_dirs"], grid)
                ax.plot(grid, m, color=GREY, lw=1.5, label="A (reference)")
            for k, a in enumerate(series):
                m, lo, hi = band(tabs[q][a]["run_dirs"], grid)
                c = SLOTS[k]
                ax.fill_between(grid, lo, hi, color=c, alpha=0.15, lw=0)
                ax.plot(grid, m, color=c, lw=2, label=f"{a} (lr {tabs[q][a]['lr']:.3g})")
            for qq in QS:
                ax.axhline(levels[qq], color=INK2, lw=0.8, ls=":")
                ax.text(grid[0], levels[qq], f" q={qq}", va="bottom", ha="left", fontsize=7, color=INK2)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.grid(True, which="major", color="#e6e6e6", lw=0.6)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if i == 0:
                ax.set_title(title, fontsize=10, color=INK)
            if j == 0:
                ax.set_ylabel(f"val MSE\n(lrs tuned for q={q})", color=INK)
            if i == len(QS) - 1:
                ax.set_xlabel("cumulative learning FLOPs", color=INK)
            ax.legend(fontsize=7, frameon=False, loc="upper right")
    fig.suptitle(f"M5 {setting}: validation MSE vs learning FLOPs (median over seeds 0–2, band = min–max)",
                 fontsize=11, color=INK)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def staleness_summary(run_dirs) -> dict:
    """E-lin: fresh-fit grad cosine (right after a probe) and the drop by steps since probe."""
    fresh, bins = [], {"0-100": [], "100-300": [], "300+": []}
    for d in run_dirs:
        for r in read_jsonl(REPO_ROOT / d / "metrics.jsonl"):
            if r["type"] == "fresh_fit":
                fresh += [v["grad_cos16"] for v in r["quality"].values()]
            elif r["type"] == "trace":
                k = r["steps_since_probe"]
                b = "0-100" if k < 100 else "100-300" if k < 300 else "300+"
                bins[b] += [v["grad_cos16"] for v in r["quality"].values()]
    return {"fresh_fit_grad_cos_median": med(fresh), "n_fresh": len(fresh),
            "trace_grad_cos_median_by_steps_since_probe": {b: med(v) for b, v in bins.items()},
            "n_trace": {b: len(v) for b, v in bins.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True)
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    L = 6 if a.setting in ("r3", "d1") else 8
    tuned = json.loads((REPO_ROOT / "results" / "summaries" / f"m5_{a.setting}_{a.tag}.json").read_text())
    arms = [k for k in tuned if not k.startswith("oracle")]
    tabs = {q: {arm: arm_at_q(tuned[arm], q) for arm in arms} for q in QS}
    any_run = tabs[QS[0]][arms[0]]["run_dirs"][0]
    s0 = json.loads((REPO_ROOT / any_run / "summary.json").read_text())
    levels = {q: med([json.loads((REPO_ROOT / d / "summary.json").read_text())["q"][q]["level"]
                      for d in tabs[QS[0]][arms[0]]["run_dirs"]]) for q in QS}
    rep = {"setting": a.setting, "levels_seed_median": levels, "per_q": {}, "verdicts": {}}
    for q in QS:
        rep["per_q"][q] = tabs[q]
        if a.setting == "d1":           # E-gate ablation (§7 #43): tables only
            rep["verdicts"][q] = None
        else:
            rep["verdicts"][q] = verdict(tabs[q], q, L)
        print(f"\n=== {a.setting}  q = {q}  (level, seed median: {levels[q]:.4g})")
        print(f"{'arm':12s} {'lr':>8s} {'edge':>4s} {'cens':>4s} {'div':>3s} {'median FLOPs':>12s} "
              f"{'per seed':>32s} {'steps':>6s} {'R_A':>6s} {'R_C':>6s}")
        for arm in arms:
            t = tabs[q][arm]
            fm = "-" if not math.isfinite(t["median_flops"]) else f"{t['median_flops']:.3g}"
            ps = " ".join("-" if not math.isfinite(f) else f"{f:.2g}" for f in t["flops"])
            fmt = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
            print(f"{arm:12s} {t['lr']:>8.3g} {'Y' if t['at_edge'] else '':>4s} {t['censored']:>4d} "
                  f"{t['diverged']:>3d} {fm:>12s} {ps:>32s} {str(t['median_steps']):>6s} "
                  f"{fmt(t['R_A_norm']):>6s} {fmt(t['R_C_norm']):>6s}")
        v = rep["verdicts"][q]
        if v is None:
            continue
        print(f"X* = {v['X*']}; verdict: {v['verdict']}; spatial-sparsity plateau: {v['spatial_sparsity_plateau']}")
        for arm, c in v["arms"].items():
            print(f"  {arm}: {c}")
    if "oracle_rerun" in tuned:
        rep["oracle"] = oracle_section(tuned, tabs)
        for q in QS:                    # the oracle settles the provisional plateau flag
            v, o = rep["verdicts"][q], rep["oracle"]["per_q"][q]["table"]
            v["plateau_status"] = ("no plateau flagged" if not v["spatial_sparsity_plateau"] else
                                   "confirmed: oracle C also censored on all seeds" if o["censored"] == len(o["seeds"])
                                   else "refuted: oracle C recovers on all seeds" if o["censored"] == 0
                                   else "partial: oracle C censored on some seeds")
            print(f"q={q}: verdict {v['verdict']}; plateau {v['plateau_status']}; "
                  f"oracle class {rep['oracle']['per_q'][q]['classification']['class']}")
    rep["cost_breakdown"] = {q: {arm: cost_breakdown(tabs[q][arm], q) for arm in ("D", "E-lin", "E-hybrid")
                                 if arm in tabs[q]} for q in ("0.5", "0.8")}
    print("\n=== cost to reach (seed median over recovered seeds)")
    for q, d in rep["cost_breakdown"].items():
        for arm, c in d.items():
            m = c["seed_median"]
            print(f"q={q} {arm:9s} n={c['n_recovered']} " + ("" if not c["n_recovered"] else
                  f"total {m['total']:.3g} = first probe+fit {m['first_probe_fit']:.3g} + refresh "
                  f"{m['refresh_probe_fit']:.3g} + updates {m['updates']:.3g}; probes {m['n_probes']}"))
    if a.setting != "d1":
        rep["confirmation"] = confirm_section(a.setting, rep["verdicts"])
    sup = [q for q in QS if rep["verdicts"][q] and rep["verdicts"][q]["verdict"] == "support"
           and (not rep.get("confirmation") or all(c["c1_recovers_all"] and c["c2_half_cost_every_seed"]
                                                   for c in rep["confirmation"][q]["criteria"].values()))]
    rep["supported_up_to"] = max(sup, key=float) if sup else None
    gate = {"detection_delay": s0["detection_delay"], "false_triggers": len(s0["false_triggers"])}
    rep["gate_example"] = gate
    if "E-hybrid" in tuned:
        h = tabs["0.9"]["E-hybrid"]
        flips, dec = [], []
        for d in h["run_dirs"]:
            s = json.loads((REPO_ROOT / d / "summary.json").read_text())
            flips.append(s["hybrid_flips"])
            dec.append([{l: x["assign"] for l, x in (p.get("hybrid_decisions") or {}).items()} for p in s["probes"]])
        rep["hybrid_q0.9_lr"] = {"flips_per_seed": flips, "decisions_per_seed": dec}
        print("\nE-hybrid flips per seed (q=0.9 lr):", flips)
    if "E-lin" in tuned:
        rep["elin_staleness"] = {q: staleness_summary(tabs[q]["E-lin"]["run_dirs"]) for q in QS}
        print("E-lin fit error vs staleness:", json.dumps(rep["elin_staleness"]["0.9"]))
    out = REPO_ROOT / "results" / "summaries" / f"m5_{a.setting}_report.json"
    out.write_text(json.dumps(rep, indent=1, default=str) + "\n")
    plot(a.setting, tabs, levels, REPO_ROOT / "results" / "plots" / f"m5_{a.setting}_mse_vs_flops.png",
         oracle=rep["oracle"]["per_q"] if "oracle" in rep else None)
    print(f"\nsupported up to q = {rep['supported_up_to']}; wrote {out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
