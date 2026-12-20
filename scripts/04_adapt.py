"""Milestone 5: adaptation arms on one setting (PLAN.md §M5, §7 #43).

Modes:
  run           --arms X,Y --lrs a,b --seeds ...      every (arm, lr, seed)
  tune          --arms X,Y --seeds 0,1,2              §7 #26 grid rule per arm, scored per q (§7 #44);
                                                      each lr on all seeds; score = (#censored, median
                                                      FLOPs-to-reach, mean final val MSE)
  confirm       --arms X,Y --seeds 3,4                frozen per-q lrs from the tune summary (§7 #45)
  oracle_search --seeds 0                             grid rule per subset on one seed (§7 #25)
  oracle_rerun  --seeds 0,1,2 [--top 3]               union of the top subsets per q, all seeds
  bench         --arms X,Y --lrs a                    each arm in a fresh process (time, memory)
Per run: results/runs/<run_name>/{config.json, metrics.jsonl, summary.json}.
Aggregates: results/summaries/m5_<setting>_<tag>.json.
"""
import argparse
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alca.utils import configure_determinism  # noqa: E402

configure_determinism()

import torch  # noqa: E402

from alca.arms import (QS, EvalData, arm_specs, gap_level, grid_rule_multi, oracle_spec,  # noqa: E402
                       oracle_subsets, run_arm)
from alca.config import TaskConfig  # noqa: E402
from alca.models import load_checkpoint  # noqa: E402
from alca.tasks import make_task, teacher_forward  # noqa: E402
from alca.utils import (REPO_ROOT, JsonlLogger, get_device, make_run_dir, peak_memory_mb,  # noqa: E402
                        reset_peak_memory, save_config)

SETTINGS = {"r3": "r3_L6_w512_d16", "hard": "r4_L8_w512_d16_g3", "d1": "r3_L6_w512_d1"}
START_LRS = (10 ** -2.5, 1e-2, 10 ** -1.5)
T_PRE, T_MAX, N_DIAG = 500, 5000, 256
DEV = get_device()
_CACHE = {}


def load(setting: str, seed: int):
    key = (setting, seed)
    if key not in _CACHE:
        name = f"{SETTINGS[setting]}_s{seed}"
        model, meta = load_checkpoint(REPO_ROOT / "checkpoints" / f"{name}.pt", DEV)
        cfg = TaskConfig(**{**meta["task"], "T_pre": T_PRE, "T_max": T_MAX, "batch_size": 16})
        task = make_task(cfg)
        ret = {k: (x1.to(DEV), x2.to(DEV),
                   (teacher_forward(task.post, x1) - teacher_forward(task.post, x2)).to(DEV))
               for k, (x1, x2) in task.retention.items()}
        ev = EvalData(task.val.x.to(DEV), task.val.y_post.to(DEV), task.test.x.to(DEV),
                      task.test.y_post.to(DEV), ret, task.val.x[:N_DIAG].to(DEV), task.val.y_post[:N_DIAG].to(DEV))
        ref = json.loads((REPO_ROOT / "results" / "summaries" / "m5_reference.json").read_text())[name]
        _CACHE[key] = (name, meta, {k: v.detach().clone() for k, v in model.state_dict().items()},
                       task.stream_x.to(DEV), task.stream_y.to(DEV), ev, ref["mse_post_ref"],
                       ref["mse_post_at_shift"])
    return _CACHE[key]


def safe(s: str) -> str:
    return s.replace("[", "").replace("]", "").replace(",", "-")


def run_one(a, spec, seed: int, lr: float) -> dict:
    name, meta, state, sx, sy, ev, mse_ref, mse_t0 = load(a.setting, seed)
    tau = gap_level(max(QS), mse_ref, mse_t0)          # controller τ = strictest level (§7 #44)
    model, _ = load_checkpoint(REPO_ROOT / "checkpoints" / f"{name}.pt", DEV)
    model.load_state_dict(state)
    run_dir = make_run_dir(f"m5_{a.setting}_{safe(spec.name)}_lr{lr:.4g}_s{seed}")
    (run_dir / "metrics.jsonl").unlink(missing_ok=True)
    save_config(run_dir, {"setting": a.setting, "checkpoint": name, "arm": vars(spec) if hasattr(spec, "__dict__") else str(spec),
                          "lr": lr, "seed": seed, "tau_controller": tau, "mse_ref": mse_ref,
                          "mse_t0_from_reference": mse_t0, "qs": QS,
                          "T_pre": T_PRE, "T_max": T_MAX, "task": meta["task"]})
    torch.cuda.empty_cache() if DEV.type == "cuda" else None
    base_mb = torch.cuda.memory_allocated() / 2 ** 20 if DEV.type == "cuda" else float("nan")
    reset_peak_memory()
    with JsonlLogger(run_dir / "metrics.jsonl") as log:
        s = run_arm(spec, model, sx, sy, T_PRE, T_MAX, lr, tau, seed, ev, logger=log, mse_ref=mse_ref)
    if abs(s["mse_t0"] - mse_t0) > 1e-6 * max(mse_t0, 1e-12):
        raise RuntimeError(f"MSE_t0 mismatch: run {s['mse_t0']} vs reference {mse_t0}")
    s.update({"setting": a.setting, "checkpoint": name, "peak_mb": peak_memory_mb(), "baseline_mb": base_mb,
              "run_dir": str(run_dir.relative_to(REPO_ROOT))})
    (run_dir / "summary.json").write_text(json.dumps(s, indent=1, default=str) + "\n")
    qs = " ".join(f"q{q}:{v['steps'] if v['recovered'] else '-'}" for q, v in s["q"].items())
    print(f"  {spec.name:12s} lr={lr:<8.4g} s{seed} steps[{qs}] val={s['final']['val_mse']:.4g} "
          f"probes={s['n_probes']} div={s['diverged_at']} wall={s['wall_s']:.1f}s", flush=True)
    return s


def score(runs: list[dict]) -> dict:
    """Per q: (#censored, median FLOPs-to-reach, mean final val MSE); diverged = +inf."""
    fv = statistics.fmean(r["final"]["val_mse"] if math.isfinite(r["final"]["val_mse"]) else math.inf
                          for r in runs)
    out = {}
    for q in map(str, QS):
        cens = sum(not r["q"][q]["recovered"] for r in runs)
        med = statistics.median([r["q"][q]["flops"] if r["q"][q]["recovered"] else math.inf for r in runs])
        out[q] = (cens, med, fv)
    return out


def slim(s: dict) -> dict:
    """Aggregate copy: per-run probe lists, ledger and gate events stay in the run's summary.json."""
    return {k: v for k, v in s.items() if k not in ("ledger", "gate_events", "probes")}


def save(a, key, obj):
    p = REPO_ROOT / "results" / "summaries" / f"m5_{a.setting}_{a.tag}.json"
    d = json.loads(p.read_text()) if p.exists() else {}
    d[key] = obj
    p.write_text(json.dumps(d, indent=1, default=str) + "\n")


def tune(a, spec, seeds) -> dict:
    if spec.update == "none":
        runs = [run_one(a, spec, s, 0.0) for s in seeds]
        return {"grid": [0.0], "best": {q: 0.0 for q in map(str, QS)},
                "best_at_edge": {q: False for q in map(str, QS)},
                "scores": {0.0: {q: list(v) for q, v in score(runs).items()}},
                "payloads": {0.0: [slim(r) for r in runs]}}

    def ev(lr):
        runs = [run_one(a, spec, s, lr) for s in seeds]
        return score(runs), [slim(r) for r in runs]
    return grid_rule_multi(ev, START_LRS, [str(q) for q in QS])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=list(SETTINGS))
    ap.add_argument("--mode", required=True,
                    choices=["run", "tune", "confirm", "oracle_search", "oracle_rerun", "bench"])
    ap.add_argument("--arms", default="")
    ap.add_argument("--lrs", default="")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--top", type=int, default=3)
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    L = 6 if a.setting in ("r3", "d1") else 8
    specs = arm_specs(L)
    arms = [x for x in a.arms.split(",") if x]
    lrs = [float(x) for x in a.lrs.split(",") if x]
    t_start = time.perf_counter()
    if a.mode == "bench":     # each arm in a fresh process: clean timing and peak memory
        for arm in arms:
            cmd = [sys.executable, __file__, "--setting", a.setting, "--mode", "run", "--arms", arm,
                   "--lrs", ",".join(map(str, lrs)), "--seeds", a.seeds, "--tag", a.tag]
            subprocess.run(cmd, check=True)
    elif a.mode == "run":
        for arm in arms:
            for lr in lrs:
                for s in seeds:
                    save(a, f"{arm}|lr{lr:g}|s{s}", slim(run_one(a, specs[arm], s, lr)))
    elif a.mode == "tune":
        for arm in arms:
            g = tune(a, specs[arm], seeds)
            save(a, arm, g)
            print(f"{arm}: grid {g['grid']} best {g['best']} edge {g['best_at_edge']} "
                  f"scores {{{', '.join(f'{q}: {g['scores'][b][q]}' for q, b in g['best'].items())}}}",
                  flush=True)
    elif a.mode == "confirm":          # frozen per-q lrs from the tuning summary (§7 #45)
        tuned = json.loads((REPO_ROOT / "results" / "summaries" / f"m5_{a.setting}_main.json").read_text())
        for arm in arms:
            lrs_arm = sorted({float(v) for v in tuned[arm]["best"].values()})
            runs = {lr: [slim(run_one(a, specs[arm], s, lr)) for s in seeds] for lr in lrs_arm}
            save(a, arm, {"lrs_by_q": tuned[arm]["best"], "seeds": seeds, "runs": runs})
    elif a.mode == "oracle_search":
        res, n_runs, flops_search = {}, 0, 0.0
        for S in oracle_subsets(L):
            spec = oracle_spec(S)
            g = grid_rule_multi(lambda lr: (lambda r: (score([r]), slim(r)))(run_one(a, spec, seeds[0], lr)),
                                START_LRS, [str(q) for q in QS])
            n_runs += len(g["grid"])
            flops_search += sum(p["total_at_end"] for p in g["payloads"].values())
            res[spec.name] = {"subset": S, "grid": g["grid"], "best": g["best"], "best_at_edge": g["best_at_edge"],
                              "best_score": {q: g["scores"][b][q] for q, b in g["best"].items()}}
        ranked = {q: sorted(res, key=lambda k: tuple(res[k]["best_score"][q])) for q in map(str, QS)}
        save(a, "oracle_search", {"seed": seeds[0], "restricted": L > 6, "n_subsets": len(res), "n_runs": n_runs,
                                  "search_flops_total": flops_search, "wall_s": time.perf_counter() - t_start,
                                  "ranked": ranked, "subsets": res})
    elif a.mode == "oracle_rerun":
        p = REPO_ROOT / "results" / "summaries" / f"m5_{a.setting}_{a.tag}.json"
        search = json.loads(p.read_text())["oracle_search"]
        out, oracle = {}, {}
        for k in dict.fromkeys(k for q in map(str, QS) for k in search["ranked"][q][:a.top]):
            spec = oracle_spec(search["subsets"][k]["subset"])
            out[spec.name] = tune(a, spec, seeds)
        for q in map(str, QS):
            means = {k: statistics.fmean([r["q"][q]["flops"] if r["q"][q]["recovered"] else math.inf
                                          for r in v["payloads"][v["best"][q]]])
                     for k, v in out.items() if k in search["ranked"][q][:a.top]}
            oracle[q] = {"mean_flops_to_reach": means, "oracle": min(means, key=means.get)}
        save(a, "oracle_rerun", {"subsets": out, "per_q": oracle, "wall_s": time.perf_counter() - t_start})
    print(f"done in {time.perf_counter() - t_start:.0f}s")


if __name__ == "__main__":
    main()
