"""Milestone 5, §3.4 reference run: full-backprop Adam on fresh post-shift samples (batch 256) from
the pretrained checkpoint, until val MSE improves < 1% over 2,000 steps (cap 20k). lr by the §7 #26
grid rule on best val MSE, starting at {3e-4, 1e-3, 3e-3}. MSE_post_ref = best val MSE (§7 #28).
Offline calibration only. Writes results/runs/m5_ref_<ckpt>_lr<lr>/ and merges
results/summaries/m5_reference.json (keyed by checkpoint name).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alca.utils import configure_determinism  # noqa: E402

configure_determinism()

from dataclasses import replace  # noqa: E402

from alca.arms import grid_rule  # noqa: E402
from alca.config import PretrainConfig, TaskConfig  # noqa: E402
from alca.models import load_checkpoint, mse, train_adam_plateau  # noqa: E402
from alca.tasks import fresh_batches, make_eval_set, make_teacher, shift_teacher  # noqa: E402
from alca.utils import REPO_ROOT, CudaTimer, JsonlLogger, get_device, make_run_dir, save_config  # noqa: E402

SETTINGS = {"r3": "r3_L6_w512_d16", "hard": "r4_L8_w512_d16_g3", "d1": "r3_L6_w512_d1"}
SUMMARY = REPO_ROOT / "results" / "summaries" / "m5_reference.json"


def reference(name: str, start, dev) -> dict:
    model0, meta = load_checkpoint(REPO_ROOT / "checkpoints" / f"{name}.pt", dev)
    cfg = TaskConfig(**meta["task"])
    pre = make_teacher(cfg)
    post = shift_teacher(pre, cfg)
    val = make_eval_set(cfg, pre, post, cfg.n_val, "val")
    vx, vpre, vpost = val.x.to(dev), val.y_pre.to(dev), val.y_post.to(dev)
    out = {"checkpoint": name, "mse_pre": mse(model0, vx, vpre), "mse_post_at_shift": mse(model0, vx, vpost)}

    def evaluate(lr):
        model, _ = load_checkpoint(REPO_ROOT / "checkpoints" / f"{name}.pt", dev)
        pcfg = replace(PretrainConfig(), batch_size=256, lr=lr, eval_every=250, plateau_window=2000,
                       plateau_tol=0.01, max_steps=20_000, decay_frac=0.0, use_plateau=1)
        run_dir = make_run_dir(f"m5_ref_{name}_lr{lr:g}")
        (run_dir / "metrics.jsonl").unlink(missing_ok=True)
        save_config(run_dir, {"checkpoint": name, "task": meta["task"], "pretrain": vars(pcfg),
                              "stream": "m5/ref_post"})
        batches = fresh_batches(cfg, post, "m5/ref_post", 256, 100, dev)
        with JsonlLogger(run_dir / "metrics.jsonl") as log, CudaTimer(dev) as tm:
            res = train_adam_plateau(model, batches, vx, vpost, pcfg, log)
        res["wall_s"] = tm.elapsed
        print(f"  {name} lr={lr:g}: best {res['best_val_mse']:.5f} final {res['final_val_mse']:.5f} "
              f"steps {res['steps']} ({res['stop_reason']}, {tm.elapsed:.0f}s)", flush=True)
        return (res["best_val_mse"],), res

    g = grid_rule(evaluate, start)
    best = g["payloads"][g["best"]]
    out.update({"lr_grid": g["grid"], "lr": g["best"], "best_at_edge": g["best_at_edge"],
                "runs": {str(k): v for k, v in g["payloads"].items()},
                "mse_post_ref": best["best_val_mse"], "mse_post_ref_final": best["final_val_mse"]})
    out["ratio_post_ref_to_pre"] = out["mse_post_ref"] / out["mse_pre"]
    out["tau_1.2"], out["tau_1.5"] = 1.2 * out["mse_post_ref"], 1.5 * out["mse_post_ref"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", default="r3,hard,d1")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--start", default="3e-4,1e-3,3e-3")
    a = ap.parse_args()
    dev = get_device()
    start = [float(v) for v in a.start.split(",")]
    summ = json.loads(SUMMARY.read_text()) if SUMMARY.exists() else {}
    for st in a.settings.split(","):
        for s in a.seeds.split(","):
            name = f"{SETTINGS[st]}_s{s}"
            summ[name] = reference(name, start, dev)
            print(json.dumps({k: v for k, v in summ[name].items() if k != "runs"}), flush=True)
            SUMMARY.write_text(json.dumps(summ, indent=1) + "\n")


if __name__ == "__main__":
    main()
