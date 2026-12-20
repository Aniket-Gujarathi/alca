"""Milestone 2: pretrain students on the pre-shift task (Adam, fresh samples, val-plateau stop).

Default grid = PLAN.md M2 start: rung 3, L = 6, w in {128, 512}, d_out in {1, 16}, seeds {0, 1}.
Per config: results/runs/pretrain_<name>/{config.json, metrics.jsonl}, checkpoints/<name>.pt.
Summary table: results/summaries/m2_pretrain.json. `--dry` skips checkpoints and the summary.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alca.utils import configure_determinism  # noqa: E402

configure_determinism()

from alca.config import ModelConfig, PretrainConfig, TaskConfig, add_dataclass_args, from_args, to_dict  # noqa: E402,E501
from alca.models import MLP, mse, save_checkpoint, train_adam_plateau  # noqa: E402
from alca.tasks import fresh_batches, make_task  # noqa: E402
from alca.utils import (REPO_ROOT, CudaTimer, JsonlLogger, get_device, make_run_dir,  # noqa: E402
                        peak_memory_mb, reset_peak_memory, save_config, set_seed)


def run_name(t: TaskConfig, m: ModelConfig) -> str:
    g = "" if t.teacher_gain == 1.0 else f"_g{t.teacher_gain:g}"   # original names unchanged at g = 1
    return f"r{t.rung}_L{m.n_layers}_w{m.width}_d{t.d_out}{g}_s{t.seed}"


def pretrain_one(tcfg: TaskConfig, mcfg: ModelConfig, pcfg: PretrainConfig, device, dry: bool) -> dict:
    name = run_name(tcfg, mcfg)
    set_seed(tcfg.seed)
    task = make_task(tcfg).to(device)
    model = MLP(tcfg.n_components * tcfg.d_in, mcfg.width, tcfg.d_out, mcfg.n_layers,
                seed=tcfg.seed).to(device)
    run_dir = make_run_dir(("dry_" if dry else "") + f"pretrain_{name}")
    (run_dir / "metrics.jsonl").unlink(missing_ok=True)  # inside results/runs/
    save_config(run_dir, {"task": to_dict(tcfg), "model": to_dict(mcfg), "pretrain": to_dict(pcfg)})
    batches = fresh_batches(tcfg, task.pre, "pretrain", pcfg.batch_size, pcfg.chunk_batches, device)
    reset_peak_memory()
    with JsonlLogger(run_dir / "metrics.jsonl") as log, CudaTimer(device) as timer:
        res = train_adam_plateau(model, batches, task.val.x, task.val.y_pre, pcfg, logger=log)
    var_pre = task.val.y_pre.var(0).mean().item()
    row = {"name": name, "rung": tcfg.rung, "n_layers": mcfg.n_layers, "width": mcfg.width,
           "d_out": tcfg.d_out, "seed": tcfg.seed, **res,
           "wall_clock_s": timer.elapsed, "ms_per_step": 1e3 * timer.elapsed / max(res["steps"], 1),
           "peak_mem_mb": peak_memory_mb(),
           "val_mse_pre": mse(model, task.val.x, task.val.y_pre),
           "test_mse_pre": mse(model, task.test.x, task.test.y_pre),   # report only (§5b.3)
           "val_mse_post_at_t0": mse(model, task.val.x, task.val.y_post),
           "var_y_pre": var_pre}
    row["val_mse_pre_norm"] = row["val_mse_pre"] / var_pre
    row["test_mse_pre_norm"] = row["test_mse_pre"] / var_pre
    (run_dir / "summary.json").write_text(json.dumps(row, indent=2) + "\n")
    if not dry:
        save_checkpoint(REPO_ROOT / "checkpoints" / f"{name}.pt", model,
                        {"task": to_dict(tcfg), "model": to_dict(mcfg), "pretrain": to_dict(pcfg),
                         "summary": row})
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rungs", type=int, nargs="+", default=[3])
    p.add_argument("--n_layers", type=int, nargs="+", default=[6])
    p.add_argument("--widths", type=int, nargs="+", default=[128, 512])
    p.add_argument("--d_outs", type=int, nargs="+", default=[1, 16])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--teacher_gain", type=float, default=1.0)
    p.add_argument("--tag", default="m2_pretrain", help="summary file name")
    p.add_argument("--dry", action="store_true", help="no checkpoints, no summary file")
    add_dataclass_args(p, PretrainConfig)
    args = p.parse_args()
    pcfg = from_args(PretrainConfig, args)
    device = get_device()
    print(f"device={device}  pretrain={to_dict(pcfg)}")
    rows = []
    hdr = (f"{'name':<20} {'steps':>6} {'stop':>9} {'time_s':>7} {'ms/st':>6} {'val_pre':>9} "
           f"{'test_pre':>9} {'test/var':>9} {'val_post@t0':>11}")
    print(hdr)
    for r in args.rungs:
        for L in args.n_layers:
            for w in args.widths:
                for d in args.d_outs:
                    for s in args.seeds:
                        tcfg = TaskConfig(rung=r, d_out=d, seed=s, teacher_gain=args.teacher_gain)
                        row = pretrain_one(tcfg, ModelConfig(n_layers=L, width=w), pcfg, device, args.dry)
                        rows.append(row)
                        print(f"{row['name']:<20} {row['steps']:>6} {row['stop_reason']:>9} "
                              f"{row['wall_clock_s']:>7.1f} {row['ms_per_step']:>6.2f} "
                              f"{row['val_mse_pre']:>9.5f} {row['test_mse_pre']:>9.5f} "
                              f"{row['test_mse_pre_norm']:>9.4f} {row['val_mse_post_at_t0']:>11.5f}",
                              flush=True)
    if not args.dry:
        out = REPO_ROOT / "results" / "summaries" / f"{args.tag}.json"
        out.write_text(json.dumps({"pretrain": to_dict(pcfg), "rows": rows}, indent=2) + "\n")
        print(f"wrote {out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
