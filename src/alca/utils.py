"""Seeding, determinism, device, JSONL logging, CUDA-synchronized timing, peak memory."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------- seeding / determinism
def configure_determinism() -> None:
    """Full-fp32 matmuls (no TF32) and deterministic kernels.

    CUBLAS_WORKSPACE_CONFIG only takes effect if set before the first cuBLAS call, so call this
    at the very start of every script, before any CUDA work.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds all CUDA devices


def derive_seed(seed: int, name: str) -> int:
    """Stable sub-seed for a named RNG stream (Python's hash() is salted per process; this isn't)."""
    h = hashlib.sha256(f"{seed}:{name}".encode()).digest()
    return int.from_bytes(h[:8], "little") & ((1 << 63) - 1)


def make_generator(seed: int, name: str) -> torch.Generator:
    """CPU generator for a named stream. Data/teachers are drawn on CPU, so they don't depend
    on the GPU's RNG implementation; move tensors to the device afterwards."""
    g = torch.Generator(device="cpu")
    g.manual_seed(derive_seed(seed, name))
    return g


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- logging
class JsonlLogger:
    """Append one JSON object per line; flushes every write."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "a", encoding="utf-8")

    def log(self, record: dict) -> None:
        self._f.write(json.dumps(record, default=_json_default) + "\n")
        self._f.flush()

    def close(self) -> None:
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _json_default(o):
    if isinstance(o, torch.Tensor):
        return o.item() if o.numel() == 1 else o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o)}")


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def git_info() -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True,
                                  text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    status = run("status", "--porcelain")
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(status) if status is not None else None}


def env_info() -> dict:
    info = {"python": platform.python_version(), "torch": torch.__version__,
            "cuda": torch.version.cuda, "gpu": None}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def make_run_dir(run_name: str, root: str | Path | None = None) -> Path:
    d = Path(root) if root is not None else REPO_ROOT / "results" / "runs"
    d = d / run_name
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_config(run_dir: str | Path, config: dict) -> Path:
    """Write config.json with the config plus git and environment info."""
    path = Path(run_dir) / "config.json"
    payload = {"config": config, "git": git_info(), "env": env_info()}
    path.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------- timing / memory
class CudaTimer:
    """Wall-clock timer that synchronizes CUDA on entry and exit. `.elapsed` is in seconds."""

    def __init__(self, device: torch.device | str | None = None):
        self.cuda = torch.device(device or get_device()).type == "cuda"
        self.elapsed = float("nan")

    def _sync(self):
        if self.cuda:
            torch.cuda.synchronize()

    def __enter__(self):
        self._sync()
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self._sync()
        self.elapsed = time.perf_counter() - self._t0


def reset_peak_memory() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def peak_memory_mb() -> float:
    """Peak CUDA memory allocated by tensors since the last reset, in MiB (nan without CUDA)."""
    if not torch.cuda.is_available():
        return float("nan")
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 2**20
