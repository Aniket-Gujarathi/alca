"""Milestone 0: environment check. Prints versions, GPU info, a timed 4096^2 GPU matmul,
and whether torch.func and FlopCounterMode are importable. Exits non-zero on a hard failure."""
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alca.utils import configure_determinism  # noqa: E402

configure_determinism()  # before any CUDA work

import platform  # noqa: E402

import torch  # noqa: E402

from alca.utils import CudaTimer, peak_memory_mb, reset_peak_memory  # noqa: E402

failures = []


def check(name, ok, detail=""):
    print(f"  [{'OK' if ok else 'FAIL'}] {name}{(': ' + detail) if detail else ''}")
    if not ok:
        failures.append(name)


print("== Versions")
print(f"  python      {platform.python_version()} ({sys.executable})")
print(f"  torch       {torch.__version__}")
print(f"  torch CUDA  {torch.version.cuda}")
print(f"  cuDNN       {torch.backends.cudnn.version()}")
for mod in ["numpy", "matplotlib", "pytest"]:
    try:
        print(f"  {mod:<11} {importlib.import_module(mod).__version__}")
    except ImportError as e:
        check(mod, False, str(e))
print(f"  fp32 matmul precision: {torch.get_float32_matmul_precision()}, "
      f"TF32 matmul: {torch.backends.cuda.matmul.allow_tf32}, "
      f"deterministic: {torch.are_deterministic_algorithms_enabled()}")

print("== GPU")
check("torch.cuda.is_available()", torch.cuda.is_available())
if torch.cuda.is_available():
    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(dev)
    free, total = torch.cuda.mem_get_info(dev)
    cc = f"sm_{props.major}{props.minor}"
    print(f"  name        {props.name}")
    print(f"  capability  {cc}  (torch built for: {' '.join(torch.cuda.get_arch_list())})")
    print(f"  VRAM        {total / 2**30:.2f} GiB total, {free / 2**30:.2f} GiB free")
    check("GPU arch in torch build", cc in torch.cuda.get_arch_list())

    print("== 4096x4096 fp32 matmul on GPU")
    n = 4096
    g = torch.Generator(device="cpu").manual_seed(0)
    a = torch.randn(n, n, generator=g).to(dev)
    b = torch.randn(n, n, generator=g).to(dev)
    reset_peak_memory()
    for _ in range(3):  # warm-up (cuBLAS init, kernel selection)
        c = a @ b
    reps = 20
    with CudaTimer(dev) as t:
        for _ in range(reps):
            c = a @ b
    ms = t.elapsed / reps * 1e3
    print(f"  {ms:.3f} ms/matmul (mean of {reps}), {2 * n**3 / (ms * 1e-3) / 1e12:.2f} TFLOP/s, "
          f"peak alloc {peak_memory_mb():.0f} MiB")
    # correctness: 64 rows against a CPU float64 reference
    ref = a[:64].double().cpu() @ b.double().cpu()
    rel = ((c[:64].double().cpu() - ref).norm() / ref.norm()).item()
    check("matmul matches CPU float64", rel < 1e-5, f"rel. Frobenius error {rel:.2e}")

print("== Imports")
try:
    from torch.func import functional_call, jacrev, vmap  # noqa: F401
    x = torch.randn(3, dtype=torch.float64)
    W = torch.randn(2, 3, dtype=torch.float64)
    ok = torch.allclose(jacrev(lambda v: W @ v)(x), W)
    check("torch.func (jacrev, vmap, functional_call)", ok, "jacrev of linear map == W")
except Exception as e:  # noqa: BLE001
    check("torch.func", False, repr(e))
try:
    from torch.utils.flop_counter import FlopCounterMode
    m_, k_, n_ = 8, 16, 32
    with FlopCounterMode(display=False) as fc:
        torch.randn(m_, k_) @ torch.randn(k_, n_)
    got = fc.get_total_flops()
    check("torch.utils.flop_counter.FlopCounterMode", got == 2 * m_ * k_ * n_,
          f"counted {got} FLOPs for an {m_}x{k_}@{k_}x{n_} matmul, expected {2 * m_ * k_ * n_}")
except Exception as e:  # noqa: BLE001
    check("FlopCounterMode", False, repr(e))

print("== Result:", "ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
