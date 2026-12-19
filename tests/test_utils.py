import argparse

import torch

from alca.config import TaskConfig, add_dataclass_args, from_args, to_dict
from alca.utils import (CudaTimer, JsonlLogger, derive_seed, make_generator, read_jsonl,
                        save_config, set_seed)


def test_set_seed_reproducible():
    set_seed(123)
    a = torch.randn(5)
    set_seed(123)
    assert torch.equal(a, torch.randn(5))


def test_named_streams_stable_and_distinct():
    assert derive_seed(0, "teacher") == derive_seed(0, "teacher")
    assert derive_seed(0, "teacher") != derive_seed(0, "stream")
    assert derive_seed(0, "teacher") != derive_seed(1, "teacher")
    x1 = torch.randn(4, generator=make_generator(7, "stream"))
    x2 = torch.randn(4, generator=make_generator(7, "stream"))
    assert torch.equal(x1, x2)


def test_jsonl_roundtrip(tmp_path):
    p = tmp_path / "m.jsonl"
    with JsonlLogger(p) as log:
        log.log({"step": 0, "loss": torch.tensor(1.5)})
        log.log({"step": 1, "loss": 0.5})
    assert read_jsonl(p) == [{"step": 0, "loss": 1.5}, {"step": 1, "loss": 0.5}]


def test_config_argparse_and_save(tmp_path):
    parser = argparse.ArgumentParser()
    add_dataclass_args(parser, TaskConfig)
    cfg = from_args(TaskConfig, parser.parse_args(["--d_out", "64", "--rho_shift", "0.5"]))
    assert cfg.d_out == 64 and cfg.rho_shift == 0.5 and cfg.d_in == 16
    path = save_config(tmp_path, to_dict(cfg))
    assert '"d_out": 64' in path.read_text()


def test_cuda_timer_runs():
    with CudaTimer() as t:
        torch.ones(10).sum()
    assert t.elapsed >= 0
