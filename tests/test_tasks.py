from dataclasses import replace

import pytest
import torch

from alca.config import TaskConfig
from alca.tasks import (SHIFTED, component_contributions, fd_response, make_task, make_teacher,
                        shift_teacher, teacher_forward)

# Small stream for speed; everything else at PLAN defaults.
SMALL = dict(T_pre=20, T_max=30)


def _tensors(task):
    t = [task.stream_x, task.stream_y]
    for e in (task.val, task.test):
        t += [e.x, e.y_pre, e.y_post]
    for k in sorted(task.retention):
        t += list(task.retention[k])
    for teacher in (task.pre, task.post):
        for p in teacher.f + [teacher.g, teacher.h]:
            if p is not None:
                t += [p[k] for k in sorted(p)]
        t += teacher.U or []
    return t


@pytest.mark.parametrize("rung", [2, 3, 4])
def test_determinism(rung):
    cfg = TaskConfig(rung=rung, **SMALL)
    a, b = _tensors(make_task(cfg)), _tensors(make_task(cfg))
    assert len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b))
    c = make_task(replace(cfg, seed=1))
    assert not torch.equal(make_task(cfg).stream_x, c.stream_x)
    assert not torch.equal(make_task(cfg).pre.f[0]["W1"], c.pre.f[0]["W1"])


def test_named_streams_independent_of_stream_length():
    a, b = make_task(TaskConfig(T_pre=20, T_max=30)), make_task(TaskConfig(T_pre=20, T_max=60))
    for ea, eb in ((a.val, b.val), (a.test, b.test)):
        assert torch.equal(ea.x, eb.x) and torch.equal(ea.y_post, eb.y_post)
    assert torch.equal(a.stream_x, b.stream_x[:50])


def test_rung2_shift_only_through_B():
    cfg = TaskConfig(rung=2, **SMALL)
    task = make_task(cfg)
    x = task.val.x
    pre, post = component_contributions(task.pre, x), component_contributions(task.post, x)
    for k in range(cfg.n_components):
        if k == SHIFTED:
            assert not torch.equal(pre[k], post[k])
        else:
            assert torch.equal(pre[k], post[k]), f"component {k} changed"


def test_rung2_fd_response_to_A_unchanged():
    task = make_task(TaskConfig(rung=2, **SMALL))
    x1, x2 = task.retention[0]
    d_pre = fd_response(lambda x: teacher_forward(task.pre, x), x1, x2)
    d_post = fd_response(lambda x: teacher_forward(task.post, x), x1, x2)
    max_abs = (d_pre - d_post).abs().max().item()
    print(f"\nrung 2 FD(A) pre vs post: max |diff| = {max_abs:.3e}, "
          f"max |FD| = {d_pre.abs().max().item():.3e}")
    torch.testing.assert_close(d_post, d_pre, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("rho", [0.25, 0.5, 1.0])
def test_shift_mask(rho):
    cfg = TaskConfig(rung=3, rho_shift=rho)
    pre = make_teacher(cfg)
    post = shift_teacher(pre, cfg)
    for name in ("W1", "W2"):
        W, W2 = pre.f[SHIFTED][name], post.f[SHIFTED][name]
        assert (W != W2).sum().item() == round(rho * W.numel())
    for name in ("b1", "b2"):
        assert torch.equal(pre.f[SHIFTED][name], post.f[SHIFTED][name])
    for k in range(cfg.n_components):
        if k != SHIFTED:
            assert all(torch.equal(pre.f[k][n], post.f[k][n]) for n in pre.f[k])
    assert all(torch.equal(pre.g[n], post.g[n]) for n in pre.g)


@pytest.mark.parametrize("rung", [2, 3, 4])
def test_stream_targets_switch_at_t0(rung):
    task = make_task(TaskConfig(rung=rung, **SMALL))
    t0 = task.t0
    torch.testing.assert_close(task.stream_y[:t0], teacher_forward(task.pre, task.stream_x[:t0]),
                               rtol=0, atol=0)
    torch.testing.assert_close(task.stream_y[t0:], teacher_forward(task.post, task.stream_x[t0:]),
                               rtol=0, atol=0)
    assert not torch.equal(teacher_forward(task.pre, task.stream_x[t0:]), task.stream_y[t0:])


@pytest.mark.parametrize("rung", [2, 3, 4])
def test_retention_pairs_differ_only_in_k(rung):
    cfg = TaskConfig(rung=rung, **SMALL)
    task = make_task(cfg)
    assert sorted(task.retention) == [k for k in range(cfg.n_components) if k != SHIFTED]
    for k, (x1, x2) in task.retention.items():
        diff_cols = (x1 != x2).any(0).nonzero().flatten().tolist()
        assert diff_cols == list(range(k * cfg.d_in, (k + 1) * cfg.d_in))


@pytest.mark.parametrize("rung", [2, 3, 4])
@pytest.mark.parametrize("d_out", [1, 16, 64])
def test_shapes(rung, d_out):
    cfg = TaskConfig(rung=rung, d_out=d_out, **SMALL)
    task = make_task(cfg)
    D, T, n = cfg.n_components * cfg.d_in, cfg.T_pre + cfg.T_max, cfg.batch_size
    assert task.stream_x.shape == (T, n, D) and task.stream_y.shape == (T, n, d_out)
    for e, N in ((task.val, cfg.n_val), (task.test, cfg.n_test)):
        assert e.x.shape == (N, D) and e.y_pre.shape == e.y_post.shape == (N, d_out)
    for x1, x2 in task.retention.values():
        assert x1.shape == x2.shape == (cfg.n_retention_pairs, D)
    assert all(t.dtype == torch.float32 for t in _tensors(task))


def test_overlap_not_implemented():
    with pytest.raises(NotImplementedError):
        make_teacher(TaskConfig(overlap=0.5))



def test_gain_one_reproduces_m1_stats_exactly():
    """teacher_gain = 1 must leave M1 results bit-identical (§7 #35)."""
    import json
    from pathlib import Path
    from alca.tasks import teacher_stats
    ref = json.loads((Path(__file__).resolve().parents[1] / "results/summaries/m1_teacher_stats.json").read_text())
    for row in ref["rows"][:6] + ref["rows"][-6:]:
        new = teacher_stats(TaskConfig(rung=row["rung"], d_out=row["d_out"], seed=row["seed"]))
        assert new == row


def test_gain_changes_teacher():
    cfg = TaskConfig(rung=4, **SMALL)
    a = make_task(cfg)
    b = make_task(replace(cfg, teacher_gain=3.0))
    assert torch.equal(a.val.x, b.val.x) and not torch.equal(a.val.y_pre, b.val.y_pre)
