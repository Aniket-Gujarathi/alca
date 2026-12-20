import pytest
import torch

from alca.config import PretrainConfig, TaskConfig
from alca.models import MLP, l_mean, train_adam_plateau
from alca.tasks import fresh_batches, make_task, teacher_forward
from alca.utils import configure_determinism, make_generator

D_IN = 48


@pytest.mark.parametrize("L", [4, 6, 8])
@pytest.mark.parametrize("d_out", [1, 16, 64])
def test_capture_shapes_and_relations(L, d_out):
    w, n = 32, 5
    model = MLP(D_IN, w, d_out, L, seed=0)
    x = torch.randn(n, D_IN)
    y, a, h = model(x, capture=True)
    assert len(a) == L and len(h) == L
    assert [t.shape for t in a] == [(n, w)] * (L - 1) + [(n, d_out)]
    assert [t.shape for t in h] == [(n, D_IN)] + [(n, w)] * (L - 1)
    assert h[0] is x and a[-1] is y
    for l in range(1, L):
        assert torch.equal(h[l], torch.relu(a[l - 1]))   # h_l = relu(a_l), lists are 0-based
    assert torch.equal(model(x), y)


def test_capture_keeps_graph():
    model = MLP(D_IN, 32, 16, 6, seed=0)
    x, target = torch.randn(8, D_IN), torch.randn(8, 16)
    y, a, h = model(x, capture=True)
    L_sum = 0.5 * (y - target).pow(2).sum()
    grads = torch.autograd.grad(L_sum, h[1:])
    for g, hl in zip(grads, h[1:]):
        assert g.shape == hl.shape and torch.isfinite(g).all() and g.abs().sum() > 0


def test_init_seeded():
    a, b, c = (MLP(D_IN, 64, 16, 6, seed=s) for s in (0, 0, 1))
    sa, sb, sc = a.state_dict(), b.state_dict(), c.state_dict()
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    assert not torch.equal(sa["layers.0.weight"], sc["layers.0.weight"])
    assert all(sa[k].abs().sum() == 0 for k in sa if k.endswith("bias"))


def test_overfits_64_samples():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = TaskConfig(rung=3, d_out=16, T_pre=1, T_max=1)
    task = make_task(cfg)
    x = torch.randn(64, D_IN, generator=make_generator(0, "overfit_test"))
    y = teacher_forward(task.pre, x)
    x, y = x.to(device), y.to(device)
    model = MLP(D_IN, 128, 16, 6, seed=0).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    var_y = y.var(0).mean().item()
    for step in range(3000):
        loss = l_mean(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    final = (model(x) - y).pow(2).mean().item()
    print(f"\noverfit 64: final MSE {final:.2e} (target var {var_y:.3f}, ratio {final / var_y:.2e})")
    assert final < 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU reproducibility test needs CUDA")
def test_pretraining_bitwise_reproducible_on_gpu():
    configure_determinism()
    cfg = TaskConfig(rung=3, d_out=16, T_pre=1, T_max=1)
    pcfg = PretrainConfig(max_steps=50, eval_every=25, plateau_window=10_000, chunk_batches=10)
    states = []
    for _ in range(2):
        task = make_task(cfg).to("cuda")
        model = MLP(D_IN, 128, 16, 6, seed=0).to("cuda")
        batches = fresh_batches(cfg, task.pre, "pretrain", pcfg.batch_size, pcfg.chunk_batches, "cuda")
        res = train_adam_plateau(model, batches, task.val.x, task.val.y_pre, pcfg)
        assert res["steps"] == 50
        states.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    assert all(torch.equal(states[0][k], states[1][k]) for k in states[0])


def test_plateau_rule_stops():
    """A model that can't improve (lr = 0) must stop at the first eligible eval with 'plateau'."""
    cfg = TaskConfig(rung=3, d_out=1, T_pre=1, T_max=1)
    task = make_task(cfg)
    pcfg = PretrainConfig(lr=0.0, eval_every=10, plateau_window=40, max_steps=1000, chunk_batches=5,
                          batch_size=8)
    model = MLP(D_IN, 16, 1, 3, seed=0)
    batches = fresh_batches(cfg, task.pre, "pretrain", pcfg.batch_size, pcfg.chunk_batches, "cpu")
    res = train_adam_plateau(model, batches, task.val.x, task.val.y_pre, pcfg)
    assert res["stop_reason"] == "plateau" and res["steps"] == 40


def test_cosine_decay_fixed_schedule_runs_to_cap():
    """decay_frac > 0 with use_plateau = 0 runs exactly max_steps (lr = 0 so nothing improves)."""
    cfg = TaskConfig(rung=3, d_out=1, T_pre=1, T_max=1)
    task = make_task(cfg)
    pcfg = PretrainConfig(lr=0.0, lr_final=0.0, eval_every=10, plateau_window=40, max_steps=100,
                          chunk_batches=5, batch_size=8, decay_frac=0.3, use_plateau=0)
    model = MLP(D_IN, 16, 1, 3, seed=0)
    batches = fresh_batches(cfg, task.pre, "pretrain", pcfg.batch_size, pcfg.chunk_batches, "cpu")
    res = train_adam_plateau(model, batches, task.val.x, task.val.y_pre, pcfg)
    assert res["stop_reason"] == "max_steps" and res["steps"] == 100
