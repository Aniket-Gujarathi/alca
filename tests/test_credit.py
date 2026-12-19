import pytest
import torch
from torch.func import jacrev

from alca.credit import exact_credit, local_grad, nonzero_mask, safe_cos, tail_forward
from alca.flops import downstream_backward
from alca.models import MLP, l_mean
from alca.predictors import (fit_loss, fit_ridge, flops_gated, flops_mlp, size_under_cap,
                             standardize_stats)

D_IN = 48


def _model64(L, d_out, w=32, seed=0):
    return MLP(D_IN, w, d_out, L, seed=seed).double()


@pytest.mark.parametrize("L", [4, 6, 8])
@pytest.mark.parametrize("d_out", [1, 16])
def test_delta_matches_jacrev_float64(L, d_out):
    model = _model64(L, d_out)
    g = torch.Generator().manual_seed(1)
    x = torch.randn(8, D_IN, generator=g, dtype=torch.float64)
    y = torch.randn(8, d_out, generator=g, dtype=torch.float64)
    C = exact_credit(model, x, y)
    for l in range(1, L):
        J = torch.stack([jacrev(lambda v: tail_forward(model, l, v))(C["h"][l][i]) for i in range(8)])
        ref = torch.einsum("nod,no->nd", J, C["e"])          # J_lᵀ e per sample
        torch.testing.assert_close(C["delta"][l], ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("d_out", [1, 16])
def test_local_update_equals_autograd_lmean(d_out):
    L = 6
    model = _model64(L, d_out)
    g = torch.Generator().manual_seed(2)
    x = torch.randn(16, D_IN, generator=g, dtype=torch.float64)
    y = torch.randn(16, d_out, generator=g, dtype=torch.float64)
    C = exact_credit(model, x, y)
    grads = torch.autograd.grad(l_mean(model(x), y), list(model.parameters()))
    for l in range(1, L + 1):
        gW, gb = local_grad(C["delta"][l], C["a"][l], C["h"][l - 1], head=(l == L))
        torch.testing.assert_close(gW, grads[2 * (l - 1)], rtol=1e-10, atol=1e-12)
        torch.testing.assert_close(gb, grads[2 * (l - 1) + 1], rtol=1e-10, atol=1e-12)


def test_delta_per_sample_independent_of_batch():
    model = _model64(6, 16)
    g = torch.Generator().manual_seed(3)
    x = torch.randn(10, D_IN, generator=g, dtype=torch.float64)
    y = torch.randn(10, 16, generator=g, dtype=torch.float64)
    full = exact_credit(model, x, y)
    single = exact_credit(model, x[3:4], y[3:4])
    for l in range(1, 6):
        torch.testing.assert_close(full["delta"][l][3:4], single["delta"][l], rtol=1e-12, atol=1e-14)


def test_ridge_recovers_head_at_L_minus_1():
    L, d_out = 6, 16
    model = _model64(L, d_out, w=64)
    g = torch.Generator().manual_seed(4)
    x = torch.randn(256, D_IN, generator=g, dtype=torch.float64)
    y = torch.randn(256, d_out, generator=g, dtype=torch.float64)
    C = exact_credit(model, x, y)
    E, D = C["e"].float(), C["delta"][L - 1].float()
    mask = nonzero_mask(D[200:])
    B, info = fit_ridge(E[:200], D[:200], E[200:], D[200:], mask, alphas=[1e-10])
    W_L = model.layers[-1].weight.float()                      # (d_out, d_{L-1}); δ = e W_L
    torch.testing.assert_close(B, W_L, rtol=1e-4, atol=1e-4)


def test_ridge_closed_form_matches_lstsq():
    g = torch.Generator().manual_seed(5)
    E, D = torch.randn(100, 4, generator=g), torch.randn(100, 7, generator=g)
    mask = torch.ones(20, dtype=torch.bool)
    B, _ = fit_ridge(E[:80], D[:80], E[80:], D[80:], mask, alphas=[0.0])
    ref = torch.linalg.lstsq(E[:80].double(), D[:80].double()).solution.float()
    torch.testing.assert_close(B, ref, rtol=1e-4, atol=1e-5)


def test_safe_cos_and_mask():
    a = torch.tensor([[1.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
    b = torch.tensor([[2.0, 0.0], [1.0, 0.0], [0.0, 0.0]])
    c = safe_cos(a, b)
    assert torch.isfinite(c).all() and c[0] == 1.0 and c[1] == 0.0 and c[2] == 0.0
    d = torch.tensor([[1.0, 0.0], [0.0, 0.0], [2.0, 0.0], [1e-9, 0.0], [1.5, 0.0]])  # median 1
    assert nonzero_mask(d).tolist() == [True, False, True, False, True]
    loss = fit_loss(torch.tensor([[1.0, 0.0]]), torch.tensor([[1.0, 0.0]]), torch.tensor([True]))
    assert loss.item() == 0.0


def test_flops_and_cap_sizing():
    dims = [48, 512, 512, 512, 512, 512, 16]
    assert downstream_backward(dims, 4) == 2 * 512 * 512 + 2 * 512 * 16
    assert downstream_backward(dims, 5) == 2 * 512 * 16
    cap = 0.25 * downstream_backward(dims, 4)
    for kind, f in (("gated", lambda H: flops_gated(512, 16, H)), ("mlp", lambda H: flops_mlp(512, 16, H))):
        H = size_under_cap(kind, 512, 16, cap)
        assert H > 0 and f(H) <= cap < f(H + 1)
    cap5 = 0.25 * downstream_backward(dims, 5)
    assert size_under_cap("gated", 512, 16, cap5) == 0
    assert size_under_cap("mlp", 512, 16, cap5) == 1
    assert size_under_cap("mlp", 512, 1, 0.25 * downstream_backward(dims[:-1] + [1], 5)) == 0


def test_standardize_dead_units():
    x = torch.zeros(10, 3)
    x[:, 0] = torch.arange(10.0)          # live, std ≈ 3.03
    x[:, 2] = torch.arange(10.0) * 2      # live, std ≈ 6.06
    mean, sd = standardize_stats(x)       # column 1 is dead on the fit split
    assert sd[1] == (sd[0] + sd[2]) / 2
    held_out = torch.tensor([[0.0, 5.0, 0.0]])
    assert ((held_out - mean) / sd).abs().max() < 10
