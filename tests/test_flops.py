"""M4: analytic FLOP counts vs FlopCounterMode, backward truncation, E path, fits, ledger."""
import math

import pytest
import torch

from alca import flops as F
from alca.utils import get_device

DEV = get_device()
CFGS = [(4, 128, 1), (6, 128, 16), (8, 512, 16)]


@pytest.mark.parametrize("L,w,d_out", CFGS)
@pytest.mark.parametrize("n", [16, 256])
def test_forward_matches_counter(L, w, d_out, n):
    r = F.check_forward(L, w, d_out, n, DEV)
    assert r["counted"] == r["analytic"]


@pytest.mark.parametrize("L,w,d_out", CFGS)
@pytest.mark.parametrize("S", ["full", "top1", "top2", "3", "2,5", "1"])
def test_backward_truncated_and_matches(L, w, d_out, S):
    S = {"full": tuple(range(1, L + 1)), "top1": (L,), "top2": (L - 1, L), "3": (3,),
         "2,5": (2, 5), "1": (1,)}[S]
    if max(S) > L:
        pytest.skip("layer set not valid at this depth")
    r = F.check_backward(L, w, d_out, 16, S, DEV)
    assert r["counted"] == r["analytic"]
    assert r["mm_calls"] == r["mm_calls_expected"]
    assert r["grads_only_on_S"] and r["none_below_s"]


def test_partial_backward_formula_by_hand():
    dims = [4, 8, 8, 8, 2]                      # L = 4
    lin = lambda a, b: 2 * a * b
    # S = {2, 4}: input-grads of layers 3, 4 + weight-grads of 2 and 4
    assert F.partial_backward(dims, (2, 4)) == lin(8, 8) + lin(8, 2) + lin(8, 8) + lin(8, 2)
    assert F.full_backward(dims) == 2 * F.forward(dims) - lin(4, 8)
    with pytest.raises(ValueError):
        F.partial_backward(dims, (5,))


@pytest.mark.parametrize("L,w,d_out", CFGS)
def test_probe_matches_counter(L, w, d_out):
    r = F.check_probe(L, w, d_out, 64, DEV)
    assert r["counted"] == r["analytic"]


@pytest.mark.parametrize("L,w,d_out", CFGS)
def test_predictor_inference_and_e_step_have_no_backward(L, w, d_out):
    rows = []
    for l in range(1, L):
        rows += F.check_predictors(L, w, d_out, 16, l, DEV)
    assert {r["pred"] for r in rows} >= {"dfa", "ridge", "gated", "mlp"} or d_out == 1
    for r in rows:
        assert r["inference_counted"] == r["inference_analytic"]
        assert r["e_step_counted"] == r["e_step_analytic"]   # predictor + one weight-grad, nothing else
        assert r["no_param_grads"]


@pytest.mark.parametrize("L,w,d_out", [(6, 128, 16), (4, 128, 1)])
def test_fit_counts(L, w, d_out):
    for l in range(1, L):
        for r in F.check_fits(L, w, d_out, l, DEV, steps=25):
            assert r["counted"] == r["analytic_matmul"]
            if r["pred"] != "ridge":
                assert r["fit_flops_reported"] == r["analytic_matmul"]
                assert r["n_evals"] == r["steps"] // 25 + 1


def test_train_step_below_old_3x_rule():
    for kind in ("gated", "mlp"):
        for d_l, d_out, H in ((512, 16, 40), (128, 1, 10)):
            fwd = F.pred_forward(kind, d_l, d_out, H)
            assert fwd < F.pred_train_step(kind, d_l, d_out, H) < 3 * fwd


def test_ledger_totals_and_exclusions():
    led = F.CostLedger(include_elementwise=False)
    led.charge("probe", 1000, elementwise=10)
    led.charge("fit", 500)
    led.charge("probe", 1000, refresh=True)
    led.charge("local_update", 40, elementwise=4)
    led.charge("optimizer", 6)
    led.exclude("inference_forward", 10 ** 9)
    led.exclude("evaluation", 10 ** 9)
    led.count(observations=16, optimizer_steps=2)
    s = led.summary()
    assert s["total"] == 2546 == sum(s["by_component"].values())
    assert s["refresh_total"] == 1000
    assert s["per_optimizer_step"] == 2546 / 2
    assert s["excluded"]["inference_forward"] == 10 ** 9
    assert math.isclose(s["elementwise_share"], 14 / (2546 + 14))
    snap = led.mark("recover")
    led.charge("fit", 1)
    assert snap["total"] == 2546 and led.summary()["marks"]["recover"]["total"] == 2546
    with pytest.raises(KeyError):
        led.charge("inference_forward", 1)          # excluded components cannot be charged
    with pytest.raises(KeyError):
        led.exclude("probe", 1)
    with pytest.raises(ValueError):
        led.charge("fit", -1)
    led2 = F.CostLedger(include_elementwise=True)
    led2.charge("probe", 100, elementwise=5)
    assert led2.total() == 105


def test_elementwise_inclusion_follows_one_percent_rule():
    shares = F.elementwise_shares()
    assert all(0 <= v < 1 for v in shares.values())
    worst = max(v for k, v in shares.items() if k != "sgd_vs_full_step")
    assert F.INCLUDE_ELEMENTWISE == (worst >= F.ELEMENTWISE_THRESHOLD)
    assert F.CostLedger().include_elementwise == F.INCLUDE_ELEMENTWISE
