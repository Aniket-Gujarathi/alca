"""M5 arms: FLOP charges vs FlopCounterMode, backward truncation per arm, equivalences, data access."""
import copy

import pytest
import torch

from alca import flops as F
from alca.arms import (EvalData, Runner, arm_specs, d_cost, hybrid_split, oracle_spec, oracle_subsets,
                       recovery, run_arm, select_layers)
from alca.config import TaskConfig
from alca.models import MLP
from alca.tasks import make_task, teacher_forward
from alca.utils import get_device

DEV = get_device()
L, W_, D_OUT = 5, 64, 4


@pytest.fixture(scope="module")
def setup():
    cfg = TaskConfig(rung=3, d_out=D_OUT, T_pre=150, T_max=200, seed=0, n_val=256, n_test=256,
                     n_retention_pairs=64)
    task = make_task(cfg)
    model = MLP(48, W_, D_OUT, L, seed=0).to(DEV)
    ret = {}
    for k, (x1, x2) in task.retention.items():
        ret[k] = (x1.to(DEV), x2.to(DEV), (teacher_forward(task.post, x1) - teacher_forward(task.post, x2)).to(DEV))
    ev = EvalData(task.val.x.to(DEV), task.val.y_post.to(DEV), task.test.x.to(DEV), task.test.y_post.to(DEV),
                  ret, task.val.x[:64].to(DEV), task.val.y_post[:64].to(DEV))
    return task, model, task.stream_x.to(DEV), task.stream_y.to(DEV), ev


def _runner(setup, name, tau=1e-9, lr=1e-3):
    task, model, sx, sy, _ = setup
    spec = arm_specs(L)[name] if name in arm_specs(L) else oracle_spec((2, 4))
    return Runner(spec, copy.deepcopy(model), sx, sy, lr, tau, seed=0)


def _force_on(r, t_on):
    r.gate.on, r.gate.on_since, r.gate.ema, r.gate.below = True, t_on, 1.0, 0
    if r.trigger is not None:
        r.trigger.start_episode(t_on)


def _matmul_total(r):
    return sum(r.ledger.matmul.values())


def _counted_step(r, t):
    before, solve0 = _matmul_total(r), r.unverified_solve
    counted, _, info = F.count_matmuls(lambda: r.step(t, operating=True))
    charged = _matmul_total(r) - before - (r.unverified_solve - solve0)
    return counted, charged, info


EXPECTED_BACKWARD = {"A": lambda r: range(1, L + 1), "B": lambda r: range(1, L + 1), "F1": lambda r: (L,),
                     "F2": lambda r: (L - 1, L), "C": lambda r: (2, 4),
                     "D": lambda r: r.exact, "D-once": lambda r: r.exact, "D-k3": lambda r: r.exact,
                     "E-hybrid": lambda r: r.exact}


@pytest.mark.parametrize("name", [n for n in arm_specs(L) if n != "none"] + ["C"])
def test_each_arm_charges_exactly_what_it_computes(setup, name):
    """Probe step and a plain step: FlopCounterMode total = shared forward + ledger matmul charges
    (ridge solves excluded: FlopCounterMode does not count them). Backward charged = the arm's
    expected backward only; local-credit arms (E-lin, E-dfa, E-gate) have none."""
    r = _runner(setup, name)
    t0 = 160
    for t in range(t0):
        r.step(t, operating=False)
    _force_on(r, t0 - 15)                      # first probe due at t0
    n = r.n
    for t in (t0, t0 + 1):
        bw0 = r.ledger.matmul["backward_full"] + r.ledger.matmul["backward_partial"]
        counted, charged, info = _counted_step(r, t)
        assert info.updated
        assert counted == n * F.forward(r.dims) + charged, (name, t)
        bw = r.ledger.matmul["backward_full"] + r.ledger.matmul["backward_partial"] - bw0
        key = name if name in EXPECTED_BACKWARD else ("C" if name.startswith("C") else None)
        exp = n * F.partial_backward(r.dims, list(EXPECTED_BACKWARD[key](r))) if key and list(EXPECTED_BACKWARD[key](r)) else 0
        assert bw == exp, (name, t, bw, exp)
        if name in ("E-lin", "E-dfa", "E-gate", "E-lin-once", "E-lin-k3", "E-lin-I50"):
            assert bw == 0 and r.exact == []
    assert all(p.grad is None for p in r.model.parameters())


def test_head_only_elin_equals_f1(setup):
    a, b = _runner(setup, "E-lin", lr=1e-2), _runner(setup, "F1", lr=1e-2)
    for r in (a, b):
        _force_on(r, 150)
    a.trigger.pending_initial, a.trigger.last = False, 159
    a.exact, a.local = [], [L]
    a.step(160, operating=True)
    b.step(160, operating=True)
    for pa, pb in zip(a.model.parameters(), b.model.parameters()):
        torch.testing.assert_close(pa, pb, rtol=1e-5, atol=1e-7)


def test_no_updates_before_t0_and_equal_data_access(setup):
    task, model, sx, sy, ev = setup
    obs, ref = {}, [p.detach().clone() for p in model.parameters()]
    for name in ("A", "B", "D", "E-lin", "E-hybrid", "F2"):
        r = _runner(setup, name, tau=0.5)
        for t in range(150):
            assert not r.step(t, operating=False).updated
        assert all(torch.equal(p, q) for p, q in zip(r.model.parameters(), ref))
        assert r.ledger.data["optimizer_steps"] == 0 and r.ledger.total() == 0
        obs[name] = r.ledger.data["observations"]
    assert len(set(obs.values())) == 1


def test_d_cost_and_selection():
    dims = [4, 8, 8, 8, 2]
    lin = lambda a, b: 2 * a * b  # noqa: E731
    assert d_cost(dims, 4, []) == lin(8, 2)
    assert d_cost(dims, 2, []) == lin(8, 8) + lin(8, 8) + lin(8, 2)           # wgrad(2) + igrad(3), igrad(4)
    assert d_cost(dims, 2, [4]) == lin(8, 8) + lin(8, 2) + lin(8, 8)          # extend 4 -> 2: igrad(3), igrad(4) + wgrad(2)
    assert d_cost(dims, 1, [3]) == lin(8, 8) + lin(8, 8) + lin(4, 8)          # igrad(2), igrad(3) + wgrad(1)
    assert d_cost(dims, 4, [2]) == lin(8, 2)                                  # above s: weight-grad only
    norms = {1: 1.0, 2: 1.0, 3: 50.0, 4: 1.0}
    S = select_layers(norms, lambda l, S: 1.0, 4, rho=0.8, k_max=2)
    assert S == [3]                                                           # 50/53 ≥ 0.8 after one pick
    S = select_layers({1: 1, 2: 1, 3: 1, 4: 1}, lambda l, S: l, 4, rho=0.8, k_max=2)
    assert S == [1, 2]                                                        # cheapest first, capped at 2


def test_hybrid_split_rule():
    assert hybrid_split([2, 4], {2: 0.9, 4: 0.8}, L=6) == ([], [2, 4])        # none fails: pure E-lin
    assert hybrid_split([2, 4], {2: 0.5, 4: 0.9}, L=6) == ([2, 4], [])        # lowest fails: pure D
    assert hybrid_split([2, 4], {2: 0.9, 4: 0.5}, L=6) == ([4], [2])          # ridge below s_exact only
    assert hybrid_split([1, 3, 5], {1: 0.9, 3: 0.2, 5: 0.95}, L=6) == ([3, 5], [1])
    assert hybrid_split([2, 6], {2: 0.9}, L=6) == ([], [2, 6])                # head always qualifies


def test_oracle_subsets():
    assert len(oracle_subsets(6)) == 63 and len(oracle_subsets(8)) == 36
    assert (1, 3, 6) in oracle_subsets(6) and (2, 3, 4) in oracle_subsets(8) and (1, 3) not in oracle_subsets(8)


def test_recovery_rule():
    ev = [{"k": 25 * i, "val_mse": v} for i, v in enumerate([5, 1, 5, 1, 1, 1, 5])]
    assert recovery(ev, tau=1.0) == {"recovered": True, "index": 3, "step": 75}
    assert not recovery(ev[:5], tau=1.0)["recovered"]


@pytest.mark.parametrize("name", ["none", "A", "B", "F1", "D", "D-once", "E-lin", "E-lin-I50", "E-dfa",
                                  "E-hybrid", "E-gate"])
def test_run_arm_smoke(setup, name):
    task, model, sx, sy, ev = setup
    recs = []

    class Log:
        def log(self, r):
            recs.append(r)

    s = run_arm(arm_specs(L)[name], copy.deepcopy(model), sx, sy, t0=150, T_max=200, lr=1e-3, tau=0.05,
                seed=0, ev=ev, logger=Log(), runner_kw={"gate_cfg": None}, mse_ref=0.01)
    assert set(s["q"]) == {"0.5", "0.8", "0.9"}
    for q, v in s["q"].items():
        assert v["level"] == pytest.approx(0.01 + (1 - float(q)) * (s["mse_t0"] - 0.01))
        assert v["recovered"] == (v["flops"] is not None)
    if name == "E-hybrid" and s["probes"]:
        dec = s["probes"][0]["hybrid_decisions"]
        assert all(d["assign"] in ("ridge", "exact", "head") for d in dec.values())
        assert isinstance(s["hybrid_flips"], dict)
    assert s["observations"] == 350 * 16
    assert len([r for r in recs if r["type"] == "eval"]) == 200 // 25 + 1
    if name == "none":
        assert s["total_at_end"] == 0 and s["n_updates"] == 0
    if name in ("E-lin", "E-dfa", "E-gate") and s["n_probes"]:
        assert any(r["type"] == "fresh_fit" for r in recs)
        assert s["ledger"]["by_component"]["backward_partial"] == 0
        assert s["ledger"]["by_component"]["backward_full"] == 0
    assert s["ledger"]["total"] == pytest.approx(sum(s["ledger"]["by_component"].values()))


def test_grid_rule_extends_at_edges_up_to_five():
    from alca.arms import grid_rule
    seen = []

    def ev(target):
        def f(lr):
            seen.append(lr)
            return (abs(__import__("math").log10(lr) - target),), None
        return f
    g = grid_rule(ev(-2.0), [10 ** -2.5, 1e-2, 10 ** -1.5])           # interior: no extension
    assert len(g["grid"]) == 3 and g["best"] == 1e-2 and not g["best_at_edge"]
    g = grid_rule(ev(-4.0), [10 ** -2.5, 1e-2, 10 ** -1.5])           # keeps extending down, stops at 5
    assert len(g["grid"]) == 5 and g["best"] == min(g["grid"]) and g["best_at_edge"]
    g = grid_rule(ev(-1.0), [10 ** -2.5, 1e-2, 10 ** -1.5])           # extend up once, then interior
    assert g["grid"][-1] > 10 ** -1.5 and not g["best_at_edge"] or len(g["grid"]) == 5


def test_grid_rule_multi_and_divergence_censoring(setup):
    from alca.arms import grid_rule_multi
    import math
    f = lambda lr: ({"a": (abs(math.log10(lr) + 2.0),), "b": (abs(math.log10(lr) + 4.0),)}, None)  # noqa: E731
    g = grid_rule_multi(f, [10 ** -2.5, 1e-2, 10 ** -1.5], ["a", "b"])
    assert g["best"]["a"] == 1e-2 and len(g["grid"]) == 5 and g["best"]["b"] == min(g["grid"])
    task, model, sx, sy, ev = setup
    s = run_arm(arm_specs(L)["A"], copy.deepcopy(model), sx, sy, t0=150, T_max=200, lr=1e3, tau=0.05,
                seed=0, ev=ev, mse_ref=1e9)                   # every level trivially met, but lr diverges
    assert s["diverged_at"] is not None and not any(v["recovered"] for v in s["q"].values())
    assert s["final"]["val_mse"] == math.inf
