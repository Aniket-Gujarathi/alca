"""M5 controller: event gate and probe trigger."""
import math

import pytest

from alca.controller import Gate, GateConfig, ProbeTrigger, ls_slope

CFG = GateConfig(warmup=10, beta_stat=0.9, k_sigma=3.0, beta_mse=0.5, off_window=5)


def _noise(i):  # deterministic small multiplicative wiggle around 1.0
    return 1.0 + 0.01 * math.sin(1.7 * i)


def test_warmup_never_triggers_and_jump_triggers_only_when_operating():
    g = Gate(tau=2.0, cfg=CFG)
    for t in range(10):
        assert g.observe(t, 100.0 if t == 3 else _noise(t), operating=False) is None   # warm-up
    assert g.mu is not None
    # the warm-up spike inflates σ (threshold ≈ log 100), so test with a larger jump
    assert g.observe(10, 1e4, operating=False) == "false_trigger"
    assert not g.on
    assert g.observe(11, _noise(11), operating=True) is None
    assert g.observe(12, 1e4, operating=True) == "on"
    assert g.on and g.on_since == 12 and g.ema == 1e4


def test_exceeding_batch_not_absorbed_into_stats():
    g = Gate(tau=2.0, cfg=CFG)
    for t in range(10):
        g.observe(t, _noise(t), operating=False)
    mu, var = g.mu, g.var
    g.observe(10, 1e3, operating=False)
    assert (g.mu, g.var) == (mu, var)


def test_gate_off_after_window_then_rewarm_blocks_triggers():
    g = Gate(tau=2.0, cfg=CFG)
    for t in range(10):
        g.observe(t, _noise(t), operating=False)
    g.observe(10, 50.0, operating=True)
    t, events = 11, []
    while g.on:
        events.append(g.observe(t, 1.0, operating=True))
        t += 1
    assert events[-1] == "off"
    assert g.below == CFG.off_window and g.mu is None
    for i in range(CFG.warmup):              # re-warm-up: no trigger even on a spike
        assert g.observe(t + i, 1e3 if i == 2 else 1.0, operating=True) is None
    assert g.mu is not None


def test_ema_above_tau_resets_counter():
    g = Gate(tau=2.0, cfg=CFG)
    for t in range(10):
        g.observe(t, _noise(t), operating=False)
    g.observe(10, 50.0, operating=True)
    for t in range(11, 30):
        g.observe(t, 1.0 if t % 4 else 40.0, operating=True)   # EMA keeps jumping above τ
    assert g.on


def test_ls_slope():
    assert ls_slope([1, 2, 3, 4]) == pytest.approx(1.0)
    assert ls_slope([5, 5, 5]) == 0.0
    assert ls_slope([4, 3, 2]) == pytest.approx(-1.0)


def test_first_probe_waits_for_np_samples():
    tr = ProbeTrigger("adaptive", tau=1.0, n_p=256, batch=16)
    tr.start_episode(100)
    decisions = [tr.decide(t, 5.0) for t in range(100, 116)]
    assert decisions[:15] == ["wait"] * 15 and decisions[15] == "probe"     # 16th batch since gate-on
    tr.probed(115)
    assert tr.decide(116, 5.0) is None


def test_adaptive_stall_and_max_interval():
    tr = ProbeTrigger("adaptive", tau=1.0, W=10, max_interval=50, n_p=16, batch=16)
    tr.start_episode(0)
    assert tr.decide(0, 9.0) == "probe"
    tr.probed(0)
    out = [tr.decide(t, 9.0 - 0.1 * t) for t in range(1, 30)]                # decreasing: no stall
    assert "probe" not in out
    assert tr.decide(30, 9.0) == "probe"                                       # flat/up: stall
    tr.probed(30)
    for t in range(31, 80):
        assert tr.decide(t, 0.5) is None or t - 30 >= 50                       # EMA ≤ τ: no stall
    tr2 = ProbeTrigger("adaptive", tau=1.0, W=10, max_interval=50, n_p=16, batch=16)
    tr2.start_episode(0); tr2.decide(0, 9.0); tr2.probed(0)
    seq = [tr2.decide(t, 0.5) for t in range(1, 51)]
    assert seq[-1] == "probe" and "probe" not in seq[:-1]


def test_fixed_and_once():
    tr = ProbeTrigger("fixed", tau=1.0, interval=7, n_p=16, batch=16)
    tr.start_episode(0)
    assert tr.decide(0, 1.0) == "probe"
    tr.probed(0)
    assert [tr.decide(t, 1.0) for t in range(1, 8)][-1] == "probe"
    once = ProbeTrigger("once", tau=1.0, n_p=16, batch=16)
    once.start_episode(0)
    assert once.decide(0, 9.0) == "probe"
    once.probed(0)
    assert all(once.decide(t, 9.0) is None for t in range(1, 2000))
    once.start_episode(3000)                                                   # later episode: no probe
    assert once.decide(3000, 9.0) is None
    with pytest.raises(ValueError):
        ProbeTrigger("fixed", tau=1.0, interval=0)
