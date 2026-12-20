"""Event gate and probe trigger (PLAN.md §M5; §7 #1, #2, #15, #20; M5 plan decisions §7 #43).

The controller sees only online batch MSEs (measured before the update) and its own gate-on time.
t0 is never passed in; `operating` (t ≥ t0) only says whether updates are allowed (§7 #2).
"""
from __future__ import annotations

import math
import statistics
from dataclasses import dataclass


@dataclass
class GateConfig:
    warmup: int = 100        # batches used to initialise μ, σ² (also the re-warm-up after gate-off)
    beta_stat: float = 0.99  # EMA rate of μ, σ² of log(batch MSE), updated only while the gate is off
    k_sigma: float = 3.0
    beta_mse: float = 0.9    # EMA of online batch MSE (gate-off rule and stall trigger)
    off_window: int = 50     # gate off once the MSE EMA has been ≤ τ for this many consecutive steps


class Gate:
    """Gate on when log(batch MSE) > μ + 3σ (log of L_mean differs by a constant, so the rule is the
    same). μ, σ² are initialised from `warmup` batches, then tracked by EMA while the gate is off;
    the exceeding batch itself is not absorbed. Before operation an exceedance is logged as a false
    trigger and the gate stays off. Gate off when the batch-MSE EMA is ≤ τ for `off_window`
    consecutive steps; then μ, σ² are re-estimated over `warmup` batches with no triggers."""

    def __init__(self, tau: float, cfg: GateConfig | None = None):
        self.tau, self.cfg = tau, cfg or GateConfig()
        self.on = False
        self.mu = self.var = None
        self._warm: list[float] = []
        self.ema = None
        self.below = 0
        self.on_since = None
        self.events: list[tuple[str, int]] = []

    def threshold(self) -> float:
        return self.mu + self.cfg.k_sigma * math.sqrt(self.var)

    def observe(self, t: int, batch_mse: float, operating: bool) -> str | None:
        """Feed step t's pre-update batch MSE. Returns 'on', 'off', 'false_trigger' or None."""
        c = self.cfg
        v = math.log(max(batch_mse, 1e-30))
        self.ema = batch_mse if self.ema is None else c.beta_mse * self.ema + (1 - c.beta_mse) * batch_mse
        if self.on:
            self.below = self.below + 1 if self.ema <= self.tau else 0
            if self.below >= c.off_window:
                self.on, self.mu, self.var, self._warm = False, None, None, []
                self.events.append(("off", t))
                return "off"
            return None
        if self.mu is None:                      # (re-)warm-up: collect, never trigger
            self._warm.append(v)
            if len(self._warm) >= c.warmup:
                self.mu = statistics.fmean(self._warm)
                self.var = statistics.pvariance(self._warm, self.mu)
            return None
        if v > self.threshold():
            if operating:
                self.on, self.ema, self.below, self.on_since = True, batch_mse, 0, t
                self.events.append(("on", t))
                return "on"
            self.events.append(("false_trigger", t))
            return "false_trigger"
        d = v - self.mu
        self.mu += (1 - c.beta_stat) * d
        self.var = c.beta_stat * (self.var + (1 - c.beta_stat) * d * d)
        return None


def ls_slope(ys) -> float:
    """Least-squares slope of ys against 0..n−1."""
    n = len(ys)
    xm, ym = (n - 1) / 2, sum(ys) / n
    return sum((i - xm) * (y - ym) for i, y in enumerate(ys)) / sum((i - xm) ** 2 for i in range(n))


class ProbeTrigger:
    """When D/E arms probe. mode:
    - 'adaptive': first probe of each gate episode, then re-probe on a stall (least-squares slope
      of the MSE EMA over the last W steps ≥ 0 while the EMA > τ; at least W steps after the last
      probe) or when max_interval steps have passed since the last probe.
    - 'fixed': first probe of each episode, then every `interval` steps.
    - 'once': a single probe at the first gate-on; never again (later episodes reuse it).
    The first probe of an episode waits until n_p samples have been observed since gate-on
    (the gate-on batch included); no updates while waiting (§7 #15)."""

    def __init__(self, mode: str, tau: float, interval: int = 0, W: int = 100, max_interval: int = 500,
                 n_p: int = 256, batch: int = 16):
        if mode not in ("adaptive", "fixed", "once") or (mode == "fixed" and interval < 1):
            raise ValueError(mode)
        self.mode, self.tau, self.interval, self.W, self.max_interval = mode, tau, interval, W, max_interval
        self.n_p, self.batch = n_p, batch
        self.t_on = None
        self.last = None
        self.pending_initial = False
        self.n_probes = 0
        self.hist: list[float] = []

    def start_episode(self, t_on: int):
        self.t_on = t_on
        self.pending_initial = not (self.mode == "once" and self.n_probes > 0)

    def decide(self, t: int, ema: float) -> str | None:
        """Called on every gate-on step before the update: 'probe', 'wait' or None."""
        self.hist.append(ema)
        if self.pending_initial:
            return "probe" if (t - self.t_on + 1) * self.batch >= self.n_p else "wait"
        if self.mode == "once":
            return None
        since = t - self.last
        if self.mode == "fixed":
            return "probe" if since >= self.interval else None
        if since >= self.max_interval:
            return "probe"
        if since >= self.W and ema > self.tau and ls_slope(self.hist[-self.W:]) >= 0:
            return "probe"
        return None

    def probed(self, t: int):
        self.last, self.pending_initial, self.hist = t, False, []
        self.n_probes += 1
