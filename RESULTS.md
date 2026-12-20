# RESULTS — ALCA, milestones M3–M5

Question: after a concept shift, can occasional full-backward probes fit a cheap credit predictor, so that adaptation uses local updates on a few layers instead of the downstream backward pass, reaching comparable recovery and retention with fewer learning FLOPs? Definitions and the pre-registered criteria are in `PLAN.md` (§3, §M3–§M5, §7). Numbers below are seed medians unless stated. "Censored" = not reached within the budget.

**Bottom line.** The hypothesis is **not supported** at any recovery level in either main setting. Ridge credit is accurate on the rung-3 task, but this does not make adaptation cheaper. The selective arms lose to cheaper alternatives for three different reasons:
- **probe overhead:** one probe costs more than retraining the head alone
- **step size:** E-lin's best lr is lower than D's, so it needs more steps
- **layer choice:** the gradient-norm selection never picks the bottom layers, which an oracle shows are the cheap ones to adapt

---

## M3 / M3b — offline credit diagnostic (Gate 1)

**Rung 3** (L = 6, w ∈ {128, 512}, d_out ∈ {1, 16}; layers 1–4; seeds 0–1):
- Ridge credit is accurate: gradient cosine 0.90–0.99 at layers 2–4, and its break-even is ≤ 6 local updates.
- The conditioned predictors (gated-linear, MLP) add little:

| Gate 1 criterion | gated-linear | MLP |
|---|---|---|
| (a) beats ridge and DFA by ≥ 0.1 cosine | 2/16 | 0/16 |
| (b) one-step loss reduction ≥ 50% of exact's | 16/16 | 16/16 |
| (c) loss reduction per FLOP above exact's | 16/16 | 16/16 |
| (d) break-even before going stale | 0/16 | 0/16 |

- For (d), N_be is 2.9k–12.9k updates, against staleness horizons of at most 400 steps.
  - Gated-linear: 11 of these horizons are censored (no staleness seen within 400 steps) and 5 fail.
  - MLP: 1 censored, 15 fail.
- The M4 recount lowered the fit costs (minimum N_be 2,127) and left Gate 1 unchanged.

**Hard config** (rung 4, L = 8, teacher gain g = 3; layers 1–6):
- **Ridge degrades:** gradient cosine 0.29–0.69, mean 0.52. Jacobian variability is 0.74–3.0.
- **Gated-linear barely helps:** it beats ridge by +0.026 on average, and by ≥ 0.1 only at layer 6.
- **Gate 1:**
  - gated-linear: (a) 1/6, (b) 2/6, (c) 3/6, (d) 0/6
  - MLP: (a) 1/6, (b) 6/6, (c) 6/6, (d) 0/6
- **Control** (same architecture with g = 1): ridge cosine mean 0.90. So the degradation comes from the teacher gain, not from depth.
- **Batch-16 exact gradients are noisy here:** their cosine with the 2,048-sample gradient is only 0.13–0.73, so Gate 1 cosines understate denoising predictors. End-to-end FLOPs in M5 decide (§7 #42).

**Caveats:**
- The hard and control checkpoints were pretrained with lr decay; the rung-3 checkpoints were not.
- The MLP's one-step advantage over exact gradients at layers 1–2 on the hard config is unexplained.

## M4 — cost accounting

- Analytic FLOP counts match FlopCounterMode on 778 configurations with 0.0% error.
- Partial-backward truncation is verified, and the E-lin step runs no backward at all (444/444 cases).
- Elementwise FLOPs are included in all totals; this is conservative.
- FLOPs are the primary cost. Wall-clock times are dominated by kernel-launch overhead at these sizes and are secondary.
- `linalg.solve` FLOPs are analytic and unverified; the elementwise and Adam counts are approximate.

## M5 — online adaptation after the shift

**Setup**
- **Settings:** rung 3 (L = 6, w512, d16) and the hard config (L = 8, g = 3) are the main settings; w512 / d_out = 1 is used only for the E-gate ablation.
- **Seeds and stream:** seeds 0–2 for tuning, fresh seeds 3–4 for confirmation. T_pre = 500 steps before the shift, then T_max = 5,000; batch 16; SGD.
- **Learning rates:** each arm's lr is tuned per recovery level with the §7 #26 grid rule.
- **Recovery** (§7 #44): reaching level q means validation MSE ≤ MSE_ref + (1 − q)(MSE_t0 − MSE_ref), sustained for 3 evaluations, for q ∈ {0.5, 0.8, 0.9}.
  - This replaces the original τ = 1.2 × MSE_ref, which even full backprop (arm A) misses by 7–8× within T_max.
- **Cost:** learning FLOPs only, charged when incurred. Probes, fits, selection, predictor inference and updates are all included.

**Sanity checks** (Gate 2):
- No-update run: never recovers.
- Observations: equal across all non-diverged runs.
- Gate: detection delay 0 in every run. Pre-shift false triggers are identical across arms within a seed and are logged with their would-be cost.
- Divergence: diverged runs are censored. None diverged at a chosen lr, except E-dfa on the hard config.
- Arm A (full backprop):
  - rung 3: recovers at every q
  - hard config: recovers only at q = 0.5

### Verdicts (pre-registered criteria, §7 #43–#46)

| Setting | q | X* (best gated exact arm) | E-lin | E-hybrid | Verdict |
|---|---|---|---|---|---|
| rung 3 | 0.5 | F1 (head only) 7.0e7 | 3.2e9 | 3.7e9 | against (45× and 53× X*) |
| rung 3 | 0.8 | B (all layers) 3.4e10 | 1 of 3 seeds censored | 1 of 3 censored | against |
| rung 3 | 0.9 | B 1.4e11 | censored 3/3 | censored 3/3 | against |
| hard | 0.5 | B 5.5e10 | 2 of 3 censored | 1 of 3 censored (1.3e11) | against |
| hard | 0.8, 0.9 | B censored 3/3 | censored | censored | uninformative (budget-limited) |

**Supported up to q = none, in both settings.**
- **Confirmation seeds 3–4** (frozen lrs, reported separately):
  - Criterion 1 (recovers on all seeds) holds for E-lin and E-hybrid at q = 0.5 in both settings and at q = 0.8 on rung 3.
  - Criterion 2 (half X*'s cost, cheaper on every seed) fails everywhere.
  - Examples: rung 3 q = 0.5, E-lin 5.1e9 and 7.7e9 vs F1 1.5e8 and 1.8e8. Hard q = 0.5, E-lin 4.5e10 and 5.1e10 vs B 3.7e10 and 3.7e10.
- **Retention:** this was not the issue. On rung 3 at q = 0.5, E-lin's normalised retention damage is slightly lower than A's (R_A 0.10 vs 0.12).

### Oracle C (offline, optimistic reference)

**Search**
- **Rung 3:** all 63 layer subsets.
- **Hard config:** the 36 contiguous blocks, a restricted oracle.
- **Procedure:** searched on seed 0; the top 3 subsets per q were rerun on seeds 0–2.
- **Search cost:** 3.5e13 FLOPs per setting. This is not an operating cost.

| Setting | q | C | C FLOPs | B / C | D / C | E-lin / C | Class |
|---|---|---|---|---|---|---|---|
| rung 3 | 0.5 | {6} (= F1) | 7.0e7 | 76 | 35 | 46 | other: probe overhead |
| rung 3 | 0.8 | {1, 2}, lr 0.316 | 2.2e9 | 15 | D censored 1/3 | E-lin censored 1/3 | **selection failure** |
| rung 3 | 0.9 | {1, 2}, lr 0.316 | 1.2e10 | 11.5 | censored | censored | **selection failure** |
| hard | 0.5 | {1, 2}, lr 0.0316 | 7.6e9 | 7.3 | D censored 2/3 | E-lin censored 2/3 | **selection failure** |
| hard | 0.8, 0.9 | {1, 2} | censored 3/3 | — | — | — | uninformative (budget-limited) |

- **Rung-3 q = 0.9 plateau refuted.** Before the oracle, D, D-once, F1 and F2 were all censored at q = 0.9, which flagged a possible spatial-sparsity plateau. Since C recovers there on every seed, the selective exact arms failed because of their layer choice, not because sparse updates can't recover.
- **The oracle adapts the bottom layers.** The shift re-draws f_B, the input-side stage of the teacher.
- **D's selection never picks them.** At D's first probe on rung 3, the squared gradient norms of layers 1–2 are 0.17 and 0.68, against 7.1 at the head. A gradient-norm score therefore ranks them last, even before dividing by cost.
- C's retention is comparable to B's:

| | C | B |
|---|---|---|
| rung 3, q = 0.8 | 0.066 / 0.067 | 0.080 / 0.082 |
| hard, q = 0.5 | 0.62 / 0.65 | 0.57 / 0.60 |

  Values are normalised R_A / R_C; lower is less damage.

### Where the cost goes (seed median at the point of reaching q)

| Setting, q | Arm | Total | First probe + fit | Refresh probes + fits | Updates | Probes |
|---|---|---|---|---|---|---|
| rung 3, 0.5 (3/3 seeds) | D | 2.5e9 | 1.65e9 | 0 | 0.8e9 | 1 |
| | E-lin | 3.2e9 | 1.67e9 | 0 | 1.5e9 | 1 |
| | E-hybrid | 3.7e9 | 2.21e9 | 0 | 1.5e9 | 1 |
| rung 3, 0.8 (2/3 seeds) | D | 5.7e10 | 1.65e9 | 2.4e10 | 3.2e10 | 15.5 |
| | E-lin | 5.3e10 | 1.67e9 | 2.7e10 | 2.5e10 | 17 |
| | E-hybrid | 6.2e10 | 2.21e9 | 3.5e10 | 2.5e10 | 17 |
| hard, 0.5 (n = 1, 1, 2) | D | 1.8e11 | 2.5e9 | 6.6e10 | 1.1e11 | 28 |
| | E-lin | 5.7e10 | 2.5e9 | 3.5e10 | 2.0e10 | 15 |
| | E-hybrid | 1.2e11 | 3.0e9 | 5.5e10 | 6.0e10 | 19.5 |

Each column is a separate median, so the columns don't sum exactly.

- **Against F1:** probe overhead explains the loss. One probe costs 24× F1's entire cost to reach q = 0.5.
- **Against D:** at q = 0.5 the probe costs are equal. E-lin's best lr is 3.2e-3 against D's 1e-2, so it needs 175 steps against 100, at a similar cost per step.
- **At q = 0.8:** refresh probes are 42–57% of the total.

### Other M5 observations

- **E-hybrid:**
  - On rung 3, no selected layer ever fell below c_h = 0.7, so it ran as pure E-lin and paid extra for the held-out scoring.
  - On the hard config, layer assignments flip often between probes (up to 13 flips at layer 4 in one seed).
- **E-lin staleness:** fresh-fit gradient cosine is 0.99 on rung 3 and 0.82 on the hard config. It drops to 0.75 (rung 3) and 0.55 (hard) more than 300 steps after a probe.
- **Refresh variants** (analysis only):
  - On rung 3 at q = 0.8, refreshing every 500 steps (5.3e10) and k_max = 3 (4.2e10) recover on all seeds; adaptive E-lin does not. Neither beats B (3.4e10).
  - On the hard config no variant recovers on all seeds at q = 0.5.
- **E-dfa:** worse than E-lin everywhere. On the hard config it diverges or is censored at every lr; its best lr (3.2e-4) is still at the grid edge after 5 values.
- **E-gate ablation (w512, d_out = 1):**
  - A recovers at every q.
  - D recovers on 1 of 3 seeds, at q = 0.5 only.
  - E-lin and E-gate are censored at every q on every seed; E-lin's fresh-fit gradient cosine is 0.65.
  - No verdict: this is an ablation.
- **Diagnostic expectations not met:**
  - Hard-config E-lin fresh-fit cosines are 0.16–0.19 above M3b's per-layer ridge values. M5's fits include refresh probes on a network that is already adapting; M3b fitted only on the pretrained network.
  - A does not reach q ≥ 0.8 on the hard config.

### Caveats

- **The oracle's advantage over B is partly step size.** B diverges at lr 0.0316 on rung 3, while layers 1–2 alone tolerate 0.316. "Selection failure" here means the gradient-norm selection rule cannot find the cheap subset at its stable step size. Per-layer learning rates were not part of the protocol.
- **The oracle is optimistic.** On rung 3 at q = 0.8/0.9, C {1, 2}'s best lr is at the top of its 5-value grid, so its cost is an upper bound. C is also selected on seed 0 and by the mean over seeds.
- **Hard config at q ≥ 0.8:** this is budget-limited (5,000 steps). Nothing there says whether selective or local updates could reach it with a longer budget.
- **Checkpoints and the recovery reference:**
  - The rung-3 checkpoints weren't fully converged: the post-shift reference ends below the pre-shift MSE (ratio 0.42–0.55 on seeds 0–2). This affects all arms equally.
  - The controller's τ (the q = 0.9 level) uses offline knowledge of the reference; this is disclosed.
- **Wall-clock times:** the tuning and oracle jobs shared the GPU with each other, so measured wall-clock is not comparable across jobs.
- **Scale:** single architecture family, small MLPs, synthetic teacher. The "gap widens with model size" part of the hypothesis was not tested.

## Files

- **M5 summaries:** `results/summaries/m5_{r3,hard,d1}_{main,report}.json` and `m5_{r3,hard}_confirm.json`.
- **Reference and pretraining:** `m5_reference.json` and `m5_pretrain_*.json`.
- **Plots:** `results/plots/m5_{r3,hard,d1}_mse_vs_flops.png` (validation MSE vs cumulative learning FLOPs; the oracle is the dashed line).
- **M3 and M4:** `m3_credit.json`, `m3b_*.json`, `m4_flops_validation.json`.
- **Not committed:** raw per-run logs in `results/runs/` (gitignored).
