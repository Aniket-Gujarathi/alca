# PLAN — ALCA: Amortized Local Credit Assignment for Efficient Adaptation under Concept Shift

## 0. Purpose (read first)

**Research question.** After a network is trained, can expensive global credit information (an occasional full backward pass) be reused so that later adaptation updates are cheap and local, without hurting adaptation or retention?

**Scope.** This covers the cost of *continued learning after initial training* only. It does not cover pretraining cost or inference latency.

**Hypothesis being tested.** Under a localized concept shift in a structured task, a network that (1) detects the shift, (2) uses an occasional global probe to select layers and fit a credit predictor, and (3) adapts those layers with *predicted* local credit can reach adaptation and retention comparable to backprop, using fewer learning FLOPs. The gap should widen as model size grows.

**What would falsify it.**
- The h-conditioned credit predictor's held-out cosine with the true credit is no better than a fixed random feedback (DFA) baseline, or
- The predictor costs as much as the downstream backward pass it replaces, or
- Arm E needs more total learning FLOPs to recover than arm F (last-k exact) or arm B (gated backprop).

---

## 1. Ground rules for Claude Code
(These are repeated in `CLAUDE.md`, which Claude Code loads automatically.)

1. **Inspect before writing.** Check the environment first: Python version, `torch` version, CUDA availability, GPU name, and whether `numpy`, `matplotlib`, `pytest` are installed. Report what you find.
2. **Do not install anything, download anything, or run git commit/push without asking me first.**
3. **One milestone at a time.** Each milestone ends with tests plus a short report. **Stop and wait for my review** before starting the next one.
4. **Never claim a test passed or a result exists unless you ran it and show the actual output.** If something fails, say so and show the error.
5. **Keep it simple.** Plain PyTorch, dataclass configs plus argparse, JSON/JSONL logs. No Lightning, Hydra, W&B, or new abstractions unless I ask. Small files, no premature generality.
6. **Reproducibility.** Every run sets seeds and writes `config.json` and `metrics.jsonl` to `results/<run_name>/`.
7. **Hardware.** RTX 5060 Ti 16 GB VRAM, 16 GB system RAM, Ubuntu. Keep data on the GPU; everything here is small. A Blackwell GPU needs a recent CUDA build of PyTorch, so verify `torch.cuda.is_available()` and run a matmul on the GPU in Milestone 0. If it fails, stop and report; don't try to fix drivers.
8. **Ambiguity.** If a design choice here is ambiguous, pick the simplest option, state it explicitly in your report, and continue. Ask only if the choice would change the conclusions.

---

## 2. Repository layout

```
alca/
  README.md
  pyproject.toml            # minimal, or skip if not needed
  src/alca/
    __init__.py
    config.py               # dataclasses for all configs
    utils.py                # seeding, device, logging (jsonl), timers
    tasks.py                # teacher generators, concept shift, streams, diagnostics
    models.py               # student MLP with activation capture
    credit.py               # exact per-sample credit δ_l, downstream Jacobian utilities
    predictors.py           # DFA, linear-ridge, h-conditioned credit predictors
    flops.py                # analytic FLOP accounting + validation vs FlopCounterMode
    controller.py           # event gate (shift detection), probe trigger, layer selection
    arms.py                 # adaptation arms A–F
    metrics.py              # recovery, retention, cosine, cost summaries
  scripts/
    00_env_check.py
    01_pretrain.py
    02_credit_diagnostic.py
    03_run_adaptation.py
    04_sweep.py
    05_plot.py
  tests/
    test_tasks.py
    test_models.py
    test_credit.py
    test_flops.py
    test_arms.py
  results/
    runs/                   # gitignored: raw run outputs
    summaries/              # committed: small JSON summaries
    plots/                  # committed: final figures
  checkpoints/              # gitignored
```

---

## 3. Definitions (implement exactly; deviations must be reported)

### 3.1 Notation
- Student MLP: `h_0 = x`, `a_l = W_l h_{l-1} + b_l`, `h_l = relu(a_l)` for l = 1..L−1, output `ŷ = W_L h_{L-1} + b_L` (linear head).
- **Two loss conventions, used for different purposes:**
  - *Credit extraction:* `L_sum = Σ_i ½‖ŷ_i − y_i‖²`. Because it's a sum, `autograd.grad(L_sum, h_l)` returns per-sample δ directly.
  - *All parameter updates (every arm):* `L_mean = L_sum / n`. Exact and approximate updates must both equal the gradient of L_mean, so learning rates mean the same thing across arms.
- Output residual: `e_i = ŷ_i − y_i ∈ R^{d_out}`.
- **Exact credit at layer l:** `δ_l,i = ∂L/∂h_l,i` (gradient w.r.t. the *post-activation* h_l). Because L is a sum over samples, `torch.autograd.grad(L, h_l)` returns all per-sample δ in one backward pass.
- Identity to verify in tests: `δ_l,i = J_l(h_l,i)ᵀ e_i`, where `J_l = ∂ŷ/∂h_l`.

### 3.2 Local update rule for layer l (given any credit estimate δ̂ for h_l)
```
g_a  = δ̂ ⊙ relu'(a_l)              # local, exact
ΔW_l = −η · g_aᵀ h_{l−1} / n         # outer product, no downstream backward
Δb_l = −η · mean(g_a)
```
With exact δ, this equals `−η ∇_{W_l} L_mean`. Add a test that checks this. For the output layer L the exact credit is e itself, which is always local.

Predicted parameter gradient: `ĝ_{W_l} = (δ̂ ⊙ relu'(a_l))ᵀ h_{l−1} / n`.

### 3.3 Teacher tasks (in `tasks.py`)
Inputs: `x = [x_A, x_B, x_C]`, each of dim `d_in` (default 16), x ~ N(0, I).
Component teachers `f_k`: fixed random 2-layer tanh MLPs, `R^{d_in} → R^{m}` (default m = 16).
The output dim `d_out` is configurable: {1, 16, 64}.

Three difficulty rungs:
- **Rung 2, additive:** `y = Σ_k U_k f_k(x_k)`, with U_k fixed random `d_out × m`.
- **Rung 3, compositional:** `y = g([f_A(x_A), f_B(x_B), f_C(x_C)])`, where g is a fixed random 2-layer tanh MLP. Option `overlap=p`: x_B shares a fraction p of its dims with x_A.
- **Rung 4, deep compositional:** `y = h(g([f_A(x_A), f_B(x_B), f_C(x_C)]))`, with g and h fixed random 2-layer tanh MLPs. This is rung 3 with a deeper downstream stack, so the change in f_B must be credited through more nonlinear stages. Components A, B and C exist, so retention is defined the same way as in rung 3.

**Concept shift:** `f_B → f_B'`. Re-sample a fraction ρ ∈ {0.25, 0.5, 1.0} of f_B's weights (default 1.0), and keep everything else fixed. The input distribution is unchanged (pure concept shift).

**Stream:** online batches of size `n` (default 16). `T_pre` steps (default 500) before the shift, then the shift at `t0`, then up to `T_max` steps (default 5000) after it.

**Replay buffer:** a FIFO buffer holding the last `M` observed stream samples (default M = 1024), shared by all arms. Probe batches, predictor fitting, and any replay draw **only** from this buffer. At time t, a probe needing n_p post-shift samples must wait until the buffer holds that many post-shift samples; otherwise it uses what's available, logs the actual n_p, and is not allowed to fetch new data. Any arm may replay from the buffer. Log sample reuse for every arm.

**Data splits (strict):**
- *Stream / buffer:* the only data used for learning, probes and predictor fitting.
- *Validation set* (default 2048, pre- and post-shift targets): used for learning-rate tuning, controller thresholds, and the recovery-based stopping rule.
- *Final test set* (default 4096): reporting only. Nothing in the algorithm or the tuning may read it.

**Retention diagnostic (finite-difference response):** for component k ∈ {A, C}, sample pairs that differ only in x_k:
```
R_k = E ‖ [ŷ(x_k¹, rest) − ŷ(x_k², rest)] − [y'(x_k¹, rest) − y'(x_k², rest)] ‖²
```
where y' is the post-shift teacher. This measures whether the student's dependence on unaffected components is correct. Report it both normalized and raw. In rung 2 it isolates A and C exactly; in rungs 3 and 4 it's a proxy (document this).

### 3.4 Recovery criterion
The post-shift task may be harder for this architecture than the pre-shift one, so the threshold is set from a reference model:
- **Reference:** for each (rung, L, w, d_out, seed), take the pretrained checkpoint and run full-backprop Adam on fresh post-shift samples for a long budget (default 20k steps) until validation MSE plateaus. Call the result `MSE_post_ref`. This is offline calibration only.
- `τ = 1.2 × MSE_post_ref`. Report `MSE_pre`, `MSE_post_ref`, and their ratio.
- `steps_to_recover` = the first post-shift step at which post-shift **validation** MSE ≤ τ, sustained for 3 consecutive evaluations (evaluate every 25 steps). Censored if not reached within `T_max`. Report the final-test MSE at that step.
- Evaluation passes are diagnostics and are not counted as learning cost; all arms use the same evaluation schedule.

---

## 4. Milestones

### Milestone 0 — Environment check and scaffolding
- `scripts/00_env_check.py`: prints the Python, torch, and CUDA versions, the GPU name, and VRAM; runs a 4096² matmul on the GPU and times it; checks whether `torch.func` and `torch.utils.flop_counter.FlopCounterMode` are importable.
- Create the repo skeleton, `config.py`, and `utils.py` (seeding, a JSONL logger, a CUDA-synchronized timer, peak-memory reset/read).
- **Done when:** the env check runs and its output is shown to me. Stop.

### Milestone 1 — Tasks
- Implement the three rungs, the concept shift, the stream, the test sets, and the retention pairs.
- Tests (`test_tasks.py`):
  - Determinism: same seed gives identical data.
  - The shift changes outputs only through B: in rung 2, the contributions of A and C are bit-identical before and after the shift.
  - Rung 2: the teacher's finite-difference response to x_A is identical before and after the shift.
  - Shapes for all d_out values.
- **Done when:** the tests pass (show the output). Report the teacher output variance per rung so loss scales are interpretable. Stop.

### Milestone 2 — Student model and pretraining
- `models.py`: an MLP with configurable depth L ∈ {4, 6, 8} and width w ∈ {128, 256, 512, 1024}, plus a `forward(x, capture=True)` that returns all `a_l` and `h_l`.
- `01_pretrain.py`: train on the pre-shift task with Adam until the test MSE plateaus. Save checkpoints for the grid {rung} × {L} × {w} × {d_out} × {seed}. Start with only rung 3, L = 6, w ∈ {128, 512}, d_out ∈ {1, 16}, and 2 seeds. Expand later.
- Tests: the model overfits 64 samples to near-zero loss; capture returns the correct shapes.
- **Done when:** a pretraining table (config → final pre-shift test MSE, wall-clock) is shown. Stop.

### Milestone 3 — Credit diagnostic ⟵ **DECISION GATE 1**
This is the cheapest test of the core mechanism. Do it before building any adaptation arms.

`credit.py`:
- Per-sample exact δ_l for all hidden layers via a single `autograd.grad`.
- Test: δ_l matches `J_lᵀ e` computed with `torch.func.jacrev` on a few samples (tolerance 1e-5).

`predictors.py`: each predictor maps (h_l, e) → δ̂_l and is fit on a **probe batch** (default n_p = 256) of post-shift samples, using the **pretrained, not-yet-adapted** network. (Milestone 3 is an offline diagnostic, so it may draw fresh samples. The operating arms in Milestone 5 must use the replay buffer.)
1. **DFA:** a fixed random `B ∈ R^{d_out × d_l}` (Gaussian, scaled), giving `δ̂ = e B`. Not fit; this is the floor.
2. **Linear ridge:** `B = (EᵀE + λI)⁻¹ Eᵀ D` with `E ∈ R^{n_p × d_out}` and `D ∈ R^{n_p × d_l}`, giving `δ̂ = e B`. Choose λ by a held-out split. Note: with d_out = 1 this is a fixed direction scaled by e. That is expected and is a result, not a bug.
3. **Gated-linear (h-conditioned, cheap):** `δ̂ = (e B) ⊙ m_φ(h_l)`, with `m_φ` = a small MLP from h_l to sigmoid gates in R^{d_l}.
4. **MLP-conditioned:** `δ̂ = M_φ([h_l, e])`, a small MLP. Size its hidden layer so its forward FLOPs are ≤ 25% of the downstream backward FLOPs from layer l. Report the ratio.

Fit predictors 3 and 4 with a loss of `(1 − cos(δ̂, δ)) + β·‖δ̂ − δ‖²/‖δ‖²` (default β = 0.1), using Adam for a fixed number of steps on the probe batch. Report the fitting FLOPs.

`02_credit_diagnostic.py` reports, for each config and each hidden layer l:
- Held-out **per-sample cosine** cos(δ̂_l, δ_l): median, IQR, and mean, on 2048 post-shift samples not in the probe batch.
- Also cos(mean-direction) as a trivial reference.
- **Parameter-gradient quality, which matters more than credit cosine.** On held-out batches of size n = 16 and n = 256:
  - `cos(ĝ_{W_l}, g_{W_l})`, with g from L_mean and ĝ as defined in §3.2
  - relative magnitude error `‖ĝ‖/‖g‖ − 1`
  - **one-step loss reduction:** apply a single update to layer l only, with ĝ and with g separately (same η, or each with its own best η from a small line search, reported both ways), and measure the change in validation loss
  - loss reduction per learning FLOP
  A predictor with good per-sample δ cosine can still give poor updates (magnitude errors, masking, averaging over the batch), and vice versa. Report both.
- Predictor forward FLOPs vs. downstream backward FLOPs from layer l.
- **Staleness test (hypothesis, not an expectation):** adapt layer l with *exact* gradients for k ∈ {0, 25, 100, 400} steps while freezing the layers above l, then re-measure the predictor's δ cosine and parameter-gradient cosine without refitting. The function h_l → J_l is unchanged when the upper layers are frozen, but h_l's distribution moves, so the predictor's accuracy on the new activations is a generalization question. Report whether it holds.
- **Numerical safety:** use a small ε in all cosine and normalized-error denominators, and log the number of near-zero-norm samples excluded.
- Repeat the staleness test with the *upper* layers also adapting, to measure how quickly the predictors go stale.

Outputs: a table plus plots of cosine vs. layer depth for each predictor, for d_out = 1 vs. 16 and w = 128 vs. 512.

**Gate 1 (report to me, then stop):**
- Does the conditioned predictor's held-out cosine clearly beat linear and DFA at mid and deep layers?
- Is its cost a clear fraction of the downstream backward it replaces?
- Recommend which E variants (if any) are worth running. Regardless of the outcome, Milestones 4–5 still run arms A, B, C, D, F, because they answer the temporal- and spatial-sparsity questions independently.

### Milestone 4 — FLOP and cost accounting
`flops.py`: analytic per-sample counts for an MLP.
- Forward for a linear layer `d_in → d_out`: `2·d_in·d_out`.
- Backward: input-gradient `2·d_in·d_out` (needed only if a layer below requires a gradient), weight-gradient `2·d_in·d_out` (only for layers being updated).
- Elementwise ops: count separately and report, but they can be ignored in totals if < 1%.
- Account for:
  - selection probe cost
  - credit-predictor fit cost
  - predictor inference cost
  - local update cost
  - partial backward cost
- **Forward passes:** exclude *only* the single ordinary inference forward pass on each online batch, which every arm shares. Count every other forward pass as learning cost: probe forwards, forwards on replayed samples, forwards done while fitting the predictor, and any re-forward after an update. Report the excluded inference FLOPs separately.
- Validate the analytic counts against `torch.utils.flop_counter.FlopCounterMode` on several configs, both full and partial backward. Agreement should be within 5% for matmul FLOPs.
- **Partial-backward implementation:** set `requires_grad=False` on the parameters of unselected layers and make sure the input does not require a gradient. Autograd then propagates from the output down to the **lowest-index selected layer** (the one closest to the input) and stops there. Its cost covers input-gradients for every layer above that one, plus weight-gradients for the selected layers only. Verify with FlopCounterMode that the backward really is truncated.
- Also measure wall-clock time (CUDA-synchronized) and peak memory per arm step.
- **Done when:** `test_flops.py` passes (show the output) and a validation table is shown. Stop.

### Milestone 5 — Adaptation arms (one config first) ⟵ **DECISION GATE 2**
All arms start from the same pretrained checkpoint, see the same stream, and use SGD (lr tuned per arm on a small grid, with the grid reported). Online batch size n = 16.

| Arm | Mechanism | Learning cost per update |
|---|---|---|
| A | Full backprop on every batch | full backward |
| B | Event-gated full backprop | full backward, only on gate-on steps |
| C | Oracle layer subset, exact gradients | partial backward down to the lowest-index oracle layer |
| D | Probe-selected layers, exact gradients | probe + partial backward |
| E-lin / E-gate / E-mlp / E-dfa | Probe-selected layers, *predicted* local credit (§3.2) | probe + predictor fit + predictor inference + local update |
| F | Last-k layers exact (truncated backprop), k ∈ {1, 2} | partial backward through the top k layers only |

Details:
- **Probe data:** every probe and predictor fit draws only from the replay buffer (§3.3), never from future stream samples.
- **Event gate (`controller.py`):** maintain an EMA mean and variance of the online batch loss (stream data, not test data) during the pre-shift period. Gate on when `loss > μ + kσ` (k = 3), or use CUSUM (choose one and report which). Gate off after recovery is sustained. Log false triggers before t0 and detection delay after t0. Arms B–E all use the same gate.
- **Layer selection (D, E):** one probe (full backward on a probe batch, n_p = 256). Score each layer by `‖∇_{W_l} L‖² / weight-grad cost_l`, then select greedily until the selected layers cover a fraction ρ_sel (default 0.8) of the total `‖∇L‖²`, capped at k_max layers. Log the selected set.
- **Oracle (C):** offline only, an optimistic reference, not a deployable method. Find the layer subset with the lowest learning FLOPs-to-recover. For L ≤ 6, enumerate **all** non-empty subsets of the trainable layers. For L > 6, search only contiguous blocks and single layers, and label the result a **restricted oracle**. Report the search space and the total search cost separately; neither counts as an operating cost.
- **Probe trigger for E (refresh):** re-probe and refit when (a) the loss EMA slope over the last W steps is ≥ 0 while still above τ (a stall), or (b) a max interval is reached (default 500 steps). Count every probe in the cost. Optional spot-check variant: an exact δ on 8 samples every S steps, with its cost counted, re-probing when cosine falls below c_min.
- **Multiple selected layers in E:** layers are updated simultaneously from the same forward pass. Note that updating an upper selected layer makes the lower layers' predictors stale. Log cosine (diagnostic-only exact δ on a small held-out batch, cost **excluded** from the algorithm's budget and logged separately) every 25 steps.

Per-run metrics (to `metrics.jsonl`):
- **Data access:** environmental observations consumed, unique samples used for learning, total sample reuses (from the buffer), optimizer steps
- steps_to_recover
- learning FLOPs to recover (total and broken down by component)
- the post-shift test MSE curve
- retention R_A, R_C over time
- pre-shift false triggers and detection delay
- number of probes
- the cosine trace
- wall-clock time
- peak memory

**Single-config run:** rung 3, L = 6, w = 512, d_out = 16, 3 seeds.

**Gate 2 (report, then stop):**
- A table of all arms: FLOPs-to-recover, steps-to-recover, final retention.
- Learning curves on a log-FLOPs axis.
- Sanity checks: A recovers; the oracle C is ≤ D in cost; arm E's cosine trace behaves as the Milestone 3 results predicted.
- Flag anything that looks like a bug before running sweeps.

### Milestone 6 — Scaling sweep and plots
Two regimes for "N grows" (report them separately, because they test different claims):
- **R1, widen everything:** w ∈ {128, 256, 512, 1024}, L = 6.
- **R2, more components:** number of input components K ∈ {3, 6, 12}, width scaled ∝ K, with the shift still on one component.

Also run: L ∈ {4, 8} at w = 512; rungs 2 and 4 at one size; d_out ∈ {1, 16, 64}. Use ≥ 5 seeds for the main R1 sweep. Estimate runtime first and tell me before launching anything longer than about 2 hours.

Plots (`05_plot.py`), each with seed-variance bands:
1. Learning FLOPs-to-recover vs. N (log-log), one line per arm, with the oracle as a reference.
2. Retention (R_A, R_C) at recovery vs. N per arm.
3. Held-out credit cosine vs. layer depth, per predictor and per d_out.
4. Cosine decay vs. steps since the last probe.
5. Pareto plot: learning FLOPs vs. final post-shift MSE, per arm.
6. Wall-clock time and peak memory vs. N per arm.

**Do not fit or report a scaling exponent as a headline.** Show the curves. With roughly one decade of N, any exponent is descriptive only.

**Done when:** the plots and a short written summary (what held, what failed, what's uncertain) are produced. Stop.

### Milestone 7 (later; only if I ask) — Recurring shifts and persistence
Alternate B → B' → B → B'' and measure whether re-adaptation to a previously seen regime is cheaper than the first time, i.e., whether the knowledge persisted.

---

## 5. Things to avoid
- Don't count diagnostic exact-δ computations in an arm's operating cost; log them separately.
- Don't compare arms at different learning-rate tuning budgets; use the same grid size for every arm.
- Don't read anything into DFA beating linear-ridge when d_out = 1; both are rank-1 in that case.
- Don't claim "sparse backward" for arm D; it's a partial backward. Only arm E avoids downstream backward.
- Don't silently change definitions in §3 to make a result look better. Changes are allowed, but report them.
- Don't add structural plasticity, metaplasticity, multi-agent setups, or foundation models. They're out of scope.

---

## 5b. Experimental validity requirements

1. All arms start from the identical pretrained checkpoint and receive the same chronological observation stream (same seed, so the samples are identical).
2. Probe and fitting data come only from previously observed samples in the shared replay buffer. No arm gets privileged future samples.
3. Learning, validation and final test data are strictly separate. No controller, recovery rule, predictor fit, or hyperparameter choice may read final-test results.
4. Learning cost includes every forward pass beyond the shared inference forward, plus all gradient probes, predictor fitting and inference, selection operations, and parameter updates.
5. Exact and approximate updates use the same loss normalization (L_mean) and learning-rate convention, and the same lr-grid size per arm.
6. Measure activation-credit alignment *and* parameter-gradient alignment, relative magnitude error, and the actual loss reduction from a controlled update.
7. Guard every cosine and normalized error against zero norms.
8. Don't assume a frozen downstream network keeps a learned predictor accurate on shifting activations. Test it.
9. The oracle is an optimistic reference. State its search space and report its search cost separately.
10. Before any sweep, verify that cost differences aren't caused by unequal data access, evaluation frequency, optimizer settings, or hidden backward passes. Use FlopCounterMode to confirm there are no unexpected backward ops in arms E and F.
11. Report only claims this experiment supports. A positive result is not evidence of general neural plasticity, foundation-model scalability, or biological plausibility.

## 6. First prompt to give Claude Code

> Read `CLAUDE.md` and `PLAN.md` fully, including §5b. Before implementing anything, list any mathematical inconsistencies, ambiguous definitions, or reproducibility issues you find, and say how you'd resolve each one. Don't expand the research scope. Then do Milestone 0 only: inspect my environment, report what's installed and what's missing (don't install anything), create the repo skeleton, and run `00_env_check.py`. Show the actual output, then stop and wait for my review.
