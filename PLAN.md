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
6. **Reproducibility.** Every run sets seeds and writes `config.json` and `metrics.jsonl` to `results/runs/<run_name>/`.
7. **Hardware.** RTX 5060 Ti 16 GB VRAM, 14 GiB usable system RAM, Ubuntu. Keep data on the GPU; everything here is small. A Blackwell GPU needs a recent CUDA build of PyTorch, so verify `torch.cuda.is_available()` and run a matmul on the GPU in Milestone 0. If it fails, stop and report; don't try to fix drivers.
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
- **Exact credit at layer l:** `δ_l,i = ∂L_sum/∂h_l,i` (gradient w.r.t. the *post-activation* h_l). Because L_sum is a sum over samples, `torch.autograd.grad(L_sum, h_l)` returns all per-sample δ in one backward pass. [§7 #5]
- **Depth:** L is the number of linear layers including the head (L − 1 hidden layers).
- **MSE** = mean over samples *and* output dims of (ŷ − y)², so `L_mean = (d_out/2)·MSE`. Every threshold (τ, gate-off, stall) and every reported error uses MSE. [§7 #6]
- Identity to verify in tests: `δ_l,i = J_l(h_l,i)ᵀ e_i`, where `J_l = ∂ŷ/∂h_l`.

### 3.2 Local update rule for layer l (given any credit estimate δ̂ for h_l)
```
g_a  = δ̂ ⊙ relu'(a_l)              # local, exact
ΔW_l = −η · g_aᵀ h_{l−1} / n         # outer product, no downstream backward
Δb_l = −η · mean(g_a)
```
With exact δ, this equals `−η ∇_{W_l} L_mean`. Add a test that checks this. For the output layer L the exact credit is e itself, which is always local. The head has no ReLU, so for l = L, `g_a = e` (no mask). [§7 #7]

Predicted parameter gradient: `ĝ_{W_l} = (δ̂ ⊙ relu'(a_l))ᵀ h_{l−1} / n`.

### 3.3 Teacher tasks (in `tasks.py`)
Inputs: `x = [x_A, x_B, x_C]`, each of dim `d_in` (default 16), x ~ N(0, I).
Component teachers `f_k`: fixed random 2-layer tanh MLPs, `R^{d_in} → R^{m}` (default m = 16).
Every teacher MLP (f_k, g, h) is `W_2 tanh(W_1 z + b_1) + b_2` (tanh hidden layer, linear output), weights N(0, 1/fan_in), zero biases; hidden width 32 for f_k and 64 for g and h. [§7 #12]
The output dim `d_out` is configurable: {1, 16, 64}.

Three difficulty rungs:
- **Rung 2, additive:** `y = Σ_k U_k f_k(x_k)`, with U_k fixed random `d_out × m`.
- **Rung 3, compositional:** `y = g([f_A(x_A), f_B(x_B), f_C(x_C)])`, where g is a fixed random 2-layer tanh MLP. Option `overlap=p`: x_B shares a fraction p of its dims with x_A. Default p = 0; no milestone uses overlap. If p > 0 (p·d_in must be an integer), the student input contains each unique dim once, and retention pairs for A vary only A's private dims. [§7 #13]
- **Rung 4, deep compositional:** `y = h(g([f_A(x_A), f_B(x_B), f_C(x_C)]))`, with g and h fixed random 2-layer tanh MLPs; g: R^{K·m} → R^{m} and h: R^{m} → R^{d_out} (in rung 3, g: R^{K·m} → R^{d_out}). [§7 #12] This is rung 3 with a deeper downstream stack, so the change in f_B must be credited through more nonlinear stages. Components A, B and C exist, so retention is defined the same way as in rung 3.

**Concept shift:** `f_B → f_B'`. Re-sample a fraction ρ_shift ∈ {0.25, 0.5, 1.0} of f_B's weights (default 1.0): an element-wise random mask over the weight entries of both f_B layers, re-drawn from the original init distribution with a dedicated RNG stream. Biases and everything else stay fixed. (`rho_shift` in code, distinct from ρ_sel.) [§7 #14] The input distribution is unchanged (pure concept shift).

**Stream:** online batches of size `n` (default 16). `T_pre` steps (default 500) before the shift, then the shift at `t0`, then up to `T_max` steps (default 5000) after it. The whole stream is pre-generated on the CPU from the seed and moved to the GPU once. One seed controls teacher, shift, data and student init through named sub-streams. [§7 #18, #23]
**No arm updates before t0.** Steps 0..T_pre−1 only fill the buffer and calibrate the gate. [§7 #2]

**Replay buffer:** a FIFO buffer holding the last `M` observed stream samples (default M = 1024), shared by all arms. Probe batches, predictor fitting, and any replay draw **only** from this buffer. The controller does not know t0: for every controller decision, "post-shift" means "observed since the gate turned on" (t0 is used only for logging and metrics). Every probe uses the most recent n_p samples observed since gate-on. The first probe after gate-on waits until n_p such samples exist (16 steps at n_p = 256, n = 16), with no updates while waiting, and logs the wait and the actual n_p. No probe may fetch new data. [§7 #1, #15] Any arm may replay from the buffer. Log sample reuse for every arm.

**Data splits (strict):**
- *Stream / buffer:* the only data used for learning, probes and predictor fitting.
- *Validation set* (default 2048, pre- and post-shift targets): used for learning-rate tuning, offline choice of controller hyperparameters, and measuring recovery (§3.4). The online controller never reads validation MSE. [§7 #1]
- *Final test set* (default 4096): reporting only. Nothing in the algorithm or the tuning may read it.

**Retention diagnostic (finite-difference response):** for component k ∈ {A, C}, sample pairs that differ only in x_k:
```
R_k = E ‖ [ŷ(x_k¹, rest) − ŷ(x_k², rest)] − [y'(x_k¹, rest) − y'(x_k², rest)] ‖²
```
where y' is the post-shift teacher. This measures whether the student's dependence on unaffected components is correct. Report it both raw and normalized by the teacher's own response energy `E ‖y'(x_k¹, rest) − y'(x_k², rest)‖²`. [§7 #19] In rung 2 it isolates A and C exactly; in rungs 3 and 4 it's a proxy (document this).

### 3.4 Recovery criterion
The post-shift task may be harder for this architecture than the pre-shift one, so the threshold is set from a reference model:
- **Reference:** for each (rung, L, w, d_out, seed), take the pretrained checkpoint and run full-backprop Adam on fresh post-shift samples (batch 256, lr chosen from a small grid by validation MSE) until validation MSE improves by < 1% over 2,000 steps, capped at 20k steps. [§7 #17] `MSE_post_ref` = the **best** validation MSE over the reference run (not its final value). [§7 #28] This is offline calibration only.
- `τ = 1.2 × MSE_post_ref`. Report `MSE_pre`, `MSE_post_ref`, and their ratio. `MSE_pre` = the pre-shift validation MSE of the pretrained checkpoint, which holds the *final* pretraining weights. [§7 #27]
- **Pre-registered fallback:** if arm A at its best lr is censored at T_max on any seed of the M5 single-config run, set τ = 1.5 × MSE_post_ref for all arms and for the controller, and report it. [§7 #17]
- `steps_to_recover` = the first post-shift step at which post-shift **validation** MSE ≤ τ, sustained for 3 consecutive evaluations (evaluate at post-shift steps 0, 25, 50, …); it is the step of the first of those 3 evaluations. Censored if not reached within `T_max`. Report the final-test MSE at that step, or at `T_max` for censored runs. [§7 #16]
- Evaluation passes are diagnostics and are not counted as learning cost; all arms use the same evaluation schedule.
- **M5 and later: superseded by gap-closure recovery levels [§7 #44].** τ = 1.2 × MSE_post_ref was unreachable for full backprop within T_max in every setting.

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
- `01_pretrain.py`: train on the pre-shift task with Adam until the pre-shift **validation** MSE plateaus; the test set is never read for stopping (§5b.3). [§7 #21] Save checkpoints for the grid {rung} × {L} × {w} × {d_out} × {seed}. Start with only rung 3, L = 6, w ∈ {128, 512}, d_out ∈ {1, 16}, and 2 seeds. Expand later.
- Tests: the model overfits 64 samples to near-zero loss; capture returns the correct shapes.
- **Done when:** a pretraining table (config → final pre-shift test MSE, wall-clock) is shown. Stop.

### Milestone 3 — Credit diagnostic ⟵ **DECISION GATE 1**
This is the cheapest test of the core mechanism. Do it before building any adaptation arms.

`credit.py`:
- Per-sample exact δ_l for all hidden layers via a single `autograd.grad`.
- Test: δ_l matches `J_lᵀ e` computed with `torch.func.jacrev` on a few samples (tolerance 1e-5, in float64). [§7 #22]

`predictors.py`: each predictor maps (h_l, e) → δ̂_l and is fit on a **probe batch** (default n_p = 256) of post-shift samples, using the **pretrained, not-yet-adapted** network. (Milestone 3 is an offline diagnostic, so it may draw fresh samples. The operating arms in Milestone 5 must use the replay buffer.)
1. **DFA:** a fixed random `B ∈ R^{d_out × d_l}` with entries N(0, 1/d_out), giving `δ̂ = e B`. Not fit; this is the floor. Its magnitude is arbitrary, so the per-predictor best-η one-step comparison is the fair one. [§7 #11]
2. **Linear ridge:** `B = (EᵀE + λI)⁻¹ Eᵀ D` with `E ∈ R^{n_p × d_out}` and `D ∈ R^{n_p × d_l}`, giving `δ̂ = e B`. Choose λ by a held-out split. Note: with d_out = 1 this is a fixed direction scaled by e. That is expected and is a result, not a bug.
3. **Gated-linear (h-conditioned, cheap):** `δ̂ = (e B) ⊙ m_φ(h_l)`, with `m_φ` = a small MLP from h_l to sigmoid gates in R^{d_l}. B is initialized at the ridge solution and trained jointly with φ; m_φ is sized under the same 25% FLOP cap as predictor 4. [§7 #10]
4. **MLP-conditioned:** `δ̂ = M_φ([h_l, e])`, a small MLP. Size its hidden layer so its forward FLOPs are ≤ 25% of the downstream backward FLOPs from layer l. Report the ratio. Downstream backward FLOPs from layer l = `Σ_{j=l+1}^{L} 2·d_{j−1}·d_j` per sample (input-gradients only). If the cap admits at most one hidden unit, the predictor is reported as **infeasible or degenerate (H ≤ 1)** at that layer. This always happens at l = L−1, whose exact credit is just `e·W_L`. [§7 #8]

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

Also: a probe-size sweep (§7 #29) and break-even counts next to the staleness curves (§7 #30).

**Gate 1 (report to me, then stop).** Report against the pre-registered descriptive criteria (a)–(d) of §7 #31, per config and layer:
- Does the conditioned predictor's held-out cosine clearly beat linear and DFA at mid and deep layers? Judge on layers l ≤ L−2; layer L−1 is trivial, since linear ridge recovers `e·W_L` exactly. [§7 #8]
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
All arms start from the same pretrained checkpoint, see the same stream, and use SGD, with lr tuned per arm under the grid rule of §7 #26 (start from 3 log-spaced values, extend at an edge, up to 5); the same rule for every arm; final grid logged per arm. [§7 #25, #26] Online batch size n = 16.

| Arm | Mechanism | Learning cost per update |
|---|---|---|
| A | Full backprop on every batch | full backward |
| B | Event-gated full backprop | full backward, only on gate-on steps |
| C | Oracle layer subset, exact gradients | partial backward down to the lowest-index oracle layer |
| D | Probe-selected layers, exact gradients | probe + partial backward |
| E-lin / E-gate / E-mlp / E-dfa | Probe-selected layers, *predicted* local credit (§3.2) | probe + predictor fit + predictor inference + local update |
| F | Last-k layers exact (truncated backprop), k ∈ {1, 2}; uses the same gate as B–E [§7 #3] | partial backward through the top k layers only, only on gate-on steps |

Details:
- **Probe data:** every probe and predictor fit draws only from the replay buffer (§3.3), never from future stream samples.
- **Event gate (`controller.py`):** maintain an EMA mean μ and variance σ² of **log(online batch loss)** (stream data only), updated only while the gate is off. Gate on when `log(loss) > μ + 3σ` (CUSUM is not used). Gate off when the EMA of the online batch MSE is ≤ τ, sustained over a window fixed in M5; that MSE is computed before the update, so it is an unbiased estimate. τ is a disclosed piece of offline knowledge, identical for all gated arms. Before t0 no arm updates: exceedances after the gate's warm-up are logged as false triggers, with their would-be cost. Log detection delay after t0. Arms B–F all use the same gate. [§7 #1, #2, #3, #20]
- **Layer selection (D, E):** one probe (full backward on a probe batch, n_p = 256). Score each layer by `‖∇_{W_l} L_mean‖² / c_l`, with an arm-specific cost c_l (per sample; input-grad and weight-grad of layer j each cost `2·d_{j−1}·d_j`) [§7 #9]:
  - **D:** c_l = marginal cost of extending the partial backward to cover l, given the already-selected set S. Let s = min(S ∪ {L}). If l > s, c_l = weight-grad of l only. Otherwise c_l = input-grads of layers l+1..s + weight-grad of l (with S empty: input-grads of all layers above l + weight-grad of l). Scores are recomputed after each pick.
  - **E (each variant):** c_l = that variant's predictor inference cost at l + local-update (weight-grad) cost of l; no reach cost. For the head, predictor cost = 0 (its credit is e).
  Select greedily (highest score first) until the selected layers cover a fraction ρ_sel (default 0.8) of the total `‖∇L_mean‖²`, capped at k_max = 2 layers (ablation: k_max = 3, single config only). Log the selected set. [§7 #4]
- **Oracle (C):** offline only, an optimistic reference, not a deployable method. Find the layer subset with the lowest learning FLOPs-to-recover. For L ≤ 6, enumerate **all** non-empty subsets of the trainable layers (63 at L = 6): search every subset on 1 seed with a 3-value lr grid, rank subsets by their best FLOPs-to-recover (censored ranked last), then rerun the top 3 subsets on all seeds with the same grid. The oracle is the one of those 3 with the lowest mean FLOPs-to-recover across seeds. Estimate the runtime before running. [§7 #25] For L > 6, search only contiguous blocks and single layers, and label the result a **restricted oracle**. Report the search space and the total search cost separately; neither counts as an operating cost.
- **Probe trigger for E (refresh):** re-probe and refit when (a) the slope of the online-batch-MSE EMA over the last W steps is ≥ 0 while that EMA is still above τ (a stall; stream data only, §7 #1), or (b) a max interval is reached (default 500 steps). Count every probe in the cost. Optional spot-check variant: an exact δ on 8 samples every S steps, with its cost counted, re-probing when cosine falls below c_min.
- **Multiple selected layers in E:** layers are updated simultaneously from the same forward pass. Note that updating an upper selected layer makes the lower layers' predictors stale. Log cosine (diagnostic-only exact δ on a small held-out batch, cost **excluded** from the algorithm's budget and logged separately) every 25 steps.

- **Notes from M3/M3b, not yet implemented [§7 #38]:**
  - Both rung 3 (L = 6) and the hard config (rung 4, L = 8, g = 3; §7 #35–#37) are main settings.
  - E-lin gets a refresh-interval sweep: fixed intervals plus the adaptive trigger, with every probe, fit and refresh counted.
  - Credit error is reported as two separate parts:
    - fit error: the cosine right after a probe
    - staleness: the decline since the last probe
  - **E-hybrid arm (pre-registered, not implemented yet) [§7 #41]:** at each probe, fit ridge per selected layer on the 80% split and score it on the 20% held-out split (median gradient cosine over n = 16 batches drawn from the held-out split). Let s_exact be the lowest selected layer whose held-out ridge gradient cosine is < c_h = 0.7. Every selected layer ≥ s_exact gets exact credit via partial backward down to s_exact; ridge local updates are used only for qualifying selected layers below s_exact. No failing layer → pure E-lin; lowest selected layer fails → pure D. All probe, fit, inference, backward and update costs are charged as usual. Reported alongside E-lin and D on rung 3 and the hard config.
  - On the hard config, batch-16 exact gradients are noise-dominated, so end-to-end FLOPs-to-recover is the deciding metric [§7 #42].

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

**Single-config run:** rung 3, L = 6, w = 512, d_out = 16, 3 seeds. Also run the k_max = 3 ablation of D and E on this config. [§7 #4]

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

### Milestone 7 — Recurring shifts and persistence (required; runs after M6) [§7 #39]
Alternate B → B′ → B → B″ (a return to a previously seen regime, then a novel one).

- **Weights are preserved across the complete sequence of operations:** no resets and no checkpoint reloads between phases. Buffer and controller state carry over as in deployment.
- **Three distinct quantities, each measured directly:**
  - **Retention:** performance on a previously learned regime *before any re-exposure*. For example, when B returns, measure the MSE on B before the first update. Compare it with the MSE on B at the end of its earlier training, and with an unexposed baseline.
  - **Faster relearning (savings):** learning FLOPs and steps to recover when B returns. Compare against learning a *novel* regime of matched difficulty at the same point in the sequence (a matched-control shift).
  - **Forward transfer:** the cost to recover on the novel B″. Compare against learning B″ (or B′) directly from the original pretrained checkpoint.
- **Faster relearning does not prove retention.** Savings can come from better-conditioned weights or shared features. Retention is claimed only from the pre-re-exposure measurement, and savings only relative to the matched novel-regime control.
- **Baselines:** compare learning performance and computational expenditure, on the same cost ledger as M4/M5, against conventional continual-learning baselines. The specific set is proposed in the M7 plan for approval. Candidates: sequential fine-tuning with full backprop (arms A/B), experience replay from the shared buffer, and a regularization-based method (EWC or L2-to-anchor).
- **Settings:** rung 3 and the hard config (§7 #38).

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

---

## 7. Resolved decisions (M0 review, 2026-12-19)

These decisions resolve the issues raised in the M0 review. Sections marked `[§7 #k]` above apply them. "Proposal" means the default proposed at M0, which was accepted.

### A. Decisions that could change conclusions
1. **What the controller can see.** The controller sees only stream losses and its own gate-on time; t0 is used only for logging and metrics. It compares an EMA of the online batch MSE (measured before each update, so unbiased) against τ. τ is disclosed offline knowledge, identical for every gated arm. Validation MSE is used only to measure recovery and to tune hyperparameters, never online. (§3.3, §M5)
2. **Before the shift.** No arm updates before t0. Steps 0..T_pre−1 only fill the buffer and calibrate the gate. False triggers are logged with their would-be cost. *Known limitation:* the operating phase starts exactly at t0, so a false trigger between the start of operation and the shift can't occur. The pre-shift false-trigger count stands in for it. (§3.3, §M5)
3. **Arm F is gated.** It uses the same gate as B–E, so E and F differ only in how they get credit. (§M5 table, event gate)
4. **k_max = 2**, to match F's k ∈ {1, 2}. Ablation: k_max = 3 for D and E on the M5 single config only. (§M5)

### B. Mathematical inconsistencies
5. δ_l is defined with `L_sum`; every update uses `L_mean`. (§3.1)
6. MSE = mean over samples and output dims of (ŷ−y)²; `L_mean = (d_out/2)·MSE`. All thresholds and reported errors use MSE. (§3.1)
7. The head has no ReLU, so for l = L, `g_a = e`, unmasked. (§3.2)
8. Layer L−1 is trivial: its exact credit is `e·W_L`, which linear ridge recovers exactly. Downstream backward FLOPs from l = `Σ_{j=l+1}^{L} 2·d_{j−1}·d_j` per sample (input-gradients only). A predictor whose cap admits H ≤ 1 hidden units is reported as infeasible or degenerate (H ≤ 1) at that layer. H = 0 is not fit; H = 1 is fit and labelled degenerate. Gate 1 is judged on l ≤ L−2. (§M3)
9. **The selection score is arm-specific.** It was fixed, not just flagged.
   - D: the marginal cost of extending the partial backward to cover l, given the selected set, recomputed after each pick.
   - E: predictor inference cost plus local-update cost, with no reach cost.

   (§M5 layer selection)
10. Gated-linear: B starts at the ridge solution and is trained jointly with φ. `m_φ` falls under the same 25% FLOP cap. (§M3)
11. DFA: B entries N(0, 1/d_out). The per-predictor best-η one-step comparison is the fair one. (§M3)

### C. Ambiguous definitions
12. **Teachers.** Each teacher is `W_2 tanh(W_1 z + b_1) + b_2`, with weights N(0, 1/fan_in) and zero biases. Hidden width is 32 for f_k and 64 for g and h. In rung 4, g: R^{K·m} → R^{m} and h: R^{m} → R^{d_out}. (§3.3)
13. **Overlap.** Default p = 0. If p > 0, each unique input dim appears once, and retention pairs for A vary only A's private dims. (§3.3)
14. **Shift.** An element-wise mask over the weights of both f_B layers, re-drawn from the init distribution with its own RNG stream. The code calls it `rho_shift`. (§3.3)
15. **First probe.** After gate-on, it waits until n_p samples have been observed since gate-on (16 steps), with no updates while waiting, and logs the wait and the actual n_p. (§3.3)
16. **steps_to_recover.** It is the first of the 3 sustained evaluations. Evaluations run at post-shift steps 0, 25, 50, … A censored run reports test MSE at T_max. (§3.4)
17. **Reference run.** Batch 256, Adam with lr from a small validation grid. It stops when validation MSE improves by < 1% over 2,000 steps, capped at 20k steps.
    - **Pre-registered fallback:** if arm A at its best lr is censored at T_max on any seed of the M5 single-config run, then τ = 1.5 × MSE_post_ref for all arms and for the controller, and this is reported.
    - "Any seed" is an interpretation, adopted at M0.

    (§3.4)
18. **Seed.** One seed controls teacher, shift, data and student init, through named sub-streams. (§3.3)
19. **Values set later.** These are fixed in the milestone that needs them and reported there: lr grids, predictor sizes and fit steps, the ridge λ grid, ε, the stall window W, the gate warm-up, and the gate-off window.
    - The lr grid follows the rule in #26, the same for every arm (§5).
    - Retention is normalized by the teacher's own response energy.

    (§3.3, §M5)
20. **Gate.** Rule: `log(batch loss) > μ + 3σ`, with the EMA of μ and σ² updated only while the gate is off. CUSUM is not used. (§M5)

### D. Validity and reproducibility
21. M2 pretraining stops on pre-shift **validation** MSE, never test MSE. (§M2)
22. fp32 matmul precision is "highest", with TF32 off and deterministic algorithms on (`alca.utils.configure_determinism`). The Jacobian credit test runs in float64. (§M3)
23. Data and teachers are drawn on the CPU from named sub-streams seeded with sha256. The stream is pre-generated and moved to the GPU once. Results are bit-exact only on the same hardware and software. (§3.3)
24. The run directory is `results/runs/<run_name>/` (gitignored). CLAUDE.md is updated to match. Usable system RAM is 14 GiB. (§1)
25. **Oracle procedure (L ≤ 6).**
    - Search all 63 subsets on 1 seed with a 3-value lr grid; censored runs rank last.
    - Rerun the top 3 subsets on all seeds with the same grid.
    - The oracle is the one of those 3 with the lowest mean FLOPs-to-recover.
    - Estimate the runtime before running.

    (§M5)

### E. Follow-up decisions
26. **Learning-rate grid rule** (replaces the fixed 3-value grid; plan-v2).
    - Start with 3 log-spaced values, adjacent values at least ~3× apart.
    - If an arm's best lr (by its validation tuning criterion) is at a grid edge, add one value in that direction at the same spacing. Repeat until the best lr is interior or the grid has 5 values.
    - The same rule applies to every arm, including C's subset search and the top-3 reruns of #25 (an interpretation, adopted at plan-v2). The final grid is logged per arm, and per subset for C.
    - The grids in #17's fallback check and #25 follow this rule.

    (§M5)

27. **Pretrained checkpoints hold the final weights** (decided after M2), not the best-validation weights. All arms share them. MSE_pre is that checkpoint's pre-shift validation MSE. (§3.4, §M2)
28. **MSE_post_ref = the reference run's best validation MSE**, not its final one. The minimum over evaluations is slightly optimistic, which makes τ slightly stricter; the final value is also logged. (§3.4)

### F. Milestone 3 additions and Gate 1 criteria (pre-registered before any M3 run)
29. **Probe-size sweep.** On w512/d16/seed 0 only, repeat the predictor fitting and the credit and gradient metrics with n_p ∈ {256, 1024, 4096}.
    - Each size uses the same 80/20 fit/held-out split rule.
    - The probe samples are fresh draws from the `m3_probe` stream and nested: the 256 are the first 256 of the 1024, which are the first 1024 of the 4096.
    - Purpose: separate data-limited predictors from capacity-limited ones. (§M3)
30. **Break-even.** For each predictor and layer l, the number of n = 16 local updates whose FLOP savings repay the fitting cost:
    `N_be = fit_FLOPs / (16 · (downstream_bwd_l − pred_inf_l))`, where the weight-gradient term cancels.
    - It is infinite if the savings are ≤ 0.
    - It is reported with fit FLOPs for the chosen lr only and for the full lr grid (including held-out evaluations), next to the staleness curves.
    - The probe backward that produces the δ targets is not part of `fit_FLOPs` here.

    (§M3)
31. **Gate 1 criteria (descriptive, pre-registered).**
    - **Scope:** layers 1–4 (l ≤ L−2) of each config (w, d_out), with metrics averaged over seeds 0 and 1.
    - Each conditioned predictor (gated-linear and MLP) is judged separately.
    - **(a) Gradient cosine.** Its median gradient cosine cos(ĝ, g) at n = 16 beats both ridge and DFA by ≥ 0.1.
    - **(b) Loss reduction.** Its best-η one-step reduction of validation MSE at n = 16 is ≥ 50% of the exact gradient's best-η reduction. Each uses its own best η.
    - **(c) Efficiency.** Its loss reduction per learning FLOP at n = 16, best η, exceeds the exact gradient's.
    - **(d) Break-even before going stale.** Its break-even N_be (chosen-lr fit cost) is below its staleness horizon under variant (i).
      - The horizon is the last measured k ∈ {0, 25, 100, 400} at which the median credit cosine is still ≥ 90% of its k = 0 value. This is a conservative lower bound.
      - If the cosine never falls below 90%, the horizon is **censored at 400** ("not stale within 400 steps", which is not a failure). Then (d) holds if N_be ≤ 400, and is reported as "censored" (unknown) otherwise. [§7 #34]
      - (d) is also reported with the full-grid fit cost.
    - These criteria are descriptive: they summarize the evidence, they are not significance tests. They are fixed before any M3 result exists. (§M3 Gate 1)

### G. M3 review decisions
32. **Gated-linear init:** B starts at 2 × B_ridge, so with gates at σ(0) = 0.5 the initial prediction equals ridge's. This replaces the literal "B starts at the ridge solution" of #10. (§M3)
33. **Arm E variants for M5:**
    - E-lin (ridge) is the primary variant.
    - E-dfa is the floor.
    - E-gate runs only as a single-config ablation on w512/d1, labelled as such.
    - E-mlp is deferred.

    All other arms are unchanged. (§M5)
34. **M3 review additions:**
    - Linearizability check on layers 1–4: Jacobian variability `‖J_l(x) − E[J_l]‖_F / ‖E[J_l]‖_F` over 512 held-out samples (median and IQR).
    - Ridge vs mean-direction baseline: credit cosine and gradient cosine at n = 16.
    - The teacher's affine-fit R² (rungs 3 and 4, scored on val).
    - A staleness horizon censored at 400 is reported as censored, not as a failure (#31 (d)).

    (§M3)

### H. M3b: hard configuration (rule pre-registered before any M3b run)
35. **Teacher gain and the hard configuration.**
    - **Gain:** `TaskConfig.teacher_gain = g` (default 1; g = 1 leaves every earlier result bit-identical). Every teacher MLP (f_k, g, h) becomes `W_2 tanh(g·(W_1 z + b_1)) + b_2`.
    - **Hard configuration:** rung 4, L = 8, w = 512, d_out = 16, seeds 0 and 1.
    - **Gain selection:** the smallest g ∈ {2, 3, 4, 6} for which the rung-4, d_out = 16 teacher's affine-fit R² (scored on val, as in #34) is ≤ 0.6 both before and after the shift, for both seeds. If no g qualifies, stop and report.
    - **Pretraining criterion:** the M2 recipe must reach a normalized pre-shift test MSE ≤ 5% on both seeds. If it doesn't, stop and report: the configuration would then test a pretraining failure rather than credit.
    - **If both pass:** run the full M3 diagnostic (all 4 predictors, staleness, break-even) and the #34 linearizability check. Gate 1 criteria (#31) are judged on layers 1..L−2 = 1–6.
    - **Questions answered:** does ridge degrade relative to rung 3 / L = 6, and does gated-linear's advantage over ridge grow?
36. **M3b pretraining budget and fallbacks** (decided after the first M3b pretraining run, before any rerun).
    - **First run:** the M2 recipe hit its 30k-step cap while still improving (12–18% per 2,000 steps). Normalized test MSE was 9.2% (seed 0) and 9.6% (seed 1), so it failed #35's ≤ 5% criterion.
    - **For M3b only:** the pretraining cap is 100k steps, with the same plateau rule.
    - **Pre-registered fallbacks, applied in order:**
      1. If ≤ 5% still fails, rerun once with the same cap plus cosine lr decay from 1e-3 to 1e-5 over the final 30% of steps.
      2. If that also fails, use g = 2 (linear R² ≈ 0.64, labelled "moderate, misses the 0.6 target"), recorded as a deviation from #35.
    - **Second run** (100k cap, plateau rule): stopped on plateau at 33,000 and 45,250 steps, with normalized test MSE 8.3% and 5.6%, so it failed. Fallback 1 is therefore applied.
    - **Fallback 1 as run (an interpretation, recorded before running):** a fixed 100k-step schedule. Constant lr 1e-3 for steps 0–70k, then cosine decay to 1e-5 over steps 70k–100k, with the plateau rule disabled. With the rule active, it would stop before the decay starts, at about 35–45k steps.
    - **Fallback 1 result:** normalized test MSE 1.13% (seed 0) and 1.08% (seed 1), so it passes. Caveat: these checkpoints were trained with lr decay, unlike the rung-3 checkpoints (constant lr).
37. **M3b results.** All seed-averaged; details in `results/summaries/m3b_{credit,control_credit,additions}.json`.
    - **Provenance:** #35 and #36 (the rule, fallbacks and the fallback-1 interpretation) were written into PLAN.md before the corresponding runs, but committed only after them, together with these results.
    - **Hard config** (rung 4, L = 8, w512, d16, g = 3; layers 1–6):
      - Jacobian variability: 0.74–3.0.
      - Ridge gradient cosine (n = 16): 0.29–0.69, mean 0.52. Ridge degrades.
      - Gated − ridge margin: mean +0.026; ≥ 0.1 only at layer 6. The advantage grows only near the top.
      - MLP: beats ridge at layers 5–6 and is worse at layers 1–4.
      - Gate 1, gated-linear: (a) 1/6, (b) 2/6, (c) 3/6 (2/6 with the η grid extended to 1e-5), (d) 0/6 (3 censored, 3 failed).
      - Gate 1, MLP: (a) 1/6, (b) 6/6, (c) 6/6, (d) 0/6.
      - One-step η grid: the pre-registered grid (1e-3..1e2) put exact's best η at the lower edge in 5 of 12 rows. The labelled extension to 1e-5 changed only layer 4.
    - **Control** (same architecture, g = 1, fallback-1 recipe):
      - Pretraining: normalized test MSE 0.15–0.16%.
      - Jacobian variability: 0.21–0.60.
      - Ridge gradient cosine: 0.82–0.975, mean 0.904, close to rung 3 (means 0.875–0.956).
      - Gated − ridge margin: mean +0.008.
      - So the degradation is caused by the teacher gain, not by rung 4 or L = 8.
    - **Ridge one-step on the hard config** (reduction as a fraction of exact's, best η):
      - Layers 1–2: 1.66 and 0.85, with loss reduction per FLOP 81× and 5× exact's.
      - Layers 3–6: −0.03 to 0.49, with per-FLOP below exact's at layers 3, 5, 6 and 1.9× at layer 4.
    - **MLP vs exact anomaly** (cosine with the full 2,048-sample gradient):
      - Exact batch-16 gradients align poorly with the full gradient on the hard config: 0.13–0.73.
      - At layers 3–5, the MLP's batch-16 updates align better than exact's (e.g. layer 5: 0.60–0.62 vs 0.46–0.59). The denoising explanation is supported there.
      - At layers 1–2 they align worse (0.09–0.17 vs 0.13–0.20), so the MLP's one-step advantage at layers 1–2 stays unexplained.
    - **Fit error vs staleness for ridge** (mean over gate layers):
      - Rung 3 and control: fit error 0.03–0.18. Staleness Δ400 is +0.02–0.10 in variant (i) and +0.24–0.35 in variant (ii).
      - Hard config: fit error 0.44. Staleness is +0.07 (i) and +0.05 (ii).
      - Refresh can address rung-3 staleness when upper layers adapt, but not the hard config's fit error.
      - The MLP goes stale fastest in every setting.

### I. Scope notes after M3b
38. **M5 settings and E-lin refresh** (notes for M5, not yet implemented):
    - Main settings: rung 3 (L = 6) and the hard config (rung 4, L = 8, g = 3).
    - E-lin refresh-interval sweep: fixed intervals plus the adaptive trigger, with all costs counted.
    - Fit error and staleness are reported separately. (§M5)
39. **Milestone 7 is required** and runs after M6. It distinguishes retention, faster relearning and forward transfer; preserves weights across the whole sequence; and compares compute and performance against conventional continual-learning baselines. Faster relearning is not taken as proof of retention. (§M7)
40. **No other scope changes:** no new predictor architectures and no new plasticity mechanisms before the M5 results.
41. **E-hybrid arm** (pre-registered, not implemented yet; a combination of the existing ridge predictor and exact partial backward, so not a new architecture under #40):
    - At each probe, ridge is fitted per selected layer on the 80% split and scored on the 20% held-out split: median gradient cosine over n = 16 batches drawn from the held-out split.
    - A selected layer *qualifies* if its held-out ridge gradient cosine is ≥ c_h. c_h = 0.7, pre-registered.
    - s_exact = the lowest selected layer that does not qualify. Every selected layer ≥ s_exact gets exact credit via partial backward down to s_exact; that backward reaches them anyway, so exact credit costs them only their weight-gradient.
    - Ridge local updates are used only for qualifying selected layers below s_exact.
    - If every selected layer qualifies, the arm is pure E-lin (no backward). If the lowest selected layer does not qualify, it is pure D.
    - Corrected after M4: the first version sent every qualifying layer to ridge, even above s_exact.
    - All probe, fit, inference, backward and update costs are charged as usual (§M4 ledger).
    - Reported alongside E-lin and D on both rung 3 and the hard config. (§M5)
42. **Batch-exact gradients are noise-dominated on the hard config.** The batch-16 exact gradient has cosine 0.13–0.73 with the 2,048-sample exact gradient (#37). Gate 1 cosines measured against batch-exact therefore understate denoising predictors there. End-to-end learning FLOPs-to-recover in M5 is the deciding metric. (§M5)

### J. M5 plan decisions (approved 2026-12-20, before any M5 sweep)
43. **M5 protocol.**
    - **Settings:** rung 3 w512/d16 (main), hard config (rung 4, L = 8, g = 3), and w512/d1 for the E-gate ablation; seeds 0–2 each (seed 2 pretrained with the setting's recipe; one substitution with seed 3 allowed if it fails the ≤ 5% criterion, disclosed). T_pre = 500, T_max = 5000, n = 16, M = 1024, n_p = 256, ρ_sel = 0.8, k_max = 2.
    - **Arms:** A, B, C (oracle; restricted at L = 8), D, D-once (single initial selection probe, no periodic re-probing), E-lin, E-dfa, E-hybrid (#41), F1, F2; E-lin refresh variants (adaptive = E-lin; fixed I ∈ {50, 150, 500, 1500}; once); k_max = 3 for D and E-lin on rung 3 only; E-gate (all 3 fit lrs charged) on w512/d1 with A, D and E-lin; a no-update reference run. Updates use the online batch only (no replay); the buffer feeds probes and fits only.
    - **Controller:** log(batch MSE) > μ + 3σ; μ, σ² from 100 warm-up batches, then EMA (β = 0.99) while off, exceeding batch not absorbed. Gate off when the batch-MSE EMA (β = 0.9, reset at gate-on) ≤ τ for 50 consecutive steps, then 100-batch re-warm-up with no triggers. Probe trigger: first probe after n_p samples since gate-on; adaptive refresh on a stall (least-squares slope of the EMA over W = 100 steps ≥ 0 while EMA > τ, ≥ W steps after the last probe) or after 500 steps. D uses the same trigger; D-once and E-lin-once probe once ever.
    - **E-hybrid scoring:** median gradient cosine over 32 batches of 16 drawn from the 51 held-out probe samples; E-lin selection costs.
    - **τ fallback:** applied separately per setting, each judged by its own arm A.
    - **lr grid:** start {10^−2.5, 10^−2, 10^−1.5}, §7 #26 extension; each lr on all 3 seeds; score = (number censored, median FLOPs-to-recover, mean final val MSE).
    - **Diagnostics (excluded cost):** fresh-fit credit quality measured immediately after each probe, before any further parameter update; traces every 25 steps; fit error and staleness reported separately.
    - **Verification:** every arm's per-step FlopCounterMode count equals the shared forward plus its ledger charges, and its backward equals its expected backward only (A/B full; C, D, F1, F2, E-hybrid partial; E-lin, E-dfa, E-gate none).
    - **Gate 2 sanity checks** (stop on failure): A recovers; no-update run does not recover; equal observations across arms; ledger = FlopCounterMode with expected backward only; false triggers and detection delay reported. **Diagnostic expectations** (unexpected results are reported, not treated as bugs): C ≤ D in cost; E-lin fresh-fit cosine within ±0.1 of M3's k = 0 ridge cosine; cosine decline when two layers are updated together.
    - **Hypothesis criteria** (per main setting and, per #44, per recovery level q; X* = best of B, D, D-once, F1, F2 by median FLOPs-to-reach): support needs E-lin or E-hybrid to recover on all seeds, median FLOPs-to-recover ≤ 0.5 × X*'s and lower on every seed, normalised R_A, R_C at recovery ≤ max(1.25 × X*'s, X*'s + 0.02), and (E-lin) ≤ E-dfa's / 1.5 or E-dfa censored on ≥ 2 seeds, (E-hybrid) ridge used on ≥ 1 layer in ≥ 2 seeds. Against: neither beats X*'s median, or both fail to recover on ≥ 2 seeds where X* recovers. Otherwise inconclusive.
    - M7 stays required (#39).

44. **Gap-closure recovery** (decided after the pre-sweep benchmark, before any sweep). On seed 0, arm A at its best lr ended 7–8× above τ = 1.2 × MSE_post_ref in all three settings (r3 0.0106 vs 0.00124; hard 0.222 vs 0.0284; d1 0.0157 vs 0.0021), so the §3.4 τ and its 1.5× fallback (#17) are replaced for M5 onward:
    - **Level q:** recovered when validation MSE ≤ MSE_ref + (1 − q)(MSE_t0 − MSE_ref), sustained for 3 consecutive evaluations (first of the 3, as #16). MSE_ref = the reference run's best val MSE (#28); MSE_t0 = the checkpoint's post-shift val MSE at t0. Both are per seed, offline calibration.
    - **Report** FLOPs-to-reach (with breakdown, steps, test MSE, retention) for every arm at q ∈ {0.5, 0.8, 0.9}.
    - **Controller τ** (gate-off rule and stall trigger; disclosed offline knowledge, #1) = the q = 0.9 level, the strictest, so no gated arm stops updating before the levels are measured. (Implementation choice, reported.)
    - **lr tuning per q:** the same grid runs are scored separately at each q, score = (number censored, median FLOPs-to-reach, mean final val MSE; diverged = +∞); the grid extends (#26) while the best lr at any q is at an edge, up to 5 values. Each arm's lr is chosen per q.
    - **Verdict per q, not one main q:** the #43 support / against / inconclusive criteria are applied separately at each q, with X* = the best deployable gated exact arm at that q among B, D, D-once, F1, F2. The result is stated as "supported up to q = X".
    - **Interpretation, written before running:** q = 0.5 tests efficiency; q = 0.8 and 0.9 test whether selective updates can fully recover at all. If the selective exact arms (D, D-once, F1, F2) are also censored at a q, that is reported as a spatial-sparsity plateau, not a credit-assignment failure.
    - **Secondary view:** validation MSE against cumulative learning FLOPs for all arms (seed median and spread).
    - **Diverged runs** (non-finite val MSE) are censored at every q; the run stops at divergence. The lr grid extends downward per #26.
    - **Note:** the M2 rung-3 checkpoints were not fully converged: the r3 seed-0 reference ends below the checkpoint's pre-shift MSE (0.00103 vs 0.00246). This affects all arms equally; no rerun.
45. **M5 amendments from the plan review** (missing from #43):
    - **Primary E variants:** E-lin = adaptive refresh. Only adaptive E-lin and E-hybrid count for support / against; the fixed-interval and once (never-refresh) variants are analysis only.
    - **Confirmation seeds:** after tuning on seeds 0–2, freeze each arm's lr (per q) and run E-lin (adaptive), E-hybrid, E-dfa and X* on fresh seeds 3–4 in both main settings (pretrained with the same recipes, ≤ 5% check). Support additionally requires criteria 1–2 (recovery on all seeds; median FLOPs-to-reach ≤ 0.5 × X*'s and lower on every seed) to hold on seeds 3–4. The two seed groups are reported separately.
    - **E-hybrid logging:** per-layer threshold decisions (cosine, qualifies, ridge / exact) at every probe, and how often each layer's assignment flips between probes.


### K. M5 review decisions and results
46. **Decisions from the review of the M5 tuning results** (seeds 0–2 tuning seen; made before any oracle, d1 or confirmation result existed):
    - **Budget-limited verdicts:** a verdict at a level q requires X* itself to recover on all seeds; otherwise the verdict is "uninformative (budget-limited)". Applied: hard config, q = 0.8 and 0.9 (A and B censored on all seeds).
    - **Spatial-sparsity plateau** (#44) is provisional until the oracle C is in. Final status: confirmed if C is censored on all seeds, refuted if C recovers on all seeds.
    - **Oracle-based failure classification** per setting × q (operational rules fixed before the oracle results): *beats* = recovers on all seeds and lower median FLOPs-to-reach (censored = ∞); *≈* = within 1.5× (the factor of criterion 4). Uninformative (budget-limited) if B does not recover on all seeds; else **capacity limit** if C does not beat B; else **selection failure** if none of D, E-lin, E-hybrid beats B; else **credit failure** if C ≈ D (D recovering on all seeds) and E-lin is worse than D on (censored seeds, median FLOPs); else "other", reported with its components.
    - **Cost breakdown at reach** (D, E-lin, E-hybrid; q = 0.5, 0.8; seed median over recovered seeds, each component's median taken separately): first probe + selection + fit; refresh probes + selections + fits (the ledger's refresh tally); per-step updates (everything else); number of probes before the reach step.
    - **d1 E-gate ablation:** descriptive tables only, no support / against verdict (it is an ablation under #33 and #43).
47. **M5 results and final verdicts** (details: `results/summaries/m5_{r3,hard,d1}_report.json`, `m5_{r3,hard}_confirm.json`; plots `results/plots/m5_*_mse_vs_flops.png`).
    - **Hypothesis (#43, #45): not supported at any q in either main setting ("supported up to q = none").**
      - Rung 3: q = 0.5 against (X* = F1 at 7.0e7 FLOPs; E-lin 3.2e9, E-hybrid 3.7e9; c2 fails); q = 0.8 against (X* = B 3.4e10; E-lin and E-hybrid censored on 1 of 3 seeds); q = 0.9 against (only A/B recover).
      - Hard config: q = 0.5 against (X* = B 5.5e10; E-lin censored on 2 of 3 seeds, E-hybrid on 1); q = 0.8 and 0.9 uninformative (budget-limited).
      - Confirmation seeds 3–4 (frozen lrs) agree: c1 holds for E-lin and E-hybrid at q = 0.5 (both settings) and q = 0.8 (rung 3), c2 fails everywhere.
    - **Oracle C** (rung 3: all 63 subsets; hard: 36 contiguous blocks, restricted; search on seed 0, top-3 per q rerun on seeds 0–2; search cost 3.5e13 FLOPs per setting, not operating cost):
      - Rung 3 q = 0.5: C = {6} (= F1), 7.0e7. Class "other": D, E-lin and E-hybrid beat B but cost 35–53× C; their first probe + fit alone (1.65e9) is 24× C's total. The loss is probe overhead, not selection or credit.
      - Rung 3 q = 0.8 / 0.9: C = {1, 2} at lr 0.316, 2.2e9 / 1.2e10 (15× / 11.5× cheaper than B), all seeds. **Selection failure.** The q = 0.9 spatial-sparsity plateau is **refuted**.
      - Hard q = 0.5: C = {1, 2} at lr 0.0316, 7.6e9 (7.3× cheaper than B). **Selection failure.**
      - Hard q = 0.8 / 0.9: C censored on all seeds; the plateau is confirmed but the class is uninformative (budget-limited).
      - Caveats: the shift is in f_B (input side), so bottom layers are the natural target; the gradient-norm score cannot find them (rung-3 first probe: ‖∇‖² 0.17 and 0.68 at layers 1–2 vs 7.1 at the head), even before cost normalisation. C's advantage over B is partly step size: B diverges at lr 0.0316 on rung 3, while layers 1–2 alone tolerate 0.316. On rung 3, C {1, 2}'s best lr is at the top of its 5-value grid at q = 0.8 / 0.9, so its cost is an upper bound. C is selected on seed 0 and by the mean over seeds (optimistic, by design).
      - Diagnostic expectation C ≤ D: holds wherever both recover.
    - **Cost breakdown** (seed medians): rung 3 q = 0.5, all three arms reach after their single first probe (first probe + fit: D 1.65e9, E-lin 1.67e9, E-hybrid 2.21e9; updates: D 0.8e9, E-lin 1.5e9). Rung 3 q = 0.8 (2 of 3 seeds): 15–17 probes; refresh probes + fits are 42–57% of the total (D 2.4e10 of 5.7e10, E-lin 2.7e10 of 5.3e10). E-lin loses to F1 through probe overhead, and to D through its lower best lr (3.2e-3 vs 1e-2): 175 vs 100 steps at a similar cost per step (8.7e6 vs 8.0e6 FLOPs).
    - **d1 E-gate ablation** (w512, d_out = 1): A recovers at all q (lr 0.1); D recovers on 1 of 3 seeds at q = 0.5 only; E-lin and E-gate are censored at every q on every seed. E-lin's fresh-fit gradient cosine is 0.65.
    - **Diagnostic expectations not met (reported, not treated as bugs):** hard-config E-lin fresh-fit gradient cosine 0.63 / 0.82 / 0.77 / 0.86 at layers 3–6 (median over all probes, seeds 0–2) vs M3b's ridge k = 0 values 0.46 / 0.66 / 0.58 / 0.69, i.e. +0.16 to +0.19 (M5's fits include refresh probes on the adapting network; M3b fitted only at the pretrained network); A does not reach q ≥ 0.8 on the hard config within T_max = 5000.
