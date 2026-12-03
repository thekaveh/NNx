# NNx mapping — post-training A: GRPO family, preference losses, KTO, on-policy distillation, LoRA upgrades, QLoRA

Scope: eight post-training methods written end to end in NNx `develop` @ `5235014f`, each beside its raw-PyTorch research loop, run and timed on this box on 2026-12-03. Runs used CPU only, torch 2.15.0, torchao 0.18.0 and `torch.set_num_threads(1)`. Times are `time.process_time()`, min of 5 repeats unless a line says otherwise.

How to read the citations:
- `src/nnx/...:line` points into the NNx checkout at `5235014f` (the scratch copy `nnx-develop`).
- `code/post_a/NN_*.py:line` and `NN_*.out:line` point into this folder's scripts and their saved stdout.
- `trl/...`, `peft/...` and `torchao/...` point into the read-only wheel sources, which were never imported: [trl 1.19.0](https://pypi.org/project/trl/1.19.0/), [peft 0.22.0](https://pypi.org/project/peft/0.22.0/) and [torchao 0.18.0](https://pypi.org/project/torchao/0.18.0/).

The toy task is the same in every script:
- The prompt is `"a b c ="` (vocab 16, PAD=1) and the verifiable answer is `a` followed by `.`.
- The policy is an NNx `TransformerNN` (d_model 32, 2 layers), SFT'd with NNx `CausalLMTask` on noisy labels (30% correct), which gives start `p_correct` = 0.315.
- `p_correct` is the mean softmax probability of the answer token after `=`.

Fit legend, as in `research_posttraining_efficiency.md:5`:
- **A**: works today.
- **B**: small NNx addition.
- **C**: major change.
- **D**: out of scope.

Proposed APIs are labelled **PROPOSED**. Everything else is NNx's real API at `5235014f`.

## Q1. GRPO / RLVR: can NNx express it end to end today, and at what cost?

### Takeaway
Yes. GRPO fits in a 108-line `Objective` subclass (rollout, reward, group advantages, clipped ratio loss with k3 KL, one `LossTerm`) trained by `GenerativeNNModel.train(objective=...)`, with a frozen reference checkpointed as a component.
- **Accuracy:** it matches the c01 core exactly (|diff| 0.0) and takes p_correct from 0.315 to 0.892 (raw loop 0.891).
- **Cost:** it is 5.3x slower per step on CPU (61.7 vs 11.7 ms), because rollouts go through 32 batch-1 `generate()` calls (51.0 vs 3.8 ms).
- **Fit:** C today, B after P-GEN, A after P-RL.

### Cited Findings
**(a) Research reference**
- The c01 core (`group_advantages`, `policy_loss`; provenance TRL 1.19 `GRPOTrainer` and verl 0.9, `research_posttraining_efficiency.md:835`) is copied verbatim at `code/post_a/01_grpo.py:88-122`.
- The raw loop (batched sampler + loss + AdamW + clip) is `01_grpo.py:125-161`, 33 LOC plus a 33-LOC core (`01_grpo.out:14`).
- TRL's GRPO is 3,583 + 1,229 lines (`wc -l trl/trainer/grpo_trainer.py trl/trainer/grpo_config.py`).
- With one iteration, TRL sets `old_per_token_logps = per_token_logps.detach()` (`trl/trainer/grpo_trainer.py:3234-3240`).
- TRL defaults to `loss_type="dapo"` (`trl/trainer/grpo_config.py:819-820`) and `beta=0.0` (`research_posttraining_efficiency.md:45`).

**(b) NNx today**
- The script is `code/post_a/01_grpo.py`, with the NNx block at `:165-291`.
- `GRPOObjective(Objective)` (`:181-261`) does five things:
  - rollout through `model.generate(text, max_new_tokens, temperature=1.0, stop=["."], on_token=ids.append, seed=...)` (`:198-214`);
  - behaviour and reference log-probs from no-grad forwards (`:223-225`);
  - group advantages with the core function;
  - the clipped/CISPO/GSPO loss;
  - one `LossTerm("pg", numerator, denominator)` per variant (`:249-254`).
- μ-reuse caches the rollout while the loader repeats each batch μ times (`:282`).
- The reference is a 9-line `FrozenModelState` StatefulComponent (`:166-178`) passed via `components=` (`:289`).
- The engine contract: a LossTerm is a differentiable numerator plus an explicit denominator. The window value is Σnum/Σden, so uneven microbatches give "exactly the full-batch update". The engine runs autocast → unscale → clip → step (`src/nnx/objectives.py:16-30`). `train(..., objective=...)` is in `src/nnx/nn/nn_model.py:5159-5172`.
- Results:
  - SFT start 0.315 (`01_grpo.out:5`).
  - NNx 60 steps: train reward 0.287 → 0.906; val p_correct per epoch [0.626, 0.827, 0.892] (`01_grpo.out:6`).
  - Objective vs core: 0.0 on the first 3 steps (`:7`).
  - The reference was written into 8 sidecar checkpoint files, came out unchanged, and had requires_grad False (`:8-9`).
  - bf16 + `accumulate_grad(2)` runs (`:10`).
  - The raw loop reaches 0.891 (`:11`).

**(d) Efficiency**
- Per step: NNx 61.7 ms vs raw 11.7 ms, 5.3x (`01_grpo.out:12`).
- Of that, 32 samples cost 51.0 ms through `generate()` vs 3.8 ms batched (`:13`; the batched figure is a mean of 5).
- LOC: research 33 + core 33 vs NNx 108 (`:14`).
- `generate` takes one `prompt: str` and returns `str` (`src/nnx/nn/generative_nn_model.py:89-104`).
- `sample_next_token` raises unless logits are `(1, vocab)` (`src/nnx/generation/sampling.py:34-35`).
- The engine reads each LossTerm numerator to the host once per microbatch (`src/nnx/objectives.py:139-143`) and sums `float(term.denominator)` (`src/nnx/_update_engine.py:235`).
- vLLM reports "up to 24x" throughput over HF Transformers generation (`performance_avenues.md:194`).
- CPU bf16 autocast was 1.14x slower than fp32 on a small transformer (`performance_avenues.md:129`).

### Inferences
- NNx overhead outside the rollout is about (61.7 − 51.0) − (11.7 − 3.8) ≈ 2.8 ms per step, roughly +35% on 7.9 ms. This subtracts separately measured minima, so it is only indicative.
- **GPU loss:** batch-1 decoding is bound by weight bandwidth, so B·G sequential decodes cost up to B·G times one batched decode of B·G rows. That is 32x at this toy size and more at R1 scale. It is the dominant GPU loss of NNx today. P-GEN removes it.
- **GPU gains:** the Objective path comes with exact accumulation, bf16 autocast and the non-finite policy (`01_grpo.out:10`), which the imperative paradigms refuse (Q3).
- The script does one extra no-grad forward for `old` when μ=1, which TRL skips (`grpo_trainer.py:3234-3240`). The raw loop does the same, so the timing comparison is fair, but P-RL should skip it.
- **(e) Fit grade: C today** (it works, but needs batch-1 rollouts, a private-helper style reference freeze and a hand-written component). It becomes **B** with P-GEN and **A** with P-RL.
- **(c) PROPOSED NNx version** (about 12 user lines instead of 108):
```python
from nnx.paradigms.rl import grpo_objective, SamplingParams        # PROPOSED (P-RL, P-GEN)
obj = grpo_objective(reward_fn=lambda batch, answers: exact_match(batch.completion_ids, answers),
                     ref_model=ref, num_generations=8, max_new_tokens=4, loss_type="grpo",
                     scale_rewards="group", beta=0.04, epsilon=0.2,
                     sampling=SamplingParams(temperature=1.0, stop_token_ids=[DOT]))
run = policy.train(params=NNTrainParams(n_epochs=3, train_loader=prompt_loader,
                                        optim=NNOptimParams.builder().adamw(max_lr=3e-3).grad_clip(1.0).build()),
                   objective=obj, eval_step_fn=eval_step)   # reference saved once by the objective's FrozenModel
```
  The change list is P-GEN G1-G4, P-RL R1, P-AMP-PARADIGMS A1-A2 and P-PREF-LOSS F1 (Q12). With batched sampling, the per-step cost should approach raw (≈12-15 ms here, inferred from the 3.8 ms batched rollout plus the 2.8 ms overhead).

### Gaps
- No GPU was available, so the GPU statements are inferences from the CPU split and cited external numbers.
- The async/remote rollout paths (TRL AsyncGRPO, vLLM weight sync) were not mapped. NNx declares production RLHF out of scope (`docs/lm.md:475-500`).

## Q2. GRPO fixes (DAPO, Dr. GRPO, GSPO, CISPO) as variant switches of one step

### Takeaway
All five variants are the same NNx objective with five keyword arguments: `variant`, `scale`, `eps_low/eps_high`, `dynamic_sampling` and `overlong`.
- The engine's explicit denominator is what makes DAPO's token-mean and Dr. GRPO's constant normaliser exact under accumulation.
- Parity with the core is ≤1e-8, including μ=2 rollout reuse.
- Every variant learns (val 0.81-0.89; raw 0.81-0.88).
- **Fit: B** relative to a GRPO objective. In practice they inherit Q1's C until P-GEN lands.

### Cited Findings
- **(a)** TRL exposes the same switches:
  - `loss_type` ("dapo" default, "dr_grpo", "cispo", …; `trl/trainer/grpo_config.py:240-266`, `:819-820`);
  - `importance_sampling_level` token/sequence for GSPO (`:211`, `:778`);
  - `scale_rewards` (`:807`), `epsilon_high` (`:723`) and `num_iterations` (`:707`).
- The papers' fixes:
  - DAPO: clip-higher 0.2/0.28, dynamic sampling, token-level loss and overlong shaping (`research_posttraining_efficiency.md:111`).
  - Dr. GRPO: no length or std normalisation (`:112`).
  - GSPO: length-normalised sequence ratio (`:113`).
  - CISPO: clip the detached IS weight, TRL cap 5.0 (`:114`).
- **(b)** Each variant maps to code:
  - GSPO's sequence ratio and CISPO's detached clipped weight are at `code/post_a/01_grpo.py:235-242`.
  - The aggregation switch is at `:249-254`:
    - `grpo`/`gspo`: `LossTerm(Σ per-sequence token means, n_seq)`
    - `dr_grpo`: `LossTerm(Σ, n_seq·max_new)`
    - `dapo`/`cispo`: `LossTerm(Σ, Σmask)`
  - Dynamic sampling (mask zero-variance groups) is at `:227`.
  - Overlong shaping is at `:264-267`.
- Results (`02_grpo_variants.out:7-11`), each as reward first5 → last5, then val p_correct and raw val:

  | Variant | Reward | Val p_correct | Raw val |
  |---|---|---|---|
  | grpo | 0.394 → 0.875 | 0.861 | 0.878 |
  | dapo | 0.394 → 0.812 | 0.849 | 0.844 |
  | dr_grpo | 0.394 → 0.844 | 0.866 | 0.854 |
  | gspo | 0.381 → 0.838 | 0.814 | 0.814 |
  | cispo | 0.381 → 0.863 | 0.886 | 0.840 |

  Parity with the core is 0.0 to 1.0e-8.
- The DAPO pieces check out in isolation:
  - keep mask `[0,0,0,0,1,1,1,1,0,0,0,0]`;
  - overlong penalty `[0, 0, -0.5, -1]`;
  - group/none/batch advantage scaling (`02_grpo_variants.out:12-14`).
- **(d)** Per update (μ=2, so half the updates reuse a rollout; single run, not min of 5), NNx vs raw is 34.0-39.1 vs 7.6-8.4 ms (`02_grpo_variants.out:7-11`).
- LOC: 108 for all five variants (`:15`), against TRL's 4,812 lines (Q1).

### Inferences
- Under accumulation, DAPO's normaliser must be the token count of the whole update window. LossTerm gives exactly Σnum/Σden over the window (`src/nnx/objectives.py:16-30`). A raw loop with `.mean()` per microbatch gets this wrong for ragged completions. Here NNx is more correct than a naive loop, not just more convenient.
- DAPO's real dynamic sampling over-samples prompts until the batch is full. The mask-only version here keeps batch shapes fixed. Proper resampling needs a rollout loop that can draw more prompts than one loader batch: P-RL `dynamic_sampling="resample"` with a bound.
- GPU: the variants differ only in elementwise ops, so their relative GPU cost equals the rollout-dominated GRPO cost (Q1).
- **(e) Fit grade: B.** With P-RL each variant is one kwarg, `grpo_objective(loss_type="dapo"|"dr_grpo"|"cispo", importance_sampling_level="sequence", epsilon_high=..., dynamic_sampling=..., overlong=OverlongShaping(max_len, cache_len))` (**PROPOSED**, Q12 R1), using TRL's names so recipes port verbatim.

### Gaps
- Single seed on a toy task, so the variant ranking is not meaningful.
- GSPO used the paper's tiny clip range (3e-4/4e-4), and sensitivity was not explored.
- DAPO's resample mode was not implemented.
- TRL's exact accumulation normalisation for "dapo" was not checked line by line.

## Q3. DPO family (IPO, cDPO, rDPO, RPO, length-normalised): what the DPO paradigm provides, and how far `train_step_fn=` / `objective=` stretch

### Takeaway
`dpo_train_step_factory` provides only sigmoid DPO, with four separate forwards, fp32 only and no accumulation.
- A 26-line `PreferenceObjective` (plus a 22-line per-row loss table) over the private `_response_logprobs` reproduces the factory's trajectory to 1.19e-7.
- It adds cDPO, rDPO, IPO, hinge, length-normalised DPO and RPO with core parity 0.0, and accumulation + bf16 work.
- `objective=` stretches to the whole family. `train_step_fn=` would too, but it inherits the paradigm refusals.
- **Fit: B.**

### Cited Findings
**What the paradigm provides**
- `dpo_train_step_factory(ref_model, *, beta=0.1, pad_token_id=None, prompt_packing=True)` is at `src/nnx/paradigms/dpo.py:48-54`.
- It raises `TypeError` unless the reference has a `.net` (`:135-138`).
- Each step it refuses a reference that shares parameters with the policy, then freezes it (`freeze_apart`, `:154-156`).
- It runs four forwards, with the reference under `pinned_eval` + `no_grad` (`:160-187`).
- The loss is sigmoid only: `-F.logsigmoid(beta * (pi_logratios - ref_logratios)).mean()` (`:192-194`).
- The step is wrapped `full_precision_only(imperative_step(...))` (`:222`).
- The batch check only verifies a 3-tuple of tensors (`:225-244`).
- The log-prob helper `_response_logprobs` is private (`:334`), with packed-layout helpers at `:358` and `:383`.

**Paradigm limits**
- `finalize_step` paradigms refuse mixed precision and `accumulate_grad_batches != 1` (`src/nnx/_step_helpers.py:375-389`).
- `full_precision_only` marks a step that `train` refuses with a reduced precision policy (`src/nnx/precision.py:82-90`).
- `finalize_step` reads `float(loss.detach())` each step (`_step_helpers.py:335`).
- NNx's own docs: "There's no IPO / cDPO / RPO variant, no offline reference log-prob cache and no PEFT integration (no LoRA-DPO)". The four forwards "dominate memory and time" for ~7B models (`docs/dpo.md:205-224`).

**(a) Research reference**
- The c02 `preference_loss` is at `code/post_a/03_dpo_family.py:84-115`.
- The raw loop is at `:132-160`: 25 LOC plus a 32-LOC core (`03_dpo_family.out:21`).
- TRL runs one forward over `[chosen; rejected]` (`trl/trainer/dpo_trainer.py:348-355`).
- TRL's `loss_type` is a list over sigmoid, hinge, ipo, robust, sigmoid_norm, … (`trl/trainer/dpo_config.py:82`, `:246-247`), with `label_smoothing` (`:289`) and `ld_alpha` (`:263-269`).
- TRL's DPO is 2,238 lines (`wc -l` of `dpo_trainer.py` + `dpo_config.py`).

**(b) NNx today**
- `NNPreferenceDataset` yields padded `(prompt (16,4), chosen (16,3), rejected (16,3))` batches (`03_dpo_family.out:6`; `src/nnx/nn/dataset/nn_preference_dataset.py:85`).
- `row_losses` (`03_dpo_family.py:180-202`) holds the per-row formulas.
- `PreferenceObjective` (`:205-236`) returns `LossTerm("pref", loss.sum(), len(P))` and records reward accuracy and margin.
- The reference is checkpointed via `FrozenModelState` (`:165-177`, `:253`).

**Results**
- The factory and `PreferenceObjective("dpo")` give the same 54-step trajectory, max |loss diff| 1.19e-07; val 0.755 / 0.755; reward accuracy 1.00 / 1.00 (`03_dpo_family.out:7`).
- Core parity is 0.0 for dpo, cdpo, robust, ipo, hinge, dpo_norm and rpo (`:8`).
- Val p_correct from 0.315, with NNx equal to raw for every type (`:10-16`):

  | Type | Val p_correct |
  |---|---|
  | dpo | 0.755 |
  | cdpo | 0.755 |
  | robust | 0.756 |
  | ipo | 0.786 |
  | hinge | 0.757 |
  | dpo_norm | 0.793 |
  | rpo | 0.836 |

- Refusals and what works:
  - `[refused]` factory + `accumulate_grad(2)` (`ValueError`, `:17`);
  - `[refused]` factory + bf16 (`PrecisionUnsupportedError`, `:18`);
  - `[ok]` Objective + accumulate(2) + bf16 (`:19`).
- Sharp edge: `(prompt, completion, label)` rows pass the factory's batch check and then fail inside torch with `RuntimeError: Tensors must have same number of dimensions` (`05_kto.out:7`).

**(d) Efficiency** (B=16, per step, `03_dpo_family.out:20`)

| Path | ms per step |
|---|---|
| NNx factory | 9.85 |
| NNx objective | 10.54 |
| raw 4-forward | 9.71 |
| raw concatenated 2-forward (TRL layout) | 6.19 |

LOC: NNx 75, of which `FrozenModelState` 9, `row_losses` 22 and the objective 26 (`:21`).

### Inferences
- `objective=` is the right extension point for every reference-model paradigm. It inherits accumulation, bf16, clipping and the non-finite policy from the engine. Every `finalize_step` paradigm refuses the first two.
- NNx overhead is small:
  - +1.4% for the factory and +8.5% for the objective, against the equivalent raw 4-forward loop.
  - The bigger cost is the four-forward layout itself. The concatenated layout is 36% cheaper on CPU (6.19 vs 9.71 ms).
  - On GPU, one forward of 2B rows also halves kernel launches and improves utilisation at small B.
- **GPU memory:** the reference doubles the weight memory. Two remedies:
  - precompute the reference log-probs once per dataset (TRL `precompute_ref_log_probs`, `research_posttraining_efficiency.md:121`);
  - use the adapters-disabled policy as the reference (Q7: avoids a full copy).
- **(e) Fit grade: B.**
- **(c) PROPOSED NNx version** (Q12 F1-F3, A2):
```python
from nnx import dpo_objective                                   # PROPOSED
obj = dpo_objective(ref, loss_type="sigmoid", beta=0.1)                         # DPO
obj = dpo_objective(ref, loss_type="sigmoid", label_smoothing=0.1)              # cDPO (TRL naming)
obj = dpo_objective(ref, loss_type="robust", label_smoothing=0.1)               # rDPO
obj = dpo_objective(ref, loss_type="ipo", beta=0.1)                             # IPO
obj = dpo_objective(ref, loss_type="sigmoid_norm")                              # length-normalised
obj = dpo_objective(ref, loss_type="sigmoid", rpo_alpha=1.0)                    # RPO
run = policy.train(params=NNTrainParams(..., train_loader=ds.train_loader,
                   optim=NNOptimParams.builder().adam(max_lr=1e-3).accumulate_grad(4).build()),
                   objective=obj)                    # concatenated forward, bf16 + accumulation allowed
```

### Gaps
- TRL's weighting variants (WPO `use_weighting`, LD-DPO `ld_alpha`), f-divergences and multi-loss weighting were not reproduced.
- Results are single-seed on a toy task. No LLM-scale DPO run.

## Q4. SimPO and ORPO (reference-free)

### Takeaway
The factory refuses a missing reference (`TypeError`). The same `PreferenceObjective` with `ref=None` covers SimPO (length-normalised margin with γ) and ORPO (NLL + log-odds) with core parity 0.0, and accumulation + bf16 work.
- Per step it is 20-24% cheaper than DPO: no reference forwards.
- **Fit: B.**

### Cited Findings
- **(a)** The core formulas are at `code/post_a/04_simpo_orpo.py:88-115` (c02).
- TRL implements SimPO as `CPOTrainer(loss_type="simpo")` and ORPO in `trl.experimental` (`research_posttraining_efficiency.md:182`). Sizes: 1,099 lines (`trl/experimental/cpo/cpo_trainer.py`) and 1,067 lines (`trl/experimental/orpo/orpo_trainer.py`).
- Hyper-parameters: SimPO β=2.0, γ=0.5; ORPO β=0.1 (`04_simpo_orpo.py:281-282`).
- **(b)** `[refused] dpo_train_step_factory(ref_model=None): TypeError ... needs an NNModel reference` (`04_simpo_orpo.out:6`; `src/nnx/paradigms/dpo.py:135-138`).
- Parity 0.0 for both (`04_simpo_orpo.out:7-8`).
- Val p_correct, the same in NNx and raw:
  - SimPO 0.610, margin +5.67;
  - ORPO 0.826, margin +0.313 (`:10-11`).
- SimPO objective + accumulate(2) + bf16 runs (`:12`).
- For reference-free losses, rewards and margins are length-normalised (`03_dpo_family.py:230-233`).
- **(d)** Per step (`04_simpo_orpo.out:13`):

  | Path | ms per step |
  |---|---|
  | NNx DPO objective | 9.97 |
  | NNx SimPO | 7.93 |
  | NNx ORPO | 7.54 |
  | raw SimPO concatenated | 6.12 |

  LOC: research 9 + seq_logps 4 + core 32, against the shared 75-line objective (`:14`).

### Inferences
- GPU: dropping the reference saves its weight memory and half the forwards. On GPU this is the main reason to choose SimPO/ORPO, and NNx today already gets it via `objective=`.
- SimPO's lower toy score most likely reflects untuned β/γ on a 2-token response. It is not an NNx issue, since raw gives the same 0.610.
- **(e) Fit grade: B.** **(c) PROPOSED**: `dpo_objective(None, loss_type="simpo", beta=2.0, simpo_gamma=0.5)` and `dpo_objective(None, loss_type="orpo", beta=0.1)` (Q12 F2). A reference passed with simpo/orpo is refused, not silently forwarded.

### Gaps
- SimPO's β/γ sweep and ORPO's λ sweep were not run.
- Paper benchmark numbers come from search summaries (`research_posttraining_efficiency.md:3`), not re-fetched.

## Q5. KTO (unpaired desirable / undesirable feedback)

### Takeaway
A 48-line `KTOObjective` (4 forwards; KL reference point z0 from batch-rolled mismatched pairs, detached and clamped at 0 as TRL does) reproduces the c02 `kto_loss` exactly. It learns 0.315 → 0.724 (raw 0.724) with accumulation + bf16.
- NNx has no unpaired dataset.
- The DPO factory accepts unpaired triples and fails late with a raw torch error.
- **Fit: B.**

### Cited Findings
- **(a)** The c02 `kto_loss` is at `code/post_a/05_kto.py:84-89`. The raw loop is `:102-120` (15 LOC + 7 core, `05_kto.out:13`).
- TRL builds the KL completions by rotating completions by one (`trl/trainer/kto_trainer.py:1238-1240`). It sets `kl = (KL_logps - ref_KL_logps).mean().detach()`, gathers it, and applies `.clamp(min=0)` (`:1530-1533`). TRL's KTO trainer is 1,770 lines.
- The paper claims KTO matches or beats DPO from 1B to 30B and tolerates up to 90% fewer desirable examples (`research_posttraining_efficiency.md:188`).
- **(b)** `KTOObjective` (`05_kto.py:140-166`): `Ykl = Y.roll(1, 0)`, z0 per microbatch, `LossTerm("kto", rows.sum(), len(P))`.
- The data has 94 desirable and 226 undesirable rows, with `w_d·n_d/(w_u·n_u)` = 1.04 (`05_kto.out:6`), following TRL's [1, 4/3] guidance (`05_kto.py:200`).
- Results:
  - `[refused]` `dpo_train_step_factory` on `(prompt, completion, label)` rows: `RuntimeError` (`05_kto.out:7`), because the factory's batch check only verifies a 3-tuple of tensors (`src/nnx/paradigms/dpo.py:225-244`).
  - Parity 0.0 (`05_kto.out:8`).
  - NNx val [0.544, 0.652, 0.724], last-step z0 0.000, rewards +0.76 / −2.32 (`:9`). Raw 0.724 (`:10`).
  - Accumulate(2) + bf16 runs (`:11`).
- **(d)** 8.01 ms vs 6.82 ms per step, +17% (`05_kto.out:12`). LOC 22 vs 48 (`:13`).

### Inferences
- Under accumulation, z0 is per microbatch, just as TRL's is per device micro-step before the cross-device gather. A window-level z0 would need a two-pass objective. Keep microbatch semantics and document them.
- GPU: KTO's 4 forwards per row, two of them reference forwards, cost the same as DPO. The KL-pair forwards can be skipped when z0 is fixed at 0 (TRL `calculate_KL`, `kto_trainer.py:1531`).
- **(e) Fit grade: B.** **(c) PROPOSED**: `kto_objective(ref, beta=0.1, desirable_weight=1.0, undesirable_weight=0.4)` with `NNUnpairedPreferenceDataset(prompts, completions, labels, tokenizer, ...)` (Q12 F4). The DPO batch check should refuse 1-D third entries with a message naming KTO.

### Gaps
- TRL's distributed gather of z0 has no NNx analogue checked here; NNx's DDP mode was not exercised.
- APO, BCO and other unpaired variants were not mapped.

## Q6. On-policy distillation (TML/Qwen3 sampled reverse KL; GKD; MiniLLM where they differ)

### Takeaway
A 78-line `OnPolicyDistillObjective` covers three modes, with core parity 0.0 and 1.5e-8:
- `rkl`: per-token reverse-KL advantage on student samples, discount 0;
- `rkl_togo`: reward-to-go, the MiniLLM-style sequence signal;
- `gkd`: generalised JSD with β=0.5 over the full vocab.

Student p_correct goes from 0.315 to 0.742 / 0.764 / 0.909, with answer-slot KL to the teacher falling from 3.39 to 0.19 for GKD.
- NNx's own `kd_objective` refuses `(B,T,V)` logits.
- Rollouts have the same batch-1 bottleneck as GRPO (58.3 vs 11.0 ms).
- **Fit: C** today, B after P-GEN, A with P-RL R2.

### Cited Findings
- **(a)** The c03 core is at `code/post_a/06_onpolicy_distill.py:85-109` (`opd_sampled_reverse_kl_loss`, `generalized_jsd_loss`). The raw loop is `:123-149` (23 LOC + 25 core, `06_onpolicy_distill.out:13`).
- TRL 1.19 `DistillationConfig.beta` defaults to 1.0. Its help text: "0.0 = forward KL, 0.5 = JSD, 1.0 = reverse KL" (`trl/trainer/distillation_config.py:376-380`). Sizes: `distillation_trainer.py` 2,381 lines; experimental GKD 449 lines.
- Qwen3's ablation: on-policy distillation beat RL on AIME with ~1/10 of the GPU-hours (`research_posttraining_efficiency.md:195`).
- **(b)** The teacher (d=64, clean SFT) scores 0.992. The student (d=32, noisy SFT) scores 0.315, with answer KL 3.388 (`06_onpolicy_distill.out:5`).
- `[refused] kd_objective(teacher) on (B,T) token batches: ValueError: the kd_objective step scores (rows, classes) logits, got shape (16, 5, 16)` (`:6`). The cause is `require_row_logits` (`src/nnx/_step_helpers.py:407-415`) called by `KDObjective` (`src/nnx/objectives.py:416`). `softened_kl` is the 2-D Hinton loss (`_step_helpers.py:427-432`).
- `OnPolicyDistillObjective` (`06_onpolicy_distill.py:169-226`) has the same `generate()` rollout as GRPO (`:182-196`), teacher logits under no_grad (`:204-205`) and `LossTerm("distill", num, Σmask)` (`:221`).
- Results, as (p_correct, answer KL) per epoch:

  | Mode | NNx epoch 1 | NNx epoch 2 | NNx epoch 3 | Raw loop | Source |
  |---|---|---|---|---|---|
  | rkl | (0.466, 2.523) | (0.632, 1.468) | (0.742, 0.906) | (0.715, 1.064) | `06_onpolicy_distill.out:7-8` |
  | rkl_togo | (0.473, 2.483) | (0.641, 1.437) | (0.764, 0.788) | not run | `:9` |
  | gkd | (0.671, 1.201) | (0.838, 0.439) | (0.909, 0.19) | (0.905, 0.204) | `:10-11` |

- **(d)** 58.3 ms vs 11.0 ms per step for 8 prompts × 4 samples (`06_onpolicy_distill.out:12`). LOC 48 vs 78 (`:13`).

### Inferences
- OPD needs the same three pieces as GRPO: batched student sampling, per-token log-probs, and a frozen second model. Building P-GEN and P-RL together serves both, as `research_posttraining_efficiency.md:817` also concludes.
- **GPU:** the rollout dominates exactly as in Q1. GKD also materialises teacher and student `(N,T,V)` log-softmaxes, which costs memory at real vocab sizes. The sampled reverse-KL mode needs only gathered per-token log-probs and is the memory-cheap default (it is the TML/Qwen3 recipe).
- MiniLLM differs from `rkl_togo` in more than reward-to-go: it also uses length normalisation, teacher-mixed sampling and PPO-style clipping. Only the reward-to-go signal was reproduced.
- **(e) Fit grade: C → B (P-GEN) → A (P-RL R2).**
- **(c) PROPOSED** (Q12 R2, A3):
```python
from nnx.paradigms.rl import onpolicy_distill_objective        # PROPOSED
obj = onpolicy_distill_objective(teacher, mode="reverse_kl", num_generations=4, max_new_tokens=4)
obj = onpolicy_distill_objective(teacher, mode="gkd", beta=0.5)   # TRL meaning of beta
run = student.train(params=..., objective=obj)                   # teacher frozen + saved once (FrozenModel)
```
  Separately, `KDObjective` should accept sequence logits `(B,T,V)` with a mask for offline sequence KD instead of refusing (Q12 A3).

### Gaps
- TRL GKD's `lmbda` (the fraction of on-policy batches) and `seq_kd` were not mapped.
- MiniLLM's full recipe was not implemented.
- Teacher/student tokenizer mismatch (GOLD, ULD) is out of scope here.

## Q7. LoRA upgrades (rsLoRA, PiSSA init, LoRA+, adapter merge / unmerge / disable)

### Takeaway
**Works today with no extra code:**
- rsLoRA: pass `alpha·√r`.
- LoRA+: `NNParamGroupSpec(name_pattern="*lora_B", lr_multiplier=16)`.
- DoRA: `apply_dora_to`.

**Needs small helpers over `LoRALinear` fields:** PiSSA init, merge/unmerge and disable (5-10 lines each).

**Sharp edges:**
- `apply_lora_to` leaves 672 non-adapter params trainable.
- The adapter file stores no r, alpha or scaling.
- A PiSSA adapter-only save loses the mutated base (output gap 4.86).
- `from_checkpoint` cannot rebuild runtime LoRA.
- The transform recipe has no rsLoRA or init option.

**Fit:** A for rsLoRA, LoRA+ and DoRA; B for PiSSA and merge/disable.

### Cited Findings
**(a) Research reference**
- The c04 core (PEFT 0.22 semantics) is at `code/post_a/07_lora_upgrades.py:87-117`. The raw loop is `:128-151` (20 LOC + 33 core, `07_lora_upgrades.out:20`).
- PEFT:
  - `scaling = lora_alpha / math.sqrt(r)` under `use_rslora` (`peft/tuners/lora/layer.py:282-283`);
  - `pissa_init` (`:484`), `merge` (`:1054`), `unmerge` (`:1123`);
  - `disable_adapter` (`peft/peft_model.py:1069`);
  - `create_loraplus_optimizer(..., loraplus_lr_ratio)` with `lr * loraplus_lr_ratio` for B (`peft/optimizers/loraplus.py:32-33`, `:107`).
- PEFT's LoRA layer file is 2,947 lines; loraplus is 125.

**(b) NNx facts**
- `LoRALinear` sets `scaling = alpha / r` (`src/nnx/peft/lora.py:125-129`).
- It allocates A and B "by torch, not by the weight … so a quantized weight subclass … needs no allocator" (`:139-146`).
- Its forward is `base(x) + (dropout(x) @ A.T @ B.T) * scaling` (`:163-167`).
- `apply_lora_to(module, *name_patterns, r=8, alpha=16.0, dropout=0.0) -> int` is at `:177-183`.
- `save_lora_weights` saves only the `lora_A`/`lora_B` tensors and "records no transformation recipe" (`:280-290`). `load_lora_weights` is at `:322`.
- Grepping `src/nnx/peft/*.py` and `src/nnx/quantize/*.py` finds no `merge`, `disable`, `rslora`, `pissa` or `nf4` symbols.
- `transforms.lora(*targets, r, alpha, dropout)` has no rsLoRA or init option (`src/nnx/transforms.py:208-212`).
- Supporting APIs:
  - `NNParamGroupSpec` (`src/nnx/finetune/param_groups.py:31-69`);
  - `build_param_groups` (`:151`);
  - `NNOptimParams.builder().param_groups(...)` (`src/nnx/nn/params/nn_optim_params_builder.py:247`);
  - `freeze(module, *patterns)` (`src/nnx/finetune/freezing.py:25`);
  - `apply_dora_to` (`src/nnx/peft/dora.py:290`).

**NNx today helpers** (`07_lora_upgrades.py`)
- `pissa_init_` (`:160-169`), `merge_` / `unmerge_` (`:171-182`), `adapters_disabled` (`:184-194`).
- `LoRADPOObjective` uses the adapters-disabled policy as its reference (`:211-224`).

**Results** (r=4, α=8, 2 epochs on clean labels; `07_lora_upgrades.out:8-12`)
- `apply_lora_to` alone leaves 672 params trainable: the norms and the tied embedding (`07_lora_upgrades.out:6`).

| Variant | Trainable | Scaling | Init drift | p_correct | Val NLL |
|---|---|---|---|---|---|
| LoRA | 4344 | 2.0 | 0 | 0.533 | |
| rsLoRA | 4344 | 4.0 | | 0.606 | |
| PiSSA | | | 4.3e-6 | 0.642 | |
| LoRA+ | | | | 0.703 | 0.183 |
| DoRA | 5004 | | | 0.550 | |
| raw c04 loop | | | | 0.525 | |

The raw c04 loop is at `07_lora_upgrades.out:18`.
- LoRA+ groups built by NNx: `[(10, 0.048), (10, 0.003)]`, equal to the core's in a different order (`:13`).
- Merge, unmerge and disable diffs are 3.3e-6, 1.5e-6 and 1.9e-6 (`:14`).
- The PiSSA adapter-only round trip loads 20 tensors but leaves a gap of 4.86 (`:15`).
- The rsLoRA round trip is exact only if the caller re-passes `alpha·√r` (`:16`).
- LoRA-DPO with the adapters-disabled reference: loss 0.6931 → 0.5909, p 0.411, and it avoids a 100,736-byte reference copy (`:17`). The factory refuses a reference sharing parameters (`src/nnx/paradigms/dpo.py:154-156`).

**(d) Efficiency**
- 7.59 ms vs 6.61 ms per step, +15% (`07_lora_upgrades.out:19`).
- LOC: 56 helper lines, with 0 needed for rsLoRA and LoRA+ (`:20`).

### Inferences
- **GPU:**
  - LoRA+ and rsLoRA are free.
  - Merging removes two skinny matmuls per wrapped Linear at inference.
  - The adapters-disabled reference saves a full model copy of memory (100,736 bytes here; a whole bf16 model at LLM scale).
  - Disabling by `scaling=0` still computes the low-rank branch. The proposed `disable_adapters` should skip it.
- The trainable-norms default differs from PEFT and silently changes what "LoRA" trains, so results are not comparable with PEFT recipes. It needs a `freeze_others` switch, or at least a warning.
- **(e) Fit grade:** A (rsLoRA via α√r, LoRA+, DoRA); B (PiSSA, merge/unmerge, disable, adapter metadata).
- **(c) PROPOSED** (Q12 L1-L4, N2):
```python
n = apply_lora_to(net, "blocks.*", r=4, alpha=8, use_rslora=True, init="pissa", freeze_others=True)   # PROPOSED
optim = NNOptimParams.builder().adamw(max_lr=3e-3).loraplus(ratio=16.0).build()                      # PROPOSED
with disable_adapters(net): ref_logits = net(x)                                                     # PROPOSED
merge_lora(net); ...; unmerge_lora(net); merge_and_unload(net)                                     # PROPOSED
save_lora_weights(net, path)   # PROPOSED: writes r/alpha/use_rslora/init; refuses PiSSA without include_base_residual=True
```

### Gaps
- Single-seed toy comparisons (LoRA+ best, rsLoRA > LoRA) are not evidence of method ranking.
- LoftQ, OLoRA, EVA init and multi-adapter switching were not mapped.

## Q8. QLoRA / NF4 frozen base

### Takeaway
torchao's `NF4Tensor` works as the frozen base under NNx `LoRALinear`, via a 21-line helper (`nf4_base_` + `freeze` + `apply_lora_to`).
- `CausalLMTask` trains it (CE 0.899 → 0.243; p 0.661 vs fp32-base LoRA 0.658; raw core 0.695).
- Frozen block weights are 7.7x smaller (4.1 bits/param).
- **Three refusals:**
  - torchao's block-size assertion at the default FFN width;
  - NNx's state-dict snapshot deep-copies NF4 tensors, and torchao `clone` re-quantizes them with default block sizes;
  - `from_checkpoint` refuses the runtime topology.
- CPU step: 21.5 vs 13.5 ms.
- **Fit: B.**

### Cited Findings
- **(a)** The c05 core (fp32 absmax, no double quant) is at `code/post_a/08_qlora_nf4.py:88-119`. The raw loop is `:141-161` (17 LOC + 30 core, `08_qlora_nf4.out:16`).
- QLoRA stores the base in 4-bit NormalFloat with 64-element blocks and double-quantised scalers. bitsandbytes is MIT; torchao ships `to_nf4(tensor, block_size=64, scaler_block_size=256)` (`research_posttraining_efficiency.md:295`).
- torchao internals:
  - `to_nf4` is at `torchao/quantization/quantize_/workflows/nf4/nf4_tensor.py:1087-1089`.
  - `LinearNF4` autograd keeps the NF4 weight for backward (`:1063-1084`).
  - `F.linear` is overridden for `NF4Tensor` (`:1147`).
  - `clone` returns `to_nf4(args[0][0].get_original_weight())`, which re-quantizes with the default sizes (`:199-203`).
  - Shape assertions: numel % block_size (`:665-671`) and scalers % scaler_block_size (`:759-762`).
- **(b)** NNx facts:
  - `_snapshot_state_dict` is `deepcopy(state)` (`src/nnx/nn/params/nn_checkpoint.py:205-207`), used by `train` (`src/nnx/nn/nn_model.py:6005`) and checkpointing (`:696`).
  - The SwiGLU hidden size is `int(2·ffn_mult·d_model/3)` (`src/nnx/nn/net/transformer_layers.py:148-153`), which is 85 for d=32.
  - `from_checkpoint` refuses "a transformed topology (LoRA wrappers or low-rank factors) [that] record[s] no transformation recipe" (`src/nnx/nn/nn_model.py:1235-1241`).
- NNx today helper: `nf4_base_` and `qlora` (`08_qlora_nf4.py:166-176`). It uses the torchao NF4 tensor as `nn.Parameter(..., requires_grad=False)`, and `LoRALinear` wraps it unchanged.
- Results:
  - `[refused]` `to_nf4` on 85×32 (`08_qlora_nf4.out:5`).
  - `[refused]` NNx `train()` on a d=32 NF4 base with scaler block 16: the snapshot's `NF4Tensor.clone` asserts (`:6`).
  - So the d=128, FFN 256 base is used (p 0.340, `:7`).
  - NF4 relative weight error is 0.0899 for both torchao and the core (`:8`).
  - fp32 1,310,720 bytes → 169,720 bytes, 7.7x (`:9`).
  - QLoRA wraps 10 NF4 Linears with 15,360 trainable params and output drift 1.246 (`:10`); it trains to 0.661 (`:11`).
  - fp32-base LoRA reaches 0.658 (`:12`) and the raw core 0.695 (`:13`).
  - `[refused]` `from_checkpoint` (`:14`).
- **(d)** Per step (`08_qlora_nf4.out:15`):

  | Path | ms per step |
  |---|---|
  | NNx torchao NF4 | 21.48 |
  | NNx fp32 LoRA | 13.52 |
  | raw core NF4 | 13.66 |

  LOC: research 17 + core 30 vs NNx 21 (`:16`).

### Inferences
- 169,720 bytes × 8 / 327,680 frozen params ≈ 4.14 bits per parameter, including the double-quantised scalers. The memory saving is the point of QLoRA on GPU, and NNx gets it today through torchao with no NNx change.
- On CPU, torchao's NF4 path (double dequantisation, then fp32 matmul) costs +59% per step over fp32. On GPU the dequant kernel runs per forward, as in bitsandbytes. The usual trade is a slower step for 4-bit base memory, but no GPU measurement was made here.
- The clone/re-quantize issue is NNx-visible: any NNx feature that deep-copies the state dict breaks NF4 with non-default block sizes. These are the train snapshot and checkpoint snapshots. The fix belongs in `_snapshot_state_dict` (Q12 L6).
- **(e) Fit grade: B.**
- **(c) PROPOSED** (Q12 L4-L6):
```python
from nnx.quantize import quantize_nf4_                      # PROPOSED (validates shapes; torchao optional extra)
from nnx.transforms import TransformRecipe, nf4, lora       # nf4() PROPOSED; lora(use_rslora=...) PROPOSED
recipe = TransformRecipe([nf4("blocks.*"), lora("blocks.*", r=4, alpha=8)])   # replayable -> from_checkpoint works
```

### Gaps
- No GPU, so GPU step time and peak memory of NNx+torchao NF4 against bitsandbytes were not measured.
- The QLoRA paper's single-GPU headline numbers were not re-fetched in this session.
- Paged optimizers and double-quant ablations were not mapped.

## Q9. What does `GenerativeNNModel.generate` support, and what is the cleanest workaround?

### Takeaway
`generate` decodes one string prompt to a string:
- options: temperature, top-k, top-p, repetition penalty, string stop, seed, KV cache, logits chains and `on_token`;
- no batch, no token ids except through `on_token`, no log-probs.

The cleanest NNx-only workaround is one `generate(..., on_token=ids.append, seed=...)` per sample, followed by one batched no-grad forward for log-probs. It is correct and seeded, but 13x slower than a batched sampler here.

The underlying `TransformerNN.forward_with_cache` already takes `(batch, seq)`, so a batched `sample()` is mostly plumbing: padding masks, batched processors and sampler.

### Cited Findings
- The signature is `generate(self, prompt: str, *, max_new_tokens=64, temperature=1.0, top_k=None, top_p=None, repetition_penalty=1.0, stop=None, seed=None, use_cache=True, logits_chain=None, on_token=None, logits_pipeline=None) -> str` (`src/nnx/nn/generative_nn_model.py:89-104`).
- `generate` encodes the prompt with the model's tokenizer (`:204`).
- It makes a per-call `torch.Generator` on the model device when `seed` is set (`:244-251`).
- It falls back to no cache if the net lacks `forward_with_cache` (`:256-257`).
- The decode loops (`_generate_no_cache`, `_generate_with_cache`) are at `:299-415`.
- `sample_next_token` refuses anything but `(1, vocab)` (`src/nnx/generation/sampling.py:17`, `:34-35`).
- Logits processors take `token_history: list[int]`, a single sequence (`src/nnx/generation/logits_processors.py:29`).
- `TransformerNN.forward_with_cache(tokens: (batch, seq), past_kvs)` is at `src/nnx/nn/net/transformer_nn.py:103-125`.
- The KV cache is concat-based (`performance_avenues.md:14`). Docs: "KV-cache acceleration on by default" (`docs/lm.md:475-500`).
- Measured: 32 `generate()` calls take 51.0 ms (≈1.6 ms per call, ≤4 new tokens), against 3.8 ms for one batched 32-row sampler (`01_grpo.out:13`).

### Inferences
- The workaround is the right NNx-today choice. It keeps seeds, stop handling and processors, and per-token log-probs are recomputed by a no-grad forward that RL needs anyway when μ>1.
- A raw batched sampler on `model.net` (`01_grpo.py:127-139`, 12 lines) is faster. It bypasses NNx processors and the KV cache, so it belongs in research code only.
- Equal-length prompts (as here) could batch through `forward_with_cache` today. Ragged prompts need a key-padding mask and position ids.
- **(c) PROPOSED** P-GEN (Q12 G1-G4): `GenerativeNNModel.sample(prompts, *, num_samples, max_new_tokens, temperature, top_k, top_p, repetition_penalty, stop_token_ids, seed, return_logprobs, use_cache) -> SampleBatch(prompt_ids, prompt_mask, completion_ids, completion_mask, logprobs, group_index, finished)`.

### Gaps
- Not checked: whether the logits processors work unchanged on `(N,V)` inputs other than through `token_history`, and how the sliding window should behave in batched decode.

## Q10. Can a reference or teacher model be NNx-managed?

### Takeaway
Partly. Freezing exists but is private (`freeze_apart`) and per paradigm. Checkpointing works for any object passed as a `StatefulComponent`: a 9-line `FrozenModelState` saved the reference with the run. But it saves the full reference in every checkpoint sidecar (8 files in a 3-epoch run). `KDObjective` freezes its teacher but does not checkpoint it.

A LoRA policy can serve as its own reference with adapters disabled, which avoids the copy entirely, but the DPO factory refuses that layout. Needed: a public `freeze_reference`, a `FrozenModel` component saved once, and `ref_model="adapters_disabled"`.

### Cited Findings
- Components are discovered from callbacks, `train_step_fn`, `eval_step_fn`, `objective` and `components=` (`src/nnx/nn/nn_model.py:5511-5515`; `src/nnx/components.py:266-281`).
- The `StatefulComponent` protocol is `component_spec`, `component_state`, `load_component_state` (`src/nnx/components.py:130-142`).
- JEPA's EMA target encoder is an in-tree precedent component (`src/nnx/paradigms/jepa.py:532-556`).
- `freeze_apart` is private (`src/nnx/_step_helpers.py:173`). The DPO factory calls it every step (`src/nnx/paradigms/dpo.py:154-156`) and runs the reference under `pinned_eval` (`:173`).
- `KDObjective.check_run` refuses a teacher sharing parameters with the student, then freezes it (`src/nnx/objectives.py:392-402`). `objectives.py` defines no `component_state`, so the teacher is not checkpointed.
- Measured: the reference appears in 8 sidecar files, unchanged, with requires_grad False (`01_grpo.out:8-9`). The adapters-disabled reference avoids a 100,736-byte copy (`07_lora_upgrades.out:17`).
- `from_checkpoint` of runtime-transformed weights is refused without a recipe (`src/nnx/nn/nn_model.py:1235-1241`; `08_qlora_nf4.out:14`).

### Inferences
- Saving the reference in every checkpoint is a GPU-scale loss: a 7B bf16 reference adds ~14 GB per checkpoint (inferred: 2 bytes × 7e9). A `FrozenModel(save="once")` component that stores a hash plus one file fixes it.
- **(c) PROPOSED**: P-AMP-PARADIGMS A1-A2 (Q12) and `dpo_objective(ref_model="adapters_disabled")` (F2).

### Gaps
- Not tested: resuming a run from a checkpoint that restores the reference component.

## Q11. Which parts must stay raw PyTorch today (`# not in NNx yet`), and why?

### Takeaway
Every method runs inside NNx's `train()` + `Objective` engine. What stays raw is the method math, plus five missing capabilities:
1. batched sampling with ids and log-probs;
2. a public response log-prob helper;
3. a public reference freeze / frozen-model component;
4. unpaired preference data;
5. LoRA init, merge, disable and NF4 operations.

### Cited Findings
- `# not in NNx yet` markers in the scripts:
  - GRPO: public `freeze_apart` (`01_grpo.py:195`); batched generate with ids and log-probs (`:199-200`); behaviour log-probs from the sampler (`:223`).
  - DPO family: public `freeze_apart` (`03_dpo_family.py:214`); one concatenated forward (`:222`); the private `_response_logprobs` import (`:23`).
  - KTO: public `freeze_apart` (`05_kto.py:149`); unpaired KTO dataset and collator (`:156`).
  - OPD: teacher freeze (`06_onpolicy_distill.py:180`); batched generate (`:183`); teacher per-token log-probs (`:204`).
  - LoRA: `pissa_init_` (`07_lora_upgrades.py:161-162`), `merge_` (`:172-173`), `adapters_disabled` (`:185-186`).
  - QLoRA: `nf4_base_` (`08_qlora_nf4.py:166-167`).
- The method math itself (advantages, clipped ratio, preference rows, KTO, JSD) is ordinary tensor code inside `Objective.__call__` (`01_grpo.py:216-261`; `03_dpo_family.py:180-236`; `05_kto.py:151-166`; `06_onpolicy_distill.py:198-226`).
- `train()` prints a config table and run details unconditionally (`src/nnx/nn/nn_model.py:5632`), which the scripts silence with `contextlib.redirect_stdout` (`01_grpo.py:36-39`).

### Inferences
- None of the raw pieces fight NNx's engine. They are additive, which is why most fits are B.
- The only C items (GRPO, OPD) are C because of rollout cost and missing sampler outputs, not engine incompatibility.

### Gaps
- DDP and `torch.compile` interaction with these objectives was not exercised.

## Q12. Exact NNx changes: refined shared proposals with change lists

### Takeaway
Seven shared proposals cover everything, refined as follows:
- **P-GEN:** gains a `SampleBatch`, a batched sampler and padded batched KV-cache decode.
- **P-PREF-LOSS:** gains a public `response_logprobs`, the TRL loss names, a `kto_objective` and an unpaired dataset.
- **P-RL:** gains an `onpolicy_distill_objective` twin and a `RepeatSampler`.
- **P-AMP-PARADIGMS:** becomes "objective twins + public `freeze_reference` + `FrozenModel(save='once')` + sequence-logit `KDObjective`".
- **P-LORA-OPS:** adds metadata, `freeze_others`, replayable `lora`/`nf4` recipe ops and the NF4 snapshot fix.
- **P-NAMED-PARAMS:** adds names in factory groups and a `.loraplus()` builder.
- **P-STEP-HOOKS:** adds `on_batch_end` and `on_optimizer_update` for step-fn runs.
- **P-VERBOSE (new, S):** silences `train()`.

Recommended order: P-PREF-LOSS F1-F2, P-LORA-OPS L1-L3 and P-AMP A1-A2 first (S/M, they unlock B→A for methods 3-5 and 7), then P-GEN, then P-RL.

### Cited Findings
- Engine guarantees that the proposals rely on: exact window normalisation, autocast, clip and step owned by the engine (`src/nnx/objectives.py:16-30`); `Objective.check_run`, `check_accumulation` and `after_update` hooks (`src/nnx/objectives.py:202-239`).
- The NNx facts each change targets are cited in Q1-Q11 and in the table rows below. Specifically:
  - `generate` is single-prompt (`generative_nn_model.py:89-104`);
  - DPO is sigmoid-only and full precision (`dpo.py:192-194`, `:222`);
  - `_response_logprobs` is private (`dpo.py:334`);
  - `freeze_apart` is private (`_step_helpers.py:173`);
  - LoRA has no rsLoRA, init, merge or disable (`peft/lora.py:125-129`, `:177-183`);
  - the snapshot is a deepcopy (`nn_checkpoint.py:205-207`);
  - the recipe has no options (`transforms.py:208-212`);
  - callbacks have no per-batch hook (`src/nnx/nn/callbacks.py:48-60`), and `on_optimizer_update` is documented for objective runs (`src/nnx/nn/nn_model.py:5193-5200`);
  - optimizer factories receive groups (`src/nnx/optimizers.py:165-186`);
  - `build_param_groups` refuses empty output (`src/nnx/finetune/param_groups.py:243-248`).

### Inferences
Change lists below are **PROPOSED**. Sizes: S < 1 day, M 1-3 days, L > 3 days, including tests and docs.

**P-GEN: batched generation with token ids, per-token log-probs, on device, seeded** (L)
- **G1 sampler** (S)
  - Path: `src/nnx/generation/sampling.py`
  - Signature: `sample_next_tokens(logits: Tensor, *, generator=None) -> LongTensor`
  - Behaviour: `(N,V)` → `(N,)`; per-row greedy marker; `sample_next_token` delegates with N=1.
  - Refusals: ndim≠2, N=0, an all-`-inf` row (name the row).
  - Tests: N=1 equals the old function under the same generator; seeded reproducibility.
- **G2 batched processors** (M)
  - Path: `src/nnx/generation/logits_processors.py`
  - Signature: processors accept `(N,V)` + `token_history: LongTensor (N,T)`.
  - Behaviour: vectorised repetition penalty, top-k and top-p.
  - Refusals: history N ≠ logits N.
  - Tests: batch result equals the row-by-row result.
- **G3 padded batched cache** (M)
  - Path: `src/nnx/nn/net/transformer_nn.py:103`
  - Signature: `forward_with_cache(tokens, past_kvs=None, *, key_padding_mask=None, position_ids=None)`
  - Behaviour: left-padded ragged prompts.
  - Refusals: mask shape mismatch.
  - Tests: padded-batch logits equal per-row unpadded logits (atol 1e-5).
- **G4 `sample`** (L)
  - Path: `src/nnx/nn/generative_nn_model.py`
  - Signature: `GenerativeNNModel.sample(prompts: Tensor | Sequence[str], *, num_samples=1, max_new_tokens=64, temperature=1.0, top_k=None, top_p=None, repetition_penalty=1.0, stop_token_ids=(), seed=None, return_logprobs=False, use_cache=True) -> SampleBatch`, where `SampleBatch` is a frozen dataclass `(prompt_ids, prompt_mask, completion_ids, completion_mask, logprobs, group_index, finished)`.
  - Behaviour:
    - runs under no_grad in eval mode, restoring the mode afterwards (as `generate` does);
    - rows are `repeat_interleave(num_samples)`, the TRL group order;
    - per-row done mask;
    - pads after stop;
    - `logprobs` are the processed-distribution log-probs of the sampled tokens (the behaviour policy);
    - one seeded generator on the model device.
  - Refusals:
    - `num_samples < 1`;
    - `max_new_tokens < 1`;
    - prompt + new tokens > `max_seq_len` (refuse rather than slide in batch mode);
    - `return_logprobs` with temperature 0;
    - stop ids outside the vocab;
    - str prompts without a tokenizer.
  - Tests:
    - greedy `sample` equals `generate` per prompt;
    - `logprobs` equal a recomputed forward (1e-5);
    - seed reproducibility;
    - mask and `finished` correctness;
    - speed regression ≥5x over 32 `generate` calls on the toy (measured 13x for the raw batched sampler, `01_grpo.out:13`).
  - Docs: `docs/lm.md` §generate plus a "Sampling for RL" section.

**P-PREF-LOSS: one loss switch for the DPO family, SimPO, ORPO, KTO** (M overall)
- **F1 public log-probs** (S)
  - Path: `src/nnx/paradigms/dpo.py`, exported from `nnx`.
  - Signature: `response_logprobs(net, prompt_ids, response_ids, *, pad_token_id, prompt_packing=True, per_token=False) -> Tensor`
  - Behaviour: promotes `_response_logprobs` (`:334`); `per_token=True` returns `(B,T)` plus a mask for RL and OPD.
  - Tests: equals the private helper; per-token sums equal the summed output.
- **F2 `dpo_objective`** (M)
  - Path: `src/nnx/paradigms/dpo.py`
  - Signature: `dpo_objective(ref_model: NNModel | None | Literal["adapters_disabled"] = None, *, loss_type: Literal["sigmoid","hinge","ipo","robust","sigmoid_norm","simpo","orpo"]="sigmoid", beta=0.1, label_smoothing=0.0, rpo_alpha=0.0, simpo_gamma=0.5, pad_token_id=None, prompt_packing=True, concatenated=True, nonfinite="fail") -> PreferenceObjective`
  - Behaviour:
    - returns `LossTerm("preference", Σrows, B)`, plus `LossTerm("rpo_nll", α·Σnll, B)` when `rpo_alpha > 0`;
    - one concatenated `[chosen; rejected]` forward;
    - reference under `pinned_eval` + no_grad, frozen in `check_run`, saved via `FrozenModel`;
    - records reward accuracy, margin and chosen/rejected rewards.
  - Refusals:
    - a reference loss with no ref;
    - a ref passed with simpo/orpo;
    - `label_smoothing ∉ [0, 0.5)`, or > 0 with ipo/hinge/simpo/orpo;
    - `beta ≤ 0`;
    - a batch that is not three 2-D tensors with equal row counts (fixes `05_kto.out:7`);
    - `"adapters_disabled"` on a policy without LoRA wrappers.
  - Tests:
    - parity against c02 per loss (measured 0.0);
    - factory-vs-objective trajectory ≤1e-6 (measured 1.19e-7);
    - concatenated equals separate (1e-6);
    - accumulation invariance (2×8 equals 1×16);
    - bf16 smoke;
    - refusals.
  - Docs: rewrite `docs/dpo.md` §6.
- **F3 factory switch** (S)
  - Signature: `dpo_train_step_factory(..., loss_type="sigmoid", label_smoothing=0.0, rpo_alpha=0.0)`
  - Behaviour: shares the row-loss function; stays fp32 with no accumulation, and its docs point to `dpo_objective`.
  - Tests: per-loss parity with F2.
- **F4 KTO** (M)
  - Paths: new `src/nnx/paradigms/kto.py`; `NNUnpairedPreferenceDataset` in `src/nnx/nn/dataset/`.
  - Signature: `kto_objective(ref_model, *, beta=0.1, desirable_weight=1.0, undesirable_weight=1.0, pad_token_id=None)`
  - Behaviour: the dataset yields `(P, Y, label)`; z0 comes from rolled pairs, detached and clamped ≥ 0, per microbatch (TRL `kto_trainer.py:1240`, `:1532-1533`).
  - Refusals: labels not bool; B < 2. Warn when `w_d·n_d/(w_u·n_u) ∉ [1, 4/3]`.
  - Tests: parity against c02 `kto_loss` (measured 0.0); z0 clamp; refusals.
  - Docs: KTO section in `docs/dpo.md`.

**P-RL: GRPO-family objective with variant switches** (M on top of P-GEN)
- **R1 `grpo_objective`**
  - Path: new `src/nnx/paradigms/rl.py`
  - Signature: `grpo_objective(reward_fn: RewardFn, *, ref_model=None, num_generations=8, max_new_tokens, sampling=SamplingParams(), num_iterations=1, loss_type: Literal["grpo","dapo","dr_grpo","cispo"]="dapo", importance_sampling_level: Literal["token","sequence"]="token", scale_rewards: Literal["group","batch","none"]="group", advantage_estimator: Literal["grpo","rloo"]="grpo", beta=0.0, epsilon=0.2, epsilon_high=None, cispo_max=5.0, dynamic_sampling: Literal[False,"mask","resample"]=False, overlong: OverlongShaping|None=None, mask_truncated_completions=False, seed=0)`, with `RewardFn = Callable[[SampleBatch, Any], Tensor]`.
  - Behaviour:
    - rollouts via `model.sample` (P-GEN);
    - `old = logp.detach()` when μ=1 (TRL `:3234-3240`), else the sampler or rollout-time log-probs;
    - the per-variant LossTerm table from Q2;
    - k3 KL to the ref;
    - a rollout cache reused `num_iterations` times, plus `nnx.data.RepeatSampler(dataset, repeats)`;
    - records reward mean/std, kl, clip fraction, zero-std group fraction and completion length.
  - Refusals:
    - `num_generations < 2` with group scaling or rloo;
    - `beta > 0` without a ref;
    - a ref sharing params (`freeze_reference`);
    - `epsilon_high < epsilon`;
    - a reward that is not `(N,)` or not finite.
  - Tests:
    - per-variant parity against c01 (measured ≤1e-8, `02_grpo_variants.out:7-11`);
    - μ=1 old equals detach;
    - DAPO accumulation invariance;
    - toy learning 0.315 → ≥0.8 in 60 steps (measured 0.892);
    - refusals.
  - Docs: new `docs/rl.md` with an honest-scope section.
- **R2 `onpolicy_distill_objective`** (S-M)
  - Path: same file.
  - Signature: `onpolicy_distill_objective(teacher, *, mode: Literal["reverse_kl","gkd"]="reverse_kl", beta=1.0, temperature=1.0, reward_to_go=False, num_generations=1, max_new_tokens, sampling=SamplingParams(), seed=0)`
  - Behaviour: `LossTerm("distill", Σ, Σmask)`; `beta` uses TRL's meaning.
  - Refusals: teacher/student vocab mismatch on the first forward; a teacher sharing params; `beta ∉ [0,1]`.
  - Tests: parity against c03 (measured 0.0 / 1.5e-8); toy learning.
  - Docs: `docs/rl.md`.

**P-AMP-PARADIGMS: objective-form paradigms with accumulation + mixed precision** (M)
- **A1 public freeze** (S)
  - Signature: `nnx.freeze_reference(policy_net, ref_net, *, role)`, a public wrapper of `freeze_apart` (`_step_helpers.py:173`).
  - Tests: refuses a shared parameter; freezes the reference.
- **A2 `FrozenModel` component** (M)
  - Path: `src/nnx/components.py`
  - Signature: `FrozenModel(name, model, *, save: Literal["once","every","never"]="once")`
  - Behaviour: "once" writes the state to one run file on the first checkpoint, and sidecars carry only a content hash; load verifies the hash.
  - Refusals: hash mismatch on resume, raised as `ComponentRestoreError`.
  - Tests: one file per run, against the 8 measured (`01_grpo.out:8`); resume restores; mismatch is refused.
  - Docs: `docs/dpo.md`, `docs/rl.md`.
- **A3 sequence `KDObjective`** (S-M)
  - Path: `src/nnx/objectives.py:348-460`
  - Behaviour: accept `(B,T,V)` logits with a mask instead of `require_row_logits` refusing (`:416`); `softened_kl` per token.
  - Tests: equals flattened 2-D KD on masked tokens.
- **A4 docs**: state that the objective twins support accumulation and bf16, while the factories do not (`_step_helpers.py:375-389`).

**P-LORA-OPS: merge/unmerge/disable, init variants, rsLoRA, LoRA+, NF4 base** (M overall; L with NF4)
- **L1 `LoRALinear` options** (M)
  - Path: `src/nnx/peft/lora.py`
  - Signature: `LoRALinear(base, *, r, alpha, dropout, use_rslora=False, init: Literal["default","gaussian","pissa","zeros"]="default")` plus `.merge()`, `.unmerge()` and a `.merged` property.
  - Behaviour: α/√r scaling; PiSSA SVD init on float bases; `extra_repr` shows the options.
  - Refusals:
    - double merge, or unmerge when not merged;
    - merge or PiSSA on a quantized base (NF4/int8) unless `dequantize=True` (and then no unmerge);
    - PiSSA with r > min(in, out).
  - Tests: rsLoRA scaling; PiSSA drift ≤1e-5 (measured 4.3e-6); merge/unmerge ≤1e-5 (measured 3.3e-6 / 1.5e-6).
- **L2 module-level ops** (S-M)
  - Signatures:
    - `apply_lora_to(..., use_rslora=False, init="default", freeze_others=False)`
    - `merge_lora(module) -> int`, `unmerge_lora(module) -> int`, `merge_and_unload(module) -> int`
    - `@contextmanager disable_adapters(module)`, which skips the branch.
  - Behaviour: `freeze_others=True` freezes every non-adapter parameter (PEFT parity; 672 params left trainable today, `07_lora_upgrades.out:6`).
  - Tests: disabled equals base (measured 1.9e-6); the merged-and-unloaded state dict loads into a fresh base model.
- **L3 adapter metadata** (S)
  - Behaviour: `save_lora_weights` writes `__nnx_lora__ = {version, targets, r, alpha, use_rslora, init, scaling}`.
  - Refusals:
    - `load_lora_weights` refuses a scaling mismatch (today the mismatch passes silently: `07_lora_upgrades.out:16`);
    - a PiSSA adapter-only save is refused unless `include_base_residual=True` (gap 4.86, `:15`).
- **L4 replayable recipe ops** (M)
  - Path: `src/nnx/transforms.py:208`
  - Signatures: `lora(*targets, r, alpha, dropout, use_rslora=False, init="default")` and a new `nf4(*targets, block_size=64, scaler_block_size=256)`.
  - Behaviour: replayable, so `from_checkpoint` rebuilds the topology (today refused: `08_qlora_nf4.out:14`).
  - Tests: train, then `from_checkpoint`, round trip.
- **L5 `quantize_nf4_`** (M)
  - Path: new `src/nnx/quantize/nf4.py`
  - Signature: `quantize_nf4_(module, *patterns, block_size=64, scaler_block_size=256) -> int` (torchao optional extra).
  - Refusals: numel % block_size ≠ 0, or #blocks % scaler_block_size ≠ 0, naming the layer and valid sizes (replaces torchao `AssertionError`s, `08_qlora_nf4.out:5`).
  - Tests: memory ratio; error ≤0.1 relative on Gaussian weights (measured 0.0899).
- **L6 NF4-safe snapshot** (S)
  - Path: `src/nnx/nn/params/nn_checkpoint.py:205`
  - Behaviour: `_snapshot_state_dict` copies tensor subclasses without re-quantizing, keeping `block_size` and `scaler_block_size`.
  - Tests: `train()` on a scaler-block-16 NF4 base runs (today refused: `08_qlora_nf4.out:6`).

**P-NAMED-PARAMS** (S)
- **N1 named groups**
  - Path: `src/nnx/optimizers.py:165-186`
  - Behaviour: factories receive each group with `"names"` next to `"params"`.
  - Tests: a custom factory reproduces LoRA+ by name.
- **N2 LoRA+ builder**
  - Path: `src/nnx/nn/params/nn_optim_params_builder.py:247`
  - Signature: `.loraplus(ratio=16.0, pattern="*lora_B")`, sugar for `param_groups([NNParamGroupSpec(name_pattern=pattern, lr_multiplier=ratio)])`.
  - Refusals: inherits the empty-group refusal (`param_groups.py:243-248`).
  - Tests: groups equal the PEFT core's (as `07_lora_upgrades.out:13`).

**P-STEP-HOOKS** (S-M)
- **H1 per-batch hooks**
  - Path: `src/nnx/nn/callbacks.py:48-60`
  - Signature: `on_batch_end(ctx, record)` for step-fn and objective runs; `on_optimizer_update` also fires for `train_step_fn` runs.
  - Uses: TR-DPO reference sync, rollout logging, periodic LoRA merge.
  - Tests: hook counts under accumulation.

**P-VERBOSE (new)** (S)
- **V1**
  - Path: `src/nnx/nn/nn_model.py:5632`
  - Signature: `train(..., verbose: bool = True)`
  - Behaviour: gates the config table and run printouts that the scripts silence with `redirect_stdout` (`01_grpo.py:36-39`).

### Gaps
- Sizes are estimates from the measured helper sizes. NNx's actual test and doc conventions per change (for example conformance suites) were not inventoried for each file.

## Q13. Efficiency summary: CPU time, lines of code, GPU gains and losses

### Takeaway
Where the method is a pure loss (DPO family, SimPO/ORPO, KTO, LoRA variants), NNx today costs +1% to +17% per step on CPU against an equivalent raw loop. The engine adds exact accumulation and bf16 at no code cost.

Where generation is inside the step (GRPO family, OPD), NNx is 5.3x slower because of batch-1 `generate()`. That is also the dominant expected GPU loss, and P-GEN fixes it.

NNx-today code is 1-2.2x the raw research loop in LOC (but 20-200x smaller than TRL/PEFT). The proposals bring each method to about 5-15 user lines.

### Cited Findings
All CPU figures are min of 5 except variants (single run). Research LOC is loop + core.

| # | Method | NNx today ms/step | Raw ms/step | Ratio | Research LOC | NNx-today LOC | Library file lines | Source |
|---|---|---|---|---|---|---|---|---|
| 1 | GRPO | 61.7 | 11.7 | 5.3x | 33 + 33 | 108 | TRL 4,812 | `01_grpo.out:12-14` |
| 2 | Variants (per update, μ=2) | 34.0-39.1 | 7.6-8.4 | 4.1-4.7x | 33 + 33 | 108 (one class) | TRL 4,812 | `02_grpo_variants.out:7-15` |
| 3 | DPO family | 9.85 factory / 10.54 objective | 9.71 (4-fwd) / 6.19 (concat) | 1.01-1.09x vs 4-fwd | 25 + 32 | 75 | TRL 2,238 | `03_dpo_family.out:20-21` |
| 4 | SimPO / ORPO | 7.93 / 7.54 | 6.12 (SimPO concat) | 1.23-1.30x vs concat | 13 + 32 | 75 (shared) | TRL 1,099 / 1,067 | `04_simpo_orpo.out:13-14` |
| 5 | KTO | 8.01 | 6.82 | 1.17x | 15 + 7 | 48 | TRL 1,770 | `05_kto.out:12-13` |
| 6 | OPD | 58.3 | 11.0 | 5.3x | 23 + 25 | 78 | TRL 2,381 + 449 | `06_onpolicy_distill.out:12-13` |
| 7 | LoRA upgrades | 7.59 | 6.61 | 1.15x | 20 + 33 | 56 | PEFT 2,947 + 125 | `07_lora_upgrades.out:19-20` |
| 8 | QLoRA (NF4) | 21.48 (fp32 LoRA 13.52) | 13.66 (core NF4) | 1.57x | 17 + 30 | 21 | torchao NF4 1,231 | `08_qlora_nf4.out:15-16` |

- Rollout split: 51.0 vs 3.8 ms for 32 samples (`01_grpo.out:13`).
- Memory: NF4 block weights are 7.7x smaller (`08_qlora_nf4.out:9`); the adapters-disabled reference avoids a full copy (`07_lora_upgrades.out:17`); the reference is saved in 8 sidecar files (`01_grpo.out:8`).
- Host syncs: one per LossTerm per microbatch (`src/nnx/objectives.py:139-143`) and one per step in `finalize_step` (`src/nnx/_step_helpers.py:335`).
- External: vLLM up to 24x over HF generation (`performance_avenues.md:194`); CPU bf16 1.14x slower than fp32 at small size (`performance_avenues.md:129`); on-policy distillation used ~1/10 of RL's GPU-hours in Qwen3 (`research_posttraining_efficiency.md:195`).
- **(e) Fit grades:**

  | # | Method | Today | After proposals |
  |---|---|---|---|
  | 1 | GRPO | C | B with P-GEN, A with P-RL |
  | 2 | Variants | B | A with P-RL |
  | 3 | DPO family | B | A with F2 |
  | 4 | SimPO / ORPO | B | A with F2 |
  | 5 | KTO | B | A with F4 |
  | 6 | OPD | C | B with P-GEN, A with R2 |
  | 7 | rsLoRA / LoRA+ / DoRA | A | |
  | 7 | PiSSA / merge / disable | B | A with L1-L3 |
  | 8 | QLoRA | B | A with L4-L6 |

### Inferences
**GPU gains NNx has today:**
- bf16 autocast and exact accumulation on every Objective-based method.
- LoRA+ and rsLoRA are free.
- torchao NF4 cuts base memory ~4x against bf16 (7.7x against fp32).
- An adapters-disabled reference removes a model copy.

**GPU losses today:**
- Batch-1 rollouts: up to B·G x slower generation, the dominant loss for methods 1, 2 and 6.
- The four-forward DPO layout: ~36% more forward work on CPU here; on GPU, more launches and lower utilisation.
- A full reference in every checkpoint.
- Imperative factories refuse bf16, so on GPU they run at fp32 speed and memory.
- One host sync per term per microbatch. This is minor next to rollouts, but it fragments CUDA graphs (as noted in `performance_avenues.md:169`).

**Expected after the proposals** (inferred from the measured components; not measured end to end):
- GRPO and OPD per step move from ~5x raw to ≈1.2-1.4x raw (rollout 3.8 ms + ~2.8 ms NNx overhead).
- DPO with the concatenated objective goes from 10.54 ms to ≈6.5-7 ms.

### Gaps
- No GPU timings or memory measurements were taken. All GPU statements above are reasoned from CPU splits and cited external figures.
- The CPU numbers come from a shared 4-CPU box (CPU time, min of 5) and a toy model where Python overhead is a large share. Ratios at real model sizes will be closer to 1 for the pure-loss methods.
