# 11. DPO — Direct Preference Optimization

`nnx.dpo_train_step_factory` implements the Direct Preference
Optimization objective from Rafailov et al. (2023) — a simpler
alternative to PPO-based RLHF that fits in a single supervised-style
training loop. Combined with `nnx.NNPreferenceDataset` and an
`nnx.GenerativeNNModel` (the decoder-only LM path; see [`docs/lm.md`](lm.md)), DPO becomes a
drop-in `train_step_fn=` for the standard `NNModel.train(...)` call.

## 1. What DPO does

DPO uses a frozen **reference policy** `π_ref` (typically the SFT
checkpoint the model was warm-started from) and a trainable **policy**
`π_θ`. It directly fits the policy to a dataset of
`(prompt, chosen_response, rejected_response)` triples by minimising:

```
L_DPO = -log σ(β · ( (log π_θ(y_w | x) - log π_ref(y_w | x))
                   - (log π_θ(y_l | x) - log π_ref(y_l | x)) ))
```

— i.e., maximise the policy's log-ratio margin (chosen over rejected)
relative to the reference's. There's no separate reward model and no
RL loop; the standard `NNModel.train()` machinery just runs.

The reference must be its own copy of the policy. Building the step
leaves it alone; each step first checks that it is not the policy's
net, does not lie inside it and shares none of its parameters, then
freezes it. A reference that fails the check raises a `ValueError` at
the first step, before anything is frozen, since freezing it would
freeze the policy.

A chosen or rejected response with no valid token (empty, or every
position `pad_token_id`) is refused: the step raises `ValueError` at
the first batch that holds one, before any forward, because its
log-prob would be 0 with no gradient yet still count as a preference
pair. This holds with and without `prompt_packing`. With the default
packing, an all-pad prompt is refused the same way (§3).
`NNPreferenceDataset` pads an empty prompt or response to all-pad
without refusing it, so drop such rows before building the dataset.

## 2. When DPO beats SFT

SFT (supervised fine-tuning on `(prompt, good_response)` pairs)
maximises the likelihood of "good" responses but says nothing about
what's *worse*. Explicit preference data says
`A > B` for the same prompt. With such data, DPO can improve the target preference
metric beyond an SFT baseline because it directly optimises the *gap*
between chosen and rejected. The result depends on preference-label
quality, reference-policy quality, hyperparameters, and evaluation design;
it is not a universal improvement guarantee.

Pick DPO over SFT when:

- You have preference pairs already (a published HF Hub dataset like
  Anthropic HH, OpenAssistant, or UltraFeedback; or annotator-labelled
  data from your own pipeline).
- The SFT model is already producing fluent output and you want to
  steer *style* / *behaviour* (helpfulness, harmlessness, refusal
  format, brevity, etc.).
- You don't have the infrastructure for a full PPO RLHF loop with a
  separate reward model.

Pick SFT (or layered SFT → DPO) over DPO when:

- You have lots of "good" examples but very few labelled
  comparison pairs.
- The base model is still learning the target task's basic format —
  preference data won't fix raw fluency.

## 3. Quickstart

```python
import torch
from nnx import (
    Devices, GenerativeNNModel, Losses, Nets, NNModelParams,
    NNOptimParams, NNPreferenceDataset, NNSchedulerParams,
    NNTokenizerParams, NNTrainParams, NNTransformerParams, Optims,
    dpo_train_step_factory, set_seed, train_bpe,
)

set_seed(0)

# 1. Tokenizer (BPE for the demo; swap in a published tokenizer for
#    real preference data).
tk = train_bpe(files=None, texts=["..."], vocab_size=8192,
               special_tokens=["<unk>", "<pad>", "<bos>", "<eos>"])
tokenizer = NNTokenizerParams.of(tokenizer=tk, path="artifacts/tok.json")

# 2. Build the policy (the trainable model) and load SFT weights.
net_params = NNTransformerParams(
    input_dim=tokenizer.vocab_size,
    output_dim=tokenizer.vocab_size,
    dropout_prob=0.0,
    vocab_size=tokenizer.vocab_size,
    n_layers=4, n_heads=4, d_model=128,
    ffn_mult=4, max_seq_len=128,
)
model_params = NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU,
                             loss=Losses.CROSS_ENTROPY)
policy = GenerativeNNModel(net_params=net_params, params=model_params,
                           tokenizer=tokenizer)
# policy.net.load_state_dict(torch.load("sft-checkpoint.pt"))   # in practice

# 3. Build the reference (a frozen copy of the SFT model).
ref_model = GenerativeNNModel(net_params=net_params, params=model_params,
                              tokenizer=tokenizer)
ref_model.net.load_state_dict(policy.net.state_dict())

# 4. Preference dataset — yields (prompt_ids, chosen_ids, rejected_ids).
preferences = NNPreferenceDataset(
    prompts=["..."],
    chosen=["..."],
    rejected=["..."],
    tokenizer=tokenizer,
    max_prompt_len=64,
    max_response_len=64,
    pad_token_id=1,  # "<pad>"
    batch_sizes=(8, 8, 8),
    seed=0,
)
# batch_sizes=(train, val, test): None (the default for every slot) means
# one batch holding the complete split — one DPO step per epoch for the
# train loader; a positive integer is an explicit mini-batch size, kept
# verbatim. Zero / False / fractions / a list or a 2-tuple raise ValueError
# naming the slot before tokenizer.encode runs — zero never disables a
# split; val_proportion=0.0 / test_proportion=0.0 do (that loader is None).

# 5. DPO step — frozen reference + β temperature.
# pad_token_id matches the dataset's — padded response positions are
# excluded from the log-prob sums.
# prompt_packing is on by default; prompt_packing=False restores the legacy padded layout.
# Packing removes the prompt's pads from between the prompt and the response.
step_fn = dpo_train_step_factory(ref_model, beta=0.1, pad_token_id=1)

# 6. Train. NNModel.train() machinery is unchanged — callbacks, schedulers,
#    checkpointing all work as usual.
policy.train(
    params=NNTrainParams(
        n_epochs=5,
        train_loader=preferences.train_loader,
        optim=NNOptimParams(name=Optims.ADAM, max_lr=5e-5,
                            momentum=(0.9, 0.999), weight_decay=0.0),
        scheduler=NNSchedulerParams(min_lr=1e-7, factor=0.5,
                                    patience=2, cooldown=1, threshold=1e-3),
    ),
    train_step_fn=step_fn,
)
```

**Prompt padding (`prompt_packing`).** Prompts are right-padded to a fixed length, and the model has no attention mask. With `prompt_packing=False`, each response is therefore scored after prompt pad tokens that generation never produces. `prompt_packing=True` places each response directly after its valid prompt tokens and puts all padding at the end, where causal attention cannot change the response scores. Packing is the default. It changes results for padded prompts compared with NNx 0.5.0; `prompt_packing=False` restores the previous layout. With packing, a prompt with no valid token is refused; `prompt_packing=False` trains on such rows.

## 4. The `beta` knob

`beta` controls the strength of the reference-policy constraint. NNx defaults
to `0.1`, matching the common starting point used by TRL. Tune it against both
preference accuracy and held-out generation quality.

- **Higher β** (e.g. 0.5): stronger reference adherence and less policy
  deviation. This can make preference learning more conservative.
- **Lower β** (e.g. 0.01): weaker reference adherence and more aggressive
  preference learning. This can increase drift or collapse risk.

Training can diverge, or the model can collapse (output goes to gibberish
or to a single fixed answer). If so, increase `beta` and reduce the learning
rate. Then inspect the preference pairs and reward metrics. See the
[TRL DPO parameter reference](https://huggingface.co/docs/trl/dpo_trainer)
for the same higher-beta/less-deviation convention.

## 5. Pair with HF Hub preference datasets

`NNPreferenceDataset` takes three parallel lists of strings — easy to
fill from the `datasets` library:

```python
from datasets import load_dataset
from nnx import NNPreferenceDataset  # tokenizer: the one built in §3

ds = load_dataset("Anthropic/hh-rlhf", split="train[:1000]")
# HH-RLHF rows are whole dialogues: chosen and rejected share every turn
# except the final assistant reply, so split at the LAST assistant turn
# and keep the "Assistant:" cue in the prompt.
marker = "\n\nAssistant:"
max_prompt_len = 256
triples = [
    (row["chosen"].rsplit(marker, 1)[0] + marker,
     row["chosen"].rsplit(marker, 1)[1],
     row["rejected"].rsplit(marker, 1)[1])
    for row in ds
]
# NNPreferenceDataset right-truncates prompts, so a long dialogue would
# lose its final "Assistant:" cue. Drop the prompts that do not fit.
triples = [t for t in triples if len(tokenizer.encode(t[0])) <= max_prompt_len]
preferences = NNPreferenceDataset(
    prompts=[p for p, _, _ in triples],
    chosen=[c for _, c, _ in triples],
    rejected=[r for _, _, r in triples],
    tokenizer=tokenizer,
    max_prompt_len=max_prompt_len,
    max_response_len=256,
    pad_token_id=1,
)
```

The DPO step joins each padded prompt and response, so
`max_prompt_len + max_response_len` must not exceed the policy's
`max_seq_len`. This recipe needs a policy with `max_seq_len >= 512`; the §3
policy (128) takes lengths such as 64 + 64.

The convention `(prompt, chosen, rejected)` matches the published
datasets directly — most HF Hub preference corpora ship in this shape
or one isomorphic to it.

## 6. Honest scope

NNx's DPO is built for **small-LM experimentation** using the
`GenerativeNNModel` path. Runtime depends on model size, sequence length,
batching, and hardware; NNx does not publish a hardware-independent duration
claim. It is **not** a production RLHF replacement.
Specifically:

- `dpo_train_step_factory` does two forward passes through the policy and
  two through the reference, per batch. `dpo_objective` (§9) scores the
  chosen and the rejected responses together, in one forward per model.
  For a `~7B` parameter model on a single GPU, these forwards dominate
  memory and time. Production stacks cache reference log-probs offline
  or share the reference with the policy via LoRA.
- `dpo_train_step_factory` trains the sigmoid loss only. `dpo_objective`
  (§9) adds cDPO, IPO, robust DPO, the SLiC hinge, a length-normalised
  sigmoid, SimPO, ORPO and RPO. There is no offline reference log-prob
  cache and no PEFT integration (no LoRA-DPO).
- `NNTrainParams.extra_metrics` do not score DPO or KTO training batches,
  which have no class labels. They score the validation split only.
- Mixed precision and gradient accumulation are explicitly **not**
  supported by `dpo_train_step_factory` (the
  [paradigm finalize_step](https://github.com/thekaveh/NNx/blob/main/src/nnx/_step_helpers.py)
  contract raises rather than silently dropping these knobs).
  `dpo_objective` (§9) supports both.
- No multi-GPU / multi-node sharding.

For production-scale preference tuning, use a dedicated stack
(`trl`, `axolotl`, `OpenRLHF`, etc.). Treat NNx's DPO as the
"how does this objective behave on my small LM?" experimentation
path. The implementation is intentionally direct and readable, so it can also
serve as a reference for understanding the DPO loss before scaling up. The
[original DPO paper](https://arxiv.org/abs/2305.18290) provides the derivation
and experimental context.

## 7. How it composes with the rest of NNx

- **`train_step_fn=` hook** — `dpo_train_step_factory` returns a
  standard `TrainStepFn`; same plug shape as KD, SimCLR, Mixup,
  CutMix, MoE, and the diffusion paradigm.
- **`NNRun` content-addressed persistence** — DPO runs hash the same
  way as any other run. The reference model isn't part of the run
  config (it's an opaque dependency); track its provenance separately
  (file hash, HF Hub revision, etc.).
- **Callbacks** — `EarlyStopping`, `ModelCheckpoint`,
  `TensorBoardCallback`, `WandbCallback` all work unchanged on the
  policy. The DPO step reports `loss` (the DPO loss) and `error`
  (negated chosen−rejected log-prob gap, so lower is better — same
  monotone direction as `loss`).

    It also stores three values in the iteration record's `train_edp.extra` (`NNIterationDataPoint.train_edp`). `reward_chosen`
    and `reward_rejected` are the batch-mean implicit rewards
    `beta * (policy_logp - reference_logp)`. `reward_accuracy` is the
    fraction of pairs where the chosen reward exceeds the rejected reward
    (range 0–1, higher is better). Track the reward margin alongside
    accuracy; accuracy alone can hide collapsing reward magnitudes.

- **Generation** — after training, `policy.generate(prompt=..., ...)`
  produces text from the tuned policy with the standard sampling
  knobs (top-k, top-p, repetition penalty, seed).

## 8. Scoring responses: `response_logprobs`

`nnx.response_logprobs` returns the log-probability of each response given
its prompt, exactly as the DPO step computes it. Use it to write your own
preference or RL loss, or to inspect a trained policy:

```python
import torch
from nnx import response_logprobs

prompt_ids, chosen_ids, rejected_ids = next(iter(preferences.train_loader))  # the dataset of §3
with torch.no_grad():
    chosen = response_logprobs(policy.net, prompt_ids, chosen_ids, 1)  # (B,); 1 is the dataset's pad id
    token_logps, mask = response_logprobs(
        policy.net, prompt_ids, chosen_ids, 1, per_token=True  # (B, T_r) each
    )
assert torch.allclose(token_logps.sum(dim=1), chosen, atol=1e-6)
```

- Positions holding `pad_token_id` are not scored; pass `None` when nothing is padded.
- `prompt_packing=True` (the default) is the DPO step's packed layout; `False` is the padded one.
- With `per_token=True` the result is `(token_logps, mask)`, aligned with the columns of `response_ids`. `token_logps` is 0 where `mask` is `False`.
- The net runs in its current mode and with gradients unless you wrap the call in `torch.no_grad()`. A float16 or bfloat16 forward is scored in float32.
- Malformed ids (not 2-D `torch.long`, different row counts) raise `ValueError` before the forward.

## 9. The DPO loss family as an objective: `dpo_objective`

`nnx.dpo_objective` is the objective form of the DPO loss and its variants.
Pass it as `objective=` instead of a `train_step_fn=`. NNx's shared update
engine then owns the update, so gradient accumulation
(`NNOptimParams.accumulate_grad_batches`), mixed precision
(`NNModelParams(precision=...)`), gradient clipping and the non-finite
policy work as for any objective. The policy scores the chosen and the
rejected responses in one forward over the stacked rows, and the reference
in one more.

```python
import copy
from nnx import NNOptimParams, NNTrainParams, Optims, dpo_objective

ref_model = copy.deepcopy(policy)  # before training
policy.train(
    params=NNTrainParams(
        n_epochs=5,
        train_loader=preferences.train_loader,  # the dataset of §3
        optim=NNOptimParams(name=Optims.ADAM, max_lr=5e-5, momentum=(0.9, 0.999),
                            weight_decay=0.0, accumulate_grad_batches=2),
    ),
    objective=dpo_objective(ref_model, loss_type="ipo", beta=0.1, pad_token_id=1),
)
```

Notation: `P_w` and `P_l` are the policy's summed log-probabilities of the
chosen and the rejected response, `R_w` and `R_l` the reference's,
`D_w = P_w - R_w`, `D_l = P_l - R_l`, `D = D_w - D_l`, `n_w` and `n_l` the
two responses' token counts, `b = beta`, `e = label_smoothing`,
`g = simpo_gamma` and `σ` the logistic sigmoid. Each pair's loss is:

| `loss_type` | Per-pair loss | Method |
|---|---|---|
| `"sigmoid"` (default) | `-(1 - e)·log σ(b·D) - e·log σ(-b·D)` | DPO; cDPO when `e > 0` |
| `"hinge"` | `max(0, 1 - b·D)` | SLiC-HF hinge |
| `"ipo"` | `(D_w/n_w - D_l/n_l - 1/(2b))²` | IPO |
| `"robust"` | `(-(1 - e)·log σ(b·D) + e·log σ(-b·D)) / (1 - 2e)` | robust DPO |
| `"sigmoid_norm"` | `-log σ(b·(D_w/n_w - D_l/n_l))` | length-normalised DPO |
| `"simpo"` | `-log σ(b·(P_w/n_w - P_l/n_l) - g)` | SimPO (no reference) |
| `"orpo"` | `-P_w/n_w - b·log σ(O_w - O_l)` | ORPO (no reference) |

`nnx.DPO_LOSS_TYPES` is the tuple of these seven names, in the table's
order; `dpo_objective` refuses any other `loss_type` with a `ValueError`.

For ORPO, `O = a - log(1 - exp(a))` is the log-odds of a response's mean
token log-probability `a = P/n`. `rpo_alpha > 0` adds a second term,
`"rpo_nll"`, worth `rpo_alpha · (-P_w/n_w)` per pair (RPO); it does not
combine with `"orpo"`, whose loss already holds that term.

- `"simpo"` and `"orpo"` take `ref_model=None`; every other loss type
  needs a reference. The reference is frozen when training starts (a
  reference that shares parameters with the policy is refused first) and
  is checkpointed once per run as the component `"dpo.reference"`.
- `label_smoothing` applies to `"sigmoid"` and `"robust"` only, in
  `[0, 0.5)`.
- The names follow TRL 1.19's `DPOConfig.loss_type`, with four
  differences. TRL's `"sigmoid"` ignores `label_smoothing`; here it gives
  cDPO. TRL's CPO trainer adds a chosen NLL to `"simpo"` by default
  (`cpo_alpha=1.0`); here `"simpo"` is the pure SimPO loss. TRL's ORPO
  averages its NLL over the prompt and the response tokens; here it
  averages over each chosen response's tokens. TRL has no `rpo_alpha`.
- The record carries `reward_chosen`, `reward_rejected`,
  `reward_accuracy` and `reward_margin`: the implicit rewards
  `b·(P - R)`, or `b·P/n` for `"simpo"` and `"orpo"`.
- The policy and the reference are each called through their own batch
  adapter, so a net that returns an object with `.logits` trains when its
  adapter's `output()` extracts them. `train(compile=...)` compiles the
  policy's forwards. Both hold for `kto_objective` (§10) too.
- `dpo_train_step_factory` is unchanged. The default `dpo_objective`
  (`"sigmoid"`, no smoothing) trains exactly as the factory does.

## 10. Unpaired feedback: `kto_objective`

KTO (Ethayarajh et al., 2024) trains on completions labelled desirable or
undesirable one at a time, with no paired alternative.
`nnx.NNUnpairedPreferenceDataset` yields `(prompt_ids, completion_ids, labels)`
batches, with `labels` a `torch.bool` tensor (`True` = desirable), and
`nnx.kto_objective` trains on them:

```python
import copy
from nnx import NNOptimParams, NNTrainParams, NNUnpairedPreferenceDataset, Optims, kto_objective

feedback = NNUnpairedPreferenceDataset(
    prompts=["...", "..."],
    completions=["...", "..."],
    labels=[True, False],
    tokenizer=tokenizer,
    max_prompt_len=64,
    max_completion_len=64,
    pad_token_id=1,  # "<pad>"
    batch_sizes=(8, 8, 8),
    seed=0,
)
ref_model = copy.deepcopy(policy)  # before training
policy.train(
    params=NNTrainParams(
        n_epochs=5,
        train_loader=feedback.train_loader,
        optim=NNOptimParams(name=Optims.ADAM, max_lr=5e-5,
                            momentum=(0.9, 0.999), weight_decay=0.0),
    ),
    objective=kto_objective(
        ref_model,
        beta=0.1,
        undesirable_weight=feedback.n_desirable / feedback.n_undesirable,
        pad_token_id=1,
    ),
)
```

With `r = P - R` (the policy's minus the reference's summed log-probability
of the completion), `b = beta` and `σ` the logistic sigmoid, each row's loss
is `desirable_weight · (1 - σ(b·(r - z0)))` for a desirable completion and
`undesirable_weight · (1 - σ(b·(z0 - r)))` for an undesirable one, averaged
over the rows. `z0` is the batch's KL reference point, as in TRL 1.19's
`KTOTrainer`: each prompt is paired with the previous row's completion, and
`z0 = max(0, mean(P' - R'))` over those mismatched pairs, with no gradient.

- `z0` is estimated per microbatch, so every training batch needs at least
  2 rows. The dataset refuses a train batch size that leaves a batch of
  one row, and the objective refuses a one-row microbatch.
- TRL builds the mismatched pairs once, when it prepares the dataset, and
  requires sequential sampling. Here they are built inside each
  microbatch, so a shuffled loader works.
- Weights: the KTO paper recommends
  `desirable_weight · n_desirable / (undesirable_weight · n_undesirable)`
  in `[1, 4/3]`. `feedback.n_desirable` and `feedback.n_undesirable` count
  the training split.
- The record carries `kl` (the batch's `z0`), and `reward_desirable` /
  `reward_undesirable`: the mean `b·r` of each label present in the
  microbatch.
- Gradient accumulation and mixed precision work as for `dpo_objective`
  (§9). The reference is frozen when training starts and checkpointed
  once per run as the component `"kto.reference"`.
- A KTO batch passed to `dpo_train_step_factory` or `dpo_objective` is
  refused before any forward, with a message that names `kto_objective`.
