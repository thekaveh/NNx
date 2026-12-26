# 8. Language modeling (decoder-only)

NNx ships a TinyStories-class decoder-only Transformer alongside the GNN and
FeedFwd architectures. Use it for small autoregressive experiments. It
provides byte-pair encoded tokenization, RoPE positional encoding, SwiGLU FFN,
RMSNorm, tied input/output embeddings, and an autoregressive `generate()` with
the standard sampling knobs.

This is intentionally **not** a production LLM stack — there's no
FlashAttention v3, no tensor parallelism, no multi-GPU sharding. The path
is sized to "train end-to-end on a laptop and inspect or publish the resulting
NNx model." It is not a stock LLaMA architecture. Production-scale
training is out of scope.

## 1. Public surface

| Symbol | Notes |
|---|---|
| `nnx.Nets.TRANSFORMER` | Enum variant; dispatches to `TransformerNN` via `NNModelParams.net`. |
| `nnx.TransformerNN` | `nn.Module` — decoder-only stack: token embed + N blocks + final RMSNorm (or DyT) + tied LM head. |
| `nnx.StaticKVCache` | Preallocated KV cache: `StaticKVCache(capacity)` passed as `past_kvs` to `TransformerNN.forward_with_cache` is written in place; `.length`, `.reset()`. `generate`, `generate_ids` and `sample` use one for a built-in `TransformerNN`. |
| `nnx.NNTransformerParams` | Frozen dataclass (subclass of `NNParams`) — `vocab_size`, `n_layers`, `n_heads`, `d_model`, `ffn_mult`, `max_seq_len`, `rope_base`, `tie_embeddings`, `attn_dropout`, `resid_dropout`, `causal`, `qk_norm`, `attn_gate`, `n_kv_heads`, `norm`, `activation_checkpointing`. Every optional field omits itself from `state()` when at its default. Construction validates the integer counts and head width; see the rules in [§3](#3-quickstart). |
| `nnx.NNTokenizerParams` | Wraps `tokenizers.Tokenizer`; `state()` returns `{"path": "<tokenizer.json>"}`. Available when `thekaveh-nnx[lm]` is installed. |
| `nnx.train_bpe(...)` | Quick BPE training helper (Whitespace pre-tokenizer + BPE + BpeTrainer). |
| `nnx.GenerativeNNModel` | `NNModel` subclass adding `generate(prompt, max_new_tokens, temperature, top_k, top_p, repetition_penalty, stop, seed, use_cache, logits_chain, on_token, logits_pipeline)`. Also `generate_ids(prompt_ids, ..., stop_token_ids) -> list[int]` on token ids, and a registered net with `forward_with_cache` (§4.7). `sample(prompts_ids, num_generations, ...) -> SampleBatch` decodes a batch (§4.8). |
| `nnx.SampleBatch` | Frozen dataclass of tensors returned by `GenerativeNNModel.sample`: `prompt_ids`, `prompt_mask`, `completion_ids`, `completion_mask`, `logprobs`, `group_index`, `finished`; `.completions()` lists the generated ids. |
| `nnx.{TemperatureScaling, TopKFilter, TopPFilter, RepetitionPenalty, apply_chain}` | LogitsProcessor chain — same shape as HF transformers' `LogitsProcessorList`. Each processes a `(rows, vocab)` batch; `token_history` is one `list[int]` for every row or a `(rows, T)` integer tensor with one history per row (negative entries are padding). |
| `nnx.sample_next_tokens` | One token per row of `(rows, vocab)` logits with `sample_next_token`'s rules (greedy marker, argmax fallback) and one `torch.multinomial` call; one row gives `sample_next_token`'s token and random stream. |
| `nnx.NNTransformerParamsBuilder` | Fluent variant-gated builder for `NNTransformerParams` — hides the dead parent-NNParams kwargs (`hidden_dims` / `activation` / `dropout_prob`); reach via `NNTransformerParams.builder()`. |
| `nnx.LogitsChain` | Frozen-dataclass wrapper around `list[LogitsProcessor]` with `.apply(logits, token_history) -> Tensor`. Pass via `GenerativeNNModel.generate(logits_chain=...)`. |
| `nnx.LogitsChainBuilder` | Fluent builder for `LogitsChain` — accepts processor calls in any order, sorts standard processors into NNx's canonical order at `.build()`. Reach via `LogitsChain.builder()`. |
| `nnx.OrderedLogitsPipeline` | Immutable stages (`LogitsStage` specs, `CustomStage` callables) run in exactly their declared order. `append` / `prepend` return new pipelines; versioned `state()` / `from_state()` (custom stages via a registered `LogitsStageCodec`). Pass via `generate(logits_pipeline=...)` — see §5.1. |

## 2. Install

The LM path is opt-in:

```bash
pip install "thekaveh-nnx[lm]"        # adds tokenizers>=0.20, datasets>=2.20
```

`tokenizers` is the HF Rust BPE / WordPiece tokenizer. `datasets` is only
used by the example for downloading TinyStories — the rest of the LM path
runs without it.

## 3. Quickstart

```python
import torch
from torch.utils.data import DataLoader

from nnx import (
    Devices, Losses, Nets, NNModelParams, NNOptimParams, NNTrainParams,
    NNTransformerParams, NNTokenizerParams, GenerativeNNModel, set_seed, train_bpe,
)

set_seed(0)

# 1. Train a tiny BPE tokenizer.
corpus = ["the quick brown fox", "the lazy dog", "once upon a time"]
tk = train_bpe(files=None, texts=corpus, vocab_size=128,
               special_tokens=["<unk>", "<pad>", "<bos>", "<eos>"])
tokenizer = NNTokenizerParams.of(tokenizer=tk, path="artifacts/tok.json")

# 2. Build the model. NNTransformerParams subclasses NNParams so
#    the rest of the NNModel machinery accepts it unchanged.
net_params = NNTransformerParams(
    input_dim=tokenizer.vocab_size,
    output_dim=tokenizer.vocab_size,
    dropout_prob=0.0,
    vocab_size=tokenizer.vocab_size,
    n_layers=4, n_heads=4, d_model=128,
    ffn_mult=4, max_seq_len=64,
)
model_params = NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU,
                             loss=Losses.CROSS_ENTROPY)
model = GenerativeNNModel(net_params=net_params, params=model_params,
                          tokenizer=tokenizer)

# 3. Train with the causal-LM task: (inputs, targets) windows are already
#    aligned, so nothing is shifted again; see examples/11_tinystories_lm.py.
from torch.utils.data import TensorDataset

from nnx.lm_tasks import CausalLMTask

ids = [i for text in corpus for i in tk.encode(text).ids]
cut = len(ids) - max(6, len(ids) // 5)  # split the token stream first: no shared tokens


def windows(stream):
    return torch.tensor([stream[i : i + 5] for i in range(len(stream) - 4)])


train, val = windows(ids[:cut]), windows(ids[cut:])
train_loader = DataLoader(TensorDataset(train[:, :-1], train[:, 1:]), batch_size=4, shuffle=True)
val_loader = DataLoader(TensorDataset(val[:, :-1], val[:, 1:]), batch_size=4)

task = CausalLMTask(vocab_size=tokenizer.vocab_size, alignment="pre_shifted")
run = model.train(
    params=NNTrainParams(n_epochs=2, train_loader=train_loader, val_loader=val_loader,
                         optim=NNOptimParams.builder().adam(max_lr=3e-4).build()),
    objective=task.objective(),         # token CE over valid tokens / window valid-token count
    eval_step_fn=task.eval_step(),      # unsmoothed NLL, perplexity = exp(NLL), token accuracy
)

# 4. Generate.
out = model.generate(
    prompt="once upon a time",
    max_new_tokens=32,
    temperature=0.8,
    top_k=20,
    seed=42,        # reproducible sampling
)
print(out)
```

**Alternative: variant-aware Builder**

Same config via `NNTransformerParams.builder()`. The dead parent
fields (`hidden_dims`, `activation`, `dropout_prob`) are hidden.
`.layers(...)` validates at call-time rather than waiting for
`__post_init__`, with the same rules the direct constructor applies:

- `n`, `heads` and `d_model` must be positive integers. NumPy integers are
  normalized to `int`; `128.0`, booleans and strings are rejected before any
  arithmetic.
- `d_model % heads == 0` is required.
- The head width `d_model / heads` must be even because RoPE rotates channel
  pairs.
- `vocab_size`, `ffn_mult` and `max_seq_len` are positive integer counts too,
  with the same rules, checked by the constructor.

```python
net_params = (
    NNTransformerParams.builder()
    .vocab(tokenizer.vocab_size)
    .layers(n=4, heads=4, d_model=128)
    .context(max_seq_len=64)
    .build()
)
```

Both paths produce identical `NNTransformerParams` instances and
round-trip through `state()` / `from_state()` interchangeably.

To vary an existing config, such as a longer context for a second run,
rebuild a builder from it instead of retyping the chain:


```python
from nnx import NNTransformerParamsBuilder

longer = (NNTransformerParamsBuilder.from_params(net_params)
          .context(max_seq_len=256, rope_base=net_params.rope_base)
          .build())
```

`from_params` carries every field, including inherited `NNParams`
fields no setter exposes. `.copy()` branches a builder in progress
(see [Concepts §2.4](concepts.md#24-variant-gated-construction-via-builder)).

Setters keep their last-call-wins rules on a rebuilt builder.
`.context()` sets `max_seq_len` *and* `rope_base`; an omitted
`rope_base` resets it to 10000.0. `.dropout()` sets both rates. Pass a
carried value again to keep it.

## 4. When to use what

### 4.1. Greedy decoding (deterministic)

```python
model.generate(prompt="...", temperature=0.0)
```

`temperature=0` short-circuits to argmax. Two calls with the same prompt
produce identical output — this is the regression-test contract.

The sampling `temperature` is chosen, not fitted. Classifier calibration fits
its own temperature on a held-out split (`nnx.calibration`, see
[Concepts §18](concepts.md#18-fitted-calibration-nnxcalibration)); the two are
unrelated.

### 4.2. Sampling with top-k

```python
model.generate(prompt="...", temperature=0.8, top_k=40)
```

`top_k=40` is the original GPT-2 default. Smaller `top_k` (≤ 10) gives more
focused, less creative output.

### 4.3. Nucleus (top-p) sampling

```python
model.generate(prompt="...", temperature=1.0, top_p=0.9)
```

Top-p adaptively shrinks the candidate set per token. Combine `top_k` +
`top_p` to layer both filters (top-k applied first, then top-p over what
remains).

### 4.4. Repetition penalty

```python
model.generate(prompt="...", repetition_penalty=1.2)
```

Divides positive logits of seen tokens by 1.2 (HF semantics — for negative
logits, the penalty *multiplies* so the relative mass still drops). A
penalty of 1.0 (the default) is a no-op.

### 4.5. Reproducible sampling

```python
out1 = model.generate(prompt="x", temperature=1.0, top_k=20, seed=42)
out2 = model.generate(prompt="x", temperature=1.0, top_k=20, seed=42)
assert out1 == out2
```

The `seed` kwarg constructs a `torch.Generator` pinned to the model's
device — same seed + same prompt + same model = same output.

### 4.6. Stream generated token IDs

Pass `on_token=` to observe each newly generated token without changing the
returned text:

```python
token_ids: list[int] = []
text = model.generate(
    prompt="Once upon",
    max_new_tokens=64,
    on_token=token_ids.append,
)
```

The callback receives integer token IDs, not decoded text. Prompt tokens are
excluded, and cached and full-recompute decoding invoke the callback at the same
point. It fires immediately after a generated token is appended and before stop
string detection, so it also observes the token that completes a stop string.

Exceptions raised by the callback propagate to the caller; model training mode
is still restored by `generate()`'s cleanup path. Decode accumulated IDs with
the configured tokenizer when a text stream is required.

### 4.7. Decode token ids and registered nets

`generate_ids` runs the same loop as `generate` on token ids and returns the generated ids only. It needs no tokenizer. `stop_token_ids` ends generation right after one of those ids is emitted:

```python
ids = model.generate_ids([3, 7, 1, 9], max_new_tokens=32, top_k=20, seed=0, stop_token_ids=[2])
```

With the same seed and prompt ids, `generate_ids` emits the tokens that `generate(..., on_token=...)` reports.

`GenerativeNNModel` also hosts a registered net (`NNModelParams(net=ModelSpec(...))`) when the module the factory builds has `forward_with_cache(tokens, past_kvs=None) -> (logits, cache)` and an integer `max_seq_len`. The loop passes the cache back unchanged and never looks inside it. A net without these members is refused at construction, naming the missing member. A runtime module (`NNModel(module=...)`) stays `NNModel`-only.

### 4.8. Sample a batch of completions

`sample` decodes several prompts, and several completions per prompt, in one batched forward pass per step, on the model's device:

```python
batch = model.sample(
    [[3, 7, 1], [9, 4, 4, 2, 8]],
    num_generations=4,
    max_new_tokens=32,
    temperature=0.8,
    top_k=50,
    stop_token_ids=[2],
    seed=0,
)
batch.completion_ids   # (8, C) long; rows 0-3 answer prompt 0, rows 4-7 prompt 1
batch.completion_mask  # (8, C) bool; True up to and including the stop id
batch.logprobs         # (8, C) float32; log_softmax(logits / temperature) at each token
batch.completions()    # list of generated id lists, padding dropped
```

Prompts of different lengths are left-padded with `pad_token_id` (default 0) and masked, so each row decodes as if alone. The window does not slide: the longest prompt plus `max_new_tokens` must fit `max_seq_len`. One seeded generator draws every row; with one prompt and `num_generations=1`, `sample` returns the ids `generate_ids` returns for the same seed. `logprobs` are taken before top-k and top-p, the definition TRL's GRPO trainer uses for its old log-probabilities.

## 5. Power-user decoding: `LogitsChain`

Some decoding setups need custom logit processors, such as a logit-bias
for forbidden tokens, a forced-decoder pattern, or a domain-specific
transformation. For these, build a `LogitsChain` and pass it
via `generate(logits_chain=...)`. The chain bypasses the inline
construction `generate()` does from the `temperature` / `top_k` /
`top_p` / `repetition_penalty` kwargs.

```python
from nnx import LogitsChain

chain = (
    LogitsChain.builder()
    .repetition_penalty(1.1)
    .top_k(50)
    .top_p(0.9)
    .temperature(0.8)
    .build()
)
text = model.generate(prompt="Once upon", max_new_tokens=64, logits_chain=chain)
```

The Builder enforces NNx's canonical order (`RepetitionPenalty →
TopKFilter → TopPFilter → TemperatureScaling`) regardless of call
order. Custom processors added via `.custom(proc)` append after the
canonical group in the order they were added.

When `logits_chain=None` (the default), `generate()` builds the chain
from the `temperature`, `top_k`, `top_p` and `repetition_penalty` kwargs.

### 5.1. Ordered pipelines: `OrderedLogitsPipeline`

`LogitsChain` (through its builder) **sorts** the standard processors into
the canonical order. Sometimes the order is the point: temperature before the
nucleus cut, a stage applied twice, or a custom stage between two built-ins.
Then use an `OrderedLogitsPipeline`. It runs its stages **exactly
in declared order** and is immutable data:

```python
from nnx.generation import CustomStage, LogitsStage, OrderedLogitsPipeline

pipeline = OrderedLogitsPipeline.of(LogitsStage.temperature(0.5), LogitsStage.top_p(0.8))
stricter = pipeline.append(LogitsStage.top_k(5))      # a new pipeline; `pipeline` is unchanged
text = model.generate(prompt="Once upon", max_new_tokens=64, logits_pipeline=stricter)
pipeline.state()  # {"version": 1, "stages": [{"kind": "temperature", "value": 0.5}, {"kind": "top_p", "value": 0.8}]}
```

Order changes the result: on logits `[2, 1, 0]`, temperature 0.5 then
top-p 0.8 keeps one finite logit, top-p 0.8 then temperature 0.5 keeps two.

| | `generate(temperature=..., top_k=...)` | `LogitsChain` | `OrderedLogitsPipeline` | `apply_chain(processors=...)` |
|---|---|---|---|---|
| Order | canonical (penalty → top-k → top-p → temperature) | canonical; custom processors after | exactly as declared, duplicates kept | the list's order |
| Holds | kwargs | processor instances (mutable list) | frozen stage specs + custom callables | processor instances |
| Serializable | — | no | yes: `state()` / `from_state()` (version 1) | no |

- **Precedence.** `generate()` uses `logits_pipeline` or `logits_chain`
  instead of the inline kwargs; passing both raises `ValueError` before the
  model is touched. The pipeline is compiled into fresh processors once
  per call, on the cached and uncached paths alike. Token history,
  `on_token`, `stop` and `max_new_tokens` behave as with the equivalent
  explicit processor list.
- **Validation.** Every stage value is checked (finite, in its domain)
  when the stage is made. A zero-temperature stage is greedy: it emits
  `±inf` argmax markers. It is therefore **terminal**. Appending after it, or
  prepending it before other stages, raises; nothing is reordered.
- **Immutability.** `append` / `prepend` return new pipelines. A built-in
  processor passed in (its exact type) is copied into a `LogitsStage` spec
  by value, so mutating it later changes nothing. A nested pipeline is
  flattened into its stages.
- **Custom stages.** `CustomStage(fn, tag=...)` runs at its declared
  position. So does any callable, including a subclass of a built-in
  processor, which keeps its own `__call__`. Its state is the caller's (the
  pipeline keeps the reference), and it is opaque to the terminal rule. It
  serializes only through a `LogitsStageCodec` registered for its tag with
  `register_logits_stage_codec`. Data never names code to import, and a
  pipeline is never part of a checkpoint or a run identity.

[`examples/ordered_logits_pipeline.py`](https://github.com/thekaveh/NNx/blob/main/examples/ordered_logits_pipeline.py)
runs the order oracle, a round trip and a tiny local-tokenizer generation
offline.

## 6. How it composes with the rest of NNx

- **The causal-LM task (`nnx.lm_tasks.CausalLMTask`)** — the built-in
  next-token path. It declares these settings:
    - The **alignment**: `"shift_inputs"` takes batches of token ids, shifted
      once; `"pre_shifted"` takes `(inputs, targets)` windows, never shifted
      again.
    - The vocabulary size (the logits' last axis), the **ignore** id (`-100`)
      and an optional **padding** id.
    - Label **smoothing** for the objective, an optional **z-loss** weight (`z_loss`, default 0), and its **version**.

    Each batch may also carry an optional per-position **loss mask** (never an
    attention mask).

    Bad shapes, dtypes, lengths and out-of-range non-ignored ids are rejected
    before any forward pass.

    - The ignore id, the padding id and the loss mask select **one set of
      valid positions**. The objective's denominator, the NLL and the token
      accuracy all use that set.
    - `task.objective()` is an objective that sums the cross-entropy over
      valid positions, with the valid count as its denominator. Gradient
      accumulation therefore normalizes by the window's **valid tokens**, not
      by the batch count. An all-masked microbatch contributes nothing. An
      all-masked window takes no optimizer or scaler step, and its gradients
      are cleared.
    - Schedulers still advance once per epoch on the default epoch clock (or
      once per committed update on the `optimizer_update` clock). A plateau scheduler skips an
      epoch whose validation record is unavailable. Such an epoch is never
      elected BEST in place of a training loss.
    - `task.eval_step()` reports the epoch's **unsmoothed** NLL as the
      record's `loss` and `metrics["nll"]`. This NLL is the total valid-token
      NLL over the valid-token count, independent of batching and right
      padding. It also reports
      `metrics["perplexity"]` (`exp(NLL)`, `+inf` on overflow, never a
      clipped value) and `metrics["token_accuracy"]`. An all-masked epoch yields an empty
      record (`status="empty"`, no loss or metrics). No classification field is fabricated, and
      `MonitorSpec("nll")` (with `MetricSpec("nll")` declared) selects BEST on
      validation NLL.
    - `CausalLMTask(..., z_loss=w)` with `w > 0` adds a second objective term,
      `LossTerm("z_loss", Σ logsumexp(logits)², n, weight=w)` over the same
      valid positions (PaLM's z-loss, arXiv:2204.02311; `1e-4` is the usual
      weight). Training records report the weighted total as `loss`;
      training and validation records add `metrics["z_loss"]`, the
      unweighted per-token value. The validation `loss` stays the NLL. The
      weight is part of the checkpointed task, so a resume with another
      weight is refused. At `0` nothing changes.
    - The model never receives the attention mask. A mapping batch whose
      `attention_mask` has padding before a real token (left padding) is
      refused. `pad_id` alone does not detect left padding, and a batch
      without an attention mask cannot show it, so right-pad the batch.
    - The task configuration (and an optional declared tokenizer identity)
      is checkpointed component state `"lm.causal_task"`. It is stored with
      the valid tokens the run's objective scored. The count starts from 0
      for each fresh run, and a window the engine then skips is still
      counted. A resume with another configuration is refused before the
      first resumed update.
    - Batches for `"shift_inputs"`: token ids; `(ids, loss_mask)` with a
      **boolean** mask (an integer second part is refused: it could be
      targets); or a mapping `{"input_ids", "labels"?, "loss_mask"?}`. The
      mapping's HuggingFace-style `labels` (unshifted, `-100` where not
      scored) shift with the ids.
    - Batches for `"pre_shifted"`: `(inputs, targets[, loss_mask])` or
      `{"inputs", "targets", "loss_mask"?}`.
    - A mapping's `attention_mask` is never a loss mask. Like a loss mask,
      it covers the ids (`"shift_inputs"`) or the targets (`"pre_shifted"`).
      A padded position it marks that would still be scored is refused
      (declare `pad_id`, use `labels=-100` or a `loss_mask`). `extra_metrics` do not
      apply to the task and are refused. Half-precision logits are widened to
      float32 for the reported NLL.
    - A run with no monitor elects BEST from the validation NLL. An epoch
      whose validation is unavailable never replaces an earlier BEST. An
      unavailable first epoch, though, stands in until one has a value.
      Declare `MonitorSpec("nll")` with `metrics=[MetricSpec("nll")]` to
      elect only epochs with a value.

    A custom `train_step_fn` still works for anything else. The built-in KD /
    Mixup / CutMix / MoE steps score `(rows, classes)` logits and refuse a
    sequence model's output.

- **`NNRun` content-addressed persistence** — TRANSFORMER runs hash the
  same way as any other run. The `omit-when-default` invariant on
  `NNTransformerParams` is what keeps existing TRANSFORMER `run.id`
  values stable as we add knobs over time.
- **PEFT (LoRA)** — `nnx.apply_lora_to(model.net, ...)` works on the
  `TransformerNN`'s `nn.Linear` projections (the fused `w_qkv`, `w_o`,
  and the SwiGLU `w1`/`w2`/`w3`). Test before publishing weights:
  pattern-match against every registration path of your config
  (`named_modules(remove_duplicate=False)`).

    With tied embeddings the output head's weight *is* the token embedding.
    `"*"` also wraps `lm_head`, so it freezes the embedding too; target the
    attention / MLP projections by name to keep training it. A `Linear`
    registered under two names is rejected before anything is wrapped.

    Each wrapper inherits the train/eval mode of the projection it wraps.
    Injecting a dropout-bearing adapter into an `eval()` model therefore keeps
    `generate()` deterministic. Modes are runtime state and never
    serialized (see [Concepts §11](concepts.md#11-parameter-efficient-fine-tuning-lora-dora-ia3-prefix-prompt-adapters)).

- **Callbacks** — `EarlyStopping`, `ModelCheckpoint`,
  `TensorBoardCallback`, `WandbCallback` all work unchanged. Logging
  `train_loss` for an LM is the standard signal. Perplexity is
  `exp(NLL)` of the **unsmoothed** valid-token NLL — the task's
  `metrics["perplexity"]` — not `exp` of a smoothed or batch-averaged loss.
- **Attention dropout and reduced precision** — with `attn_dropout=0` (or in
  eval mode), attention runs through `torch.nn.functional.scaled_dot_product_attention`.
  Without `attention_mask`, a full forward and a prefill pass `is_causal=True`
  and no mask tensor, so PyTorch may choose FlashAttention on CUDA; a one-token
  decode step passes no mask, and only several new tokens over a cache pass an
  explicit mask. With `attention_mask` (**Left-padded batches** below), every
  call passes the padded causal mask built from it. A
  nonzero `attn_dropout` in train mode takes the manual, seed-deterministic
  path.

    For FP16/BF16 layers, that path accumulates the scaled scores, additive
    mask, softmax and dropout in FP32; FP32 and FP64 keep their own dtype. It
    casts the attention result back to the value dtype before the output
    projection. A half or bf16 model therefore trains with dropout and returns
    logits in its own dtype.

    The same rule covers the rectangular prefix/cache masks
    built by `PrefixTuner` and cached decoding. CPU FP16/BF16/FP32/FP64 and CPU
    bf16 autocast are the lanes exercised by the test suite; other
    backend/dtype combinations are not claimed until run on that hardware.

- **RMSNorm precision** — every `RMSNorm` computes the mean of squares in
  at least FP32. This covers each block's `norm1` / `norm2` and the final
  `norm_out`. FP16/BF16 inputs are promoted to FP32, and FP32 and FP64 keep
  their own dtype (the same rule as the manual attention path above).

    The norms of a `.double()` model therefore keep FP64 range and precision:
    a `1e30` activation normalises to unit RMS instead of collapsing to zero.
    The normalised value is cast back to the input dtype before the weight
    multiply. The output dtype therefore still follows the input/weight
    promotion. Parameters, `eps` (the `1e-6` the GGUF writer exports) and
    checkpoint keys are unchanged.

    Double attention is covered too. For FP64 queries, the dropout-free SDPA
    path upcasts every explicit FP32 mask (several tokens over a cache, and
    `PrefixTuner`'s prefix/cache mask) to FP64; the plain causal case passes no mask. CPU `scaled_dot_product_attention` silently
    mis-applies an FP32 mask to FP64 queries once the sequence reaches the
    kernel's vector width (8 tokens on AVX2, 16 on AVX512). FP16/BF16/FP32
    queries are unaffected and receive the mask unchanged.

    The RoPE cos/sin tables are computed in FP32 at construction. A module-wide dtype change such as
    `.double()` casts them as well, so a double model's rotations carry
    FP32-level rounding. `from_checkpoint` rebuilds the net in the default dtype. Call
    `.double()` and reload the FP64 `net_state` to restore a double model
    exactly.

- **KV cache** — `TransformerBlock` exposes a `use_cache` kwarg whose
  off-path returns `None` for the new kv tuple. `GenerativeNNModel.generate`
  defaults `use_cache=True`. It runs a single prefill pass through
  `forward_with_cache`, followed by incremental token-by-token decoding.
  A fixed 256-token CPU regression threshold requires at least 1.2× over
  full recomputation. Results on other workloads and hardware vary.
- **Architecture options** — `NNTransformerParams` fields that change the
  blocks. Each is left out of `state()` at its default, so a default config
  keeps its run id; `run.yaml`, NNx checkpoints and `save_pretrained` keep
  every option.
    - `causal=False` (builder: `.causal(False)`) builds a bidirectional
      encoder: every position attends to every position, as a masked
      diffusion LM's denoiser or a masked LM needs. `forward_with_cache`,
      `GenerativeNNModel`, `CausalLMTask`, `PrefixTuner` and GGUF export
      refuse it. So does everything that scores a token from the tokens
      before it: `dpo_objective`, `dpo_train_step_factory` and
      `kto_objective` (the policy and the reference), `grpo_objective`
      (its reference), `onpolicy_distill_objective` (its teacher) and
      `response_logprobs`. `PromptTuner` wraps a bidirectional net for an
      objective of your own; the entry points above refuse it inside a
      `PromptTuner` too.
    - `qk_norm=True` (builder: `.qk_norm(True)`) applies an RMSNorm over
      each head's query and key after the head split and before RoPE, as
      Qwen3 does (OLMo 2 normalizes the whole projection instead). It adds
      `blocks.{i}.attn.q_norm.weight` and `k_norm.weight`, each `head_dim`
      wide. Cached decoding is unchanged. `PrefixTuner` and GGUF export
      refuse it.
    - `attn_gate="elementwise"` or `"headwise"` (builder: `.attn_gate(...)`) multiplies the attention output by
      `sigmoid(w_gate(x))` before the output projection, as in "Gated Attention for Large Language Models"
      (NeurIPS 2025) and Qwen3-Next. `w_gate` has `d_model` outputs (elementwise) or `n_heads` outputs
      (headwise). Cached decoding is unchanged. `PrefixTuner` and GGUF export refuse it.
    - `n_kv_heads=k` (builder: `.kv_heads(k)`) turns on grouped-query
      attention: `k` key/value heads, each shared by `n_heads // k`
      consecutive query heads. `k` must divide `n_heads`; `k == n_heads`
      is the default multi-head attention. The KV cache holds `k` heads,
      so it is `n_heads / k` times smaller, and `w_qkv` has
      `d_model + 2 * k * head_dim` output rows. GGUF export writes
      `head_count_kv = k`, and the Hugging Face Llama export writes
      `num_key_value_heads = k`. `PrefixTuner` refuses it.
    - `norm="dyt"` (builder: `.norm("dyt")`) replaces each block's two
      RMSNorms and the output RMSNorm with Dynamic Tanh,
      `weight * tanh(alpha * x) + bias` ("Transformers without
      Normalization", CVPR 2025). `alpha` is one learnable scalar per
      layer and starts at 0.5, the reference implementation's default.
      At NNx's toy scale DyT learned more slowly than RMSNorm in the
      roadmap study (val NLL 2.76 against 1.63 after 36 updates; 1.98
      with a starting alpha of 2.0), so compare it against RMSNorm on
      your own task. QK-norm (`qk_norm=True`) stays an RMSNorm. GGUF and
      Hugging Face Llama exports refuse it.
    - `activation_checkpointing=True` (builder:
      `.activation_checkpointing(True)`) recomputes each block's
      activations during backward instead of keeping them
      (`torch.utils.checkpoint`, non-reentrant), so training holds about
      one block's intermediates at a time. It costs about one extra
      forward pass per step. Loss and gradients are unchanged, dropout
      included; evaluation, `generate` and the KV cache are unaffected.
      With dropout, `train(compile=...)` refuses torch's debug backends
      `eager`, `eager_debug` and `eager_noexcept`. They redraw the dropout
      masks during backward, which gives wrong gradients. The default
      `inductor` and `aot_eager` replay them.
      The setting is recorded in `state()`, so it gives the run its own
      id; exports ignore it.
- **Left-padded batches** — `TransformerNN.forward_with_cache(tokens, past_kvs,
  attention_mask=mask)` runs prompts of different lengths in one batch. Pad
  each prompt on the left; `mask` is a `(batch, cached + new)` bool tensor,
  True at real tokens, that grows by one `True` column per decoded token.
  Padding keys are never attended to, and each row's RoPE positions count
  from its first real token, so a padded row gives its unpadded logits
  (within 1e-5 in the tests). `position_ids=` sets the positions explicitly.
  A `PrefixTuner`-patched net refuses both arguments.
- **Preallocated cache** — for a built-in `TransformerNN` whose attention
  is not replaced (no `PrefixTuner`), `generate`, `generate_ids` and
  `sample` decode into an `nnx.StaticKVCache`: per-layer key/value buffers
  sized to the prompt plus `max_new_tokens` (at most `max_seq_len`) and
  written in place, instead of a tuple cache grown with `torch.cat` at
  every step. The tokens are identical. Call
  `net.forward_with_cache(tokens, past_kvs=nnx.StaticKVCache(capacity))`
  to use one directly. On CPU it speeds up batched decoding, not batch 1;
  `uv run python -m scripts.bench.generate_throughput --rows 32` measures
  both caches. The static cache is for inference: each call overwrites
  buffers an earlier call's backward pass reads, so `forward_with_cache`
  refuses it while grad is enabled and the net has trainable parameters.
  Wrap direct calls in `torch.no_grad()`, or use the tuple cache to
  backpropagate through cached calls. A reused cache must come from a net
  with the same layer count, key/value head count and head size.

    Once
    generation slides past the window, the cache is rebuilt each step for
    RoPE-position correctness and the cost converges to the full-recompute path.

## 7. Scope explicit

The decoder-only LM path covers:

- Decoder-only architecture (LLaMA / Mistral conventions: RMSNorm, RoPE,
  SwiGLU, tied embeddings).
- HF tokenizer integration via the `tokenizers` Rust library.
- Autoregressive `generate()` with greedy + sampling (`LogitsProcessor`
  chain: temperature / top-k / top-p / repetition-penalty).
- KV-cache acceleration on by default, with a fixed 256-token CPU regression
  test requiring at least a 1.2× speedup over full recomputation.
- CPU-friendly TinyStories-class training (sub-30-min runs).
- Integrations built on the LM path:
    - `PrefixTuner` / `PromptTuner` PEFT for frozen `TransformerNN` (see [Concepts §11](concepts.md#11-parameter-efficient-fine-tuning-lora-dora-ia3-prefix-prompt-adapters)).
    - `dpo_train_step_factory` preference fine-tuning (see [`docs/dpo.md`](dpo.md)).
    - `grpo_objective` on-policy RL: GRPO, DAPO, Dr. GRPO, GSPO and CISPO (see [§8](#8-on-policy-rl-grpo-and-its-variants)).
    - `onpolicy_distill_objective` on-policy distillation from a frozen teacher (see [§9](#9-on-policy-distillation)).
    - Experimental GGUF export, NNx-tagged or as `llama`, and the Hugging Face Llama export (see
      [`docs/gguf.md`](gguf.md)).

Out of scope:

- Multi-GPU / multi-node training.
- FlashAttention v3 (uses `torch.nn.functional.scaled_dot_product_attention`,
  which picks the best backend kernel automatically).
- Tensor parallelism / FSDP / ZeRO sharding.
- Production-scale RLHF: PPO with a learned value model, and rollouts
  generated by a separate inference server or across machines. NNx ships
  DPO for preferences and `grpo_objective` (§8) for on-policy RL with
  rollouts sampled in the training process.

## 8. On-policy RL: GRPO and its variants

`grpo_objective(reward_fn, ref_model=None, ...)` trains a `GenerativeNNModel` with Group Relative Policy Optimization (GRPO) and the variants of TRL 1.19's `GRPOTrainer`, under the same option names. Pass it as `objective=` to `NNModel.train` or `Trainer.train`. Each training batch is a `(B, P)` tensor of prompt ids (all prompts in a batch have one length), or a tuple whose first item is one. For every batch the objective:

1. samples `num_generations` completions per prompt with `GenerativeNNModel.sample` (§4.8);
2. calls `reward_fn(samples, batch)`, which returns one float per completion: a `(B * num_generations,)` tensor, in `samples`' row order (prompt 0's completions first);
3. turns rewards into advantages: each reward minus its prompt group's mean, divided by the group's standard deviation plus `1e-4` (`scale_rewards="group"`), by the batch's (`"batch"`), or not divided (`"none"`). `"batch"` takes the standard deviation over the batch the objective receives, so it is batch-coupled and needs `accumulate_grad_batches=1`;
4. returns the clipped policy-gradient loss as loss terms, so the shared update engine runs backward, gradient accumulation, mixed precision, clipping and the optimizer step.

```python
import torch
from nnx import NNOptimParams, NNTrainParams, grpo_objective

policy = ...     # a GenerativeNNModel after supervised fine-tuning
reference = ...  # a second GenerativeNNModel with the same weights (needed only when beta > 0)


def reward(samples, batch):
    # samples.completion_ids is (N, C); samples.completion_mask is True up to and including the stop id.
    return (samples.completion_ids[:, 0] == 7).float()  # one float per completion


objective = grpo_objective(reward, reference, num_generations=8, max_new_tokens=32, loss_type="grpo", beta=0.04)
prompts = [(torch.randint(8, 16, (4, 3)),) for _ in range(20)]  # 20 batches of 4 prompts, 3 tokens each
policy.train(
    params=NNTrainParams(n_epochs=1, train_loader=prompts, optim=NNOptimParams.builder().adamw(max_lr=1e-5).build()),
    objective=objective,
)
```

| Method | Arguments |
|---|---|
| DAPO (the default) | `loss_type="dapo"`, usually with `epsilon_high=0.28`: token losses summed and divided by the update window's token count |
| GRPO | `loss_type="grpo"`: each completion's mean token loss, averaged over completions |
| Dr. GRPO | `loss_type="dr_grpo"`, usually with `scale_rewards="none"`: divided by completions × `max_new_tokens` |
| GSPO | `loss_type="grpo"`, `importance_sampling_level="sequence"`, `epsilon=3e-4`, `epsilon_high=4e-4`: one importance weight per completion |
| CISPO | `loss_type="cispo"`: the importance weight is capped at `epsilon_high` (default 5.0) and detached, so clipped tokens still train |

Other options:

- `beta > 0` with `ref_model` adds the per-token KL penalty `exp(ℓ_ref − ℓ) − (ℓ_ref − ℓ) − 1` against the frozen reference. The reference is frozen when training starts and stored once per run, not in every checkpoint. A reference that is the policy's net, lies inside it or shares a parameter with it is refused.
- `num_iterations=μ` reuses each rollout for μ optimizer updates. The loader must yield each prompt batch μ times in a row (`[batch for batch in batches for _ in range(μ)]`), and `accumulate_grad_batches` must be 1.
- `mask_truncated_completions=True` gives no loss to completions that reached `max_new_tokens` without a stop id.
- `temperature`, `top_k`, `top_p`, `stop_token_ids` and `seed` are passed to `sample`. Rollout `k` uses the seed `seed * 1_000_003 + k`, so a resumed run samples what an uninterrupted one would.

Each step's record (`NNEvaluationDataPoint.extra`) holds `reward`, `reward_std`, `frac_reward_zero_std` (the share of groups whose rewards are all equal, which teach nothing), `completion_length`, `clip_ratio` and, with a reference, `kl`.

Scope: rollouts are sampled in the training process, one batch at a time, by the model being trained. There is no separate inference server, no asynchronous or off-policy rollout queue, no value model (PPO), no dynamic sampling and no overlong shaping option (write length penalties into `reward_fn`).

## 9. On-policy distillation

`onpolicy_distill_objective(teacher, ...)` distills a frozen teacher into a `GenerativeNNModel` on the student's own samples. Pass it as `objective=` to `NNModel.train` or `Trainer.train`. Batches are prompt ids, as in [§8](#8-on-policy-rl-grpo-and-its-variants). For every batch the objective:

1. samples `num_generations` completions per prompt from the student with `GenerativeNNModel.sample` (§4.8);
2. runs the student and the frozen teacher over the same prompt and completion tokens;
3. returns the per-token loss summed over completion tokens, which the shared update engine divides by the update window's completion-token count.

```python
import torch
from nnx import NNOptimParams, NNTrainParams, onpolicy_distill_objective

student = ...  # a GenerativeNNModel after supervised fine-tuning
teacher = ...  # a larger GenerativeNNModel with the same tokenizer and vocabulary

objective = onpolicy_distill_objective(teacher, mode="reverse_kl", num_generations=4, max_new_tokens=64)
prompts = [(torch.randint(8, 16, (4, 3)),) for _ in range(20)]  # 20 batches of 4 prompts, 3 tokens each
student.train(
    params=NNTrainParams(n_epochs=1, train_loader=prompts, optim=NNOptimParams.builder().adamw(max_lr=1e-5).build()),
    objective=objective,
)
```

| `mode` | Per-token loss on the student's samples |
|---|---|
| `"reverse_kl"` (the default) | The sampled reverse KL `log p_student(token) − log p_teacher(token)` as a per-token penalty with no discount, trained as a policy gradient. It needs only the two models' log-probabilities of the sampled tokens. |
| `"gkd"` | The generalized Jensen-Shannon divergence over the whole vocabulary, as in TRL 1.19's `DistillationTrainer`. `beta=0.0` is the forward KL(teacher ‖ student), `beta=1.0` (the default) the reverse KL(student ‖ teacher), and a value between them uses the mixture `(1 − beta)·student + beta·teacher`. |

- `temperature` divides both models' logits, for sampling and in the loss.
- The teacher must use the student's tokenizer and vocabulary. A teacher whose vocabulary size differs is refused on the first batch, and a teacher that is the student's net, lies inside it or shares a parameter with it is refused when training starts.
- The teacher is frozen when training starts and stored once per run, not in every checkpoint.
- Each step's record (`NNEvaluationDataPoint.extra`) holds `sampled_reverse_kl`, the mean of `log p_student − log p_teacher` over sampled tokens, which falls toward 0 as the student matches the teacher, and `completion_length`.
- `mode="gkd"` holds both models' full `(completions, length, vocabulary)` log-probabilities in memory. `"reverse_kl"` reads only the sampled tokens', so it is the cheaper mode for a large vocabulary.

Scope: the student generates every completion. There is no mix of dataset and student completions (the `lmbda` of TRL's experimental `GKDTrainer`), no reward-to-go variant, and no teacher with a different tokenizer.
