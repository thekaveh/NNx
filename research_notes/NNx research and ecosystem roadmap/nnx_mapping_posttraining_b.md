# NNx mapping of model-efficiency methods 9–18: runnable NNx code, what is missing, and proposals

Scope: methods 9–18 of `research_posttraining_efficiency.md` (GPTQ, AWQ, QuaRot/SpinQuant, BitNet b1.58, FP8/MXFP4/NVFP4,
Wanda + SparseGPT + N:M, merging, speculative decoding + EAGLE-3, test-time scaling, KIVI). Each method has a complete,
standalone script written against NNx **develop 5235014f** (verified: `git log -1` of the checkout gives
`5235014f7a67d0d8b619aee0638b55e1bc4348ef`). Each script trains a small NNx model, applies the method with the verbatim
research core, evaluates against the original, and checks save, reload and export.

- Scripts and their exact outputs are in `code/post_b/NN_<method>.py` and `.out` (this folder). Run them as
  `cd <scratch>/research/map/post_b && PYTHONPATH=<nnx-develop>/src <venv>/bin/python "<path>/NN_<method>.py"`.
  Every script starts with the same 78-line shared header and calls `torch.set_num_threads(1)`.
- Research cores are in `<scratch>/research/posttrain/cores/c06…c15_*.py`. Each script embeds its core verbatim between
  `# ---- research core` markers and re-runs the core's own test from `cores/test_cores.py`. All ten tests reproduce the
  numbers quoted in `research_posttraining_efficiency.md`.
- Timing is CPU time (`time.process_time`), the minimum of at least 5 repeats. Five other agents share this 4-CPU box.
  Two identical computations measured 13.9 vs 10.1 ms in an early run, so the A/B pairs that matter (13, 14, 18) were
  switched to **interleaved** pairs (minimum of 9 each). Even then, treat CPU differences under about 20% as noise.
- Every NNx claim cites `path:line` relative to `src/nnx/` at 5235014f. Anything not in NNx is labelled **PROPOSED**.
  Raw-PyTorch parts of the scripts carry `# not in NNx yet: <why>`.

Grading rubric used below:

| Grade | Meaning |
|---|---|
| **A** | NNx's public API expresses the method end to end; only the method's own math is user code. |
| **B** | The method's math runs on NNx models, and NNx trains, evaluates and saves the result. Capture or apply glue is raw PyTorch, and something is lost on persistence (codes, masks, lineage). |
| **C** | Only part of the method runs. NNx silently loses or refuses an essential piece (reload breaks, a hook is dropped, the cache is refused), and it needs a new NNx subsystem. |
| **D** | Cannot be expressed. |

---

## Q1. What do nnx.quantize / prune / surgery / generation support today, and where would these methods plug in?

### Takeaway
NNx today has:
- **quantization:** one-call int8 weight-only PTQ and torchao 8da4w QAT;
- **pruning:** per-layer L1 magnitude pruning and a CUDA-only 2:4 conversion;
- **surgery:** five shape-changing primitives;
- **generation:** single-prompt, string-returning `generate()` over a `forward_with_cache` that takes plain full-precision `(k, v)` tuples.

The NNx-level "recipe" mechanism (`TransformRecipe` / `TransformOp`) is a **closed set of two ops** (`lora`, `low_rank`)
plus a special-cased QAT replay. None of the ten methods has a home today.

The right plug-in points are:
1. A **registry of topology ops** (`TransformOp` ids) recorded in checkpoints and replayed on load. These are the
   modules a method swaps in: a quantized Linear, a BitLinear, an online Hadamard, a masked Linear.
2. **Method dispatch tables**: `quantize(method=…)` and `prune(method=…)`, fed by one calibration-capture utility.
3. **Generation-API extensions**: batched/ids/log-prob generation, a draft model, a cache object. These cover
   speculative decoding, test-time scaling and KV quantization, which are inference algorithms, not recipes.

### Cited Findings
- `nnx.quantize` exports only `quantize_int8`, `qat_train_step_factory` and `QATLifecycleCallback`
  (quantize/__init__.py:25-28). Its docstring says INT4 weight-only PTQ "land[s] here as future PRs"
  (quantize/__init__.py:15).
  - `quantize_int8(model)` deep-copies the net and applies torchao `Int8WeightOnlyConfig(version=2)` (quantize/ptq.py:44-49).
  - QAT builds the legacy `Int8DynActInt4WeightQATQuantizer(groupsize)`, and only the `"8da4w"` config is accepted
    (quantize/qat.py:85-111).
  - The callback records `NNCheckpointTransform("torchao_qat", 1, {"qat_config", "groupsize"})` (quantize/qat.py:375-388;
    transforms.py:78).
- `nnx.prune` exports `magnitude_prune` and `semi_structured_24` (prune/__init__.py:35-38).
  - `magnitude_prune(net, sparsity, *layer_patterns, layer_pattern=None, bake=True)` wraps `l1_unstructured` **per layer**
    (prune/magnitude.py:39-51).
  - With `bake=True`, "nothing enforces the zeros afterward … subsequent training … regrows the pruned entries"
    (prune/magnitude.py:15-19).
  - `semi_structured_24` is CUDA-only (prune/semi_structured.py:16,33).
  - Linear selection is a private helper `_matched_linears(net, patterns)` (prune/_select.py:24).
- `nnx.surgery` exports `widen`, `deepen`, `drop_layer`, `low_rank_factorize`, `expand_embedding` (surgery/__init__.py:38-44).
  None quantizes, rotates or merges.
- `TransformOp` docs: id is "`"lora"` or `"low_rank"`" (transforms.py:151-154).
  - The version table is `_VERSIONS = {LORA: (1,), LOW_RANK: (1,)}` (transforms.py:75).
  - `_build` is an if-chain over those two ids (transforms.py:581-612).
  - `_topology_problems` checks only LoRA wrappers and low-rank pairs (transforms.py:762-775).
  - Any other recorded id "is not an operation NNx can replay; only its producer can rebuild it" (transforms.py:624-641).
- `GenerativeNNModel.generate(prompt: str, *, max_new_tokens, temperature, top_k, top_p, repetition_penalty, stop, seed,
  use_cache, logits_chain, on_token, logits_pipeline) -> str` (nn/generative_nn_model.py:89-104).
  - The cached path decodes one sequence (nn/generative_nn_model.py:338-415).
  - `sample_next_token` refuses anything but shape `(1, vocab)` (generation/sampling.py:34).
- `TransformerNN.forward_with_cache(tokens, past_kvs)` (nn/net/transformer_nn.py:103) validates each layer entry:
  - it must be a "key/value pair" (nn/net/transformer_nn.py:156);
  - its dtype must equal the model/autocast dtype (nn/net/transformer_nn.py:175);
  - attention concatenates the past onto the new k/v every step with `torch.cat` (nn/net/transformer_layers.py:299-302).
- `PrecisionPolicy` modes are `fp32`, `fp16`, `bf16` only (precision.py:56-58,127-128).
  - Measured: `PrecisionPolicy('fp8')` raises `ValueError` (13_lowprec_formats.out).
- `write_gguf` emits only `F32`, `F16`, `BF16` (interop/gguf/writer.py:54-59). Sub-F16 types raise ImportError and point
  to `llama-quantize` (interop/gguf/writer.py:108-133).
  - Measured: `Q4_0` is refused (09_gptq.out) and `TQ2_0` is refused (12_bitnet.out).
  - Yet gguf-py 0.19 in the same venv quantizes `Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, TQ1_0, TQ2_0, MXFP4` in pure Python
    (checked in this session).

### Inferences
- **Plug-in map** (PROPOSED names; full change lists in Q14):

| Method | Plugs into | Recorded in checkpoint? |
|---|---|---|
| GPTQ, AWQ, RTN | `nnx.quantize.quantize(model, method=…, data=…)` + `nnx.capture`; output `QuantizedLinear` via `quant_linear` TransformOp | yes (topology op; codes as plain buffers) |
| QuaRot | `nnx.quantize.rotate(model)` (value-only) + `online_hadamard` TransformOp | rotation: values only; Hadamard: yes |
| BitNet | `bitlinear` TransformOp in a `TransformRecipe` before training | yes |
| FP8/MXFP4/NVFP4 | `quant_linear(scheme=…)` with a fake-quant forward on CPU, torchao kernels on CUDA | yes |
| Wanda/SparseGPT/N:M | `nnx.prune.prune(method=…, data=…)` + optional `mask` TransformOp | mask: yes, if kept |
| Merging | `nnx.merge.merge(base, finetuned, method=…)` | lineage/provenance record |
| Speculative decoding | `generate(draft_model=…)` on top of `generate_ids` | no |
| Test-time scaling | `generate_ids(num_return_sequences=…, return_logprobs=True)` | no |
| KIVI | `KVCache` object accepted by `forward_with_cache` / `generate(kv_cache=…)` | no |

- A registry of **topology ops**, not a plugin entry-point system, is the right granularity. NNx's safety story rests on
  "the checkpoint can rebuild the topology from data" (transforms.py:624-641). Each new op must provide
  `build(allocate_only=True)`, which lets `_replay` (transforms.py:658-668) rebuild it before tensors load.

### Gaps
- `to_onnx` (nn/nn_model.py:4336) was not exercised on any transformed model.
- Whether ONNX export of `QuantizedLinear` should emit QDQ nodes or dequantized weights is undecided.

---

## Q2. Do transformed models survive save / load / export?

### Takeaway
**Value-only transforms survive exactly**, because the tensors stay plain fp32: GPTQ/AWQ/RTN fake-quant weights,
rotation, baked pruning, merges and NVFP4 simulation. But the low-bit codes, masks and lineage are lost.

Everything that **changes module types or adds hooks** is refused, breaks, or, worst, **reloads silently as a different
model**:
- torchao-quantized weights cannot be saved;
- a BitLinear swap either fails `from_checkpoint` or comes back as plain `nn.Linear`;
- an online-Hadamard pre-hook is silently dropped, and ppl goes from 2.395 to 7.02.

QAT 8da4w is the one non-value transform that replays correctly.

### Cited Findings (measured; outputs in code/post_b/*.out)

| Transformed model | `save_pretrained` → `from_pretrained` | `from_checkpoint` | `write_gguf` |
|---|---|---|---|
| GPTQ 4-bit fake-quant in fp32 Linear (09) | exact: ppl 2.3958; fp32 container 386,510 B; codes not kept | exact | F16 193,536 B; **Q4_0 refused** (ImportError) |
| `nnx.quantize_int8` (torchao Int8Tensor) (09) | **refused**: "hold quantized tensor subclasses" (nn/nn_model.py:4781-4792) | — | — |
| torchao Float8WeightOnly (13) | **refused** (same check) | — | — |
| AWQ scale-folded + RTN (10) | exact (2.4284 == 2.4284) | exact | not tested |
| QuaRot residual rotation (11) | exact (ppl 2.3953; norm weights all 1) | exact | not tested |
| + online Hadamard forward pre-hook on `ffn.w2` (11) | **silently dropped**: live 2.3953 → reloaded **7.02** | same | — |
| BitNet, faithful BitLinear with inner RMSNorm (12) | — | **RuntimeError**: unexpected keys `blocks.0.attn.w_qkv.norm.weight`, … | **TQ2_0 refused** |
| BitNet, parameter-free BitLinear (12) | — | **silently plain `nn.Linear`**: ppl 2.4696 vs live 2.4014 | — |
| QAT 8da4w (12) | — | replays `torchao_qat`: 2.3892 == 2.3892 | — |
| NVFP4 simulation in fp32 (13) | exact (2.4004 == 2.4004); 4-bit codes not stored | — | MXFP4 bytes possible via gguf-py (43,520 B vs 327,680 B), NNx refuses |
| Wanda 2:4, baked (14) | zeros and 2:4 pattern kept (0.5, True) | — | — |
| Wanda masks kept as a `torch.nn.utils.prune` reparameterization (14) | — | `train()` **refused** before the run (nn/nn_model.py:4304-4309) | — |
| TIES merge loaded into an NNx model (15) | exact (max diff 0.0e+00); config.json keys `['net_params','params','tokenizer','transforms']`, `transforms []` | — | — |

- Root cause of the silent failures:
  - `_topology_preflight` calls `_assert_reconstructible_topology` (nn/nn_model.py:1078-1086).
  - With no recipe recorded, that check is a **denylist** of known reparameterizations (nn/nn_model.py:4269-4334):
    `weight_orig + weight_mask` (4304-4309), low-rank replaced layers (4310-4314), parametrizations (4316-4334).
  - A module-type swap that keeps the state-dict keys passes it, and so does one that adds keys under new names.
  - With a recipe recorded, `_topology_drift` → `_topology_problems` compares state keys/shapes and checks only
    LoRA/low-rank target types (nn/nn_model.py:4250-4267; transforms.py:731-775).
- Forward hooks and pre-hooks are not part of `state_dict`, and nothing in the save path inspects them
  (nn/nn_model.py:4715-4816 checks portability, tensor subclasses, transforms, drift and non-tensor state only).

### Inferences
- Two fixes close every silent failure above. Both are PROPOSED in Q14:
  1. an **allowlist** preflight that compares **module types** against the descriptor's freshly built net (QR-3);
  2. a **plain-tensor quantized container** (`QuantizedLinear`, QR-1) recorded as a replayable op (QR-2).
- The container also unlocks lossless GGUF export. 09 shows GPTQ codes on the Q4_0 grid pack into GGUF Q4_0 bytes that
  dequantize back exactly: max |diff| 0.00e+00.

### Gaps
- `push_to_hub` and `nnx.bundles.export_bundle` share the refusals (nn/nn_model.py:4766-4774), but they were not run.

---

## Q3. Is there an NNx calibration-capture idiom? (design of P-CALIB-CAPTURE)

### Takeaway
**No.** NNx has two single-purpose forward hooks, and neither aggregates input statistics:
- `viz.activation_map` captures one output for a plot (viz/activation.py:45,135);
- feature distillation captures teacher/student outputs (paradigms/distillation.py:344-345).

The name `nnx.calibration` is already taken by probability calibration (calibration.py:105), so the new module should be
`nnx.capture`. In GPTQ (09), AWQ (10) and Wanda/SparseGPT (14), the capture glue (`capture_hessians`, `capture_inputs`,
`InputNormStat`, `prune_lm`) is 12–31 lines per method, and it is the same idea each time.

### Cited Findings
- 09 `capture_hessians(net, forward, targets)`: 15 lines, forward hooks accumulating `2XᵀX`, n.
- 10 `capture_inputs`: 12 lines.
- 14 `prune_lm`: 31 lines, including per-block hooks for Wanda (`‖X_j‖²`) and SparseGPT (Hessian).
- All three are block-sequential in the official order: block *b*'s inputs come from already-transformed blocks < *b*
  (09 `quantize_lm`, 14 `prune_lm`).
- Pattern selection is the same fnmatch-over-dotted-names convention as `magnitude_prune` (prune/_select.py:24), and the
  scripts reimplement it as `linears(net, *patterns)` in the shared header.
- NNx's own idiom for safe evaluation forwards is to snapshot training modes, run under `no_grad`, and restore
  (nn/generative_nn_model.py:266,293; nn/utils `_capture_training_modes`).

### Inferences: PROPOSED API (full change list in Q14, P-CALIB-CAPTURE)
```python
# PROPOSED — src/nnx/capture.py, exported as nnx.capture
stats = nnx.capture.capture_inputs(
    model, calib,                    # NNModel | nn.Module; Tensor (N,T) | DataLoader | iterable of batches
    "blocks.*",                      # fnmatch over dotted names; nn.Linear only (same matcher as magnitude_prune)
    stats=("hessian", "sq_norm"),    # subset of {"hessian","sq_norm","abs_mean","abs_max","rows"}
    max_rows=4096, seed=0)           # "rows": reservoir-sampled raw inputs (AWQ grid search)
stats["blocks.0.ffn.w1"].hessian     # (in, in) = 2 XᵀX / n   ; .sq_norm (in,) ; .n_rows

for block, stats in nnx.capture.blockwise(model, calib, blocks="blocks.*", stats=("hessian",)):
    ...  # apply GPTQ / SparseGPT / Wanda to `block` here; the next block's stats see the modified block
```

### Gaps
- For large models, blockwise capture should cache each block's input instead of re-running the whole prefix. The
  scripts re-run the full forward per block, which is fine for 2 blocks. That is a later M-size follow-up.

---

## Q4. Method 9 — GPTQ

### Takeaway
GPTQ runs unchanged on NNx `TransformerNN` and `FeedFwdNN` Linears, given 15 lines of hook capture and a 15-line
block-sequential driver.
- It beats RTN on every layer and setting, by much more in KL than in ppl.
- Results persist only as fp32 fake-quant: there is no packed container, `save_pretrained` refuses torchao int types, and
  `write_gguf Q4_0` is refused.
- GPTQ run on the **Q4_0 grid** packs losslessly into GGUF Q4_0. That is the strongest argument for a plain-codes
  container plus a pure-Python GGUF writer.

Grade: **B** today → **A** with P-CALIB-CAPTURE + P-QUANT-REGISTRY (QR-1/2/4/8).

### Cited Findings
- **Research reference:** `cores/c06_gptq.py` (54 lines, 42 code); notes §9 (`research_posttraining_efficiency.md:340-403`).
  It follows IST-DASLab/gptq and torchao 0.18 prototype GPTQ, which "asserts `device.type == "cuda"`" (notes §9).
- **NNx today:** `code/post_b/09_gptq.py`. Pipeline:
  1. NNx LM, 2 blocks, d=64, 94,528 params, trained with `CausalLMTask`;
  2. 64×32 = 2,048 calibration tokens;
  3. hook capture `H = 2XᵀX/n`;
  4. block-sequential GPTQ vs RTN at 4/3/2 bits;
  5. per-layer output error;
  6. `nnx.quantize_int8` and torchao int4 baselines;
  7. Q4_0-grid GPTQ, packed with gguf-py;
  8. NNx persistence and export refusals;
  9. an NNx MLP;
  10. timing.
  Output (`09_gptq.out`):
```
[reference test 256x128, 3-bit g128] GPTQ out-MSE 69.92 vs RTN 132.46; GPTQ CPU 0.013s (min of 5)
[LM] 94528 params, fp32 val ppl 2.3956
[LM asym 4-bit g32, blocks.* quantized, lm_head fp32] ppl RTN 2.3983 GPTQ 2.3959 | KL(fp||q) RTN 1.25e-04 GPTQ 3.09e-05
[LM asym 3-bit g32, blocks.* quantized, lm_head fp32] ppl RTN 2.3952 GPTQ 2.3963 | KL(fp||q) RTN 8.18e-04 GPTQ 1.21e-04
[LM asym 3-bit g64, blocks.* quantized, lm_head fp32] ppl RTN 2.3975 GPTQ 2.3948 | KL(fp||q) RTN 1.29e-03 GPTQ 1.39e-04
[LM asym 2-bit g32, blocks.* quantized, lm_head fp32] ppl RTN 2.4328 GPTQ 2.4026 | KL(fp||q) RTN 1.21e-02 GPTQ 1.50e-03
[LM asym 2-bit g64, blocks.* quantized, lm_head fp32] ppl RTN 2.4343 GPTQ 2.3999 | KL(fp||q) RTN 1.33e-02 GPTQ 1.59e-03
  blocks.0.attn.w_qkv    GPTQ/RTN output-error ratio 0.194
  blocks.0.attn.w_o      GPTQ/RTN output-error ratio 0.167
  blocks.0.ffn.w1        GPTQ/RTN output-error ratio 0.130
  blocks.0.ffn.w2        GPTQ/RTN output-error ratio 0.068
  blocks.0.ffn.w3        GPTQ/RTN output-error ratio 0.118
[NNx quantize_int8] ppl 2.3957 KL 5.31e-06  CPU 0.005s  (torchao Int8Tensor)
[torchao IntxWeightOnly int4 g32 (RTN, sym) via raw quantize_] ppl 2.3982 KL 2.33e-04
[GPTQ on Q4_0 grid] ppl 2.3958 KL 2.82e-05 vs Q4_0-RTN ppl 2.3954 KL 1.62e-04; packed Q4_0 46080 B vs fp32 327680 B (7.11x); max|gguf.dequantize(packed) - GPTQ weight| = 0.00e+00
[re-quantizing the GPTQ fp weights with gguf.quants Q4_0 instead] ppl 2.3960 KL 4.55e-05
[NNx save_pretrained -> from_pretrained] ppl 2.3958 (fp32 container: 386510 B on disk; no recipe needed, codes not kept)
[NNx write_gguf F16] 193536 B
[NNx write_gguf Q4_0] refused: ImportError: Quantization 'Q4_0' requires the C++ `llama-quantize` binary (NNx's GGUF writer is pure-Python and only suppor
[NNx save_pretrained of quantize_int8 model] refused: save_pretrained refused before writing anything: ['blocks.0.attn.w_o.weight', 'blocks.0.attn.w_qkv.weight', 'blocks.0.ff...
[MLP 32-128-128-4] fp32 acc 0.916  RTN-3b 0.912  GPTQ-3b 0.918  RTN-2b 0.898  GPTQ-2b 0.922
[CPU, LM 10 Linears, 2048 calib tokens] raw reference 0.061s | NNx-today 0.056s (of which NNx from_checkpoint copy 0.003s)
```
- The toy LM sits at its grammar's entropy floor (ppl ≈ 2.39) with no activation outliers, so ppl barely moves at 3–4
  bits. **KL(fp‖q)** is the sensitive metric here: GPTQ is 4–9× lower than RTN at every setting.
- **Raw parts** (`# not in NNx yet`):
  - `capture_hessians`: no activation-capture utility;
  - torchao int4 via raw `quantize_`: no int4 PTQ in NNx;
  - `pack_q4_0`: no packed-int container and no quantized GGUF writer;
  - `kl_to`: no model-vs-model evaluation.

### Inferences
```python
# PROPOSED
q = nnx.quantize.quantize(lm, method="gptq", data=calib, targets=("blocks.*",),
                          bits=4, group_size=32, scheme="q4_0", percdamp=0.01, sequential=True)
nnx.lm_tasks.compare_lm(lm, q, va)            # {'kl': ..., 'top1_agreement': ..., 'ppl': ...}   (P-MODEL-COMPARE)
q.save_pretrained(d); nnx.GenerativeNNModel.from_pretrained(d)   # codes as plain buffers; recipe op 'quant_linear'
nnx.interop.gguf.write_gguf(q.net, q.tokenizer, "m.gguf", quantization="Q4_0")  # lossless: writes the GPTQ codes
```
- Change lists: P-CALIB-CAPTURE; QR-1 `QuantizedLinear`; QR-2 `quant_linear` op; QR-4 `quantize(method="gptq")`;
  QR-8 GGUF Q4_0/Q8_0 writer (Q14).
- **Efficiency:** at the same shapes NNx-today costs the same as raw (0.056 vs 0.061 s; `from_checkpoint` copy 0.003 s).
  LOC: core 42; NNx glue 43 (`q40_params` 5, `capture_hessians` 15, `quantize_lm` 15, `pack_q4_0` 8) → PROPOSED ~3 calls.
- **GPU:**
  - CPU fake-quant gives no speedup. Speed comes from packed-int4 GEMM kernels, which are CUDA-only in torchao 0.18's
    GPTQ prototype (notes §9).
  - The win is memory: 7.11× smaller block weights as Q4_0 (measured bytes).
  - No GPU measurement in this study.

### Gaps
- `act_order` (desc-act) and true per-channel `static_groups` were not exercised.
- No GPU timing.

---

## Q5. Method 10 — AWQ

### Takeaway
The AWQ grid search runs verbatim. The NNx-specific work is the **scale-folding map** for `TransformerNN`:
- `norm1 → w_qkv`;
- the v rows of fused `w_qkv` → `w_o`;
- `norm2 → w1, w3`;
- the rows of `w3` → `w2`.

It is exactly function-preserving (max |Δlogits| 3.3e-6). On this outlier-free toy model AWQ helps at 4/3-bit and at
2-bit g64, but hurts at 2-bit g32, and it gives nothing on the MLP. That is consistent with AWQ's premise: it needs
salient channels. The script re-runs the reference outlier test (0.144 vs 0.473) to show the core works where outliers
exist.

Grade: **B−** today → **A−** with P-QUANT-REGISTRY QR-4 (a per-net fold map is necessary design work).

### Cited Findings
- **Research reference:** `cores/c07_awq.py` (33 lines, 26 code); notes §10 (`research_posttraining_efficiency.md:404-446`):
  "TinyChat >3× over HF FP16".
- **NNx today:** `code/post_b/10_awq.py` (`capture_inputs`, `awq_lm` with 4 fold groups, `rtn_lm`, MLP fold through
  ReLU). Output (`10_awq.out`):
```
[reference test, 4 outlier channels, 3-bit] AWQ out-MSE 0.1436 vs RTN 0.4732; search CPU 0.009s
[LM] fp32 val ppl 2.4118
[input channel spread, block 0: max/median of mean|x_j|] w_qkv 1.7  w_o 2.4  w1 1.8  w3 1.8  w2 9.7
[AWQ scaling only, no quantization] max|logits - fp32| = 3.34e-06
[LM 4-bit g32] ppl RTN 2.4088 AWQ+RTN 2.4120 | KL(fp||q) RTN 1.91e-04 AWQ+RTN 1.23e-04
[LM 3-bit g32] ppl RTN 2.4171 AWQ+RTN 2.4177 | KL(fp||q) RTN 7.43e-04 AWQ+RTN 6.93e-04
[LM 2-bit g32] ppl RTN 2.4261 AWQ+RTN 2.4284 | KL(fp||q) RTN 4.96e-03 AWQ+RTN 7.17e-03
[LM 2-bit g64] ppl RTN 2.4372 AWQ+RTN 2.4242 | KL(fp||q) RTN 8.99e-03 AWQ+RTN 6.78e-03
[NNx save_pretrained -> from_pretrained] ppl 2.4284 == 2.4284
[MLP] fp32 acc 0.918  RTN-3b 0.910  AWQ-3b 0.904  RTN-2b 0.895  AWQ-2b 0.895
[CPU AWQ search+fold, LM 2 blocks, 2048 calib rows] raw reference 0.144s | NNx-today 0.148s
```
- **Raw parts:** `capture_inputs` (no capture utility); `awq_lm` (no per-architecture "previous op" map or scale-folding
  surgery for TransformerNN).

### Inferences
```python
# PROPOSED
q = nnx.quantize.quantize(lm, method="awq", data=calib, targets=("blocks.*",), bits=4, group_size=32, n_grid=20)
# fold map resolved by nnx.quantize.fold_map(lm.net); explicit override: fold_map=[("blocks.0.norm1", ["blocks.0.attn.w_qkv"]), ...]
```
- **Efficiency:** raw 0.144 s vs NNx-today 0.148 s (equal). LOC: core 22; glue 36 (`capture_inputs` 12, `awq_lm` 19,
  `rtn_lm` 5) → PROPOSED 1 call.
- **GPU:** TinyChat >3× over FP16 (notes §10) comes from int4 kernels. Nothing measured here.

### Gaps
- AWQ's weight clipping search (`auto_clip`) is not in the core and was not run.

---

## Q6. Method 11 — QuaRot / SpinQuant (rotation)

### Takeaway
On an NNx `TransformerNN`, folding RMSNorm into the following Linears plus a random-Hadamard rotation of the residual
stream is **exactly function-preserving** (4.8e-6). It persists through `save_pretrained`, because the values change but
the topology does not. Residual rotation does not help on this outlier-free toy model.

The **online Hadamard on the `w2` input** is the part that matters: kurtosis 45.5 → 3.8, and int4 error 0.194 → 0.099.
That part can only be expressed as a forward pre-hook today, which **NNx drops silently on reload**: ppl 2.395 → 7.02.

Grade: **C+** today (silent loss) → **B+** with QR-2 `online_hadamard` op + QR-3 allowlist + QR-5 `rotate()`.
Activation quantization still needs QR-9.

### Cited Findings
- **Research reference:** `cores/c08_rotate.py` (38 lines, 28 code); notes §11 (`research_posttraining_efficiency.md:447-493`).
- **NNx today:** `code/post_b/11_rotation.py` (`rotate_lm`, `online_hadamard_w2`, `rtn_rows`, `act_quant` pre-hooks).
  Output (`11_rotation.out`):
```
[reference test] invariant True; per-token int4 error of residual 0.190 -> 0.070
[LM] fp32 val ppl 2.3953
[rotation, no quantization] max|logits - fp32| = 4.77e-06
[block 1 Linear inputs: kurtosis plain -> rotated] w_qkv 2.5->2.8  w_o 5.8->5.8  w1 2.5->2.9  w3 2.5->2.9
[per-token int4 error] w_qkv input plain 0.100 -> rotated 0.108 | w2 input plain 0.194 -> online Hadamard 0.099 (w2 input kurtosis 45.5 -> 3.8)
[LM W4                        ] plain ppl 2.3959 KL 2.13e-04 | rotated ppl 2.3950 KL 2.98e-04
[LM W3                        ] plain ppl 2.3928 KL 1.12e-03 | rotated ppl 2.4064 KL 1.47e-03
[LM A4                        ] plain ppl 2.3950 KL 8.69e-04 | rotated ppl 2.3963 KL 6.45e-04
[LM A3                        ] plain ppl 2.4025 KL 4.71e-03 | rotated ppl 2.4084 KL 3.94e-03
[LM W4A4                      ] plain ppl 2.3965 KL 8.50e-04 | rotated ppl 2.3962 KL 8.35e-04
[LM W4A4 + online Hadamard(w2)] plain ppl 2.3969 KL 5.93e-04 | rotated ppl 2.3960 KL 7.30e-04
[NNx save_pretrained -> from_pretrained, rotated] ppl 2.3953 (fp32 2.3953); norm weights all 1: True
[same, with online Hadamard before w2] live ppl 2.3953 -> reloaded ppl 7.02  (pre-hook silently dropped)
[CPU fold+rotate, LM d=64 2 blocks] raw reference 0.0029s | NNx-today 0.0045s
```
- **Raw parts:**
  - `rotate_lm`: no rotation / norm-folding transform;
  - the pre-hook for `online_hadamard_w2`: not recorded, lost on reload;
  - `act_quant`: precision has fp32/fp16/bf16 only, with no activation fake-quant (precision.py:56-58).

### Inferences
```python
# PROPOSED
r = nnx.quantize.rotate(lm, seed=0, online_hadamard=("blocks.*.ffn.w2",))   # refuses tie_embeddings=True
q = nnx.quantize.quantize(r, method="gptq", data=calib, bits=4, act_scheme="int4_per_token")
```
- SpinQuant's learned rotation (Cayley SGD) would be a training objective over the rotation matrices. It stays a research
  variant (raw), on top of `rotate(…, init=Q)`.
- **Efficiency:** fold+rotate takes milliseconds (0.0029 s raw vs 0.0045 s NNx-today, mostly `from_checkpoint`). LOC: core
  22; glue 36 (`rotate_lm` 12, `online_hadamard_w2` 8, `rtn_rows` 8, `act_quant` 8).
- **GPU:** W4A4 speed needs int4 GEMM and fused Hadamard kernels; none measured here.

### Gaps
- KV-cache rotation (QuaRot's K/V Hadamard) was not done; it interacts with P-KV-QUANT.

---

## Q7. Method 12 — BitNet b1.58

### Takeaway
A ternary-weight / int8-activation LM **trains from scratch through NNx's own loop**: 2.3972–2.4088 vs fp32 2.3949 after
8 epochs. But NNx cannot persist it:
- the faithful BitLinear (with its inner RMSNorm) trains, then `from_checkpoint` crashes on unexpected keys;
- the parameter-free variant reloads **silently as plain `nn.Linear`** (2.4696 vs 2.4014);
- `write_gguf TQ2_0` is refused, although gguf-py packs TQ2_0/TQ1_0.

NNx's own QAT 8da4w path, in contrast, replays correctly.

Grade: **C** today → **A−** with QR-2 `bitlinear` op + QR-3 + QR-6 + QR-8.

### Cited Findings
- **Research reference:** `cores/c09_bitnet.py` (42 lines, 29 code); notes §12 (`research_posttraining_efficiency.md:494-544`):
  "speed benefits need bitnet.cpp kernels".
- **NNx today:** `code/post_b/12_bitnet.py`. Output (`12_bitnet.out`):
```
[reference test] ternary levels [-1.0, -0.0, 1.0]; toy regression MSE 10.338 -> 1.966; swapped ['BitLinear', 'ReLU', 'BitLinear']
[fp32 LM from scratch, 8 epochs] val ppl 2.3949
[NNx train() with the faithful BitLinear (adds *.norm.weight keys)] accepted; val ppl 2.4088
[NNx from_checkpoint of that run] RuntimeError: Unexpected key(s) in state_dict: "blocks.0.attn.w_qkv.norm.weight", "blocks.0.attn.w_o.norm.weight", "blocks.0.ffn.w1.no...
[workaround: fresh model + swap + load_state_dict(checkpoint.net_state)] ppl 2.4088
[BitNet LM, 8 epochs, val ppl] with inner norm 2.4088 | parameter-free lr 3e-3 2.4014 | parameter-free lr 6e-3 2.3972  (fp32 2.3949)
[BitNet] ternary levels of blocks.0.ffn.w1 (x absmean): [-1.0, -0.0, 1.0]
[NNx from_checkpoint, parameter-free BitLinear run] Linear types ['Linear']; ppl 2.4696 vs live 2.4014  <- silently a different model
[manual re-swap after reload] ppl 2.4014
[ternary block weights] fp32 327680 B | 2-bit packed 20520 B (16.0x) | GGUF TQ2_0 21120 B | TQ1_0 17280 B; TQ2_0 round-trip max error 3.7e-04 x scale (rows reshaped to 256: llama.cpp TQ types need row length % 256 == 0, NNx d_model=64 rows do not)
[NNx write_gguf TQ2_0] refused: ValueError: Unknown quantization 'TQ2_0'. Supported pure-Python: ('F32', 'F16', 'BF16'). Sub-F16 quant
[NNx QAT 8da4w fine-tune 2 epochs] ppl live 2.3892 | from_checkpoint (torchao_qat replayed) 2.3892; transforms ['torchao_qat']
[CPU] fwd+bwd step fp32 13.7 ms vs BitNet (fake-quant STE) 20.0 ms | one NNx training epoch fp32 0.29s vs BitNet 0.36s (min of 5)
```
- **Raw parts:** `swap_to_bitlinear_` before training (no BitLinear / ternary QAT recipe); the reload workaround
  (fresh model + swap + `load_state_dict(ckpt.net_state)`).

### Inferences
```python
# PROPOSED
recipe = nnx.transforms.TransformRecipe([nnx.transforms.bitlinear("blocks.*", inner_norm=True)])  # glob expanded at build
lm = recipe.materialize(make_lm(tok)); lm.train(params=..., objective=task.objective())
nnx.GenerativeNNModel.from_checkpoint(...)                  # replays 'bitlinear' -> identical model
nnx.interop.gguf.write_gguf(lm.net, tok, "b.gguf", quantization="TQ2_0")   # refuses rows % 256 != 0, naming the tensor
```
- TransformOp targets are explicit paths, not globs (transforms.py:208-212). The factory should expand globs at
  `materialize` time and record the explicit list.
- **Efficiency:** the STE fake-quant step costs 1.46× fp32 per step (20.0 vs 13.7 ms) and 1.24× per NNx epoch.
  LOC: core 25; glue about 11–15 (`BitLinearNoNorm` 7, swap, reload workaround).
- **GPU:** no gain without packed-ternary kernels (bitnet.cpp, notes §12). Memory is 16× smaller for block weights as
  2-bit packed (measured bytes).

### Gaps
- llama.cpp TQ types need rows divisible by 256. NNx toy rows (64) do not qualify, so the TQ2_0 bytes were measured on
  reshaped rows and are not a loadable llama.cpp model.

---

## Q8. Method 13 — FP8 / MXFP4 / NVFP4 (simulated on CPU)

### Takeaway
Weight-only and weight+activation fake quantization of every block Linear runs on an NNx LM, and two independent
implementations confirm the reference cores:
- gguf-py MXFP4 is bit-identical;
- torchao NVFP4 matches 93.5% of elements exactly, with max diff 1.5e-8.

NVFP4 < MXFP4 in KL, as expected, and FP8 is nearly lossless. torchao's real FP8/NVFP4/MX activation paths **refuse on
CPU**, and NNx refuses to save torchao weights. The simulation persists only in fp32.

Grade: **B** today → **B+** with QR-1/QR-9. The benefit is GPU-only by construction.

### Cited Findings
- **Research reference:** `cores/c10_fp4.py` (35 lines, 24 code); notes §13 (`research_posttraining_efficiency.md:545-589`).
  It reports NVFP4 12B/10T-token training close to FP8, and that real throughput needs Hopper (FP8) or Blackwell (MX/NVFP4).
- **NNx today:** `code/post_b/13_lowprec_formats.py`. Output (`13_lowprec_formats.out`):
```
[reference test, Gaussian 64x128] rel. error FP8-E4M3/row 0.0259  MXFP4/32 0.1156  NVFP4/16 0.0960
[cross-check] gguf-py MXFP4 vs reference MXFP4 core: max|diff| 0.00e+00, identical elements 1.0000
[LM] fp32 val ppl 2.4006
[NNx PrecisionPolicy('fp8')] refused: PrecisionPolicy.mode must be one of ['fp32', 'fp16', 'bf16'], got 'fp8'
[LM FP8-E4M3/row] W-only ppl 2.4004 KL 2.64e-05 | W+A ppl 2.4006 KL 5.27e-05
[LM MXFP4/32    ] W-only ppl 2.3979 KL 5.68e-04 | W+A ppl 2.4040 KL 1.26e-03
[LM NVFP4/16    ] W-only ppl 2.4004 KL 4.26e-04 | W+A ppl 2.4041 KL 6.57e-04
[LM NVFP4 W + stochastic-rounded A] ppl 2.4078 KL 1.54e-03 (NVIDIA uses stochastic rounding for gradients only)
[torchao Float8WeightOnly on CPU] ppl 2.4004 KL 2.64e-05 weight type Float8Tensor
  NNx save_pretrained of the torchao model refused: save_pretrained refused before writing anything: ['blocks.0.attn.w_o.weight', 'blocks.0.attn.w_qkv.w...
[torchao NVFP4WeightOnly on CPU] ppl 2.4004 KL 4.26e-04 weight type NVFP4Tensor
  cross-check torchao NVFP4 vs reference core on blocks.0.ffn.w1: identical elements 0.9352, max|diff| 1.49e-08
[torchao Float8DynamicActivationFloat8Weight on CPU] AssertionError: Float8 dynamic quantization requires CUDA compute capability ≥8.9 or MI300+ or XPU.
[torchao NVFP4DynamicActivationNVFP4Weight on CPU] AssertionError: NVFP4 DYNAMIC mode is only supported on sm100+ machines
[torchao MXDynamicActivationMXWeight(fp4) on CPU] ValueError: CPU does not support swizzle.
[NNx save_pretrained -> from_pretrained, NVFP4-simulated] ppl 2.4004 == 2.4004 (fp32 container; the 4-bit codes are not stored)
[bytes, block weights] fp32 327680 | GGUF MXFP4 (gguf-py, pure Python) 43520 (7.53x); NNx write_gguf supports ('F32', 'F16', 'BF16') only
[CPU FP8-E4M3/row] reference fake-quant (incl. deepcopy) 3.0 ms | torchao Float8WeightOnly quantize_ (incl. deepcopy) 6.4 ms
[CPU MXFP4/32    ] reference fake-quant (incl. deepcopy) 6.4 ms
[CPU NVFP4/16    ] reference fake-quant (incl. deepcopy) 8.9 ms | torchao NVFP4WeightOnly quantize_ (incl. deepcopy) 7.1 ms
[CPU forward, 64x32 tokens, interleaved min of 9] fp32: 11.4 ms | NVFP4 fake-quant W (fp32 storage, identical arithmetic): 10.8 ms
[CPU forward, 64x32 tokens, interleaved min of 9] fp32: 9.3 ms | torchao NVFP4WeightOnly (dequantize per call): 13.5 ms
```
- **Raw parts:** `weight_fq` / `act_fq` (no low-precision-format option); raw torchao `quantize_` (NNx exposes only
  `Int8WeightOnlyConfig`).

### Inferences
- Do **not** add `"fp8"` to `PrecisionPolicy`; that is the training-precision axis (precision.py:56-58). Express the
  formats as `quant_linear(scheme="fp8_e4m3"|"mxfp4"|"nvfp4", act_scheme=…)` (QR-1/QR-9). Use the reference fake-quant
  forward on CPU, and dispatch to torchao configs on CUDA when the capability check passes.
- **Efficiency:** the CPU simulation costs nothing at inference (identical fp32 arithmetic). torchao NVFP4 weight-only is
  1.45× slower on CPU because it dequantizes on every call. LOC: core 21; glue 12.
- **GPU:** gains only on sm89+ (FP8) or sm100 (NVFP4, MX), per the measured torchao assertions.

### Gaps
- FP8 *training* (`Float8LinearConfig`) was not attempted; it also needs CUDA.

---

## Q9. Method 14 — Wanda (+ SparseGPT, N:M)

### Takeaway
At 50% sparsity on an NNx LM the ordering is the textbook one, and it holds for 2:4 as well:
1. SparseGPT (KL 1.6e-3)
2. Wanda (7.1e-3)
3. per-row magnitude (8.5e-3)
4. NNx's per-layer `magnitude_prune` (1.08e-2)
5. torchao `WandaSparsifier` (2.2e-2), because it compares scores across the whole layer, not per row.

Baked masks persist. But prune-then-fine-tune is broken in NNx today:
- baked zeros regrow (0.500 → 0.000 after one epoch);
- the mask reparameterization that would prevent it is refused by `train()`;
- the 2:4 hardware path is CUDA-only.

Grade: **B** today → **A−** with P-CALIB-CAPTURE + P-PRUNE-REGISTRY.

### Cited Findings
- **Research reference:** `cores/c11_wanda.py` (36 lines, 28 code); notes §14 (`research_posttraining_efficiency.md:590-635`).
  `sparsegpt_prune` in the script is written from the official structure and labelled as such (30 lines).
- **NNx today:** `code/post_b/14_wanda.py`. Output (`14_wanda.out`):
```
[reference test, 3 outlier channels, 50%] out-MSE Wanda 0.049 vs per-row magnitude 0.814 (SparseGPT 0.046)
[LM] fp32 val ppl 2.3906
[LM 50% NNx magnitude_prune (per layer)] ppl 2.4244 KL 1.08e-02  zeros 0.500  2:4-valid False
[LM 50% magnitude per row              ] ppl 2.4145 KL 8.49e-03  zeros 0.500  2:4-valid False
[LM 50% Wanda                          ] ppl 2.4042 KL 7.14e-03  zeros 0.500  2:4-valid False
[LM 50% SparseGPT                      ] ppl 2.3966 KL 1.57e-03  zeros 0.500  2:4-valid False
[LM 50% magnitude 2:4                  ] ppl 2.4265 KL 1.43e-02  zeros 0.500  2:4-valid True
[LM 50% Wanda 2:4                      ] ppl 2.4246 KL 1.70e-02  zeros 0.500  2:4-valid True
[LM 50% SparseGPT 2:4                  ] ppl 2.3962 KL 2.15e-03  zeros 0.500  2:4-valid True
[LM 50% torchao WandaSparsifier (one pass, per-layer compare)] ppl 2.4389 KL 2.20e-02  zeros 0.500
[NNx semi_structured_24 on CPU] RuntimeError: Error original_tensor.device= cpu is not supported! Only CUDA tensors are currently supported.
[NNx save_pretrained -> from_pretrained, Wanda 2:4] ppl 2.4246; zeros/2:4 kept (0.5, True)
[NNx fine-tune 1 epoch after Wanda] ppl 2.3740; zeros 0.000 (masks not kept)
[NNx train() with the Wanda masks kept as a reparameterization] refused: blocks.0.attn.w_o.weight, blocks.0.attn.w_qkv.weight, blocks.0.ffn.w1.weight, blocks.0.ffn.w2.weight, blocks.0.ffn.w3.weight carry...
[MLP 32-128-128-4] fp32 acc 0.928  NNx-magnitude-50% 0.873  Wanda-50% 0.910  NNx-magnitude-70% 0.838  Wanda-70% 0.873
[CPU] NNx-today Wanda 0.026s (raw reference on a deepcopy 0.024s; NNx from_checkpoint alone 0.004s) | SparseGPT 0.062s | NNx magnitude_prune 0.011s
```
- **Raw parts:** `prune_lm` (no calibration capture, no Wanda/SparseGPT/N:M method); `custom_from_mask` (refused by
  `train()`, nn/nn_model.py:4304-4309; NNx's own doc says to "fine-tune such a net as `NNModel(module=net)` or with a
  custom loop", prune/magnitude.py:20-23).

### Inferences
```python
# PROPOSED
p = nnx.prune.prune(lm, 0.5, "blocks.*", method="wanda", data=calib, n_m=(2, 4), keep_mask=True)
p.train(params=ft_params, objective=task.objective())   # 'mask' op recorded: zeros enforced, checkpoint replays it
nnx.prune.bake(p)                                         # fold masks, drop the op -> plain Linear state
```
- **Efficiency:** Wanda in NNx-today costs the same as raw (0.026 vs 0.024 s, interleaved). SparseGPT costs 2.4× Wanda.
  LOC: core 26 (+30 SparseGPT); glue 31 (`prune_lm`) → PROPOSED 1 call.
- **GPU:** 2:4 speedups need CUDA sparse kernels (prune/semi_structured.py:16; measured CPU refusal). Not measured.

### Gaps
- An iterative prune/fine-tune schedule (gradual sparsity) is not in scope.

---

## Q10. Method 15 — Model merging (task arithmetic, TIES, DARE)

### Takeaway
This is the most natural fit. Pure state-dict arithmetic on `NNCheckpoint.load(...).net_state` of an NNx base plus three
NNx fine-tunes (lineage via `parent_run_id`) loads straight into an NNx model and round-trips exactly. Every merge beats
every single expert on mean ppl. The best was the uniform soup (8.95) and TIES d=0.2 (9.14) vs best expert 56.8.

What NNx lacks:
- a merge API with **validation** (same descriptor/tokenizer);
- a **lineage** record: the merged model has none;
- a clear statement of **weight semantics**: PEFT-style TIES weights of 1/n shrink the result n×, and the reference
  identity holds only for w=1.

Grade: **A−** today → **A** with P-MERGE.

### Cited Findings
- **Research reference:** `cores/c12_merge.py` (37 lines, 26 code); notes §15 (`research_posttraining_efficiency.md:636-682`).
- **NNx today:** `code/post_b/15_merge.py`. Output (`15_merge.out`):
```
[reference test] TIES of 3 identical fine-tunes, density 1, w=0.333 returns the fine-tune: False
[reference test] TIES of 3 identical fine-tunes, density 1, w=1.000 returns the fine-tune: True
[base (mix, 3 epochs)        ] animals  20.280  sums  19.215  things  12.980  | mean  17.491
[expert animals              ] animals   2.391  sums 291.281  things  97.786  | mean 130.486
[expert sums                 ] animals 181.909  sums   3.619  things  71.592  | mean  85.707
[expert things               ] animals  73.431  sums  94.810  things   2.285  | mean  56.842
[uniform average (soup)      ] animals  10.563  sums  11.003  things   5.293  | mean   8.953
[task arithmetic w=0.7       ] animals   8.634  sums  15.121  things   5.308  | mean   9.688
[TIES d=0.5 w=1              ] animals   4.576  sums  20.873  things   5.667  | mean  10.372
[TIES d=0.2 w=1              ] animals   7.428  sums  13.977  things   6.022  | mean   9.142
[DARE-linear d=0.5 w=1/3     ] animals  11.063  sums  11.617  things   5.358  | mean   9.346
[DARE-TIES d=0.5 w=1         ] animals   8.062  sums  26.688  things   7.942  | mean  14.230
[NNx save_pretrained -> from_pretrained, TIES] max|state diff| 0.0e+00
[lineage NNx records] experts: NNTrainParams(parent_run_id=base) on their runs; merged model: no run, no parents, no merge recipe; Hub config.json keys ['net_params', 'params', 'tokenizer', 'transforms'], transforms []
[CPU merge task arithmetic] 0.6 ms  [CPU merge TIES           ] 15.8 ms  [CPU merge DARE-TIES      ] 7.6 ms  | NNx NNCheckpoint.load x4 3.4 ms
```
- Note on the first reference-test line: `test_cores.py` asserts the w=1/3 identity, which is **False** under PEFT
  semantics. The notes state the semantics correctly (notes §15, "TIES weights of 1/n shrink the result by n").
- `parent_run_id` lineage exists for training runs (nn/params/nn_train_params.py:61-82). The Hub
  config records only `transforms` (nn/nn_model.py:4894).
- **Raw parts:** state-dict arithmetic (no merge utility).

### Inferences
```python
# PROPOSED
m = nnx.merge.merge(base_run.id, [r.id for r in expert_runs.values()], method="ties", weights=[1, 1, 1], density=0.5,
                    seed=0, weight_semantics="peft")    # refuses mismatched descriptors / tokenizers / transforms
m.save_pretrained(d)                                   # config.json gains {"merge": {"method", "parents", ...}}
```
- **Efficiency:** milliseconds. LOC: core 26; glue about 6 lines.
- **GPU:** irrelevant.

### Gaps
- Merging LoRA adapters (merge before vs after `merge_lora`) and merging models with different recorded recipes are
  design decisions left to the P-MERGE ticket. The first version refuses them.

---

## Q11. Method 16 — Speculative decoding (+ what EAGLE-3 adds)

### Takeaway
A lossless draft-verify loop with **KV-cache rollback** is expressible today over two NNx LMs using only
`TransformerNN.forward_with_cache`. The cache is a list of tuples, so rollback is a slice.
- It is **exact**: greedy output is identical to NNx `generate(temperature=0)`, and sampled marginals are at the noise
  floor.
- On CPU it is **1.37× faster than NNx `generate`** at k=2, because verifying 5 tokens costs about the same as 1.
- `generate()` cannot host it: no draft model, no rollback, string-only output.

EAGLE-3 needs hidden-state taps and tree attention masks, which `TransformerNN` does not expose.

Grade: **B** today → **A−** with P-GEN + P-SPEC; EAGLE-3 **C** until masks and hidden-state outputs exist.

### Cited Findings
- **Research reference:** `cores/c13_specdec.py` (30 lines, 22 code); notes §16 (`research_posttraining_efficiency.md:683-722`).
  EAGLE-3: "up to 6.5× (temperature 0), ~1.4× over EAGLE-2"; vLLM up to 2.5×; SGLang 2–3× on Llama 4 Scout.
- **NNx today:** `code/post_b/16_specdec.py` (`spec_generate` over `forward_with_cache`, cache slicing on rejection;
  `target_only` baseline). Output (`16_specdec.out`):
```
[reference test] bigram toy, first-token TV vs target 0.0121
[target] 681088 params, ppl 2.611 | [draft] 16480 params, ppl 2.969
[greedy] speculative == NNx generate(temperature=0) for 3 prompts x 40 tokens: [True, True, True]
[sampling, N=2000] TV to exact target marginal: token1 spec 0.0343 / plain 0.0326 | token2 spec 0.0322 / plain 0.0364  (plain = sampling noise floor)
[CPU tok/s] NNx target.generate   769.1 | raw target-only cached loop   797.9 | draft alone  2942.2
[CPU tok/s] speculative k=2:  1050.4 (1.37x NNx generate, 1.32x raw loop) | acceptance 0.70, tokens per target forward 2.37
[CPU tok/s] speculative k=4:   893.0 (1.16x NNx generate, 1.12x raw loop) | acceptance 0.45, tokens per target forward 2.78
[CPU tok/s] speculative k=6:   812.4 (1.06x NNx generate, 1.02x raw loop) | acceptance 0.41, tokens per target forward 3.37
[CPU target forward with a 16-token cache] 1 new token 3.08 ms | 5 new tokens 2.79 ms (verification is nearly free per token on CPU at this size)
```
- `generate` returns `str` (nn/generative_nn_model.py:104) and owns its cache internally
  (nn/generative_nn_model.py:338-415). There is no parameter for a second model.
- **Raw parts:** `spec_generate` / `target_only` (no draft model, no cache rollback, string-only output).
- **EAGLE-3 needs:**
  - fused low/mid/high-layer features: `forward_with_cache` returns logits and caches only (nn/net/transformer_nn.py:197-199);
  - "training-time test" draft-head training;
  - tree attention: attention has no custom mask input (nn/net/transformer_layers.py:262-302).

### Inferences
```python
# PROPOSED
out = target.generate("the red", max_new_tokens=64, temperature=1.0, seed=0, draft_model=draft, num_draft_tokens=2)
o = target.generate_ids(ids, max_new_tokens=64, draft_model=draft, num_draft_tokens=2, return_stats=True)
o.stats  # {'proposed': ..., 'accepted': ..., 'target_forwards': ...}
```
- **Efficiency:** 1.37× (k=2), 1.16× (k=4) and 1.06× (k=6) on CPU. The k=2 optimum reflects acceptance 0.70 with a
  41×-smaller draft. LOC: core 22; glue about 40 (`spec_generate` 36 + `dist` 4) → PROPOSED 1 kwarg.
- **GPU:** decode is memory-bound, so gains are larger. Notes cite EAGLE-3 up to 6.5× and frameworks 2–3× (§16). Not
  measured here.

### Gaps
- Batch > 1 speculative decoding (ragged acceptance) needs attention masks/padding. Out of scope for the first P-SPEC.

---

## Q12. Method 17 — Test-time scaling (self-consistency, best-of-N, budget forcing)

### Takeaway
The reference core runs **unchanged** on `lm.generate`, because NNx's `generate(prompt, seed=, stop=, max_new_tokens=)`
already matches its contract. On an under-trained NNx arithmetic LM:
- self-consistency lifts single-sample accuracy from 0.190 to 0.317 (N=8);
- an LM-likelihood best-of-8 reaches 0.367;
- the oracle pass@8 is 0.667, which shows the headroom for a verifier;
- budget forcing controls think length as designed, and truncating to 1–3 think tokens collapses accuracy.

What NNx lacks is **throughput and log-probs**. N sequential `generate()` calls are 6.4× slower than a batched sampler
over `forward_with_cache`. That sampler is bit-identical to `generate` at n=1 (30/30 seeds).

Grade: **A−** today → **A** with P-GEN.

### Cited Findings
- **Research reference:** `cores/c14_tts.py` (37 lines, 26 code); notes §17 (`research_posttraining_efficiency.md:723-768`).
- **NNx today:** `code/post_b/17_tts.py`. Output (`17_tts.out`):
```
[reference test] self_consistency '7' | best_of_n 'xxx' | budget_forcing 'Q: think. step0 Wait step0 Wait step0 </think>\nFinal Answer: 42'
[LM] 89664 params, val ppl 1.828
[accuracy on 60 problems] greedy 0.333 | one sample (T=1, mean of 8 seeds) 0.190
[self-consistency N= 4] accuracy 0.217
[self-consistency N= 8] accuracy 0.317
[self-consistency N=16] accuracy 0.317
[best-of-8] LM-likelihood verifier 0.367 | oracle verifier (pass@8) 0.667
[budget forcing max_think= 1 extend=0] accuracy 0.050, mean think tokens 1.0
[budget forcing max_think= 3 extend=0] accuracy 0.067, mean think tokens 3.0
[budget forcing max_think= 6 extend=0] accuracy 0.333, mean think tokens 5.0
[budget forcing max_think=12 extend=0] accuracy 0.333, mean think tokens 5.0
[budget forcing max_think=12 extend=1] accuracy 0.067, mean think tokens 7.0
[batched sampler, n=1] identical to NNx generate(seed=s) for 30/30 (problem, seed) pairs
[self-consistency N=8, 5 seed sets] sequential NNx generate 0.200-0.317 (mean 0.257) | batched sampler 0.183-0.383 (mean 0.277) (same estimator, different random streams)
[CPU, one problem, 8 samples x 16 tokens] NNx generate x8 with stop 46.5 ms | without stop 81.3 ms (1574 tok/s) | batched sampler 12.7 ms (10079 tok/s, 6.4x)
[CPU batched sampler, 32 samples x 16 tokens] 19.3 ms (26585 tok/s)
```
- The forced extension (" think" appended once) hurts here (0.333 → 0.067), because this LM never saw an extension in
  training. s1 trains on traces before using "Wait" (notes §17).
- Self-consistency ≤ greedy because this model's mode already is the greedy answer. The 5-seed spread (0.200–0.317) shows
  how noisy N=8 on 60 problems is.
- **Raw parts:** `lm_score` (`generate()` returns no log-probs, so one extra forward per sample); `batched_sample` (no
  batched / ids generate). `sample_next_token` refuses batch > 1 (generation/sampling.py:34).

### Inferences
```python
# PROPOSED
o = lm.generate_ids(lm.tokenizer.encode(prompt), num_return_sequences=8, max_new_tokens=16, temperature=1.0, seed=0,
                    stop=[" ."], return_logprobs=True)     # one batched decode; o.ids (8, T+new), o.logprobs (8, new)
answers = [answer_of(lm.tokenizer.decode(r)) for r in o.continuations()]
lp = lm.logprobs(prompt, continuation)                     # verifier scoring without a hand-written forward
```
- **Efficiency:** batched sampling is 6.4× (8 samples) and about 17× tokens/s (32 samples) on CPU. LOC: core 23 (runs
  unchanged); glue 17 (`lm_score` 5, `batched_sample` 12).
- **GPU:** the batched win grows with batch, since decode is memory-bound. Not measured here.

### Gaps
- PRM/ORM verifiers and tree search are outside this core.

---

## Q13. Method 18 — KIVI KV-cache quantization

### Takeaway
KIVI runs on an NNx LM only as an **outside store** that is dequantized and handed to `forward_with_cache` each step.
`forward_with_cache` refuses any cache object, uint8 codes, or even fp16 tensors on an fp32 model.

Accuracy matches the method's design:
- 4-bit is near-lossless (KL 5e-5);
- 2-bit costs KL 1.6–2.8e-3 and greedy outputs diverge after 5–44 tokens;
- cache bytes drop 2.3–2.6×.

On this outlier-free model, per-channel keys beat per-token keys only modestly (2.8e-3 vs 4.2e-3). The reference test
with a 10× key channel shows the large gap (0.247 vs 0.402).

Dequantize-on-read costs 1.36–1.49× more CPU time and saves no peak memory inside NNx. Real gains need a cache object
read by attention, plus fused kernels.

Grade: **C+** today → **B+** with P-KV-QUANT; memory and speed gains are GPU-kernel-bound.

### Cited Findings
- **Research reference:** `cores/c15_kivi.py` (37 lines, 25 code); notes §18 (`research_posttraining_efficiency.md:769-814`):
  "2-bit KV with 2.6× lower peak memory on Llama-2-7B".
- **NNx today:** `code/post_b/18_kivi.py`. It covers:
  - `cached_decode`: teacher-forced, one token per `forward_with_cache`;
  - `greedy`;
  - `cache_bytes`;
  - a per-token-key ablation;
  - API refusals;
  - interleaved timing.
  Output (`18_kivi.out`):
```
[reference test KIVI-2              ] shapes (1, 2, 20, 16), 2 quantized groups, residual 4 | rel. error k 0.247 v 0.289
[reference test KIVI-4              ] shapes (1, 2, 20, 16), 2 quantized groups, residual 4 | rel. error k 0.047 v 0.057
[reference test per-token keys 2-bit] shapes (1, 2, 20, 16), 2 quantized groups, residual 4 | rel. error k 0.402 v 0.289
[LM] 94528 params; NNx CausalLMEval val ppl 2.5984; eval slice (29 x 64 tokens) full-forward ppl 2.5984
[fp32 cache via forward_with_cache] ppl 2.5984 (matches full forward: True)
[layer 0 cache stats] key channel amax max/median 1.90 | value channel amax max/median 1.65
[layer 1 cache stats] key channel amax max/median 2.51 | value channel amax max/median 2.35
[KIVI-4 g16              ] ppl 2.5981  KL 5.41e-05  top-1 agreement 0.9874 | cache at T=63: 478.5 KiB vs fp16 913.5 KiB (1.91x)
[KIVI-2 g32              ] ppl 2.6154  KL 2.81e-03  top-1 agreement 0.9475 | cache at T=63: 551.0 KiB vs fp16 913.5 KiB (1.66x)
[KIVI-2 g16              ] ppl 2.6149  KL 2.79e-03  top-1 agreement 0.9239 | cache at T=63: 391.5 KiB vs fp16 913.5 KiB (2.33x)
[KIVI-2 g8               ] ppl 2.6076  KL 1.58e-03  top-1 agreement 0.9102 | cache at T=63: 355.2 KiB vs fp16 913.5 KiB (2.57x)
[per-token keys 2-bit g16] ppl 2.6178  KL 4.15e-03  top-1 agreement 0.9223 | cache at T=63: 391.5 KiB vs fp16 913.5 KiB (2.33x)
[per-token keys 4-bit g16] ppl 2.5979  KL 7.78e-05  top-1 agreement 0.9863 | cache at T=63: 478.5 KiB vs fp16 913.5 KiB (1.91x)
[greedy, fp32 cache loop == NNx generate(temperature=0), 5 prompts x 96 tokens] [True, True, True, True, True]
[greedy KIVI-2 g16              ] identical [False, False, False, False, False], new tokens before first divergence [44, 23, 15, 12, 11]
[greedy KIVI-2 g8               ] identical [False, False, False, False, False], new tokens before first divergence [44, 9, 15, 10, 5]
[greedy per-token keys 2-bit g16] identical [False, False, False, False, False], new tokens before first divergence [40, 55, 15, 12, 11]
[forward_with_cache(a KIVICache object per layer)] ValueError: past_kvs layer 0 must be a key/value pair
[forward_with_cache(uint8 codes as (k, v))] ValueError: past_kvs layer 0 dtype must be torch.float32, got torch.uint8
[forward_with_cache(float16 (k, v))] ValueError: past_kvs layer 0 dtype must be torch.float32, got torch.float16
[CPU tok/s, batch  1, 96 new tokens, min of 9 interleaved] fp32 NNx cache     1984 | KIVI-2 g16 (dequantize-on-read every step)     1460 (1.36x the time)
[CPU tok/s, batch 16, 96 new tokens, min of 9 interleaved] fp32 NNx cache    18654 | KIVI-2 g16 (dequantize-on-read every step)    12523 (1.49x the time)
[CPU tok/s, batch 1] NNx generate(temperature=0)     1610
```
- KIVI-2 g32 holds more bytes than g16 at T=63: only one group has flushed, and 31 residual tokens stay fp16.
- Byte counts assume packed codes plus fp16 scale/min. The reference stores one uint8 per code.
- The validation that refuses these inputs is in nn/net/transformer_nn.py:141-182. Attention re-concatenates the full
  cache every step (nn/net/transformer_layers.py:299-302).
- **Raw parts:** `cached_decode` / `greedy`. `forward_with_cache` takes only full-precision `(k, v)` tensors of the model
  dtype, and the quantized store lives outside NNx.

### Inferences
```python
# PROPOSED
out = lm.generate("the big", max_new_tokens=96, temperature=0.0, kv_cache=nnx.generation.KIVICache.factory(bits=2, group=32, residual=128))
logits, cache = lm.net.forward_with_cache(ids, nnx.generation.DenseKVCache.empty(lm.net))   # cache object accepted
cache.truncate(n)   # also serves P-SPEC rollback
```
- **Efficiency:** 1.36× (batch 1) and 1.49× (batch 16) the CPU time with dequantize-on-read. LOC: core 24; glue 35
  (`cached_decode` 18, `greedy` 17).
- **GPU:** the paper's 2.6× lower peak memory (notes §18) assumes fused dequant-attention kernels. A dequantize-on-read
  implementation re-materializes the fp cache each step and recovers only the *stored* bytes.

### Gaps
- No fused kernel exists in NNx or torchao for this.
- Grouped-query attention (GQA) does not exist in `TransformerNN` (n_heads only, nn/net/transformer_nn.py:142-145).

---

## Q14. Proposal change lists (ticket-ready)

Sizes: **S** ≤ 1 day, **M** 2–5 days, **L** > 1 week (including tests and docs). Paths are relative to the repo root.

### P-CALIB-CAPTURE — activation statistics over named Linears (M)
- **Files:**
  - new `src/nnx/capture.py`; export `nnx.capture` in `src/nnx/__init__.py`;
  - promote `prune/_select.py:24 _matched_linears` to a shared `src/nnx/_select.py: matched_linears(net, patterns)`;
    `prune/` re-imports it.
- **API:**
  - `capture_inputs(model: NNModel | nn.Module, data: Tensor | DataLoader | Iterable, *layer_patterns: str,
    stats: Sequence[str] = ("hessian",), max_rows: int = 4096, max_batches: int | None = None, seed: int = 0,
    accumulate_dtype: torch.dtype = torch.float32, forward: Callable[[nn.Module, Any], Any] | None = None)
    -> dict[str, InputStats]`
  - `@dataclass(frozen=True) InputStats(n_rows: int, hessian: Tensor | None, sq_norm: Tensor | None,
    abs_mean: Tensor | None, abs_max: Tensor | None, rows: Tensor | None)`
  - `blockwise(model, data, blocks: str = "blocks.*", stats=…, **kw) -> Iterator[tuple[str, dict[str, InputStats]]]`
- **Behaviour:**
  - Hooks only `nn.Linear` modules matched by fnmatch on dotted names.
  - Runs under `no_grad` in eval mode, then restores training modes (`_capture_training_modes`/`_restore_training_modes`
    as in nn/generative_nn_model.py:266,293).
  - Removes hooks in `finally`.
  - Batches: uses the net's `unpack_batch` when present (nn/net/transformer_nn.py:202), otherwise the first tensor, moved
    to the model device.
  - `hessian` = 2XᵀX/n (GPTQ/SparseGPT convention); `sq_norm` = ΣX² per input channel (Wanda); `rows` =
    reservoir-sampled raw inputs (AWQ).
  - `blockwise` yields block *b*'s stats after the caller has modified blocks < *b* (official GPTQ/SparseGPT/Wanda order).
    v1 re-runs the full forward per block.
- **Refusals (ValueError unless noted):**
  - no Linear matched (name the patterns);
  - an unknown stat name;
  - a non-finite activation (name the layer and batch);
  - `hessian` for in_features > 16384 unless `max_hessian_dim` is raised (memory in²·4 B);
  - empty data;
  - TypeError for a non-tensor batch without `forward=`.
- **Tests:** `tests/test_capture.py`:
  1. Hessian equals a hand-computed 2XᵀX/n on a FeedFwdNN.
  2. On TransformerNN, `w_qkv` inputs equal `norm1` outputs.
  3. Hooks removed after an exception (`_forward_hooks` empty).
  4. Training mode restored.
  5. The matcher gives the same selection as `magnitude_prune`.
  6. `blockwise` stats for block 1 change after block 0 is edited.
  7. Seeded `rows` is deterministic.
  8. Every refusal.
- **Docs:** new `docs/quantization.md` §"Calibration capture"; `docs/api.md` entries.

### P-QUANT-REGISTRY — quantized container, open op registry, methods, QAT migration, formats, GGUF
- **QR-1 `QuantizedLinear` container (M).**
  - Location: new `src/nnx/quantize/qlinear.py`.
  - Signature: `class QuantizedLinear(nn.Module)` with buffers `codes: uint8/int8`, `scales: fp16|fp32 (out, in//group)`,
    `zeros: same | None`, `bias`; attributes `scheme ∈ {"affine","q4_0","q8_0","ternary","fp8_e4m3","mxfp4","nvfp4"}`,
    `bits`, `group_size`, `act_scheme: str | None`.
  - Methods: `from_float(linear, *, scheme, bits, group_size) -> QuantizedLinear` (RTN); `from_codes(linear, codes,
    scales, zeros, scheme, …)` (for GPTQ/AWQ results); `dequantize() -> Tensor`; `forward` = `F.linear(act_fq(x),
    self.dequantize(), bias)`.
  - All state is **plain tensors**, so it passes nn/nn_model.py:4781-4792 and safetensors.
  - Refusals: `in_features % group_size`; bits outside the scheme's set; code dtype/shape mismatch; NaN scales.
  - Tests (`tests/test_quantize_qlinear.py`): dequantize equals the reference cores (`rtn_quantize`, Q4_0,
    `mxfp4_fake_quant`, `nvfp4_fake_quant` within 1e-7); state is all plain tensors; `torch.save`/`load` roundtrip.
- **QR-2 open TransformOp registry (L).**
  - File: `src/nnx/transforms.py`.
  - Replace `_VERSIONS` (transforms.py:75), the `_build` if-chain (transforms.py:581-612) and the per-op checks in
    `_topology_problems` (transforms.py:762-775) with `_OPS: dict[str, OpSpec]`, where `OpSpec(versions: tuple[int,…],
    build(op, linear, allocate_only) -> nn.Module, check(op, module) -> str | None, config_problems(op) -> list[str],
    trainable: bool)`.
  - Re-express `lora`/`low_rank` as specs, with no behaviour change.
  - New factories: `quant_linear(*targets, scheme, bits, group_size, act_scheme=None)`;
    `bitlinear(*targets, inner_norm=False)`; `online_hadamard(*targets, seed=None)` (builds `HadamardInput(linear)`, a
    module applying a fixed Hadamard before the wrapped Linear, so state keys are `X.linear.weight`); `mask(*targets)`
    (for P-PRUNE).
  - Glob targets are expanded at `materialize` and recorded as explicit paths (TransformOp targets are explicit,
    transforms.py:208-212).
  - `_replay` (transforms.py:658-668) and `_unportable_transform` (transforms.py:624-641) consult `_OPS`.
  - `trainable=False` ops (`quant_linear`) make `train()` refuse with "quantized modules are inference-only; train the
    float model or use QAT".
  - Tests (`tests/test_model_recipes.py`): each op round-trips through `from_checkpoint` and
    `save_pretrained`/`from_pretrained` bit-exactly; a version mismatch is refused; malformed config is refused.
  - Docs: `docs/concepts.md` recipes section; `docs/surgery.md` cross-link.
- **QR-3 allowlist topology preflight (M).**
  - File: `src/nnx/nn/nn_model.py`. Covers `_assert_reconstructible_topology` (4269-4334) and
    `_refuse_unloadable_hub_artifact` (4776-4816).
  - Build the descriptor's net on the `meta` device; `_base_state` (4215) already gives keys, so extend it to module
    types per registration path.
  - Refuse any path whose module type differs from the base's and is not a recorded op target. Message:
    "`blocks.0.ffn.w1` is `BitLinearNoNorm`, the descriptor builds `Linear`; record it with `nnx.transforms.bitlinear(...)`".
  - Refuse forward hooks/pre-hooks registered by user code on `model.net` at `save_pretrained`/`train` (NNx-owned
    hooks excluded).
  - Tests: both 12 failure modes (unexpected keys; silent plain Linear) and 11's pre-hook become refusals before any
    file or run is written.
- **QR-4 PTQ methods (L).**
  - Files: `src/nnx/quantize/ptq.py` (+ `gptq.py`, `awq.py`).
  - API: `quantize(model, method: Literal["rtn","gptq","awq"], data=None, targets=("*",), *, bits=4, group_size=128,
    scheme="affine", act_scheme=None, **method_cfg) -> type(model)`. It deep-copies like `quantize_int8`
    (quantize/ptq.py:44) and returns a model whose targets are `QuantizedLinear`, with a recorded `quant_linear` op and
    provenance `{"method", "bits", "group_size", "calib_rows", "percdamp"|"n_grid"}`.
  - GPTQ: `percdamp=0.01`, `blocksize=128`, `act_order=False`, `sequential=True`, via `capture.blockwise`.
  - AWQ: `n_grid=20`, `fold_map=None` → `nnx.quantize.fold_map(net)`, defined for `TransformerNN` (norm1→w_qkv;
    w_qkv v-rows→w_o; norm2→w1,w3; w3 rows→w2) and for `FeedFwdNN` (through ReLU/LeakyReLU only, which are positively
    homogeneous). Other activations and other nets are refused.
  - Refusals: `data is None` for gptq/awq; `lm_head` included without `allow_head=True`; a model with torchao tensor
    subclasses; tied embeddings when the head is targeted.
  - Tests: GPTQ error < RTN per layer; AWQ scaling alone is function-preserving (<1e-5); results equal the cores.
  - Docs: `docs/quantization.md`.
- **QR-5 `rotate()` (M).**
  - File: `src/nnx/quantize/rotate.py`.
  - API: `rotate(model, *, seed=0, online_hadamard: Sequence[str] = ()) -> type(model)`, TransformerNN only.
  - Behaviour: folds `norm1`/`norm2`/`norm_out` weights into the following Linears and rotates `tok_embed`, attention
    and FFN readers/writers and `lm_head`; norm weights become 1; adds `online_hadamard` ops for the listed targets.
  - Refusals: other nets; `tie_embeddings=True` (folding `norm_out` into `lm_head` would untie); `d_model` not a power
    of 2 for Hadamard (or fall back to a random orthogonal matrix with `method="orthogonal"`).
  - Tests: logits within 1e-5; `save_pretrained` round trip including the online Hadamard.
- **QR-6 BitNet (M).**
  - Files: `src/nnx/quantize/bitnet.py` (`BitLinear(in, out, bias=False, inner_norm=False)` from the core);
    `bitnet_recipe(net, skip=("lm_head",)) -> TransformRecipe`.
  - Tests: an NNx run reloads to the identical model; ternary levels are {-1, 0, 1}.
- **QR-7 QAT migration to torchao `QATConfig` (M).**
  - File: `src/nnx/quantize/qat.py:85-111`.
  - Replace `Int8DynActInt4WeightQATQuantizer(groupsize)` with `quantize_(net, QATConfig(Int8DynamicActivationIntxWeightConfig(
    weight_dtype=torch.int4, weight_granularity=PerGroup(groupsize)), step="prepare"))` and later `step="convert"`.
    Verified in this session on torchao 0.18 CPU: prepare gives `FakeQuantizedLinear`, gradients flow, convert gives
    `Linear` with `IntxUnpackedToInt8Tensor`.
  - Bump `QAT_TRANSFORM` to `("torchao_qat", 2)` (transforms.py:78). Keep v1 replay with the legacy quantizer while
    torchao ships it.
  - Add configs `"4w"` (Int4WeightOnly) and `"8da8w"`.
  - Converted weights are tensor subclasses, so `save_pretrained` still refuses (nn/nn_model.py:4781-4792). Add
    `QATLifecycleCallback(export="quantized_linear")`, which converts into QR-1 modules.
  - Tests (`tests/test_quantize_qat.py`): v1 vs v2 forward parity within tolerance on a toy net; a v1 checkpoint
    fixture still replays.
- **QR-8 GGUF quantized writer (M).**
  - File: `src/nnx/interop/gguf/writer.py:54-59,108-133`.
  - Add `Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, TQ1_0, TQ2_0, MXFP4` via `gguf.quants.quantize`. gguf-py 0.19 does these in pure
    Python, verified in this venv.
  - `_validate_quantization` no longer raises ImportError for them. K-quants keep the llama-quantize message.
  - **Prequantized path:** a `QuantizedLinear` whose scheme matches the requested type writes its own codes. This is
    lossless: 09 measured max diff 0.0, while re-quantizing from float measured KL 4.55e-5 vs 2.82e-5.
  - Refuse a tensor whose row length is not divisible by the type's block (32 for Q*_0/Q*_1/MXFP4, 256 for TQ*),
    naming it. Norms stay F32.
  - Tests (`tests/test_interop_gguf_writer.py`): per-type round trip through `gguf.quants.dequantize`; prequantized
    exactness; row refusal.
  - Docs: `docs/gguf.md`.
- **QR-9 low-precision formats (M).** `scheme="fp8_e4m3"|"mxfp4"|"nvfp4"` and `act_scheme` on QR-1 use the reference
  fake-quant forward (cores c10, plus FP8 per-row in 13) on any device. On CUDA they dispatch to torchao
  `Float8DynamicActivationFloat8WeightConfig` (sm ≥ 8.9 / MI300 / XPU), `NVFP4DynamicActivationNVFP4WeightConfig`
  (sm100) or `MXDynamicActivationMXWeightConfig`, using the exact capability checks measured in 13. `PrecisionPolicy` is
  unchanged.

### P-PRUNE-REGISTRY (M, plus S for the mask op after QR-2)
- **Files:** `src/nnx/prune/__init__.py`; new `src/nnx/prune/methods.py` (Wanda, SparseGPT, per-row magnitude).
- **API:**
  - `prune(model_or_net, sparsity: float, *layer_patterns: str, method: Literal["magnitude","magnitude_row","wanda",
    "sparsegpt"] = "magnitude", n_m: tuple[int, int] | None = None, data=None, sequential: bool = True,
    keep_mask: bool = False) -> int` (number of zeroed weights).
  - `bake(model)`.
  - `is_n_m(weight, n, m) -> bool`.
- **Behaviour:**
  - `wanda`/`sparsegpt` use P-CALIB-CAPTURE (`sq_norm` / `hessian`, blockwise when `sequential`).
  - Scores are compared **per output row**: the torchao `WandaSparsifier` per-layer variant measured KL 2.2e-2 vs 7.1e-3.
  - `keep_mask=True` swaps in a `MaskedLinear` (buffer `weight_mask`, forward uses `weight * mask`, gradients masked)
    recorded as the `mask` op, so `train()` accepts it. This replaces the refused `torch.nn.utils.prune`
    reparameterization (nn/nn_model.py:4304-4309), and checkpoints replay it.
  - `semi_structured_24` refuses a weight that is not 2:4 before conversion (prune/semi_structured.py notes torchao drops
    extra nonzeros by position).
- **Refusals:** `data` missing for wanda/sparsegpt; an `n_m` that does not divide in_features; sparsity ≠ 1 − n/m when
  `n_m` is given; sparsity ≥ 1.
- **Tests:** Wanda masks equal the core's; SparseGPT error < Wanda on the outlier test; `keep_mask` fine-tune keeps
  zeros (today 0.500 → 0.000); 2:4 validity; `from_pretrained` round trip.
- **Docs:** `docs/quantization.md` §Pruning (or a new `docs/pruning.md`).

### P-MERGE (M)
- **Files:** new `src/nnx/merge.py`; Hub config writer `nn/nn_model.py:4894` and reader `5087`; checkpoint provenance
  in `nn/params/nn_checkpoint.py`.
- **API:** `merge(base: NNModel | str, finetuned: Sequence[NNModel | str], *, method: Literal["task_arithmetic","ties",
  "dare_linear","dare_ties","magnitude"], weights: Sequence[float], density: float = 1.0, seed: int = 0,
  weight_semantics: Literal["peft","normalized"] = "peft") -> type(base)`. Strings are run ids, loaded with
  `NNCheckpoint.load(type=LAST)`.
- **Behaviour:**
  - Core math from c12.
  - `"normalized"` divides TIES/DARE-TIES weights by their sum, so w=1/n does not shrink the result (15 reference
    test: w=1/3 False, w=1 True).
  - Non-float tensors are copied from the base.
  - Records `merge = {"method", "weights", "density", "seed", "weight_semantics", "parents": [run ids or checkpoint
    digests]}` in the model's provenance, the checkpoint, and Hub `config.json` beside `transforms`.
- **Refusals:** descriptors (`net_params`) differ; state keys or shapes differ (name the first 5); tokenizer digests
  differ for `GenerativeNNModel`; any model carries topology transforms (merge after `merge_lora`/bake);
  `len(weights) != len(finetuned)`; density not in (0, 1].
- **Tests:** TIES identity at w=1; DARE seeded reproducible; refusals; lineage survives `save_pretrained`/`from_pretrained`.
- **Docs:** new `docs/merge.md`.

### P-GEN — ids-level, batched, log-prob generation (M; L with ragged batches)
- **Files:** `src/nnx/nn/generative_nn_model.py` (beside `generate`, 89); `src/nnx/generation/sampling.py`
  (`sample_next_tokens(logits (B,V), generator) -> LongTensor (B,)`); `src/nnx/generation/logits_processors.py:187`
  `apply_chain` per-row history.
- **API:**
  - `generate_ids(prompt_ids: list[int] | LongTensor (B,T), *, max_new_tokens, temperature=1.0, top_k=None, top_p=None,
    repetition_penalty=1.0, stop: list[str] | None = None, stop_ids: list[list[int]] | None = None,
    num_return_sequences: int = 1, seed=None, return_logprobs: bool = False, kv_cache=None, draft_model=None,
    num_draft_tokens: int = 4) -> GenerationOutput`
  - `GenerationOutput(ids: LongTensor (N, T+new), lengths: LongTensor (N,), logprobs: Tensor (N, new) | None,
    finished: BoolTensor (N,), stats: dict)` with `.continuations()`.
  - `logprobs(text_or_ids, continuation) -> Tensor` (per-token).
  - `generate()` becomes a thin wrapper that keeps its exact RNG stream. 17 shows a batch-1 sampler is bit-identical for
    30/30 seeds.
- **Refusals:** ragged prompt lengths in v1 (`TransformerNN` attention has no padding mask, nn/net/transformer_layers.py:262-302);
  `num_return_sequences < 1`; prompt + max_new_tokens > max_seq_len when `use_cache` (no sliding window in batched mode v1).
- **Tests:** n=1 parity with `generate`; seeded batch reproducibility; per-row stop handling; log-probs equal a
  full-forward `log_softmax` gather.
- **Docs:** `docs/lm.md` §Generation.

### P-SPEC — draft-model speculative decoding (M); EAGLE-3 (L, blocked on masks)
- **Files:** `src/nnx/generation/speculative.py` (the loop from 16, KV-cached, with rollback); hooks in `generate` and
  `generate_ids` (`draft_model=`, `num_draft_tokens=`).
- **Behaviour:** the lossless min(1, p/q) rule plus residual resampling (core c13); processors (temperature/top-k/top-p)
  are applied identically to p and q; rollback via `KVCache.truncate` (P-KV-QUANT) or tuple slicing in v1; stats in
  `GenerationOutput.stats`.
- **Refusals:** tokenizer digests or vocab sizes differ; either net lacks `forward_with_cache`; batch > 1 in v1;
  `logits_pipeline`/custom chains in v1; `num_draft_tokens < 1`.
- **Tests:** greedy equals `generate(temperature=0)` (16: 3/3); sampled marginals TV within noise (16: N=2000); cache
  lengths after rejection.
- **EAGLE-3 (separate L ticket):** needs `forward_with_cache(..., return_hidden=(i, j, k))` taps, a draft-head trainer
  with "training-time test", and tree attention with a custom attention mask. That last one needs a mask argument in
  `TransformerNN` attention first.

### P-KV-QUANT — cache objects (M dense + protocol; M KIVI)
- **Files:** new `src/nnx/generation/kv_cache.py`; `src/nnx/nn/net/transformer_nn.py:103-199` accepts `KVCache`;
  `src/nnx/nn/net/transformer_layers.py:293-302` calls `cache.update(layer, k, v) -> (k_all, v_all)`;
  `generate(..., kv_cache=…)`.
- **API:** `class KVCache(Protocol)` with `update(layer: int, k, v) -> tuple[Tensor, Tensor]`, `length: int`,
  `truncate(n: int)`, `nbytes: int`; `DenseKVCache` (preallocated; replaces the per-step `torch.cat`); `KIVICache(bits=2,
  group=32, residual=128)` with dequantize-on-read in v1.
- **Behaviour:** the tuple path keeps working unchanged. The dtype check (nn/net/transformer_nn.py:174-175) applies to
  what the cache *returns*, not to its storage.
- **Refusals:** cache built for a different layer count or head geometry; `truncate` beyond length; KIVI `group` not
  dividing `residual`.
- **Tests:** dense cache equals tuples (greedy identical to today); KIVI-4 KL < 1e-4 on a toy LM (18: 5.4e-5); group
  flush counts; truncate.
- **Docs:** `docs/lm.md` §KV cache.

### P-MODEL-COMPARE — model-vs-model LM metrics (S, new)
- **File:** `src/nnx/lm_tasks.py` (beside `CausalLMTask`, 160).
- **API:** `compare_lm(reference, candidate, data, *, metrics=("kl","top1_agreement","ppl")) -> dict[str, float]`, where
  KL is mean per-token KL(ref‖cand) in nats.
- **Why:** every script here re-implements `kl_to` in its header (`# not in NNx yet: no model-vs-model eval`). On
  converged toy models ppl hides 4–9× differences that KL shows (09, 10, 14).
- **Tests:** KL(m, m) = 0; agrees with a hand computation.

---

## Q15. Efficiency, LOC, grades, and what stays raw

### Takeaway
- Wherever NNx can host the method today, its overhead is negligible. NNx-today vs raw at the same shapes: GPTQ
  0.056/0.061 s, AWQ 0.148/0.144 s, Wanda 0.026/0.024 s, `generate` 769 vs a raw cached loop 798 tok/s.
- The cost of NNx today is method glue: 12–49 lines per method, which the proposals reduce to one or two calls, plus
  correctness hazards on persistence.
- The only measured CPU **wins** are inference-side: speculative decoding 1.37×, and batched sampling 6.4× for 8 samples
  and about 17× tokens/s for 32. Quantization formats give memory wins (Q4_0 7.1×, MXFP4 7.5×, ternary 16×, KV 2.3–2.6×)
  and need GPU kernels for speed.

### Cited Findings

| # | Method | CPU NNx-today vs raw | Other measured cost | LOC core / NNx glue | Grade today → proposed |
|---|---|---|---|---|---|
| 9 | GPTQ | 0.056 s vs 0.061 s (10 Linears, 2048 tok) | `quantize_int8` 0.005 s | 42 / 43 | B → A |
| 10 | AWQ | 0.148 s vs 0.144 s | — | 22 / 36 | B− → A− |
| 11 | QuaRot | 0.0045 s vs 0.0029 s (incl. `from_checkpoint`) | — | 22 / 36 | C+ → B+ |
| 12 | BitNet | train step 20.0 vs fp32 13.7 ms; epoch 0.36 vs 0.29 s | — | 25 / ~13 | C → A− |
| 13 | FP8/MX/NVFP4 | fake-quant 3.0/6.4/8.9 ms; forward 10.8 vs fp32 11.4 ms (equal) | torchao NVFP4-WO forward 13.5 vs 9.3 ms | 21 / 12 | B → B+ |
| 14 | Wanda / SparseGPT | 0.026 vs 0.024 s; SparseGPT 0.062 s | NNx magnitude 0.011 s | 26 (+30) / 31 | B → A− |
| 15 | Merging | TA 0.6, TIES 15.8, DARE-TIES 7.6 ms | `NNCheckpoint.load` ×4 3.4 ms | 26 / ~6 | A− → A |
| 16 | Spec. decoding | 1050 tok/s vs NNx `generate` 769 (1.37×, k=2) | verify 5 tok 2.79 ms vs 1 tok 3.08 ms | 22 / 40 | B → A− (EAGLE-3: C) |
| 17 | Test-time scaling | batched 12.7 ms vs `generate`×8 81.3 ms (6.4×) | 32 samples 26.6k tok/s | 23 / 17 | A− → A |
| 18 | KIVI | 1460 vs 1984 tok/s (b=1), 12523 vs 18654 (b=16) | cache bytes 2.33× smaller (2-bit g16) | 24 / 35 | C+ → B+ |

- "LOC core" counts the verbatim research core's code lines inside each script. "NNx glue" counts the method-application
  helpers outside the core and the shared header (function line counts via `ast`). Each script also has a 78–79-line
  shared header and 64–161 lines of evaluation, checks and timing.
- **GPU evidence** (none measured here):
  - torchao refusals on CPU (13): FP8 dynamic needs sm ≥ 8.9/MI300/XPU; NVFP4 dynamic needs sm100; MX needs CUDA
    swizzle.
  - `semi_structured_24` is CUDA-only (14).
  - torchao's GPTQ prototype is CUDA-only (notes §9).
  - Headline gains from notes: AWQ/TinyChat >3× (§10); EAGLE-3 up to 6.5× and frameworks 2–3× (§16); KIVI 2.6× lower
    peak memory (§18); BitNet needs bitnet.cpp kernels (§12).

### Inferences
- **What should stay raw PyTorch even after the proposals:**
  - research variants that are not stable recipes: SpinQuant's Cayley-optimized rotations, stochastic-rounding
    experiments (13), TTS answer extractors and custom verifiers (17);
  - EAGLE-3 draft-head training until attention masks and hidden-state outputs exist;
  - fused dequant-attention kernels (out of scope for a pure-Python library; would come from torchao or another kernel
    library).
- **What must stay raw today**, as marked in the scripts with `# not in NNx yet`:
  - capture hooks (09, 10, 14);
  - int4 PTQ and packing (09);
  - fold maps (10);
  - rotation and online Hadamard, which is lost on reload (11);
  - BitLinear swap and reload workaround (12);
  - format fake-quant (13);
  - Wanda/SparseGPT/mask-kept fine-tune (14);
  - state-dict merge (15);
  - draft-verify loop (16);
  - log-prob scoring and batched sampling (17);
  - the quantized KV store (18);
  - `kl_to` (all scripts).
- **Suggested order of tickets:**
  1. QR-3 (fixes silent failures; no new features);
  2. P-CALIB-CAPTURE;
  3. QR-1 + QR-2;
  4. QR-4 + QR-8;
  5. P-PRUNE-REGISTRY;
  6. P-GEN → P-SPEC;
  7. P-MERGE;
  8. QR-6 / QR-7 / QR-5 / QR-9;
  9. P-KV-QUANT.
  QR-3 first because the silent reload of a different model is the only finding here that can corrupt a user's result
  without any error.

### Gaps
- No GPU was available, so every GPU claim is either a measured CPU refusal or a figure from the research notes.
- The toy models (≤ 0.7M params) have no activation outliers. Method rankings that depend on outliers (AWQ, rotation,
  KIVI key handling) are shown by the reference tests, not by the NNx LMs.
- ONNX export of transformed models was not tested.
