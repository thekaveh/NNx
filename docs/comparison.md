# 16. NNx vs Lightning / HF / fastai

An evidence-oriented, scope-explicit comparison of NNx against nearby PyTorch
training and specialization toolkits. Comparing your own runs (repeated
seeds, paired configurations) is `nnx.comparison`, described in
[`docs/concepts.md` §23](concepts.md#23-multi-seed-summaries-and-paired-comparisons-nnxcomparison). Competitor behavior was last checked
against official documentation and released packages on **2026-12-03**.
Follow the linked sources before making a version-sensitive platform decision.

NNx's own claims about **combinations** of its features live in the
[feature-composition matrix](feature-composition.md). It records which
combinations are verified, refused or unverified on which profile. Examples
are accumulation `TC-01`, DDP parity `TC-04`, compile and resume `CR-02`,
compile with QAT refused `MT-01`, and FP16 AMP on CUDA unverified `TC-06`. The
rows below describe single capabilities.

## 1. Quick decision matrix

| If you need... | Reach for |
|---|---|
| Multi-node, elastic or sharded training (FSDP / DeepSpeed) | **Lightning** or **Accelerate** |
| Single-node data parallelism (DDP under `torchrun`) | NNx `nnx.distributed` (FP32, default steps), or **Lightning** / **Accelerate** for more |
| Production-grade LM fine-tuning + Hub model zoo | **HF Transformers + PEFT + TRL** |
| Production-scale diffusion (SD, SDXL, ControlNet) | **HF diffusers** |
| Opinionated high-level API + tabular / vision / collab stacks | **fastai** |
| GNN training/checkpoint integration | **NNx** when a PyG-backed model should share the same NNx training and checkpoint contracts |
| Single-package breadth (graph + LM + diffusion + PEFT + surgery in one package, each domain an opt-in extra) | **NNx** |
| Content-addressed run reproducibility (`run.id` = md5 of config) | **NNx** |
| Model surgery (Net2Net widen/deepen, low-rank, drop, embedding expansion) | **NNx** when these operations should compose directly with the NNx training loop |
| Tight notebook research loop on a single GPU | **NNx** or **fastai** |

## 2. Landscape map

| Competitor | Overlap axis with NNx | Where they're stronger | Where NNx is stronger |
|---|---|---|---|
| [**PyTorch Lightning + Fabric**](https://lightning.ai/docs/pytorch/stable/) | Generic training-loop toolkit | Distributed strategies, accelerator abstraction, callback integrations, and `LightningCLI` | Functional `train_step_fn` hook, content-addressed runs, and NNx's combined specialization modules |
| [**HF Transformers + Accelerate + PEFT + TRL**](https://huggingface.co/docs) | LM / PEFT / preference fine-tuning | Model and dataset ecosystem, distributed integrations, broad PEFT coverage, generation strategies, and production-oriented preference tooling | One NNx package combines its smaller LM surface with graph, diffusion, surgery, and experiment persistence |
| [**fastai**](https://docs.fast.ai/) | High-level opinionated training and notebook UX | Built-in application stacks, learning-rate finder, data blocks, and teaching ecosystem | Direct NNx/PyTorch configuration, graph/LM/diffusion/PEFT modules, and content-addressed runs |

MosaicML Composer and LLM Foundry were archived on 2026-10-23 and are
read-only on GitHub ([composer](https://github.com/mosaicml/composer),
[llm-foundry](https://github.com/mosaicml/llm-foundry)). Their last PyPI
releases are `composer` 0.32.1 and `llm-foundry` 0.22.0 (July 2025), so this
page no longer compares NNx with them.

## 3. Capability-axis comparison

Each row: what NNx ships today, the credible competitor on that axis, and the scope difference. **No "NNx is better" claims — just what each tool covers.**

### 3.1. Training loop core

| Aspect | NNx | Lightning |
|---|---|---|
| Loop abstraction | `NNModel.train(params, train_step_fn=...)` — functional injection hook | `LightningModule.training_step(self, batch, batch_idx)` — class method override |
| Callback bus | `Callback.on_{train,epoch}_{begin,end}`, `on_batch_end` and `on_optimizer_update` — 6 hooks | `Callback.on_*` — 35 hooks in Lightning 2.6.6 |
| Auto-resume | Content-addressed: `resume_from_run_id=run.id` + `resume_from_checkpoint="last"` | `Trainer.fit(..., ckpt_path=path_or_last)` restores full training state |
| Custom step | `train_step_fn=...` kwarg | Subclass override |

### 3.2. Distributed / scale

| Aspect | NNx | Lightning + Accelerate |
|---|---|---|
| DDP | Opt-in, single node: `train(distributed=DDP())` under `torchrun`; FP32, default steps, one optimizer | Built-in |
| FSDP | Not shipped | Built-in |
| DeepSpeed | Not shipped | Integrated |
| `torch.compile` | Opt-in, scoped: `train(compile=CompileSpec())` for the built-in step's or an objective's FP32 or BF16 forward on built-in non-graph nets; not with DDP or quantization; no speedup guaranteed | Per-strategy opt-in |

If you need multi-node, elastic or sharded training, NNx is the wrong tool today.

### 3.3. PEFT methods

| Method | NNx | HF PEFT |
|---|---|---|
| LoRA | Yes | Yes |
| DoRA | Yes | Yes |
| IA3 | Yes | Yes |
| Prefix-Tuning | Yes | Yes |
| Prompt-Tuning | Yes | Yes |
| Bottleneck adapters (Houlsby / Pfeiffer) | Yes | No (PEFT's `adaption_prompt` is LLaMA-Adapter, a prompt method) |
| QLoRA (4-bit base) | Not shipped | Yes |
| AdaLoRA | Not shipped | Yes |
| LoHA / LoKr / OFT / BOFT / VeRA | Not shipped | Yes |
| `merge_lora` (bake adapter into base) | Yes (`nnx.peft.merge_lora`, undone by `unmerge_lora`; LoRA layers, not DoRA) | Yes |

HF PEFT 0.22 defines 46 method types (its `PeftType` enum), including X-LoRA,
FourierFT, VB-LoRA and HRA. The rows above compare NNx's methods with a
sample of PEFT's, not its full list.

### 3.4. LM / generation

| Aspect | NNx | HF `generate` |
|---|---|---|
| Greedy / top-k / top-p / temperature / repetition penalty | Yes | Yes |
| KV cache | Yes (default-on; regression-tested at ≥1.2× CPU for the fixed 256-token workload) | Yes |
| Beam search | Not shipped | Yes |
| Contrastive search | Not shipped | Outside the core library: the Hub repo `transformers-community/contrastive-search`, loaded with `trust_remote_code=True` |
| Constrained generation (vocab / regex / grammar) | Not shipped | Token-level constraints in core (`bad_words_ids`, `prefix_allowed_tokens_fn`); constrained beam search from the Hub repo `transformers-community/constrained-beam-search`; no regex or grammar constraints in core |
| Streaming | Token-ID callback via `generate(on_token=...)` | Text-oriented streamer objects such as `TextStreamer` |

### 3.5. Diffusion

| Aspect | NNx | HF diffusers |
|---|---|---|
| DDPM training step + reverse sampler | Yes (toy) | Yes |
| Noise schedules | Linear / cosine | Many |
| Denoiser | `DiffusionMLP` only | UNet / DiT / etc. |
| Stable Diffusion / SDXL / ControlNet | Not shipped | Yes |

NNx's `nnx.diffusion` is teaching/research-scoped. For production, use HF diffusers.

### 3.6. GNN

| Aspect | NNx | PyG (raw) |
|---|---|---|
| GCN / GraphSAGE / GAT | Yes | Yes |
| HGT / GraphTransformer / RGCN | Not shipped | Yes |
| Training-loop integration | Yes (via `NNModel`) | User-owned loop around PyG modules/loaders |
| `NeighborLoader` batching | Yes (via `NNGraphDataset`) | Yes |
| Node classification (one graph) | Yes (`NNGraphDataset` + built-in nets) | Yes (user-owned loop) |
| Graph classification (whole graphs) | Yes (`nnx.graph_tasks`: mean / sum pooling, per-labeled-graph loss and metrics, graph ids through prediction and reload) | Yes (global pooling ops; user-owned loop and bookkeeping) |
| Edge / link prediction | Yes (`nnx.link_tasks`: homogeneous static graphs; replayable edge-split manifest, training-only message topology, complement negatives, exact AUROC / AP, leakage checks before any update) | Yes (`RandomLinkSplit`; user-owned loop and leakage checks) |

NNx's GNN value is the training-loop + checkpoint integration on top of PyG's primitives.

### 3.7. Model surgery

| Aspect | NNx | Broader ecosystem |
|---|---|---|
| Net2Net widen / deepen | Yes | Available in research implementations and focused libraries; APIs vary |
| `drop_layer` | Yes | Can be implemented directly against PyTorch modules; no single comparison target |
| `low_rank_factorize` (SVD truncation) | Yes | Available through PyTorch linear algebra and compression libraries |
| `expand_embedding` | Yes | Can be implemented directly or through model-specific ecosystem helpers |

NNx keeps these surgery operations in one namespace and makes their results immediately composable with `NNModel.train()`.

### 3.8. Observability

| Aspect | NNx | Lightning loggers |
|---|---|---|
| TensorBoard | Yes (basic) | Yes (rich) |
| Weights & Biases | Yes (basic) | Yes (rich) |
| CSV | Yes (`CSVLogger`) | Yes |
| MLflow | Yes (`MLflowLogger`, `mlflow` extra) | Yes |
| Comet | Not shipped | Yes |
| Neptune / Aim | Not shipped | No: Lightning 2.6.6's `NeptuneLogger` always raises `RuntimeError` (Neptune was sunset), and core Lightning has no Aim logger |
| Custom Logger API | Yes (`Logger`: `log_hparams`, `log_metrics`, `finalize`) | Yes (Logger protocol) |

### 3.9. Hub / model sharing

| Aspect | NNx | HF Hub ecosystem |
|---|---|---|
| Publish to HF Hub | Yes (via `PyTorchModelHubMixin`) | Yes |
| Load from HF Hub | Yes | Yes |
| Discoverable NNx-tagged model zoo | Not shipped | Yes |

NNx publishes to the same Hub HF uses; there's no separate NNx model zoo.

### 3.10. Training-loop diagnostics

| Aspect | NNx | fastai | Lightning |
|---|---|---|---|
| LR finder | Yes (`nnx.lr_finder`, Smith 2017) | Yes (`Learner.lr_find`) | Yes (`Tuner.lr_find`) |
| Per-parameter gradient norms | Yes (`nnx.viz.gradient_flow`, Plotly bar chart, one bar per parameter tensor) | Hook-based recipes | `grad_norm` utility from `on_before_optimizer_step` |
| `_repr_html_` for runs in Jupyter | Yes (`NNRun._repr_html_`) | Notebook-native displays | Rich notebook/logging integrations; no `NNRun` equivalent |
| PEP 561 `py.typed` marker | Yes | Check the installed fastai distribution/version | Yes |


### 3.11. Label-conditioned (zero-shot) decisions

| Aspect | NNx | HF Transformers | GLiClass |
|---|---|---|---|
| Labels supplied at inference | `nnx.decisions.NLIProvider` over a caller-supplied NLI cross-encoder; typed `Choice` / `Boolean` results keyed by bookkeeping ids | [`zero-shot-classification` pipeline](https://huggingface.co/docs/transformers/main_classes/pipelines#transformers.ZeroShotClassificationPipeline) over an NLI model | [GLiClass](https://github.com/Knowledgator/GLiClass) — a dedicated label-conditioned encoder ([paper](https://arxiv.org/abs/2508.07662)) |
| Model loading | Never: the caller passes a loaded model and tokenizer (and records the revision) | A Hub name (downloaded) or an already-loaded model and tokenizer passed to the pipeline | The caller loads a checkpoint (`GLiClassModel.from_pretrained`, a Hub name or a local path) and passes the model and tokenizer to its pipeline |
| Scoring recorded with each result | Templates, label ids, scoring method, truncation, revision; `calibrated: False` | Scores only | Scores only |

Among label-conditioned providers, NNx ships only the NLI baseline (`NLIProvider`); GLiClass is a follow-on comparison under the same provider contract, not a shipped adapter. Transfer to a decision task is
measured on labelled records, never assumed. GLiClass is a follow-on
comparison under the same provider contract rather than a shipped adapter.

A local label-conditioned scorer is a research pilot, **experimental
and no-go**. Its mechanics are verified offline. Its empirical comparison
against these baselines is blocked: resources were not supplied, and the
empirical runs are outside this repository
([Decision-model pilot](decision-model-pilot.md)).

### 3.12. Decision-provider benchmarking

*Methodology dated 2026-10-01 (NNx's own `nnx.decisions.benchmark`; no competitor claim).*

| Aspect | NNx |
|---|---|
| Replay format | JSONL records (`nnx.decision-record/1`): sample id, question digest, provider, status, answer or reason, model revision, prompt identity, execution metadata; replay needs no provider, credentials or network |
| Coverage statuses | Per sample: `eligible`, `missing`, `duplicate`, `mismatched` (question digest), `invalid` (an answer that does not fit its question), `unsupported`, `failed` (with reasons). `extra` records. Records are joined by sample id and digest, never row position. |
| Capabilities | A provider's declared limits give `unsupported` rows with its own reason and denominator (a fixed head outside its label space), never scored as wrong |
| Budgets | A live collection needs an explicit provider and `Budget(max_calls, max_samples)`; one attempt per batch; a cut-short batch is marked `partial_batch` |
| Metrics | Accuracy, macro-F1, exact NLL, Brier, ECE and reliability bins, optional selective coverage / risk; unavailable values carry a reason and denominator |

It compares providers on identical samples; it is not a leaderboard and makes
no superiority claim.

## 4. When to use what

**Use NNx when** any combination of these matters:

- You need graph neural networks alongside LM / diffusion / PEFT in the same project.
- Reproducibility via `run.id` content-addressing has organizational value.
- You want model-surgery primitives (Net2Net, low-rank).
- You're on one machine — one GPU, or several through `torchrun` and `nnx.distributed`.
- You prefer a tight, hold-in-your-head core over a deep ecosystem.

**Use Lightning when** you need distributed training, accelerator strategy abstraction, or the deep callback-integrations ecosystem.

**Use HF Transformers + PEFT + TRL when** you're doing production-scale LM work. They also fit when you want the Hub model zoo, or need QLoRA / RLHF / DeepSpeed integration.

**Use fastai when** you want strongly-opinionated defaults and built-in tabular / vision / collab-filtering stacks.

## 5. Scope explicit

This page documents NNx's current coverage as of `main`. Multi-node, elastic
and sharded (FSDP / DeepSpeed) training and Lightning-style strategy
abstraction are not shipped. The `nnx` command runs one plan with a built-in
network from a YAML file; unlike `LightningCLI`, it does not configure
arbitrary classes. If you need the missing capabilities,
NNx today is the wrong tool.

Data parallelism is opt-in and single-node (`nnx.distributed`). `torchrun`
launches the processes, and PyTorch's `DistributedDataParallel` averages
gradients. NNx makes every update equal the union batch's and keeps one
writer rank for artifacts. On every rank together, it refuses what it does
not cover:

- custom steps or objectives, mixed precision and `compile=`;
- a history journal, graph nets and batch normalization;
- topology-changing callbacks (QAT) and loaders not built by `nnx.distributed`;
- an undeclared callback.

`torch.compile` is opt-in and deliberately narrow (`nnx.compilation`). It
covers the built-in train step's and objectives' FP32 or BF16 forward on built-in
non-graph nets. It is refused with custom steps, reduced precision or
topology-changing callbacks (QAT), and is not combined with DDP or
quantization. It guarantees no speedup; `nnx.benchmarking` measures compile
cost and warmed latency on your hardware.

This page does not promise untracked roadmap work. Future capabilities should
appear here only after they ship or when they have a linked, approved public
issue.

## 6. What NNx does not do, and when that may change

The rows below record deliberate non-goals and deferred work. A non-goal is
not planned; a deferred item is reconsidered only when its condition is met.
None of them is scheduled.

| Area | Decision | What would change it |
|---|---|---|
| Full ports of NNx to other languages | Not planned. Programs in other languages read NNx's saved artifacts (safetensors files, run bundles, ONNX exports) instead | Not foreseen: NNx is too small to maintain a second implementation, and no demand for one has been seen |
| Tensor, context, pipeline or expert parallelism; multi-node or sharded (FSDP / DeepSpeed) training | Not planned. Use Accelerate, Lightning Fabric or torchtitan; NNx keeps single-node data parallelism (`nnx.distributed`) | Not foreseen: these strategies are built together with compilation and low-precision training, and rebuilding them would reach into NNx's checkpoint and resume guarantees |
| NNx-owned CUDA kernels, including fused dequantize-attention | Not planned. Use torchao and dedicated kernel libraries | Not foreseen: kernel libraries maintain them for each GPU generation |
| Production RLHF with asynchronous remote rollouts | Not planned. Use TRL with a vLLM rollout server | Not foreseen |
| Diffusion pipelines at the scale of HF diffusers (Stable Diffusion, SDXL, ControlNet) | Not planned. `nnx.diffusion` stays teaching-scale; use HF diffusers | Not foreseen |
| Direct TensorRT, OpenVINO and Core ML adapters | Not planned. TensorRT and OpenVINO load the file `NNModel.to_onnx` writes; coremltools converts the PyTorch module `model.net` directly | Not foreseen |
| Mojo | Not now | Mojo's Python interoperability matures |
| An optional Rust (PyO3) accelerator for NNx's Python code | Deferred | A profiled real workload shows one Python-bound NNx path above about 20% of wall time, measured after the per-step overhead work on the roadmap (metric recording, attention masks, fused optimizers, gradient rescaling, data loading) has shipped |
| TypeScript, then Rust, readers for NNx artifacts (run bundles, calibrators, abstention policies) | Deferred | Users ask to consume NNx artifacts outside Python |
| FP8 / MXFP8 training | Deferred | A GPU benchmark shows a gain at the model sizes NNx targets (`compile=` already covers bf16 training) |

## 7. Primary comparison sources

- [Lightning checkpoint resume](https://lightning.ai/docs/pytorch/stable/common/checkpointing_basic.html),
  [Lightning `Tuner.lr_find`](https://lightning.ai/docs/pytorch/stable/api/pytorch_lightning.tuner.tuning.Tuner.html),
  and [Lightning gradient inspection](https://lightning.ai/docs/pytorch/stable/debug/debugging_intermediate.html)
- [Hugging Face generation](https://huggingface.co/docs/transformers/main_classes/text_generation),
  [streamers](https://huggingface.co/docs/transformers/internal/generation_utils),
  [PEFT](https://huggingface.co/docs/peft), and [TRL](https://huggingface.co/docs/trl)
- [PyTorch Geometric documentation](https://pytorch-geometric.readthedocs.io/en/latest/)
- [fastai documentation](https://docs.fast.ai/)
