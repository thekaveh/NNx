# 18. Capability reference

This page lists the main capabilities of NNx, grouped by task. Each entry names
its entry points and links to the guide or example that shows it. It describes
the current source; an older PyPI release can lack some entries (see
[Release or source](../README.md#21-release-or-source)). For installation and a
first trained model, see the [README](../README.md#2-install) and the
[Quickstart](quickstart.md). Extras named here are installed as
`pip install "thekaveh-nnx[<extra>]"`.

## 1. Training loop

- **Supervised loop.** `NNModel` builds the network from frozen configuration
  objects and runs `train()`, `evaluate()` and `predict()`. Callbacks, early
  stopping, gradient clipping, gradient accumulation and seeded reproducibility
  are built in. `NNTrainParams(determinism=...)` chooses what a `seed` does to
  cuDNN's flags (`"strict"`, `"seeded"` or `"fast"`), and `verbose=False` stops
  a run printing its details table, progress bar and "Run saved to" line. See
  [Concepts §13](concepts.md#13-reproducibility).
- **Schedulers.** The `Schedulers` enum provides `REDUCE_LR_ON_PLATEAU`,
  `STEP`, `COSINE_ANNEALING`, `ONE_CYCLE` and `LINEAR_WARMUP_DECAY`, `WSD` (warmup-stable-decay with a linear, cosine or 1-sqrt decay) and `CONSTANT`. A
  scheduler steps once per epoch by default, or once per committed optimizer
  update with `NNSchedulerParams(clock="optimizer_update")`.
- **Precision.** `PrecisionPolicy` selects FP32, FP16 or BF16 explicitly.
- **Metrics and monitors.** `NNTrainParams.extra_metrics` maps a name to any
  `callable(y_true, y_pred) -> float`. Declared metrics (`MetricSpec`) and one
  named monitor (`MonitorSpec`) drive BEST selection, plateau scheduling and
  an `EarlyStopping` given the same monitor.
- **Objectives.** `LossTerm`s with explicit denominators run over one shared
  update engine, which gives accumulation, clipping and the precision policy to
  `NNModel` and `Trainer` alike. Built-in objectives: `supervised_objective`,
  `kd_objective`, `diffusion_objective`, `flow_matching_objective`,
  `siglip_objective`, `jepa_objective`, `lejepa_objective`, `dpo_objective`,
  `kto_objective`, `grpo_objective` and `onpolicy_distill_objective`. An
  objective that draws its own random numbers subclasses
  `StochasticObjective`: its generator restarts with each run, and a resume
  restores it. An objective whose loss scores each sample against the rest of
  its batch sets `Objective.batch_coupled`, and gradient accumulation is then
  refused. See
  [Concepts §6.5](concepts.md#65-objectives-and-the-shared-update-engine).
- **Custom steps.** The `train_step_fn` hook replaces the per-batch supervised
  step with your own function. Use it for autoencoders, VAEs, recommendation
  or other methods without changing NNx internals.
- **Multi-optimizer `Trainer`.** `nnx.trainer.Trainer` parallels
  `NNModel.train()` for several optimizers, such as GAN generator and
  discriminator or actor-critic. Each entry of its name-keyed optimizer
  dictionary is scoped by an `NNParamGroupSpec`, and each optimizer owns only
  the parameters its specs match. With two or more optimizers, every one must
  be scoped.

    Objective and FP16 runs refuse optimizers that share a parameter.
  A `trainer_step_fn` owns its updates: scopes may overlap, and every
  optimizer it steps updates a shared parameter. Trainable parameters that no
  optimizer owns draw a `RuntimeWarning`. See
  [Concepts §6.5](concepts.md#65-objectives-and-the-shared-update-engine) and
  [§8.1](concepts.md#81-strict-param-groups-semantics).

- **Optimizers.** `Optims` provides SGD, Nesterov SGD, Adam, AMSGrad and AdamW.
  Any other `torch.optim.Optimizer` is a registered factory
  (`nnx.register_optimizer_factory` with `NNOptimFactoryParams`). `run.yaml`
  stores only the factory's id, version and config, so runs reload offline. See
  [Concepts §3.1](concepts.md#31-optimizers-adamw-registered-factories-and-the-shared-build-hook).
- **Callbacks.** The `Callback` base class has `on_{train,epoch}_{begin,end}`
  hooks, plus `on_batch_end` after every training batch and
  `on_optimizer_update` once per committed optimizer update, on every training
  path. Built in: `EarlyStopping`, `LRMonitor`,
  `ModelCheckpoint` (custom epoch tags), `TensorBoardCallback` (`tensorboard`
  extra) and `WandbCallback` (`wandb` extra), and `EMACallback` (weight averaging, `nnx.ema`, with the shared `EMATeacher`); `TensorBoardCallback` and `WandbCallback` are `Logger`s, the base of NNx's experiment loggers, with `CSVLogger` and `MLflowLogger` (`mlflow` extra). A legacy
  `Callable[[List[IDP]], None]` is still accepted.
- **Data-parallel training.** `model.train(params, distributed=nnx.distributed.DDP())` runs
  one process per device under `torchrun` on one machine. NNx partitions the
  data and keeps every update equal to the union batch's, and one rank writes
  the run. See
  [Quickstart recipes §3.10](quickstart-recipes.md#310-data-parallel-training-on-one-machine).
- **Opt-in compilation.** `model.train(params, compile=CompileSpec())` compiles
  the FP32 or BF16 forward pass of the built-in step or an objective (FP16 is
  refused); checkpoints, export and later inference stay eager. It records requested and effective state and never
  guarantees a speedup. `nnx.benchmarking` separates first-call compile cost
  from warmed latency. It is not available with DDP or quantization. See
  [Concepts §28](concepts.md#28-opt-in-compilation-and-benchmarks-nnxcompilation-nnxbenchmarking).

## 2. Runs, checkpoints and resume

- **Content-addressed runs.** `NNRun` saves `run.yaml`, `idps.csv` and
  `metadata.yaml` under `runs/<id>/`, where `id` is the MD5 of the
  configuration's `state()`.
- **Checkpoints.** `NNCheckpoint` saves the FIRST, Q1, Q2, Q3, LAST and BEST
  tags. LAST is the epoch commit marker: a failed LAST write rolls the history
  back, and `NNRun.load()` drops history newer than LAST after an interrupted
  process.
- **Warm resume.** Each checkpoint names a generation-addressed training-state
  sidecar. A resume restores the optimizer, scheduler, scaler, loader
  generators and every RNG stream; a torn or corrupted resume point is refused
  before anything is restored. See [Concepts §14](concepts.md#14-resuming-training).
- **Bounded history.** `history=nnx.history.HistoryJournal(retention, chunk_size)` keeps a
  bounded window in memory and appends each record once to
  `runs/<id>/history/`, with lazy tail reads and CSV export.
- **Experiment plans.** An immutable `ExperimentPlan` branches a configuration
  (`with_epochs`, `with_seed`, `with_data`, ...). `validate()` reports every
  problem without reading data. `probe(batch)` runs an eval-mode no-grad
  forward pass, plus a train-mode loss pass when the batch has a target. It
  then restores the ambient state. `fit()` trains a distinct attempt. See
  `examples/experiment_plan.py`. The `nnx` command validates, fits and
  resumes a plan read from a YAML file and exports a run's checkpoint
  (Quickstart recipes §2.23).
- **Budgeted search** (`optuna` extra). `nnx.search.search(plan, space, ...)`
  runs a sequential Optuna study over an experiment plan; each trial fits a new
  plan in its own run directory. See
  [Concepts §29](concepts.md#29-budgeted-experiment-search-nnxsearch).
- **Provenance.** `train(..., provenance=ExperimentManifest(...))` records the
  declared task, labels, model, data and split identities with a SHA-256
  fingerprint and one attempt record per fit. `nnx.provenance.compare` diffs
  two plans without loading models.
- **Run bundles and the Hub.** `nnx.bundles` exports a checkpoint as a
  verified, portable bundle. With the `hub` extra, `NNModel` supports
  `save_pretrained`, `push_to_hub` and `from_pretrained`, and checkpoints can
  be saved as safetensors. See [HuggingFace Hub](hub.md).
- **Artifact schemas.** The repository's `schemas/` directory holds a JSON
  Schema (Draft 2020-12) for each JSON file NNx writes for other programs to
  read: the run-bundle manifest and state, the temperature and scaling
  calibrators, conformal sets, an abstention policy and a decision record. See
  [Concepts §31](concepts.md#31-artifact-schemas-and-golden-vectors).

## 3. Tasks

- **Task adapters.** `NNModelParams(task=TaskSpec.regression(n))`,
  `.multilabel(n, threshold=...)`, `.categorical(n, ignore_index=...)` or
  `.quantile(levels)` (pinball loss, `predict_quantiles`)
  validates batches before any update and masks NaN or ignored targets out of
  the loss and metrics. The loss is averaged over valid targets. See
  `examples/regression_task.py`.
- **Ranking.** `nnx.ranking.RankingTask` trains a scorer with a pairwise
  logistic objective within each query. It reports MRR@k, Recall@k and NDCG@k
  per complete query. See `examples/ranking_offline.py`.
- **Graph classification.** `nnx.graph_tasks` classifies whole graphs from a
  `GraphCollection` with stable graph ids and mean or sum pooling. See
  `examples/graph_classification_offline.py` (`graph` extra).
- **Link prediction.** `nnx.link_tasks` splits edges into a replayable
  manifest, passes messages over training edges only and reports exact AUROC
  and AP. A held-out positive edge in a message graph is refused before any
  update. See `examples/link_prediction_offline.py` (`graph` extra).
- **Your own modules.** `NNModel` trains any `torch.nn.Module`. Register a
  factory (`register_model_factory`, `ModelSpec`) for a model that rebuilds
  from checkpoints, safetensors and the Hub, or pass an instance with
  `NNModel(module=m, ...)` for runtime-only use. See `examples/custom_module.py`.

## 4. Training methods

- **Diffusion (DDPM).** `nnx.diffusion` provides LINEAR and COSINE noise
  schedules and a conditional MLP denoiser (`DiffusionMLP`). Train with a step
  factory or `diffusion_objective`, and sample with `sample`.
- **Flow matching.** `flow_matching_objective` trains velocity or
  clean-sample prediction on straight noise-to-data paths, with uniform or
  logit-normal times, an optional minibatch optimal-transport coupling
  (`flow-ot` extra) and label dropout for classifier-free guidance.
  Sample with `ode_sample` (Euler or Heun steps, classifier-free guidance).
- **Distillation.** `kd_train_step_factory` mixes Hinton-style soft and hard
  losses with a frozen teacher. `feature_kd_train_step_factory` adds an MSE
  term between named intermediate activations. `born_again_train` iterates
  self-distillation over generations.
- **Offline teacher distributions.** `nnx.paradigms.offline_distillation`
  distills from stored teacher probabilities, aligned by sample and candidate
  id, without a live teacher.
- **Contrastive and augmentation.** SimCLR (NT-Xent), Mixup and CutMix step
  factories, and SigLIP's sigmoid loss as `sigmoid_contrastive_loss` and a
  batch-coupled `siglip_objective` with a learnable scale and bias.
- **Mixture of Experts.** Sparse top-k routing with a Switch-style
  load-balancing loss, and a drop-in `nnx.MoELinear`.
- **I-JEPA.** Masked-patch latent prediction against an EMA target encoder,
  with `JEPAPredictor`, `build_target_encoder`, `update_ema`,
  `random_block_mask` and a small `ViTNN` encoder. See [I-JEPA](jepa.md).
- **LeJEPA.** Multi-view invariance plus SIGReg, an Epps–Pulley test of
  random projections against an isotropic Gaussian, as
  `lejepa_objective`, with no EMA target or predictor. `SIGReg` is also
  exported on its own.
- **DPO and KTO.** Preference-pair fine-tuning against a frozen reference
  policy. `dpo_objective` takes TRL's loss types (`sigmoid`, `hinge`, `ipo`,
  `robust`, `sigmoid_norm`, `simpo` and `orpo`), and `kto_objective` trains on
  unpaired desirable and undesirable completions. `nnx.freeze_reference`
  freezes the reference model, and `nnx.FrozenModel` checkpoints it once per
  run as component state. `nnx.response_logprobs` returns each response's
  log-probability given its prompt, as the DPO step computes it. See
  [DPO](dpo.md).
- **On-policy RL and distillation.** `grpo_objective` trains a
  `GenerativeNNModel` with GRPO and its DAPO, Dr. GRPO, GSPO and CISPO
  variants from sampled completions and a reward function, and
  `onpolicy_distill_objective` distills a frozen teacher on the student's own
  samples. See
  [Language modeling §8](lm.md#8-on-policy-rl-grpo-and-its-variants).

Paradigm and diffusion step factories share a NaN guard and gradient
clipping.

## 5. Fine-tuning and model transforms

- **Transfer learning.** `nnx.finetune` freezes layers by glob pattern, loads
  external state dicts with optional key remapping and sets per-group learning
  rates through `NNOptimParams.param_groups`.
- **Parameter-efficient fine-tuning.** `nnx.peft` provides LoRA, DoRA, IA3,
  prefix tuning, prompt tuning and adapter layers. Each `save_*_weights`
  function saves only the trainable delta (DoRA's `magnitude` needs the full
  `state_dict()`). LoRA starts from the pretrained
  behavior because its second factor is zero-initialized. `merge_lora` folds
  LoRA layers into their base weights for inference and `unmerge_lora` takes
  them out again; `disable_adapters` turns LoRA and DoRA layers off inside a
  `with` block. `apply_lora_to` also takes rsLoRA scaling (`use_rslora=True`)
  and PiSSA initialization (`init="pissa"`).
- **Model merging.** `nnx.merge.merge(base, finetuned, method=..., weights=...)`
  combines models fine-tuned from one base model into one model. The methods
  are task arithmetic, magnitude trimming, TIES and two DARE variants
  (`nnx.merge.METHODS`). It returns a merged copy of the base and never changes
  its inputs. The copy's `merge_record` (a `MergeRecord`) holds the method,
  its arguments and the weight digests of the base and of each fine-tune.
  `save_pretrained` and `from_pretrained` keep the record. See [API reference §11.2](api.md#112-model-merging-nnxmerge).
- **Quantization** (`quantize` extra). `nnx.quantize.quantize_int8(model)`
  applies torchao INT8 weight-only post-training quantization without
  calibration data and returns the same model class. It leaves the float32
  matmul precision (TF32) and the inductor flags as they were; to opt in to
  torchao's recommended inductor settings, call
  `torchao.quantization.utils.recommended_inductor_config_setter()`
  directly. QAT 8da4w uses
  `qat_train_step_factory` with `QATLifecycleCallback`. Without any extra,
  `nnx.quantize.QuantizedLinear` stores low-bit integer weights that save and
  reload, and `nnx.quantize.quantize(model, targets, data=...)` fills it by
  GPTQ (or `method="rtn"`, round-to-nearest) and returns a quantized copy.
- **Pruning.** `nnx.prune.magnitude_prune` applies unstructured masks,
  baked into checkpoint-safe weights by default; `semi_structured_24` applies 2:4 sparsity through
  torchao. `nnx.prune.prune(model, sparsity, targets, method="wanda", data=...)`
  scores each weight by its magnitude times its input channel's activation
  norm over calibration batches (Wanda), and `n_m=(2, 4)` makes the result 2:4.
  `keep_mask=True` (or `nnx.prune.keep_masks`) keeps the zeros through
  fine-tuning as `MaskedLinear` layers that checkpoints and Hub saves rebuild;
  `bake_masks` folds them back into plain Linears before `quantize_int8`, QAT, or a GGUF or Hugging
  Face Llama export.
- **Calibration statistics.** `nnx.capture.capture(model, data, targets, stats)`
  runs calibration batches through a model and returns, for each `nn.Linear`
  that `targets` matches, its input rows, per-channel sum of squares and
  `2XᵀX/n` Hessian, the inputs of GPTQ, SparseGPT and Wanda. See
  [Concepts §16](concepts.md#16-tier-2-subpackage-deep-dives).
- **Model surgery.** `nnx.surgery` provides `widen` and `deepen`
  (function-preserving Net2Net edits on validated topologies), `drop_layer`,
  `low_rank_factorize` (SVD) and `expand_embedding`. See
  [Model surgery](surgery.md).
- **Recorded recipes.** `nnx.transforms.TransformRecipe` records LoRA, SVD
  low-rank, kept prune-mask (`prune_mask`) and quantized-linear (`quant_linear`) transforms in every checkpoint
  and Hub save, so `from_checkpoint` and `from_pretrained` rebuild the
  transformed topology.

## 6. Networks, language models and export

- **Networks.** `FeedFwdNN`, `FeedFwdMoENN`, `ConvNN`, `GraphConvNN`,
  `GraphSageNN`, `GraphAttNN`, `TransformerNN` and `ViTNN` (`Nets.VIT` with
  `NNViTParams`). The graph networks need the `graph` extra.
- **Causal language-model task.** `nnx.lm_tasks.CausalLMTask` provides the
  next-token objective and evaluation for a `TransformerNN`, reporting token
  NLL, perplexity and accuracy. `CausalLMTask(z_loss=w)` adds PaLM's z-loss
  term, the squared `logsumexp` of the logits, with weight `w`. See
  [Quickstart recipes §3.6](quickstart-recipes.md#36-causal-language-models).
- **Language modeling.** `TransformerNN` is a decoder-only model with
  RMSNorm, RoPE, SwiGLU, tied embeddings and a KV cache. `NNTransformerParams`
  options add grouped-query attention (`n_kv_heads`), QK-norm (`qk_norm`), a
  gated attention output (`attn_gate`), Dynamic Tanh normalization
  (`norm="dyt"`), activation checkpointing (`activation_checkpointing`) and
  bidirectional attention (`causal=False`).
  `GenerativeNNModel.generate()` supports greedy, top-k, top-p and
  repetition-penalty sampling, `generate_ids()` returns token ids, and
  `sample()` returns a batch of completions with their masks and
  log-probabilities. `nnx.sample_next_tokens` draws one token for each row
  of a `(rows, vocab)` batch of logits. A built-in `TransformerNN` without a `PrefixTuner`
  decodes into a preallocated `nnx.StaticKVCache`. The `lm` extra adds the BPE
  tokenizer. See [Language modeling](lm.md).
- **KV-cache scope.** A CPU regression test requires cached decoding to be at
  least 1.2× faster than full recomputation for its fixed 256-token workload.
  Results on other hardware and workloads vary. Past `max_seq_len`, the cache
  rebuilds every step.
- **Decoding order.** `LogitsChain.builder()` sorts logit processors into the
  canonical order. `OrderedLogitsPipeline` runs stages exactly as declared,
  through `generate(logits_pipeline=...)`.
- **ONNX export.** `NNModel.to_onnx(path, example_input)` follows
  `torch.onnx.export`'s default exporter: the `torch.export`-based one on
  torch 2.9 and later (its weights go to `<path>.data` beside the file), the
  legacy TorchScript-based one on earlier torch. `dynamo=True` or
  `dynamo=False` selects one; torch deprecates the TorchScript-based exporter
  from 2.8. The `onnx` extra installs what both need (`onnx` and
  `onnxscript`).
  `nnx.export_conformance` checks numerical parity in ONNX Runtime
  (`onnx-runtime` extra) for a 4-8-2 `FeedFwdNN` and one small `TransformerNN` and `ConvNN`
  configuration under each exporter; other configurations have no
  executed-parity test. See
  [Export conformance](export-conformance.md).
- **`.pt2` export** (torch ≥ 2.6, no extra). `NNModel.to_pt2(path, example_input)`
  captures the network with `torch.export` and compiles it with AOTInductor
  into one `.pt2` package that Python (`torch._inductor.aoti_load_package`)
  and C++ (`torch::inductor::AOTIModelPackageLoader`) load without NNx.
  `NNModel.load_pt2(path)` loads it as a callable that checks every call's
  input dtypes and shapes against those recorded at export, and that the
  inputs of a dynamic-batch package share one batch size; AOTInductor's own
  loaders check them only when the process sets `AOTI_RUNTIME_CHECK_INPUTS=1`
  (torch ≥ 2.7).
  Compiling needs a C++ compiler. `tests/test_to_pt2.py` matches every logit
  of the three models of [Export conformance](export-conformance.md) §1 at
  batches 1, 2, 3 and 7.
- **Experimental GGUF** (`gguf-write` extra). `nnx.interop.write_gguf` writes an NNx-tagged GGUF file by default, which stock llama.cpp, Ollama and LM Studio do not implement, or llama.cpp's stock `llama` architecture with `architecture="llama"`. See [Experimental GGUF export](gguf.md).
- **Hugging Face Llama export** (`hub` extra).
  `nnx.interop.write_hf_llama(net, tokenizer, out_dir)`, or
  `GenerativeNNModel.to_hf_llama(out_dir)`, writes a `TransformerNN` and its
  tokenizer as a `transformers.LlamaForCausalLM` checkpoint directory that
  `transformers` loads with the network's logits (within 1e-4 in the tests).
  See [HuggingFace Hub §5](hub.md#5-export-a-transformernn-as-a-hugging-face-llama-checkpoint).
- **Embeddings** (`embeddings` extra). `nnx.embeddings` trains a text embedder
  from `(anchor, positive)` pairs and exports a FAISS index for downstream
  retrieval. See [Embeddings](embeddings.md).

## 7. Data, evaluation and decisions

- **Datasets.** `NNDataset` (torchvision, `vision` extra), `NNGraphDataset`
  (PyTorch Geometric, `graph` extra), `NNTabularDataset` (pandas),
  `NNPreferenceDataset` (DPO preference triples) and
  `NNUnpairedPreferenceDataset` (KTO's unpaired completions).
- **Hugging Face datasets.** `nnx.interop.from_hf_dataset` builds an
  `NNTabularDataset` from one split of a Hub dataset and records its
  repository, commit, config, split and a content digest for provenance
  (`datasets` extra).
- **Reproducible splits.** `nnx.data_splits.plan_split` plans group,
  chronological and stratified splits into a JSON `SplitManifest`, which
  `NNTabularDataset` replays by sample id. See `examples/split_replay.py`.
- **Train-only preprocessing.** `nnx.preprocessing.Standardizer` fits on the
  training rows only and reloads from JSON. See
  `examples/preprocessing_offline.py`.
- **Probabilities.** `NNModel.predict_proba(X, ProbabilitySpec(...))` returns
  probabilities for an explicitly declared task; `predict()` is unchanged.
- **Streaming prediction and metrics.** `NNModel.iter_predict(loader)` yields
  predictions batch by batch with bounded memory, and `nnx.streaming`
  provides mergeable metrics. See
  [Concepts §21](concepts.md#21-streaming-prediction-and-mergeable-metrics-nnxstreaming).
- **Calibration.** `nnx.calibration.fit_temperature` fits one temperature on a
  named calibration split and reports NLL, Brier and reliability before and
  after. `fit_vector_scaling` and `fit_matrix_scaling` fit a per-class scale and
  bias or a full matrix, and `adaptive_ece` scores equal-mass bins. See
  `examples/calibration_offline.py`.
- **Abstention.** `nnx.abstention` accepts a prediction at or above a
  probability or margin threshold, or when its conformal set holds one to
  `max_set_size` labels (`AbstentionPolicy.from_conformal`). `select_threshold`
  tunes a probability or margin threshold against a risk ceiling, empirically
  or with conformal risk control (`basis="conformal_risk_control"`). See
  `examples/abstention_offline.py`.
- **Conformal prediction sets.** `nnx.conformal.fit_conformal_sets` fits a
  split-conformal threshold (LAC or APS) on a held-out split; its sets hold
  the true label with probability at least `1 - alpha`. See
  [Concepts §30](concepts.md#30-conformal-prediction-sets-nnxconformal).
- **Multi-seed comparisons.** `nnx.comparison` summarizes repeated runs
  without pooling incompatible observations and pairs two configurations by
  replicate key. See `examples/compare_seeds.py`.
- **Typed decisions.** `nnx.decisions` asks `Choice`, `Boolean` or `Score`
  questions and returns validated, labelled probabilities. Providers serve a
  trained classifier, a local NLI model or hosted Jev models (`jev` extra). See
  [Typed decisions](decisions.md).

## 8. Configuration, diagnostics and typing

- **Configuration objects.** `NNParams`, `NNModelParams`, `NNTrainParams`,
  `NNOptimParams`, `NNSchedulerParams` and `NNTrainerParams` are frozen
  dataclasses that round-trip through `state()` and `from_state()`. A field at
  its default is left out of `state()`, so adding a field does not change
  existing run ids.
- **Builders.** `NNOptimParams.builder()`, `NNSchedulerParams.builder()`,
  `NNTransformerParams.builder()` and `NNTrainerParams.builder()` expose one
  method per valid variant, such as `.adam(...)` or `.one_cycle(...)`, so an
  invalid combination cannot be built. `.copy()` branches a Builder and
  `Builder.from_params(params)` rebuilds an existing value. See
  `examples/builder_branching.py`.
- **Enum factories.** `Nets`, `Losses`, `Optims`, `Schedulers`, `Activations`,
  `Devices` and `NoiseSchedulers` construct their objects when called.
  `Checkpoints` names the checkpoint tags.
- **Reproducibility.** `nnx.set_seed(seed)` seeds every RNG and cuDNN;
  `nnx.dataloader_worker_init_fn` seeds loader workers.
- **Learning-rate finder** (`plots` extra). `nnx.lr_finder` runs an
  exponential sweep, suggests a one-cycle `max_lr` and restores the model and
  RNG state afterwards.
- **Run plots** (`plots` extra). `VisUtils` returns Plotly figures (confusion
  matrix, line and scatter plots, t-SNE of checkpoint logits) and a
  classification-report DataFrame.
- **Model internals** (`viz` extra). `nnx.viz` provides `summary`,
  `weight_histogram`, `activation_map`, `attribute` (Captum), `gradient_flow`
  and `netron_export`, which also needs the `onnx` extra.
- **Errors as values.** `nnx.result` provides opt-in `Ok` and `Err` values
  for code that prefers to branch on a value; every NNx API still raises. See
  [Concepts §27](concepts.md#27-errors-as-values-nnxresult).
- **Typing.** NNx ships a PEP 561 `py.typed` marker, so `pyright` and `mypy`
  use its annotations.
