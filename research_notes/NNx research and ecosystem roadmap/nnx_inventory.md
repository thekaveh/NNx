# NNx capability inventory (develop @ 5235014f, version 0.5.0)

Scope: code-verified inventory of `thekaveh/NNx` (PyPI `thekaveh-nnx`) from the read-only worktree at commit `5235014f` ("refactor: share the JSONL record reader, writer and key checks (#1150)"). Citations are `path:line` inside that worktree. Every idiom below was run on CPU (Python 3.13.18, torch 2.15.0+cu132 build on a CPU-only host, torchao 0.18.0, onnx 1.23.2, onnxruntime 1.32.0, optuna 5.1.0, torch_geometric 2.8.1, tokenizers 0.23.3, gguf 0.19.0) with `cd work && NNX_TQDM_DISABLE=1 PYTHONPATH=<worktree>/src python <script>`; scripts and raw logs are in `/tmp/claude-0/-home-user-NNx/11f05a29-8365-5138-9342-787fd28b7c18/scratchpad/research/inventory/` (`iNN_*.py`, `iNN_*.raw`). Printed outputs below drop only NNx's config table, the "Run saved to" line and third-party deprecation warnings.

## Q1. What are NNx's public modules and what does each provide?

### Takeaway
NNx is a pure-Python, single-package PyTorch toolkit (175 `.py` files, ~68k lines under `src/nnx`) with two orchestrators (`NNModel.train` and the multi-optimizer `Trainer`). Around them sit about 50 public modules: paradigms, diffusion, PEFT, quantize/prune/surgery, LM generation, interop (ONNX, GGUF, Ollama, Hub), and a large "evidence" layer (calibration, abstention, decisions, provenance, bundles, history, plans, search, comparison). `import nnx` loads the core eagerly. Domain extras (vision, graph) and `decisions` / `export_conformance` load lazily.

### Cited Findings
- Package facts: `src/nnx` holds 175 `.py` files and 67,966 lines (counted with `find | wc`). `src/nnx/nn/nn_model.py` alone is 6,937 lines. The package docstring is "lightweight PyTorch training / eval / visualization toolkit" — `src/nnx/__init__.py:1`.
- `import nnx` eagerly imports 32 submodules (abstention … viz) — `src/nnx/__init__.py:31-64`. The graph nets, `NNDataset` and `NNGraphDataset` resolve lazily and raise an ImportError naming their extra — `src/nnx/__init__.py:267-298`. `decisions` and `export_conformance` are lazy submodules — `src/nnx/__init__.py:277`. `__all__` drops the graph and vision names when their extras are absent — `src/nnx/__init__.py:607-613`.
- Top-level flat surface (`nnx.__all__`, `src/nnx/__init__.py:308-604`), grouped:

| Group | Exported names (top level) | Purpose |
|---|---|---|
| Orchestration | `NNModel`, `PredictResult`, `TrainStepContext`, `TrainStepFn`, `EvalStepContext`, `EvalStepFn`, `default_train_step` | build net from params; `train/evaluate/predict/predict_proba/iter_predict/to_onnx/from_checkpoint/save_pretrained` (`src/nnx/nn/nn_model.py:3988-6870`) |
| Multi-optim | `Trainer`, `TrainerStepContext`, `TrainerStepFn`, `NNTrainerParams`, `NNTrainerParamsBuilder` | GAN / actor-critic loops with name-keyed optimizers (`src/nnx/trainer/trainer.py:1-30`) |
| Params (frozen dataclasses) | `NNParams`, `NNModelParams`, `NNTrainParams`, `NNOptimParams`(+`Builder`), `NNSchedulerParams`(+`Builder`), `NNOptimFactoryParams`, `NNConvParams`, `NNMoEParams`, `NNTransformerParams`(+`Builder`), `NNViTParams`, `NNTokenizerParams`, `NNRun`, `NNCheckpoint`, `NNCheckpointTransform`, `ResumePointError`, `NNIterationDataPoint`, `NNEvaluationDataPoint` | configuration-as-data; `state()`/`from_state()` round-trip; run id = MD5 of state (`docs/capabilities.md:70-72, 245-249`) |
| Enums-as-factories | `Nets`, `Losses`, `Optims`, `Schedulers`, `Activations`, `Devices`, `Checkpoints` | `Nets.FEED_FWD(params=...)` builds the module, etc. (`docs/capabilities.md:256-258`) |
| Networks | `FeedFwdNN`, `FeedFwdMoENN`, `ConvNN`, `GraphNNBase`, `GraphConvNN`, `GraphSageNN`, `GraphAttNN`, `TransformerNN`, `ViTNN`, `ViTBlock`, `MoELinear` | built-in model zoo (see Q4) |
| LM / generation | `GenerativeNNModel`, `train_bpe`, `LogitsChain`, `LogitsChainBuilder`, `LogitsProcessor`, `TemperatureScaling`, `TopKFilter`, `TopPFilter`, `RepetitionPenalty`, `apply_chain`, `sample_next_token`, `OrderedLogitsPipeline`, `LogitsStage`, `CustomStage`, `LogitsStageCodec`, `(un)register_logits_stage_codec(s)` | decoding with KV cache; logits processors |
| Objectives | `Objective`, `ObjectiveContext`, `ObjectiveResult`, `LossTerm`, `UpdateEvent`, `SupervisedObjective`, `KDObjective`, `supervised_objective`, `kd_objective` | describe a loss as terms; a shared update engine owns backward, accumulation, precision, clipping and the step (`src/nnx/objectives.py:1-45`) |
| Monitors / metrics | `MetricSpec`, `MonitorSpec`, `MonitorRecord`, `MonitorUnavailableError`, `register_metric`, `unregister_metric`, `registered_metrics` | registered epoch metrics; BEST / plateau / early-stop driven by one monitor |
| Components | `ComponentSpec`, `ComponentRegistry`, `ComponentRestoreError`, `StatefulComponent`, `ResumeStatus` | extra state saved with checkpoints and restored on resume |
| Callbacks | `Callback`, `EarlyStopping`, `LRMonitor`, `ModelCheckpoint`, `TensorBoardCallback`, `WandbCallback` | 5 hooks: `on_train_begin/end`, `on_epoch_begin/end`, `on_optimizer_update` (`src/nnx/nn/callbacks.py:48-66`) |
| Datasets | `NNDataset` (vision), `NNGraphDataset` (graph), `NNTabularDataset`, `NNDatasetBase`, `NNPreferenceDataset` | loaders plus metadata; any iterable of batches also works (`src/nnx/nn/params/nn_train_params.py:261`) |
| Paradigms | `kd_train_step_factory`, `feature_kd_train_step_factory`, `born_again_train`, `simclr_train_step_factory`, `nt_xent_loss`, `mixup_train_step_factory`, `cutmix_train_step_factory`, `moe_train_step_factory`, `jepa_train_step_factory`, `jepa_objective`, `JEPAObjective`, `JEPATrainStep`, `JEPAPredictor`, `build_target_encoder`, `update_ema`, `random_block_mask`, `dpo_train_step_factory` | step factories for `train_step_fn=` or objectives for `objective=` (`src/nnx/paradigms/__init__.py`) |
| Diffusion | `DiffusionMLP`, `NoiseSchedule`, `NoiseSchedulers`, `diffusion_train_step_factory`, `diffusion_objective`, `DiffusionObjective`, `sample` | DDPM ε-prediction, LINEAR/COSINE schedules |
| PEFT | `LoRALinear`, `apply_lora_to`, `save/load_lora_weights`, `DoRALinear`, `apply_dora_to`, `IA3Linear`, `apply_ia3_to`, `save/load_ia3_weights`, `PrefixTuner`, `save/load_prefix_weights`, `PromptTuner`, `save/load_prompt_weights`, `AdapterLayer` | `nn.Linear`-targeted adapters |
| Quantize / prune / surgery | `quantize_int8`, `qat_train_step_factory`, `QATLifecycleCallback`; `nnx.prune.{magnitude_prune, semi_structured_24}`; `widen`, `deepen`, `drop_layer`, `low_rank_factorize`, `expand_embedding` | torchao PTQ/QAT, pruning, Net2Net-style surgery |
| Fine-tuning | `freeze`, `unfreeze`, `frozen`, `load_pretrained`, `LoadPretrainedResult`, `NNParamGroupSpec` | glob freezing, key remapping, per-group LR |
| Models registry | `ModelSpec`, `RuntimeModule`, `MissingModelFactoryError`, `PositionalInputs`, `KeywordInputs`, `register/unregister_model_factory`, `registered_model_factories` | wrap or register any `nn.Module` (`src/nnx/models.py:1-35`) |
| Optimizers registry | `OptimizerFactorySpec`, `NNOptimFactoryParams`, `build_optimizer`, `register/unregister_optimizer_factory`, `registered_optimizer_factories` | any `torch.optim.Optimizer` by (id, version, config) (`src/nnx/optimizers.py:1-50`) |
| Precision / compile | `PrecisionPolicy`, `ResolvedPrecision`, `PrecisionUnsupportedError`, `precision_support`; `CompileSpec`, `CompileRecord`, `CompileFailed` | FP32/FP16/BF16 autocast; opt-in `torch.compile` |
| Prediction / tasks / streaming | `ProbabilitySpec`, `PredictionResult`, `PredictionValidationError`, `prediction_from_logits`; `TaskSpec`, `TaskAdapter`, `TaskMetricAccumulator`, `TaskValidationError`, `task_adapter`; `PredictionStream`, `PredictionBatch`, `StreamingMetrics`, `MetricSnapshot`, `streaming_eval_step` | declared task semantics (categorical, multilabel, regression), masked targets, bounded-memory prediction |
| Plans | `ExperimentPlan`, `FitResult` | immutable fluent experiment config |
| Reproducibility / diagnostics | `set_seed`, `dataloader_worker_init_fn`, `env_snapshot`, `lr_finder`, `LRFinderResult`, `Utils`, `VisUtils` | seeding, LR range test, plots |

- Per-module `__all__` (dumped with `importlib` from the worktree, `research/inventory/all_exports.txt`):

| Module | Purpose (module docstring) | Key public names |
|---|---|---|
| `nnx.nn` | core layer: model, params, datasets, enums, nets, callbacks | (no `__all__`; re-exported at top level) |
| `nnx.trainer` | multi-optimizer `Trainer` parallel to `NNModel.train` | `Trainer`, `NNTrainerParams`, `TrainerStepContext` |
| `nnx.paradigms` | alternative training paradigms | top-level names above + `OfflineDistillationObjective`, `TeacherRecord`, `TeacherDataset`, `evaluate_offline`, `read/write_teacher_records` |
| `nnx.diffusion` | DDPM training and sampling | above + `sinusoidal_time_embed` |
| `nnx.embeddings` | text embedder training + FAISS export | `ContrastiveTextDataset`, `pair_collate`, `train_contrastive`, `text_contrastive_train_step_factory`, `embed_texts`, `export_to_faiss`, `export_to_safetensors` |
| `nnx.generation` | autoregressive generation utilities | logits processors, `LogitsChain`, `OrderedLogitsPipeline`, codecs, `PIPELINE_VERSION` |
| `nnx.peft` | PEFT | LoRA, DoRA, IA3, Prefix, Prompt, `AdapterLayer` |
| `nnx.prune` | magnitude unstructured + 2:4 | `magnitude_prune`, `semi_structured_24` |
| `nnx.quantize` | PTQ and QAT | `quantize_int8`, `qat_train_step_factory`, `QATLifecycleCallback` |
| `nnx.interop` / `nnx.interop.gguf` | exporters to external stacks | `write_gguf`, `export_ollama_modelfile`, `SUPPORTED_QUANTIZATIONS` |
| `nnx.decisions` | provider-neutral typed decisions | `Choice`, `Boolean`, `Score`, `Option`, `*Result`, `DecisionProvider`, `Capabilities`, `FixedHeadProvider`, `NLIProvider`, `JevProvider`, `DecisionJob`, `Limits`, `validate_response`, Jev error types |
| `nnx.calibration` | fitted classifier calibration | `fit_temperature`, `TemperatureCalibrator`, `CalibrationReport`, `reliability_bins`, `expected_calibration_error`, `brier_score`, `negative_log_likelihood` |
| `nnx.abstention` | abstention policies, risk-coverage | `select_threshold`, `AbstentionPolicy`, `AbstentionResult`, `risk_coverage_curve`, `CoverageAccumulator`, `decide` |
| `nnx.compilation` | opt-in `torch.compile` of the built-in FP32 forward | `CompileSpec`, `CompileRecord`, `CompileFailed`, `COMPILE_MODES` |
| `nnx.precision` | FP32 / FP16 / BF16 policy | `PrecisionPolicy`, `resolve_precision`, `precision_support`, `full_precision_only`, `REFERENCE_TOLERANCES` |
| `nnx.distributed` | single-node DDP under torchrun | `init_process_group`, `train_loader`, `validation_loader`, `DDP`, `writer_only`, `shutdown`, `RankPartition`, `ShardedLoader`, `DistributedFailure` (`src/nnx/distributed.py:141-489`) |
| `nnx.search` | budgeted Optuna search | `search`, `SearchSpace`, `FloatParam`, `IntParam`, `CategoricalParam`, `SearchBudget`, `TrialOutcome`, `SearchResult` (`src/nnx/search.py:127-546`) |
| `nnx.viz` | model-internals visualization | `summary`, `weight_histogram`, `activation_map`, `attribute` (Captum), `gradient_flow`, `netron_export` |
| `nnx.vis_utils` | run-output plots (Plotly) | `VisUtils`, `confusion_matrix`, `classification_report`, `two_dim_tsne_checkpoint_logits`, … |
| `nnx.surgery` | function-preserving edits | `widen`, `deepen`, `drop_layer`, `low_rank_factorize`, `expand_embedding` |
| `nnx.finetune` | fine-tuning infrastructure | `freeze`, `unfreeze`, `frozen`, `load_pretrained`, `NNParamGroupSpec`, `build_param_groups` |
| `nnx.models` | arbitrary modules and registered factories | `ModelSpec`, `RuntimeModule`, `BatchAdapter`, `PositionalInputs`, `KeywordInputs`, `build_module`, `module_topology`, registry functions |
| `nnx.objectives` | objectives over one update engine | see top level |
| `nnx.optimizers` | optimizer build hook + registered factories | see top level |
| `nnx.streaming` | streaming prediction + mergeable metrics | `PredictionStream`, `StreamingMetrics`, `streaming_eval_step`, `concatenate_predictions` |
| `nnx.provenance` | versioned provenance manifests | `ExperimentManifest`, `Attempt`, `ProvenanceRecord`, `compare`, `hash_file` |
| `nnx.history` | bounded history + append journal | `HistoryJournal`, `iter_history`, `export_history_csv`, `migrate_history` |
| `nnx.bundles` | portable data-only run bundles | `export_bundle`, `inspect_bundle`, `validate_bundle`, `reconstruct_bundle` |
| `nnx.export_conformance` | executable ONNX conformance profiles | `run_profile(s)`, `Profile`, `execute`, `verify_artifacts`, `EXIT_CODES` |
| `nnx.graph_tasks` | graph-level classification | `GraphCollection`, `graph_classifier_spec`, `GraphClassifier`, `GraphPool`, `IGNORE`, `POOLS` |
| `nnx.link_tasks` | leakage-aware link prediction | `split_links`, `LinkSplit`, `LinkTask`, `LinkObjective`, `LinkEval`, `link_predictor_spec`, `link_metrics` |
| `nnx.lm_tasks` | causal-LM task | `CausalLMTask`, `CausalLMObjective`, `CausalLMEval`, `perplexity`, `ALIGNMENTS` |
| `nnx.ranking` | query-grouped ranking | `RankingTask`, `RankingObjective`, `RankingEval`, `pairwise_logistic_loss`, `ndcg_at_k`, `mrr_at_k`, `recall_at_k` |
| `nnx.benchmarking` | bounded forward benchmarks / profiling | `benchmark_forward`, `compare_compile`, `profile_forward`, `BenchmarkReport` |
| `nnx.lr_finder` | fastai-style LR finder | `lr_finder(model, train_loader, *, loss_fn, optimizer_cls, …)` (`src/nnx/lr_finder.py:61-73`) |
| `nnx.monitors` | named metric/monitor contracts | `MetricSpec`, `MonitorSpec`, `register_metric`; built-in metrics accuracy, f1, mae, mse, … (`src/nnx/monitors.py:475-482`) |
| `nnx.plans` | immutable fluent plans | `ExperimentPlan` (`with_net/with_model/with_train/with_epochs/with_optim/with_scheduler/with_metrics/with_data/with_seed/with_callbacks/with_step_fns/with_objective/with_components/with_batch_adapter/with_provenance/resuming/validate/probe/fit`), `FitResult`, `PlanError` |
| `nnx.transforms` | replayable LoRA / low-rank recipes | `TransformRecipe`, `TransformOp`, `lora`, `low_rank`, `check_optimizer` (`src/nnx/transforms.py:1-40`) |
| `nnx.tasks` | task adapters | `TaskSpec.{categorical, multilabel, regression}`, `TaskAdapter` |
| `nnx.prediction` | probability-aware prediction | `ProbabilitySpec`, `PredictionResult`, `prediction_from_logits` |
| `nnx.preprocessing` / `nnx.data_splits` | train-fitted transforms; reproducible splits | `Standardizer`, `SplitView`; `plan_split`, `SplitManifest` |
| `nnx.comparison` | multi-seed summaries | `summarize`, `compare`, `observations_from_runs`, `PairedComparison`, `Bootstrap` |
| `nnx.result` | opt-in `Ok`/`Err` | `Result`, `Ok`, `Err`, `decide_result` |
| `nnx.components`, `nnx.seeding`, `nnx.utils` | checkpointable state; seeding; printing | see top level |

### Inferences
- `nnx.models` is a factory registry, not a pretrained model zoo. The built-in nets live in `nnx/nn/net/`, and there are no pretrained weights anywhere in the package.
- About half the surface by line count is evaluation, provenance or reproducibility infrastructure (calibration, abstention, decisions, bundles, history, plans, provenance, comparison, export_conformance). A research-method port mostly uses `NNModel`, `objectives`, `paradigms`, `lm_tasks`, `peft` and `generation`.

### Gaps
- I did not catalogue `nnx.viz`, `nnx.bundles`, `nnx.comparison` or `nnx.streaming` signatures beyond their exports. No idiom exercised them.

## Q2. How does a user define model, data, loss, optimizer and scheduler, then train, evaluate and infer? (12+ idioms, run on CPU)

### Takeaway
The canonical flow is `NNModel(net_params=NNParams|NNTransformerParams|NNViTParams…, params=NNModelParams(net=Nets.X, loss=Losses.Y, precision=…, task=…))`, then `model.train(params=NNTrainParams(train_loader=…, val_loader=…, optim=NNOptimParams.builder()…build(), scheduler=NNSchedulerParams.builder()…build(), n_epochs=…))`, then `evaluate(loader)`, `predict(X)` and `predict_proba(X, ProbabilitySpec)`. The loop has three extension seams: `train_step_fn=` (imperative), `objective=` (declarative loss terms) and `eval_step_fn=`. Every run writes to `./runs/<md5-of-config>/`. All 12 requested idioms run on CPU, plus four extras (precision/compile, Trainer + callback, DDP under torchrun, custom optimizer/metric). One sub-idiom cannot run on CPU: 2:4 semi-structured sparsity is CUDA-only.

### Cited Findings
**Core API facts**
- `NNModel.__init__(net_params=None, params=None, *, module=None, batch_adapter=None)` takes one of three net descriptors: a `Nets` member, a registered `ModelSpec`, or a wrapped `module=` instance — `src/nnx/nn/nn_model.py:4006-4029`.
- `NNModel.train(params, callbacks, train_step_fn, eval_step_fn, salt, components, objective, provenance, history, compile, distributed) -> NNRun` — `src/nnx/nn/nn_model.py:5159-5172`. `train_step_fn` and `objective` are mutually exclusive — `src/nnx/objectives.py:31-35`.
- `NNModelParams` fields: `net`, `device=Devices.CPU`, `loss=Losses.CROSS_ENTROPY`, `mixed_precision=False`, `task=None`, `precision=None` — `src/nnx/nn/params/nn_model_params.py:27-45`.
- `NNTrainParams` fields: `n_epochs`, `scheduler` (default plateau), `optim` (default Adam), `seed`, `data_id`, `save_phase_checkpoints`, `train_loader`, `val_loader`, `metrics`, `monitor`, `extra_metrics`, `resume_from_run_id`, `resume_from_checkpoint="last"`, `parent_run_id`, `overwrite_existing=False`, `resume_mode="auto"`, `resume_epochs="additional"` — `src/nnx/nn/params/nn_train_params.py:238-303`.
- `NNOptimParams(name, max_lr, weight_decay, momentum, grad_clip_norm=None, accumulate_grad_batches=1, param_groups=None, eps)` — `src/nnx/nn/params/nn_optim_params.py:178-186`. The builder has one method per variant: `.adam/.adam_amsgrad/.adamw/.sgd/.sgd_nesterov`, plus `.grad_clip`, `.accumulate_grad`, `.param_groups`, `.build` — `src/nnx/nn/params/nn_optim_params_builder.py:128-257`.
- `NNSchedulerParams(min_lr, factor, patience, cooldown, threshold, kind, step_size, max_lr, total_steps, warmup_steps, clock="epoch")` — `src/nnx/nn/params/nn_scheduler_params.py:22-44`. The builder has `.reduce_on_plateau/.step/.cosine_annealing/.one_cycle/.linear_warmup_decay/.clock` — `src/nnx/nn/params/nn_scheduler_params_builder.py:96-245`. The `cosine_annealing` and `one_cycle` builders still require plateau-only knobs (`factor`, `patience`, `cooldown`, `threshold`) — `src/nnx/nn/params/nn_scheduler_params_builder.py:162-216`.
- `evaluate(loader, extra_metrics=None, metrics=())` aggregates over the whole loader — `src/nnx/nn/nn_model.py:6126-6153`. `predict(X) -> PredictResult(logits, classes)` — `src/nnx/nn/nn_model.py:1518-1529, 6155`. `iter_predict` streams — `src/nnx/nn/nn_model.py:6212`. `predict_proba(X, spec)` — `src/nnx/nn/nn_model.py:6285`.
- A run id is content-addressed, so rerunning the same config raises `FileExistsError` unless `overwrite_existing=True` — `docs/quickstart.md:53`. Idiom 17 below reproduces this.
- `TrainStepContext` fields: `model`, `batch`, `optimizer`, `scaler`, `grad_clip_norm`, `extra_metrics`, `accumulate_grad_batches`, `batch_idx`, `epoch_idx`, `is_last_batch`, `accumulation_state`, `epoch_summary`, `precision`, `report_update`. A custom step owns forward, backward, step, accumulation, AMP, clipping and the NaN guard — `src/nnx/nn/nn_model.py:1541-1596`.

**Idiom 1 — MLP classification end to end** (builder API, one-cycle per-update scheduler, accumulation, clipping, early stopping, evaluate, predict, predict_proba, reload BEST)
```python
import torch
from torch.utils.data import DataLoader, TensorDataset
import nnx
from nnx import (NNModel, NNParams, NNModelParams, NNTrainParams, NNOptimParams, NNSchedulerParams,
                 Activations, Devices, Losses, Nets, EarlyStopping, MetricSpec, MonitorSpec, Checkpoints)
torch.manual_seed(0)
X = torch.randn(256, 8); y = (X[:, 0] + X[:, 1] > 0).long() + (X[:, 2] > 1).long()
tr = DataLoader(TensorDataset(X[:192], y[:192]), batch_size=32, shuffle=True)
va = DataLoader(TensorDataset(X[192:], y[192:]), batch_size=64)
net_params = NNParams(input_dim=8, output_dim=3, hidden_dims=[32, 16], dropout_prob=0.1, activation=Activations.RELU)
model = NNModel(net_params=net_params, params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY))
optim = NNOptimParams.builder().adamw(max_lr=1e-2, weight_decay=1e-4).grad_clip(1.0).accumulate_grad(2).build()
sched = NNSchedulerParams.builder().one_cycle(max_lr=1e-2, total_steps=60, min_lr=1e-6, factor=0.5, patience=2, cooldown=0, threshold=1e-3).clock("optimizer_update").build()
params = NNTrainParams(n_epochs=20, seed=0, train_loader=tr, val_loader=va, optim=optim, scheduler=sched,
                       overwrite_existing=True)
run = model.train(params=params, callbacks=[EarlyStopping(patience=5)])
print("run id", run.id, "n idps", len(run.idps))
edp = model.evaluate(va)
print("val loss %.4f acc %.3f f1 %.3f" % (edp.loss, edp.accuracy, edp.f1))
res = model.predict(X[192:200]); print("classes", res.classes.tolist(), "logits shape", res.logits.shape)
pp = model.predict_proba(X[192:196], nnx.ProbabilitySpec("categorical"))
print("proba rows", pp.probabilities.shape, pp.probabilities.sum(1))
best = NNModel.from_checkpoint(nnx.NNCheckpoint.load(run=run.id, type=Checkpoints.BEST))
print("reloaded BEST:", type(best).__name__)
```
Output:
```
run id 4a8c1e70b0e45508997d7d64e19bab20 n idps 78
val loss 0.5238 acc 0.781 f1 0.538
classes [1, 0, 0, 0, 1, 1, 0, 1] logits shape (8, 3)
proba rows (4, 3) [0.99999994 0.99999994 1.0000001  1.        ]
reloaded BEST: NNModel
```
(`run.idps` holds one record per batch: 6 batches × 13 epochs before early stopping.)

**Idiom 2 — custom `torch.nn.Module` (runtime wrap vs. registered portable factory)**
```python
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import nnx
from nnx import NNModel, NNModelParams, NNTrainParams, NNOptimParams, Losses, ModelSpec, register_model_factory, NNCheckpoint, Checkpoints

class Gated(nn.Module):            # any torch module
    def __init__(self, d_in=8, width=16, n_cls=3):
        super().__init__()
        self.inp = nn.Linear(d_in, 2 * width); self.out = nn.Linear(width, n_cls)
    def forward(self, x):
        a, g = self.inp(x).chunk(2, -1)
        return self.out(a * torch.sigmoid(g))

torch.manual_seed(0)
X = torch.randn(128, 8); y = (X[:, 0] > 0).long()
tr = DataLoader(TensorDataset(X, y), batch_size=32)
opt = NNOptimParams.builder().adam(max_lr=1e-2).build()

# (a) runtime-only wrap of an instance
m = Gated()
wrapped = NNModel(module=m, params=NNModelParams(loss=Losses.CROSS_ENTROPY))
assert wrapped.net is m
run = wrapped.train(params=NNTrainParams(n_epochs=3, train_loader=tr, optim=opt, overwrite_existing=True))
print("wrapped descriptor:", type(wrapped.params.net).__name__, "last train loss %.4f" % run.idps[-1].train_edp.loss)

# (b) portable: registered factory -> rebuildable from checkpoint without pickled code
register_model_factory("demo.gated", 1, lambda cfg: Gated(**cfg))
portable = NNModel(params=NNModelParams(net=ModelSpec("demo.gated", 1, {"width": 16}), loss=Losses.CROSS_ENTROPY))
run2 = portable.train(params=NNTrainParams(n_epochs=3, train_loader=tr, optim=opt, overwrite_existing=True))
re = NNModel.from_checkpoint(NNCheckpoint.load(run=run2.id, type=Checkpoints.LAST))
import numpy as np
print("rebuilt:", type(re.net).__name__, "same logits:", np.allclose(re.predict(X[:4]).logits, portable.predict(X[:4]).logits))
```
Output:
```
wrapped descriptor: RuntimeModule last train loss 0.7340
rebuilt: Gated same logits: True
```

**Idiom 3 — custom objective (declarative `LossTerm`s), custom imperative `train_step_fn`, and wrapping `default_train_step`**
```python
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from nnx import (NNModel, NNParams, NNModelParams, NNTrainParams, NNOptimParams, Nets, Losses, Activations,
                 Objective, ObjectiveContext, ObjectiveResult, LossTerm, TrainStepContext, NNEvaluationDataPoint, default_train_step)

torch.manual_seed(0)
X = torch.randn(96, 8); y = (X.sum(1) > 0).long()
tr = DataLoader(TensorDataset(X, y), batch_size=32)
def mk():
    return NNModel(net_params=NNParams(input_dim=8, output_dim=2, hidden_dims=[16], dropout_prob=0.0, activation=Activations.RELU),
                   params=NNModelParams(net=Nets.FEED_FWD, loss=Losses.CROSS_ENTROPY))
opt = NNOptimParams.builder().adam(max_lr=1e-2).accumulate_grad(2).grad_clip(1.0).build()

# (A) Objective: describe loss terms; NNx's update engine owns backward/accum/clip/AMP/step
class CEPlusLogitL2(Objective):
    def __call__(self, ctx: ObjectiveContext) -> ObjectiveResult:
        x, t = ctx.batch
        logits = ctx.model.net(x.to(ctx.model.device))
        ce_sum = F.cross_entropy(logits, t.to(ctx.model.device), reduction="sum")
        l2_sum = logits.pow(2).sum()
        n = x.shape[0]
        return ObjectiveResult(terms=[LossTerm("ce", ce_sum, denominator=n),
                                      LossTerm("logit_l2", l2_sum, denominator=n, weight=1e-3)])
run = mk().train(params=NNTrainParams(n_epochs=3, train_loader=tr, optim=opt, overwrite_existing=True), objective=CEPlusLogitL2())
print("objective run losses:", [round(i.train_edp.loss, 4) for i in run.idps if i.train_edp is not None][-3:])

# (B) Imperative train_step_fn: user owns forward/backward/step (opt without accumulation)
opt1 = NNOptimParams.builder().adam(max_lr=1e-2).build()
def my_step(ctx: TrainStepContext) -> NNEvaluationDataPoint:
    m = ctx.model; m.net.train(); ctx.optimizer.zero_grad()
    x, t = ctx.batch
    loss = F.cross_entropy(m.net(x), t, label_smoothing=0.1)
    loss.backward(); ctx.optimizer.step(); ctx.report_update()
    v = float(loss.detach()); return NNEvaluationDataPoint(loss=v, error=v)
run = mk().train(params=NNTrainParams(n_epochs=3, train_loader=tr, optim=opt1, overwrite_existing=True, seed=1), train_step_fn=my_step)
print("custom step final loss %.4f" % run.idps[-1].train_edp.loss)

# (C) wrap the default step (layer behaviour on top)
calls = []
def logged(ctx):
    edp = default_train_step(ctx); calls.append(edp.loss); return edp
mk().train(params=NNTrainParams(n_epochs=1, train_loader=tr, optim=opt1, overwrite_existing=True, seed=2), train_step_fn=logged)
print("wrapped default step calls:", len(calls))
```
Output:
```
objective run losses: [0.5855, 0.5573, 0.5547]
custom step final loss 0.5537
wrapped default step calls: 3
```

**Idiom 4 — paradigms: DPO (tiny TransformerNN, raw token tensors, no tokenizer), SimCLR, I-JEPA as an objective**
```python
import copy, torch
from torch.utils.data import DataLoader, TensorDataset
from nnx import (NNModel, NNModelParams, NNTrainParams, NNOptimParams, NNParams, NNTransformerParams, NNViTParams,
                 Nets, Losses, Activations, dpo_train_step_factory, simclr_train_step_factory,
                 JEPAPredictor, build_target_encoder, jepa_objective, random_block_mask, set_seed)
set_seed(0)
opt = NNOptimParams.builder().adam(max_lr=1e-3).build()

# --- DPO on a tiny TransformerNN; batches are (prompt_ids, chosen_ids, rejected_ids), right-padded LongTensors
V = 32
tp = NNTransformerParams(input_dim=V, output_dim=V, vocab_size=V, n_layers=2, d_model=32, max_seq_len=24, n_heads=4,
                         hidden_dims=None, dropout_prob=0.0)
policy = NNModel(net_params=tp, params=NNModelParams(net=Nets.TRANSFORMER, loss=Losses.CROSS_ENTROPY))
ref = copy.deepcopy(policy)                         # frozen reference = SFT copy
P = torch.randint(2, V, (16, 6)); C = torch.full((16, 4), 7); R = torch.full((16, 4), 9)
pref = DataLoader(TensorDataset(P, C, R), batch_size=8)
run = policy.train(params=NNTrainParams(n_epochs=3, train_loader=pref, optim=opt, overwrite_existing=True),
                   train_step_fn=dpo_train_step_factory(ref, beta=0.1, pad_token_id=1))
e = run.idps[-1].train_edp
print("DPO loss %.4f extra keys %s" % (e.loss, sorted((e.extra or {}).keys())))

# --- SimCLR: loader yields (view1, view2)
x = torch.randn(64, 8)
views = DataLoader(TensorDataset(x + 0.05 * torch.randn_like(x), x + 0.05 * torch.randn_like(x)), batch_size=16)
enc = NNModel(net_params=NNParams(input_dim=8, output_dim=4, hidden_dims=[16], dropout_prob=0.0, activation=Activations.RELU),
              params=NNModelParams(net=Nets.FEED_FWD, loss=Losses.CROSS_ENTROPY))
run = enc.train(params=NNTrainParams(n_epochs=3, train_loader=views, optim=opt, overwrite_existing=True),
                train_step_fn=simclr_train_step_factory(temperature=0.5))
print("SimCLR NT-Xent first->last %.4f -> %.4f" % (run.idps[0].train_edp.loss, run.idps[-1].train_edp.loss))

# --- I-JEPA as an objective (engine owns accumulation/clipping; EMA advances per committed update)
vit = NNModel(net_params=NNViTParams(input_dim=3*16*16, output_dim=32, dropout_prob=0.0, image_size=16, patch_size=4,
                                     d_model=32, n_layers=2, n_heads=2),
              params=NNModelParams(net=Nets.VIT, loss=Losses.CROSS_ENTROPY))
target = build_target_encoder(vit.net)
pred = JEPAPredictor(embed_dim=vit.net.d_model, n_patches=vit.net.n_patches, predictor_dim=16, n_layers=1, n_heads=2)
vit.net.add_module("_jepa_predictor", pred)       # predictor must live under model.net
imgs = DataLoader(TensorDataset(torch.randn(16, 3, 16, 16), torch.zeros(16, dtype=torch.long)), batch_size=8)
obj = jepa_objective(target, pred, lambda n, dev: random_block_mask(n_patches=n, grid_size=4, device=dev), ema_momentum=0.99)
run = vit.train(params=NNTrainParams(n_epochs=2, train_loader=imgs, optim=NNOptimParams.builder().adamw(max_lr=5e-4).accumulate_grad(2).build(),
                                     overwrite_existing=True), objective=obj)
print("JEPA latent MSE last %.5f" % run.idps[-1].train_edp.loss)
```
Output:
```
DPO loss 0.5581 extra keys ['reward_accuracy', 'reward_chosen', 'reward_rejected']
SimCLR NT-Xent first->last 2.5788 -> 2.1628
JEPA latent MSE last 1.01125
```

**Idiom 5 — causal LM training (`CausalLMTask` objective + eval step) and generation (greedy, top-k/top-p, `LogitsChain`, streaming callback)**
```python
import os, tempfile, torch
from torch.utils.data import DataLoader, TensorDataset
from nnx import (GenerativeNNModel, NNModelParams, NNTrainParams, NNOptimParams, NNTransformerParams, NNTokenizerParams,
                 Nets, Losses, train_bpe, set_seed, LogitsChain)
from nnx.lm_tasks import CausalLMTask
set_seed(0)
corpus = ["the cat sat on the mat. "] * 50 + ["a dog ran in the park. "] * 50
tok = NNTokenizerParams.of(tokenizer=train_bpe(texts=corpus, vocab_size=64), path=os.path.join(tempfile.mkdtemp(), "tok.json"))
V = tok.vocab_size
ids = torch.tensor(sum((tok.encode(t) for t in corpus), []))
T = 16; n = (len(ids) - 1) // T
seqs = ids[: n * T].view(n, T)                           # (B, T) token ids; task shifts once
tr = DataLoader(TensorDataset(seqs), batch_size=16, shuffle=True)
va = DataLoader(TensorDataset(seqs[:16]), batch_size=16)
net = NNTransformerParams(input_dim=V, output_dim=V, vocab_size=V, n_layers=2, d_model=48, n_heads=4, max_seq_len=32,
                          hidden_dims=None, dropout_prob=0.0)
lm = GenerativeNNModel(net_params=net, params=NNModelParams(net=Nets.TRANSFORMER, loss=Losses.CROSS_ENTROPY), tokenizer=tok)
task = CausalLMTask(vocab_size=V, alignment="shift_inputs")
run = lm.train(params=NNTrainParams(n_epochs=8, train_loader=tr, val_loader=va,
                                    optim=NNOptimParams.builder().adamw(max_lr=3e-3).accumulate_grad(2).grad_clip(1.0).build(),
                                    overwrite_existing=True),
               objective=task.objective(), eval_step_fn=task.eval_step())
v = run.idps[-1].val_edp
print("val nll %.3f ppl %.2f tok_acc %.3f" % (v.loss, v.metrics["perplexity"], v.metrics["token_accuracy"]))
print("greedy :", repr(lm.generate("the cat", max_new_tokens=8, temperature=0.0)))
print("sampled:", repr(lm.generate("a dog", max_new_tokens=8, temperature=0.8, top_k=10, top_p=0.9, seed=1)))
chain = LogitsChain.builder().temperature(0.7).top_k(5).build()
toks = []
print("chain  :", repr(lm.generate("the", max_new_tokens=6, logits_chain=chain, seed=2, on_token=toks.append)), "streamed ids", toks)
```
Output:
```
val nll 1.562 ppl 4.77 tok_acc 0.963
greedy : 'the cat sat on the mat . the cat sat'
sampled: 'a dog a a the park in dog ran in'
chain  : 'the cat . the cat the cat' streamed ids [25, 4, 22, 25, 22, 25]
```

**Idiom 6 — diffusion (DDPM): objective mode and step-factory mode, then sampling**
```python
import math, torch
from torch.utils.data import DataLoader, TensorDataset
from nnx import NNModel, NNModelParams, NNTrainParams, NNOptimParams, Losses, set_seed
from nnx.diffusion import DiffusionMLP, NoiseSchedulers, diffusion_objective, diffusion_train_step_factory, sample
set_seed(0)
# 2-D mixture of 4 Gaussians
c = torch.tensor([[2., 2.], [-2., 2.], [2., -2.], [-2., -2.]])
x0 = c[torch.randint(0, 4, (1024,))] + 0.2 * torch.randn(1024, 2)
loader = DataLoader(TensorDataset(x0, torch.zeros(1024)), batch_size=128, shuffle=True)
sched = NoiseSchedulers.COSINE(T=50)
opt = NNOptimParams.builder().adam(max_lr=2e-3).build()
# (a) objective mode (engine handles accumulation / clipping / precision; own checkpointed RNG)
m = NNModel(module=DiffusionMLP(input_dim=2, hidden_dims=[64, 64], time_embed_dim=16), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))
run = m.train(params=NNTrainParams(n_epochs=30, train_loader=loader, optim=opt, overwrite_existing=True), objective=diffusion_objective(sched))
print("eps-MSE first->last %.3f -> %.3f" % (run.idps[0].train_edp.loss, run.idps[-1].train_edp.loss))
xs = sample(m, sched, (512, 2), generator=torch.Generator().manual_seed(0))
near = (torch.cdist(xs, c).min(1).values < 0.75).float().mean()
print("samples", tuple(xs.shape), "frac within 0.75 of a mode: %.2f" % near)
# (b) imperative step factory, same schedule
m2 = NNModel(module=DiffusionMLP(input_dim=2, hidden_dims=[64, 64]), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))
run2 = m2.train(params=NNTrainParams(n_epochs=2, train_loader=loader, optim=opt, overwrite_existing=True, seed=3),
                train_step_fn=diffusion_train_step_factory(sched))
print("step-factory last loss %.3f" % run2.idps[-1].train_edp.loss)
```
Output:
```
eps-MSE first->last 1.014 -> 0.442
samples (512, 2) frac within 0.75 of a mode: 0.87
step-factory last loss 0.819
```

**Idiom 7 — PEFT: LoRA by glob, adapter-only save, recorded `TransformRecipe` that survives `from_checkpoint`, DoRA**
```python
import os, tempfile, torch
from torch.utils.data import DataLoader, TensorDataset
from nnx import (NNModel, NNParams, NNModelParams, NNTrainParams, NNOptimParams, Nets, Losses, Activations, set_seed,
                 apply_lora_to, save_lora_weights, load_lora_weights, apply_dora_to, NNCheckpoint, Checkpoints)
from nnx.transforms import TransformRecipe, lora
set_seed(0)
X = torch.randn(128, 8); y = (X[:, 0] * X[:, 1] > 0).long()
tr = DataLoader(TensorDataset(X, y), batch_size=32)
opt = NNOptimParams.builder().adam(max_lr=1e-2).build()
def base():
    return NNModel(net_params=NNParams(input_dim=8, output_dim=2, hidden_dims=[32, 32], dropout_prob=0.0, activation=Activations.RELU),
                   params=NNModelParams(net=Nets.FEED_FWD, loss=Losses.CROSS_ENTROPY))
m = base()
print("linear names:", [n for n, mod in m.net.named_modules() if isinstance(mod, torch.nn.Linear)])
# (a) direct, runtime: wrap matching nn.Linear (base frozen), train, save only the adapter delta
n = apply_lora_to(m.net, "*", r=4, alpha=8.0)
trainable = sum(p.numel() for p in m.net.parameters() if p.requires_grad); total = sum(p.numel() for p in m.net.parameters())
m.train(params=NNTrainParams(n_epochs=3, train_loader=tr, optim=opt, overwrite_existing=True))
path = save_lora_weights(m.net, os.path.join(tempfile.mkdtemp(), "lora.pt"))
print(f"wrapped {n} layers; trainable {trainable}/{total}; adapter file {os.path.getsize(path)} bytes")
# (b) recorded recipe: topology travels with checkpoints, from_checkpoint replays it
m3 = base()
m3 = TransformRecipe((lora("layers.0", "layers.1", r=4, alpha=8.0),)).materialize(m3)
run = m3.train(params=NNTrainParams(n_epochs=2, train_loader=tr, optim=opt, overwrite_existing=True, seed=5))
re = NNModel.from_checkpoint(NNCheckpoint.load(run=run.id, type=Checkpoints.LAST))
print("recipe reload LoRA modules:", sorted({type(mod).__name__ for _, mod in re.net.named_modules() if 'LoRA' in type(mod).__name__}))
# (c) DoRA on a fresh base
m4 = base(); print("dora wrapped:", apply_dora_to(m4.net, "layers.*", r=2))
```
Output:
```
linear names: ['layers.0', 'layers.1', 'layers.2']
wrapped 3 layers; trainable 552/1962; adapter file 4757 bytes
recipe reload LoRA modules: ['LoRALinear']
dora wrapped: 3
```

**Idiom 8 — quantize (torchao INT8 PTQ, QAT 8da4w) and prune (magnitude; 2:4)**
```python
import torch, numpy as np
from torch.utils.data import DataLoader, TensorDataset
from nnx import (NNModel, NNParams, NNModelParams, NNTrainParams, NNOptimParams, Nets, Losses, Activations, set_seed,
                 quantize_int8, qat_train_step_factory, QATLifecycleCallback)
from nnx.prune import magnitude_prune, semi_structured_24
set_seed(0)
X = torch.randn(256, 64); y = (X[:, :4].sum(1) > 0).long()
tr = DataLoader(TensorDataset(X, y), batch_size=64)
opt = NNOptimParams.builder().adam(max_lr=1e-2).build()
def mk():
    return NNModel(net_params=NNParams(input_dim=64, output_dim=2, hidden_dims=[128, 64], dropout_prob=0.0, activation=Activations.RELU),
                   params=NNModelParams(net=Nets.FEED_FWD, loss=Losses.CROSS_ENTROPY))
m = mk(); m.train(params=NNTrainParams(n_epochs=3, train_loader=tr, optim=opt, overwrite_existing=True))
acc = lambda mm: float((mm.predict(X).classes == y.numpy()).mean())
# PTQ int8 weight-only (torchao); original untouched, new instance returned
q = quantize_int8(m)
print("int8 PTQ: acc fp32 %.3f int8 %.3f; weight type %s" % (acc(m), acc(q), type(q.net.layers[0].weight).__name__))
# magnitude pruning (baked by default)
n = magnitude_prune(m.net, 0.5, "layers.*")
print("pruned %d layers, sparsity layers.0 = %.2f, acc %.3f" % (n, float((m.net.layers[0].weight == 0).float().mean()), acc(m)))
# 2:4 semi-structured (torchao); try on CPU
try:
    m2 = mk(); k = semi_structured_24(m2.net, "layers.0"); print("2:4 applied to", k, "layer(s)")
except Exception as e:
    print("2:4 on CPU ->", type(e).__name__, str(e)[:160])
# QAT 8da4w: step factory + lifecycle callback (prepare on train begin, convert on train end)
try:
    m3 = mk()
    m3.train(params=NNTrainParams(n_epochs=1, train_loader=tr, optim=opt, overwrite_existing=True, seed=9),
             train_step_fn=qat_train_step_factory(), callbacks=[QATLifecycleCallback()])
    print("QAT 8da4w trained+converted; acc %.3f" % acc(m3))
except Exception as e:
    print("QAT ->", type(e).__name__, str(e)[:200])
```
Output (torchao deprecation warnings elided):
```
int8 PTQ: acc fp32 1.000 int8 1.000; weight type Int8Tensor
pruned 3 layers, sparsity layers.0 = 0.50, acc 1.000
2:4 on CPU -> RuntimeError Error original_tensor.device= cpu is not supported! Only CUDA tensors are currently supported.
QAT 8da4w trained+converted; acc 0.887
```

**Idiom 9 — export: ONNX (legacy and dynamo) checked in ONNX Runtime; experimental GGUF**
```python
import os, tempfile, torch, numpy as np
from torch.utils.data import DataLoader, TensorDataset
from nnx import (NNModel, GenerativeNNModel, NNParams, NNModelParams, NNTrainParams, NNOptimParams, NNTransformerParams,
                 NNTokenizerParams, Nets, Losses, Activations, set_seed, train_bpe)
import nnx
set_seed(0); tmp = tempfile.mkdtemp()
X = torch.randn(64, 8); y = (X[:, 0] > 0).long()
m = NNModel(net_params=NNParams(input_dim=8, output_dim=2, hidden_dims=[16], dropout_prob=0.0, activation=Activations.RELU),
            params=NNModelParams(net=Nets.FEED_FWD, loss=Losses.CROSS_ENTROPY))
m.train(params=NNTrainParams(n_epochs=2, train_loader=DataLoader(TensorDataset(X, y), batch_size=16),
                             optim=NNOptimParams.builder().adam(max_lr=1e-2).build(), overwrite_existing=True))
p = m.to_onnx(os.path.join(tmp, "mlp.onnx"), X[:1])                    # legacy TorchScript exporter, dynamic batch
import onnxruntime as ort
sess = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
out = sess.run(None, {sess.get_inputs()[0].name: X[:5].numpy()})[0]
print("onnx legacy max|diff| = %.2e" % np.abs(out - m.predict(X[:5]).logits).max())
p2 = m.to_onnx(os.path.join(tmp, "mlp_dynamo.onnx"), X[:1], dynamo=True)  # torch.export-based exporter (onnxscript)
s2 = ort.InferenceSession(p2, providers=["CPUExecutionProvider"])
print("onnx dynamo  max|diff| = %.2e" % np.abs(s2.run(None, {s2.get_inputs()[0].name: X[:5].numpy()})[0] - m.predict(X[:5]).logits).max())
# GGUF (experimental, NNx-tagged architecture) from a TransformerNN + tokenizer
tok = NNTokenizerParams.of(tokenizer=train_bpe(texts=["hello world "] * 20, vocab_size=48), path=os.path.join(tmp, "t.json"))
V = tok.vocab_size
lm = GenerativeNNModel(net_params=NNTransformerParams(input_dim=V, output_dim=V, vocab_size=V, n_layers=1, d_model=32, n_heads=4,
                                                      max_seq_len=16, hidden_dims=None, dropout_prob=0.0),
                       params=NNModelParams(net=Nets.TRANSFORMER, loss=Losses.CROSS_ENTROPY), tokenizer=tok)
g = nnx.interop.write_gguf(lm.net, tok, os.path.join(tmp, "lm.gguf"), quantization="F16")
import gguf
r = gguf.GGUFReader(g)
print("gguf bytes", os.path.getsize(g), "arch", bytes(r.fields["general.architecture"].parts[-1]).decode(), "n_tensors", len(r.tensors))
```
Output (torch.onnx progress lines elided):
```
onnx legacy max|diff| = 1.19e-07
onnx dynamo  max|diff| = 1.19e-07
gguf bytes 27968 arch nnx_transformer n_tensors 11
```

**Idiom 10 — HPO: `ExperimentPlan` + `nnx.search` (Optuna TPE)**
```python
from dataclasses import replace
import torch, optuna
from torch.utils.data import DataLoader, TensorDataset
from nnx import NNParams, NNModelParams, NNTrainParams, NNOptimParams, Nets, Losses, Activations, Devices, MonitorSpec
from nnx.plans import ExperimentPlan
from nnx.search import search, SearchSpace, SearchBudget, FloatParam, IntParam
optuna.logging.set_verbosity(optuna.logging.WARNING)
g = torch.Generator().manual_seed(0)
X = torch.randn(96, 4, generator=g); Y = (X[:, 0] > 0).long() + (X[:, 1] > 0).long()
plan = (ExperimentPlan()
        .with_net(NNParams(input_dim=4, output_dim=3, hidden_dims=[16], dropout_prob=0.0, activation=Activations.RELU))
        .with_model(NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY))
        .with_train(NNTrainParams(n_epochs=4, optim=NNOptimParams.builder().adam(max_lr=1e-2).build(), monitor=MonitorSpec("loss")))
        .with_data(lambda: DataLoader(TensorDataset(X[:64], Y[:64]), batch_size=16),
                   val=lambda: DataLoader(TensorDataset(X[64:], Y[64:]), batch_size=32), identity="toy")
        .with_seed(0))
plan.validate()
def apply(p, params):
    p = p.with_optim(replace(p.train.optim, max_lr=params["lr"]))
    return p.with_net(replace(p.net, hidden_dims=[params["width"]]))
res = search(plan, SearchSpace(FloatParam(name="lr", low=1e-3, high=1e-1, log=True), IntParam(name="width", low=8, high=32, step=8)),
             apply=apply, monitor=MonitorSpec("loss"), budget=SearchBudget(trials=4), study_name="demo",
             sampler=optuna.samplers.TPESampler(seed=0))
for t in res.outcomes: print(t.number, t.state, {k: round(v, 4) if isinstance(v, float) else v for k, v in t.params.items()}, "val loss", None if t.monitor_value is None else round(t.monitor_value, 4), "run", t.run_id[:8])
print("BEST:", dict(res.best.params), round(res.best.monitor_value, 4), "stop:", res.stop_reason, "asked:", res.asked)
```
Output:
```
0 completed {'lr': 0.0125, 'width': 24} val loss 0.8106 run 95d838e9
1 completed {'lr': 0.0161, 'width': 24} val loss 0.7457 run 8a725c10
2 completed {'lr': 0.007, 'width': 24} val loss 0.9067 run 3ed4af39
3 completed {'lr': 0.0075, 'width': 32} val loss 0.8476 run af7ed48e
BEST: {'lr': 0.01605191133358762, 'width': 24} 0.7457 stop: budget asked: 4
```

**Idiom 11 — calibration, abstention and typed decisions**
```python
import numpy as np, torch
from torch.utils.data import DataLoader, TensorDataset
from nnx import NNModel, NNParams, NNModelParams, NNTrainParams, NNOptimParams, Nets, Losses, Activations, TaskSpec, set_seed
from nnx.calibration import fit_temperature
from nnx.abstention import select_threshold
from nnx.decisions import Choice, FixedHeadProvider
set_seed(0)
LABELS = ("cat", "dog", "fox")
X = torch.randn(600, 6); y = ((X[:, 0] > 0).long() + (X[:, 1] > 0.5).long()).clamp(max=2)
y = torch.where(torch.rand(600) < 0.15, torch.randint(0, 3, (600,)), y)          # label noise
tr, ca, te = slice(0, 300), slice(300, 450), slice(450, 600)
m = NNModel(net_params=NNParams(input_dim=6, output_dim=3, hidden_dims=[64, 64], dropout_prob=0.0, activation=Activations.RELU),
            params=NNModelParams(net=Nets.FEED_FWD, loss=Losses.CROSS_ENTROPY, task=TaskSpec.categorical(3, labels=LABELS)))
m.train(params=NNTrainParams(n_epochs=10, train_loader=DataLoader(TensorDataset(X[tr], y[tr]), batch_size=32),
                             optim=NNOptimParams.builder().adam(max_lr=1e-2).build(), overwrite_existing=True))
logit = lambda s: m.predict(X[s]).logits
# 1) temperature scaling fitted on a named calibration split
fit = fit_temperature(logit(ca), y[ca].numpy(), labels=LABELS, model_id="demo", split_id="calib", train_split_id="train", test_split_id="test")
cal = fit.require()
rep = cal.report(logit(te), y[te].numpy(), labels=LABELS, model_id="demo", split_id="test", n_bins=5)
print("T=%.3f  test NLL %.3f -> %.3f  ECE %.3f -> %.3f  outcome=%s" % (cal.temperature, rep.before.nll, rep.after.nll, rep.before.ece, rep.after.ece, rep.outcome))
# 2) abstention threshold tuned on calibrated calib-split probabilities under a risk ceiling
p_ca = cal.transform(logit(ca), labels=LABELS, model_id="demo").calibrated_probabilities
sel = select_threshold(p_ca, y[ca].numpy(), kind="max_probability", risk_ceiling=0.2, split_id="calib", test_split_id="test", labels=LABELS, model_id="demo")
pol = sel.require()
p_te = cal.transform(logit(te), labels=LABELS, model_id="demo").calibrated_probabilities
res = pol.apply(p_te, labels=LABELS, model_id="demo", sample_ids=list(range(450, 600)))
r = res.report(y[te].numpy())
print("threshold %.3f coverage %.2f selective risk %.3f" % (pol.threshold, r.coverage, r.risk))
# 3) typed decision over the trained head (option ids are bookkeeping; descriptions are model-facing)
q = Choice("Which animal?", (("a-cat", "A cat"), ("a-dog", "A dog"), ("a-fox", "A fox")))
prov = FixedHeadProvider(m, option_map={"a-cat": "cat", "a-dog": "dog", "a-fox": "fox"})
out = prov.decide(q, X[450:452])
print([(o.top, {k: round(v, 3) for k, v in o.probabilities().items()}) for o in out])
```
Output:
```
T=2.052  test NLL 0.699 -> 0.647  ECE 0.090 -> 0.145  outcome=mixed
threshold 0.481 coverage 0.91 selective risk 0.147
[('a-cat', {'a-cat': 0.785, 'a-dog': 0.19, 'a-fox': 0.025}), ('a-fox', {'a-cat': 0.0, 'a-dog': 0.001, 'a-fox': 0.999})]
```
(On this seed temperature scaling lowers test NLL but raises ECE. The report labels this `outcome=mixed` rather than claiming an improvement.)

**Idiom 12 — graph tasks: link prediction (leakage-aware) and graph-level classification**
```python
import numpy as np, torch
from torch_geometric.data import Data
from nnx import Losses, MonitorSpec, NNModel, NNModelParams, NNOptimParams, NNTrainParams, TaskSpec, NNCheckpoint, Checkpoints, set_seed
from nnx.link_tasks import LinkTask, link_metrics, link_predictor_spec, split_links
from nnx.graph_tasks import IGNORE, GraphCollection, graph_classifier_spec
set_seed(0)
# ---- link prediction: leakage-aware edge split; message passing over train edges only
N = 60; g = torch.Generator().manual_seed(0); comm = torch.arange(N) % 2
edges = [(u, v) for u in range(N) for v in range(u + 1, N) if torch.rand(1, generator=g).item() < (0.2 if comm[u] == comm[v] else 0.01)]
ei = torch.tensor(edges).t().contiguous(); x = torch.nn.functional.one_hot(comm, 2).float() + 0.3 * torch.randn(N, 2, generator=g)
split = split_links(ei, N, val=0.1, test=0.1, seed=0, negatives=1)
task = LinkTask(split, train_negatives=1)
lp = NNModel(params=NNModelParams(net=link_predictor_spec(input_dim=2, hidden_dims=[16]), loss=Losses.MEAN_SQUARED_ERROR))
run = lp.train(params=NNTrainParams(n_epochs=8, train_loader=task.loader("train", x, batch_size=64, seed=0),
                                    val_loader=task.loader("val", x, batch_size=64), optim=NNOptimParams.builder().adam(max_lr=1e-2).build(),
                                    metrics=task.metric_specs(), monitor=MonitorSpec("auroc"), seed=0, overwrite_existing=True),
               objective=task.objective(), eval_step_fn=task.eval_step())
best = NNModel.from_checkpoint(NNCheckpoint.load(run=run.id, type=Checkpoints.BEST))
pred = task.predict(best, task.loader("test", x, batch_size=32))
mt = link_metrics(pred.logits, pred.targets, from_logits=True)
print("link: test AUROC %.3f AP %.3f over %d candidates" % (mt["auroc"].value, mt["ap"].value, pred.ids.shape[0]))
# ---- graph-level classification with stable graph ids and mean pooling
rng = np.random.default_rng(0); graphs, targets = [], []
def chain(n): s = torch.arange(n - 1); return torch.stack([torch.cat([s, s + 1]), torch.cat([s + 1, s])])
for i in range(45):
    n = int(rng.integers(2, 9)); xx = rng.normal(scale=0.6, size=(n, 4)); xx[:, i % 3] += 1.0
    graphs.append(Data(x=torch.tensor(xx, dtype=torch.float32), edge_index=chain(n))); targets.append(i % 3)
ids = [1000 + i for i in range(45)]
col = GraphCollection(graphs, ids, targets=targets, num_classes=3)
trn, val = col.subset(ids[:33]), col.subset(ids[33:])
gm = NNModel(params=NNModelParams(net=graph_classifier_spec(input_dim=4, num_classes=3, hidden_dims=[32], pool="mean", seed=0),
                                  loss=Losses.CROSS_ENTROPY, task=TaskSpec.categorical(3, ignore_index=IGNORE)))
run = gm.train(params=NNTrainParams(n_epochs=6, train_loader=trn.loader(batch_size=8, shuffle=True, seed=0), val_loader=val.loader(batch_size=8),
                                    optim=NNOptimParams.builder().adam(max_lr=2e-2).build(), seed=0, overwrite_existing=True))
pp = gm.predict_proba(val.loader(batch_size=5))
print("graph: val acc %.3f; first ids %s -> %s" % (run.idps[-1].val_edp.accuracy, pp.sample_ids[:3].tolist(), pp.decoded[:3].tolist()))
```
Output (a torch_geometric `torch.jit.script` FutureWarning elided):
```
link: test AUROC 0.830 AP 0.802 over 40 candidates
graph: val acc 1.000; first ids [1033, 1034, 1035] -> [0, 1, 2]
```

**Idiom 13 (extra) — BF16 autocast, `torch.compile` and the compile benchmark**
```python
import torch
from torch.utils.data import DataLoader, TensorDataset
from nnx import (NNModel, NNParams, NNModelParams, NNTrainParams, NNOptimParams, Nets, Losses, Activations, set_seed,
                 CompileSpec, PrecisionPolicy, precision_support)
from nnx.benchmarking import compare_compile
set_seed(0)
X = torch.randn(512, 32); y = (X[:, 0] > 0).long()
tr = DataLoader(TensorDataset(X, y), batch_size=64)
np_ = NNParams(input_dim=32, output_dim=2, hidden_dims=[256, 256], dropout_prob=0.0, activation=Activations.RELU)
opt = NNOptimParams.builder().adamw(max_lr=1e-3).build()
print("precision_support(cpu):", precision_support("cpu"))
# BF16 autocast on CPU (fp16 is CUDA-only)
m = NNModel(net_params=np_, params=NNModelParams(net=Nets.FEED_FWD, loss=Losses.CROSS_ENTROPY, precision=PrecisionPolicy("bf16")))
run = m.train(params=NNTrainParams(n_epochs=2, train_loader=tr, optim=opt, overwrite_existing=True))
print("bf16 run precision record:", {k: run.precision.record()[k] for k in ("requested", "effective")})
# torch.compile of the built-in step's FP32 forward
m2 = NNModel(net_params=np_, params=NNModelParams(net=Nets.FEED_FWD, loss=Losses.CROSS_ENTROPY))
run2 = m2.train(params=NNTrainParams(n_epochs=2, train_loader=tr, optim=opt, overwrite_existing=True, seed=1),
                compile=CompileSpec(mode=None, fullgraph=False, on_failure="eager"))
rec = run2.compile
print("compile record:", rec.effective if hasattr(rec, "effective") else rec)
# refused combos
for kw in ({"compile": CompileSpec(), "train_step_fn": lambda ctx: None},):
    try: NNModel(net_params=np_, params=NNModelParams(net=Nets.FEED_FWD)).train(params=NNTrainParams(n_epochs=1, train_loader=tr, optim=opt, overwrite_existing=True, seed=2), **kw)
    except Exception as e: print("refused:", type(e).__name__, str(e)[:150])
cmp = compare_compile(m2.net, (X[:64],), warmup=2, repeats=5)
print("eager warm median ms %.3f | compiled first-call s %.2f warm median ms %.3f" % (
    cmp.eager.median_seconds * 1e3, cmp.compiled.first_call_seconds, cmp.compiled.median_seconds * 1e3))
```
Output:
```
precision_support(cpu): {'cpu': {'fp32': 'verified', 'fp16': 'unsupported', 'bf16': 'verified'}}
bf16 run precision record: {'requested': 'bf16', 'effective': 'bf16'}
compile record: compiled
refused: ValueError compile= covers the built-in train step only; drop train_step_fn / objective, or compile inside your own step
eager warm median ms 61.003 | compiled first-call s 0.29 warm median ms 111.996
```
(Timings come from this sandbox's slow 4-vCPU CPU, where a raw 64×32→256→256→2 forward takes ~77 ms. They do not represent real hardware.)

**Idiom 14 (extra) — multi-optimizer `Trainer` (GAN) plus a custom `Callback`**
```python
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from nnx import (NNModel, NNModelParams, NNOptimParams, NNParamGroupSpec, NNEvaluationDataPoint, Losses, set_seed,
                 Trainer, NNTrainerParams, TrainerStepContext, Callback)
set_seed(0)
class GD(nn.Module):
    def __init__(s):
        super().__init__(); s.G = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 1)); s.D = nn.Sequential(nn.Linear(1, 32), nn.LeakyReLU(0.2), nn.Linear(32, 1))
    def forward(s, z): return s.G(z)
def step(ctx: TrainerStepContext) -> NNEvaluationDataPoint:
    net, oG, oD = ctx.model.net, ctx.optimizers["G"], ctx.optimizers["D"]
    x, _ = ctx.batch; n = x.size(0)
    oD.zero_grad(); fake = net.G(torch.randn(n, 4)).detach()
    dl = F.binary_cross_entropy_with_logits(net.D(x), torch.ones(n, 1)) + F.binary_cross_entropy_with_logits(net.D(fake), torch.zeros(n, 1))
    dl.backward(); oD.step(); ctx.report_update("D")
    oG.zero_grad(); gl = F.binary_cross_entropy_with_logits(net.D(net.G(torch.randn(n, 4))), torch.ones(n, 1))
    gl.backward(); oG.step(); ctx.report_update("G")
    return NNEvaluationDataPoint(loss=float((dl + gl).detach()) / 2, error=float(gl.detach()))
scoped = lambda pat: NNOptimParams.builder().adam(max_lr=2e-4, betas=(0.5, 0.999)).param_groups([NNParamGroupSpec(name_pattern=pat)]).build()
class Log(Callback):                     # custom callback: epoch/update hooks
    distributed = "all"
    def __init__(s): s.updates = 0
    def on_optimizer_update(s, ctx, event): s.updates += 1
    def on_epoch_end(s, ctx): print(f"epoch {ctx.epoch} train loss {ctx.idp.train_edp.loss:.4f}")
real = torch.where(torch.rand(512, 1) < 0.5, -3.0, 3.0) + 0.5 * torch.randn(512, 1)
loader = DataLoader(TensorDataset(real, torch.zeros(512, dtype=torch.long)), batch_size=64, shuffle=True)
cb = Log()
run = Trainer(model=NNModel(module=GD(), params=NNModelParams(loss=Losses.CROSS_ENTROPY))).train(
    params=NNTrainerParams(n_epochs=3, train_loader=loader, optims={"G": scoped("G.*"), "D": scoped("D.*")}, overwrite_existing=True),
    trainer_step_fn=step, callbacks=[cb])
print("run", run.id[:8], "| on_optimizer_update calls:", cb.updates, "(fires only for objective= runs)")
```
Output:
```
epoch 0 train loss 1.0273
epoch 1 train loss 1.0099
epoch 2 train loss 1.0068
run 37bd484d | on_optimizer_update calls: 0 (fires only for objective= runs)
```

**Idiom 15 (extra) — single-node DDP on CPU (gloo) under `torchrun --standalone --nproc_per_node=2`**
```python
# launch: torchrun --standalone --nproc_per_node=2 i15_ddp.py
import torch
from torch.utils.data import TensorDataset
from nnx import NNModel, NNParams, NNModelParams, NNTrainParams, NNOptimParams, Nets, Losses, Activations, distributed
rank, world = distributed.init_process_group()          # gloo on CPU, nccl with CUDA
g = torch.Generator().manual_seed(0); X = torch.randn(256, 8, generator=g); y = (X[:, 0] > 0).long()
m = NNModel(net_params=NNParams(input_dim=8, output_dim=2, hidden_dims=[16], dropout_prob=0.0, activation=Activations.RELU),
            params=NNModelParams(net=Nets.FEED_FWD, loss=Losses.CROSS_ENTROPY))
params = NNTrainParams(n_epochs=2, seed=0, overwrite_existing=True,
                       train_loader=distributed.train_loader(TensorDataset(X[:192], y[:192]), batch_size=16, policy="pad", seed=0),
                       val_loader=distributed.validation_loader(TensorDataset(X[192:], y[192:]), batch_size=32),
                       optim=NNOptimParams.builder().adamw(max_lr=1e-3).build())
run = m.train(params=params, distributed=distributed.DDP())
print(f"rank {rank}/{world} run {run.id[:8]} last val loss {run.idps[-1].val_edp.loss:.4f}")
distributed.shutdown()
```
Output (c10d IPv6 socket warnings elided):
```
rank 1/2 run 48de1dbd last val loss 0.6762
rank 0/2 run 48de1dbd last val loss 0.6762
```

**Idiom 16 (extra) — custom optimizer (registered Lion factory) plus a custom registered metric used as the monitor**
```python
import numpy as np, torch
from torch.utils.data import DataLoader, TensorDataset
from nnx import (NNModel, NNParams, NNModelParams, NNTrainParams, Nets, Losses, Activations, set_seed, EarlyStopping,
                 register_optimizer_factory, NNOptimFactoryParams, OptimizerFactorySpec, register_metric, MetricSpec, MonitorSpec)
set_seed(0)
# custom optimizer: any torch.optim.Optimizer through a registered (id, version) factory; run.yaml stores only id/version/config
class Lion(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))
    @torch.no_grad()
    def step(self, closure=None):
        for g in self.param_groups:
            b1, b2 = g["betas"]
            for p in g["params"]:
                if p.grad is None: continue
                m = self.state[p].setdefault("m", torch.zeros_like(p))
                p.mul_(1 - g["lr"] * g["weight_decay"]).add_(torch.sign(b1 * m + (1 - b1) * p.grad), alpha=-g["lr"])
                m.mul_(b2).add_(p.grad, alpha=1 - b2)
register_optimizer_factory("demo.lion", 1, lambda groups, cfg: Lion(groups, betas=tuple(cfg["betas"])))
# custom metric: accumulator with update/result (+ optional merge for streaming)
class BalancedAcc:
    def __init__(self): self.t, self.p = [], []
    def update(self, target, prediction): self.t.append(target); self.p.append(prediction)
    def result(self):
        if not self.t: return None
        t, p = np.concatenate(self.t), np.concatenate(self.p)
        return float(np.mean([np.mean(p[t == c] == c) for c in np.unique(t)]))
register_metric("demo.bal_acc", 1, lambda cfg: BalancedAcc(), input="labels", mode="max")
X = torch.randn(256, 8); y = (X[:, 0] > 0.8).long()                       # imbalanced
tr = DataLoader(TensorDataset(X[:192], y[:192]), batch_size=32); va = DataLoader(TensorDataset(X[192:], y[192:]), batch_size=64)
m = NNModel(net_params=NNParams(input_dim=8, output_dim=2, hidden_dims=[16], dropout_prob=0.0, activation=Activations.RELU),
            params=NNModelParams(net=Nets.FEED_FWD, loss=Losses.CROSS_ENTROPY))
mon = MonitorSpec("bal_acc")
run = m.train(params=NNTrainParams(n_epochs=6, train_loader=tr, val_loader=va, overwrite_existing=True,
                                   optim=NNOptimFactoryParams(factory=OptimizerFactorySpec(id="demo.lion", version=1, config={"betas": [0.9, 0.99]}), max_lr=3e-4, weight_decay=0.1),
                                   metrics=(MetricSpec("demo.bal_acc", name="bal_acc"),), monitor=mon,
                                   extra_metrics={"pos_rate": lambda yt, yp: float(np.mean(yp))}),
              callbacks=[EarlyStopping(patience=3, monitor=mon)])
v = run.idps[-1].val_edp
print("val metrics:", {k: round(x, 3) for k, x in v.metrics.items()}, "| extra:", {k: round(x, 3) for k, x in (v.extra or {}).items()})
```
Output:
```
val metrics: {'bal_acc': 0.426} | extra: {'pos_rate': 0.125}
```

### Inferences
- Writing a new method in NNx comes down to three choices. An `Objective` gets accumulation, BF16/FP16, clipping and scheduler clocks for free. A `train_step_fn` owns everything itself. A factory/`ModelSpec` gives a portable architecture. The `Objective` path is the most future-proof, because the compile, DDP and precision features hang off the default step and the engine.
- `NNTransformerParams` inherits `NNParams`, so callers must pass the redundant `input_dim`, `output_dim`, `hidden_dims=None` and `dropout_prob` (`src/nnx/nn/params/nn_transformer_params.py:30-57`; `examples/22_dpo_synthetic_preferences.py`). Ported research code will carry this boilerplate.
- `GenerativeNNModel.generate` takes a single `str` prompt and needs a tokenizer (`src/nnx/nn/generative_nn_model.py:89-104`). Batched or token-id generation requires the lower-level `sample_next_token` / `apply_chain` primitives or `TransformerNN.forward_with_cache`.

### Gaps
- I did not run the embeddings (`train_contrastive` + FAISS), `nnx.viz`, Hub `save_pretrained/from_pretrained`, `lr_finder`, surgery or bundles idioms. Their signatures were read but not executed.
- No CUDA or MPS hardware was available, so the GPU paths of idioms 8 (2:4) and 13 (FP16) are unverified here.

## Q3. Extension points: which are first-class and which force raw PyTorch?

### Takeaway
Most extension points are first-class registries or protocols keyed by `(id, version)`: model factories, optimizer factories, metrics, logits-stage codecs, components, objectives, step and eval functions, batch adapters and callbacks. They serialize only ids and config, never code. Users fall back to raw PyTorch for per-batch callback hooks (none exist), custom layers inside built-in nets (built-in nets are fixed; use `module=` or a factory), custom attention/KV-cache logic, any multi-node or sharded parallelism, and any paradigm that needs accumulation or mixed precision on top of an imperative step.

### Cited Findings
| Extension | Mechanism | Status | Evidence |
|---|---|---|---|
| Custom layer/block/model | `NNModel(module=m)` (runtime-only, `reconstructible=False`) or `register_model_factory(id, ver, fn)` + `ModelSpec` (portable: rebuilds from checkpoints, safetensors, Hub) | first-class | `src/nnx/models.py:1-35`; idiom 2 |
| Batch layout | `PositionalInputs`, `KeywordInputs(("input_ids","attention_mask"), target="labels")`, or a module's own `unpack_batch` | first-class | `src/nnx/models.py:29-34, 775-873`; `docs/quickstart-recipes.md:528-552` |
| Custom loss | (a) `Objective.__call__(ctx) -> ObjectiveResult(terms=[LossTerm(name, numerator_sum, denominator, reduction, weight)])`; the engine runs autocast → unscale → clip → step, exact for uneven microbatches; optional `check_run` and `after_update` hooks | first-class | `src/nnx/objectives.py:1-45, 82-110, 202-240`; idiom 3 |
| Custom train step | `train_step_fn(ctx: TrainStepContext) -> NNEvaluationDataPoint`; owns backward/step/AMP/accum; should call `ctx.report_update()` | first-class but "you own everything" | `src/nnx/nn/nn_model.py:1541-1596`; idiom 3 |
| Reusing step tail | `finalize_step(loss, ctx, paradigm=...)` gives NaN guard, clip, step and report, but lives in the private `nnx._step_helpers` and refuses AMP and accumulation | semi-private | `src/nnx/_step_helpers.py:275-298`; not exported by any `__init__.py` (grep) |
| Custom eval | `eval_step_fn(ctx: EvalStepContext) -> NNEvaluationDataPoint`, run under `no_grad` in eval mode | first-class | `src/nnx/nn/nn_model.py:1598-1619` |
| Custom paradigm | a new `train_step_fn` factory or `Objective` subclass. Built-in paradigm factories are plain closures (`src/nnx/paradigms/*.py`) | first-class (pattern, no base class for step factories) | `docs/concepts.md:698` |
| Custom optimizer | `register_optimizer_factory(id, ver, lambda groups, cfg: Optimizer)` + `NNOptimFactoryParams(factory=OptimizerFactorySpec(...), max_lr, weight_decay, …)`; ownership of params is validated | first-class | `src/nnx/optimizers.py:1-50, 165, 227-245`; idiom 16 |
| Custom scheduler | none: only the 5 `Schedulers` enum kinds; no factory registry for schedulers | missing (bypass via `train_step_fn` or a callback mutating `optimizer.param_groups`) | `src/nnx/nn/enum/schedulers.py:21-26, 62-124` |
| Multi-optimizer | `Trainer` + `trainer_step_fn` + `NNParamGroupSpec` scopes | first-class | `src/nnx/trainer/trainer.py:1-30, 123-134, 317-327`; idiom 14 |
| Callbacks | `Callback` with `on_train_begin/end`, `on_epoch_begin/end`, `on_optimizer_update` (objective runs only), `checkpoint_transforms()`; `ctx` exposes model, run, optimizer, idps, `should_stop`, `stop_at_update`, scheduler, `update_listeners` | first-class but coarse: no per-batch hooks | `src/nnx/nn/callbacks.py:34-66`; `src/nnx/nn/nn_model.py:6893-6937`; `docs/comparison.md:51` ("5 hooks" vs Lightning ~30); idiom 14 shows 0 `on_optimizer_update` calls for a step-function run |
| Custom metric | `register_metric(id, ver, factory, input="labels"|"probabilities"|"continuous", mode)`; accumulator protocol `update/result` (+`merge` for streaming); `MetricSpec(id, name=)`; or ad-hoc `extra_metrics={name: f(y_true,y_pred)}` | first-class | `src/nnx/monitors.py:82, 96-175, 234-262`; idiom 16 |
| Monitor-driven control | `MonitorSpec(metric, split, mode, min_delta, …)` drives BEST, plateau scheduler and `EarlyStopping(monitor=)` | first-class | `src/nnx/monitors.py:489-510` |
| Checkpointed extra state | `StatefulComponent` / `components=[...]` | first-class | `src/nnx/nn/nn_model.py:5187-5192` (docstring) |
| Data pipeline | any iterable of batches (`train_loader: Optional[Iterable[Any]]`); `NNDatasetBase` subclasses; iterable-style loaders without `len()` are tolerated (`src/nnx/nn/nn_model.py:5623`; `src/nnx/_scheduler_clock.py:260`); DDP needs map-style datasets via `distributed.train_loader` | first-class (bring your own `DataLoader`) | `src/nnx/nn/params/nn_train_params.py:261-262`; `src/nnx/nn/dataset/nn_dataset_base.py:16-28`; `src/nnx/distributed.py:70-76` |
| Logits processors | `CustomStage` + `register_logits_stage_codec`; `LogitsChain.builder()` | first-class | `src/nnx/generation/__init__.py` exports; `docs/capabilities.md:197-199` |
| Topology transforms | `TransformRecipe((lora(...), low_rank(...)))`: only `lora` and `low_rank` ops, `nn.Linear` targets only | first-class but closed set | `src/nnx/transforms.py:1-40, 208-215` |

### Inferences
- A new research method is easiest as an `Objective` subclass. Methods that need an EMA teacher, as JEPA does, can use `after_update(events)`, which `JEPAObjective` uses for its EMA (`src/nnx/objectives.py:36-45`).
- The missing per-batch callback, scheduler registry and finalize-step export are the main gaps that make users write raw PyTorch inside a `train_step_fn`.

### Gaps
- I did not test `components=` or `StatefulComponent` resume semantics hands-on.

## Q4. Built-in building blocks, optimizers, schedulers, model zoo

### Takeaway
The building blocks are deliberately small. One LLaMA-style decoder (RMSNorm, RoPE, SwiGLU, fused-QKV MHA over SDPA with an explicit float causal mask, concatenating KV cache, no GQA/MQA). One ViT (learned position embeddings, SDPA). One FFN, one CNN, a tutorial-grade MoE linear, and PyG GCN/SAGE/GAT wrappers. There are no SSM or linear-attention layers, no FlexAttention, no sliding-window attention, and no prebuilt LayerNorm-transformer encoder. Optimizers are torch's SGD, Nesterov, Adam, AMSGrad and AdamW only; Lion, Muon, SOAP and Schedule-Free are absent (any can be registered as a factory). There are five LR schedulers.

### Cited Findings
| Area | What exists | Evidence |
|---|---|---|
| Nets enum | `CONV`, `FEED_FWD`, `FEED_FWD_MOE`, `GRAPH_ATT`, `GRAPH_CONV`, `GRAPH_SAGE`, `TRANSFORMER`, `VIT` | `src/nnx/nn/enum/nets.py:15-32` |
| Decoder LM | Pre-norm RMSNorm, RoPE on Q/K, SwiGLU, bias-free, tied embeddings; scope "TinyStories-class single-GPU LM … FlashAttention v3 / tensor parallelism / multi-node … out of scope" | `src/nnx/nn/net/transformer_layers.py:1-16, 39, 71, 140`; `src/nnx/nn/params/nn_transformer_params.py:39-57` |
| Attention | `F.scaled_dot_product_attention(q,k,v, attn_mask=<float additive mask>)` when dropout=0; manual FP32-accumulating math path when attention dropout>0; `is_causal` never used | `src/nnx/nn/net/transformer_layers.py:172-228`; grep `is_causal` → no hits |
| QKV / heads | fused `w_qkv = Linear(d, 3d)`; `d_model % n_heads == 0`; MHA only, "NNx is MHA (not GQA)" | `src/nnx/nn/net/transformer_layers.py:249-260`; `src/nnx/interop/gguf/writer.py:274` |
| KV cache | `past_kv` tuples, `torch.cat` per step (no preallocated/static cache); past `max_seq_len` "the cache rebuilds every step"; CPU regression bar ≥1.2× vs no-cache for a 256-token workload | `src/nnx/nn/net/transformer_layers.py:295-317`; `docs/capabilities.md:193-196` |
| Generation | greedy/temperature/top-k/top-p/repetition penalty, stop strings, seed, `on_token` streaming, `LogitsChain`, `OrderedLogitsPipeline`; single string prompt; no beam/contrastive/constrained search, no EOS stop | `src/nnx/nn/generative_nn_model.py:89-160`; `docs/comparison.md:81-90` |
| ViT | patch conv, CLS token, learned `pos_embed` (trunc-normal init), SDPA attention, LayerNorm/RMSNorm blocks | `src/nnx/nn/net/vit_nn.py:40-81, 122, 200-205, 256` |
| Normalization | RMSNorm (transformer); LayerNorm (ViT); no BatchNorm/GroupNorm in built-in FFN | grep `LayerNorm|BatchNorm` → transformer_layers, vit_nn; `src/nnx/nn/net/feed_fwd_nn.py:16-31` |
| Positional enc. | RoPE (decoder), learned absolute (ViT), sinusoidal time embedding (diffusion) | above; `src/nnx/diffusion/nets.py:25` |
| MoE | `MoELinear(in, out, num_experts, top_k=2)`, "Tutorial-grade … Production-scale MoE (MegaBlocks block-sparse kernels, expert parallelism …)" out of scope; Switch-style load-balancing aux loss via `moe_train_step_factory(aux_loss_weight=0.01)` ; forward "iterates `top_k × num_experts` times" (clarity over throughput) | `src/nnx/nn/moe.py:1-30, 41-104` (loop: `11-14`); `src/nnx/paradigms/moe.py:54`; `src/nnx/nn/params/nn_moe_params.py:40-42` |
| SSM / linear attn | none | grep `mamba|SSM|selective_scan|linear_attention|flex_attention` → no hits |
| Conv | `ConvNN` (Conv2d stack + pool; `conv_channels`, `kernel_size=5`, `stride`, `padding`, `pool_size`) | `src/nnx/nn/net/conv_nn.py:29-49`; `src/nnx/nn/params/nn_conv_params.py:50-56` |
| Graph | PyG `GCNConv`, `SAGEConv`, `GATConv` wrappers (node level), `graph_classifier_spec` (mean/sum pool), `link_predictor_spec`; no HGT/RGCN/GraphTransformer | `src/nnx/nn/net/graph_conv_nn.py:9`; `src/nnx/nn/net/graph_att_nn.py:9`; `docs/comparison.md:103-113` |
| Diffusion net | `DiffusionMLP(input_dim, hidden_dims, time_embed_dim)` only; no UNet/DiT; DDPM ancestral sampler with T steps (no DDIM, v-pred or flow matching) | `src/nnx/diffusion/nets.py:50-78`; `src/nnx/diffusion/sampling.py:23-48`; grep `ddim|v_pred|flow match|rectified` → none; `docs/comparison.md:92-101` |
| Losses | `CROSS_ENTROPY`, `MEAN_SQUARED_ERROR`, `BINARY_CROSS_ENTROPY`, `NEGATIVE_LOG_LIKELIHOOD` | `src/nnx/nn/enum/losses.py:8-12` |
| Activations | ELU, SELU, TANH, RELU, SOFTMAX, SIGMOID, SOFTPLUS, LEAKY_RELU (no GELU/SiLU enum) | `src/nnx/nn/enum/activations.py:10-18` |
| Optimizers | `SGD`, `ADAM`, `ADAM_AMSGRAD`, `SGD_NESTEROV`, `ADAMW` → plain `torch.optim.*`, no `fused`/`foreach` kwargs passed | `src/nnx/nn/enum/optims.py:47-140`; grep `fused|foreach` in src → only update engine internals |
| Muon / Schedule-Free / Lion / SOAP | not shipped; docs suggest a registered factory (example uses "acme.lion") | `src/nnx/optimizers.py:11-25`; `docs/capabilities.md:47-51` |
| LR schedulers | `REDUCE_LR_ON_PLATEAU`, `STEP`, `COSINE_ANNEALING`, `ONE_CYCLE`, `LINEAR_WARMUP_DECAY` (LambdaLR); epoch or `optimizer_update` clock; no warmup+cosine combo, no WSD | `src/nnx/nn/enum/schedulers.py:21-26, 62-124`; `docs/capabilities.md:17-20` |
| PEFT | LoRA, DoRA, IA3, Prefix, Prompt, Adapter; all LoRA-family wrap `nn.Linear` only; no QLoRA, AdaLoRA, LoHA/LoKr/OFT/VeRA, `merge_lora` | `src/nnx/peft/lora.py:177-190`; `docs/comparison.md:66-79` |
| "Model zoo" | `nnx.models` is a registry (`ModelSpec`, `RuntimeModule`, `register_model_factory`), not pretrained weights; Hub load uses `PyTorchModelHubMixin`; "Discoverable NNx-tagged model zoo: Not shipped" | `src/nnx/models.py:1-35`; `docs/comparison.md:139-145` |

### Inferences
- Modern research methods built on GQA, sliding-window or FlexAttention masks, MLA, SSM/Mamba, DiT/UNet denoisers, flow matching, Muon, or batched KV-cached decoding need new user code: a module via `module=` or a factory, plus an `Objective`. NNx contributes the loop, persistence and evaluation, not those layers.
- Because the explicit float mask is always passed to SDPA (`transformer_layers.py:208`) instead of `is_causal=True`, the decoder cannot use the FlashAttention SDPA backend. Switching is a likely cheap win on CUDA (inferred from PyTorch SDPA kernel-selection rules; not measured here).

### Gaps
- I did not measure the attention backend actually chosen. No CUDA was available.

## Q5. Performance features present vs. missing

### Takeaway
NNx has opt-in, narrowly scoped performance features: BF16/FP16 autocast policy, gradient accumulation, `torch.compile` of the built-in FP32 forward, single-node DDP (FP32, default step only), KV cache, and torchao INT8 PTQ, QAT 8da4w and 2:4 sparsity. FSDP, DeepSpeed, multi-node, FP8, activation checkpointing, CUDA-graph control beyond compile modes, fused/foreach optimizer flags, pinned memory and bitsandbytes are all absent. Measured on CPU, the default loop runs about 15× slower per step than a raw PyTorch loop for a tiny MLP. About 89% of the default step's profiled time is per-batch scikit-learn metric computation, which makes it the clearest performance target.

### Cited Findings
| Feature | Present? | Detail / evidence |
|---|---|---|
| AMP FP16 | yes (CUDA only) | `PrecisionPolicy("fp16")`: autocast + `GradScaler`; refuses on CPU unless `fallback="fp32"` — `src/nnx/precision.py:1-33`; idiom 17 |
| BF16 | yes | CPU and CUDA cc≥8.0; autocast only, params stay fp32 — `docs/quickstart-recipes.md:22-26`; idiom 13 (`effective: bf16`) |
| FP8 / TF32 control | no | only float8 dtype names in bundle dtype map — `src/nnx/bundles.py:637-638`; TF32 is "reported (never set)" — `src/nnx/precision.py:31` |
| Precision coverage | default step, objectives, Trainer objectives, evaluate/predict | NOT `lr_finder`, diffusion sampling, or generation — `src/nnx/precision.py:28-32`; imperative paradigm steps (DPO, KD, SimCLR, …) refuse bf16/fp16 — idiom 17 |
| Gradient accumulation | yes | default step and engine (exact token/sample-weighted) — `src/nnx/objectives.py:16-24`; refused by `finalize_step` paradigm factories — `src/nnx/_step_helpers.py:291-298`; idiom 17 |
| Grad clipping | yes | L2 `grad_clip_norm` — `src/nnx/nn/params/nn_optim_params.py:183` |
| `torch.compile` | opt-in, narrow | `CompileSpec(backend="inductor", mode, fullgraph, dynamic, on_failure)`; built-in non-graph nets, FP32, default step only, not with DDP, QAT or a custom step/objective; wrapper never replaces `model.net`; "no speedup is guaranteed" — `src/nnx/compilation.py:1-56, 78, 105-109`; idioms 13, 17 |
| CUDA graphs | only through compile modes `reduce-overhead` / `max-autotune` | `src/nnx/compilation.py:78` |
| Benchmarks / profiling | yes | `benchmark_forward`, `compare_compile`, `profile_forward` (forward only, eval, no_grad) — `src/nnx/benchmarking.py:312-476` |
| DDP | single node, torchrun, FP32, default steps, one optimizer, no BatchNorm, map-style data; exact global-batch semantics; one writer rank | `src/nnx/distributed.py:1-76`; idiom 15 runs 2 CPU ranks |
| FSDP / DeepSpeed / multi-node / TP / PP | no | `src/nnx/distributed.py:70-76`; `docs/comparison.md:55-64` ("If you need multi-node, elastic or sharded training, NNx is the wrong tool today") |
| Activation checkpointing | no (model-level) | only `torch.utils.checkpoint` use is inside `ranking.py`'s loss — `src/nnx/ranking.py:57, 238` |
| Fused/foreach optimizers | not exposed | `Optims.__call__` builds `optim.Adam/AdamW/SGD` without these kwargs — `src/nnx/nn/enum/optims.py:63-140` |
| DataLoader tuning | none applied by NNx | user builds loaders; NNx only reads `num_workers` (warnings/resume) — `src/nnx/nn/nn_model.py:260-268`; grep `pin_memory` → none |
| Determinism vs speed | `set_seed` (called whenever `NNTrainParams.seed` is set) forces `cudnn.deterministic=True`, `cudnn.benchmark=False` | `src/nnx/seeding.py:72-76`; `src/nnx/nn/nn_model.py:5328-5330` |
| KV cache | yes, default-on; concatenation-based; single sequence | `src/nnx/nn/net/transformer_layers.py:295-317`; `src/nnx/nn/generative_nn_model.py:89-104` |
| Batched generation / paged KV / speculative decoding | no | `generate(prompt: str, …)` — `src/nnx/nn/generative_nn_model.py:89-92` |
| Quantization backends | torchao only: INT8 weight-only PTQ (`Int8WeightOnlyConfig`), QAT 8da4w, 2:4 semi-structured (CUDA-only kernel); no bitsandbytes, GPTQ, AWQ or FP8 | `src/nnx/quantize/ptq.py:44-60`; `src/nnx/quantize/qat.py:193-215`; `src/nnx/prune/semi_structured.py:16`; idiom 8 (2:4 fails on CPU) |
| GGUF quantization | writer `quantization="F16"` default (`SUPPORTED_QUANTIZATIONS`); NNx-only architecture `nnx_transformer`, not runnable in stock llama.cpp/Ollama | `src/nnx/interop/gguf/writer.py:137-145`; `docs/capabilities.md:205-207` |
| Native code | none | no `.c/.cpp/.cu/.pyx/.rs` in repo (find) |

**Measured loop overhead (CPU, 1 thread, 16→64→2 MLP, batch 32, 3 epochs × 100 batches; `b01_overhead.py`):**
```
3 epochs x 100 batches: NNx train() 3.77s  raw loop 0.24s  ratio 15.5x  (per step: 12.58 ms vs 0.81 ms)
```
**cProfile of the same `train()` (`b02_profile.py`; cumulative seconds, profiler-inflated):** `default_train_step` 6.15 s total. Of that, `_classification_edp_for_loss` → `classification_edp` → `NNEvaluationDataPoint.of` (sklearn `accuracy/f1/recall/precision_score` per batch) takes 5.47 s, about 89%. One `_atomic_torch_save` (LAST checkpoint) takes 2.49 s.
- Per-batch metric path: `classification_edp` calls `NNEvaluationDataPoint.of(Y=Y.cpu().numpy(), Y_hat=Y_hat.cpu().numpy())` — `src/nnx/_metrics.py:145-161`. `of()` calls `sklearn.metrics.accuracy_score/f1_score/recall_score/precision_score` — `src/nnx/nn/params/nn_evaluation_data_point.py:10, 142-173`. The default step reaches it at `src/nnx/nn/nn_model.py:1849-1877`. `NNTrainParams` has no switch to disable per-batch metrics; its documented contract is to compute `extra_metrics` per batch — `src/nnx/nn/params/nn_train_params.py:221-227`.
- Each step also syncs the loss to the host before backward (`float(train_loss.detach())` for the NaN guard) — `src/nnx/nn/nn_model.py:1623-1634`.

### Inferences
- Highest-leverage performance work, in order:
  1. Make per-batch training metrics lazy, torch-native or epoch-only. NNx already has NumPy mergeable confusion counts in `src/nnx/_confusion.py`. This should remove most of the ~15× small-model overhead.
  2. Defer the per-step loss `.item()` sync, for example with an on-device finite check.
  3. Use `is_causal=True` / FlashAttention in SDPA, add GQA, and add a static KV cache so generation can be compiled.
  4. Expose `fused=True`/`foreach` on the optimizers.
  5. Widen `compile=` to objectives, custom steps and BF16.
  6. Add FSDP2/multi-node later.
- `set_seed` silently disabling cuDNN autotuning is a speed trap for conv nets on CUDA whenever `seed=` is set.

### Gaps
- No GPU measurements. The overhead ratio on CUDA (where the sklearn cost stays CPU-side but a device sync is added) is unknown.
- The 2.49 s LAST-checkpoint save looks sandbox-filesystem-specific. I did not investigate it further.

## Q6. Known limitations, sharp edges and design constraints

### Takeaway
NNx is "Development Status :: 3 - Alpha" and deliberately conservative. It refuses unsupported feature combinations up front rather than degrading silently, so many power-feature combinations are refused: compile with a custom step, paradigm steps with accumulation or BF16, DDP with mixed precision or custom steps. Multi-process is single-node DDP only. CPU and MPS have hardware evidence. CUDA FP16/BF16 and NCCL are documented as unverified on real hardware.

### Cited Findings
- Refusals observed live (idiom 17):
```python
import copy, torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from nnx import (NNModel, GenerativeNNModel, NNParams, NNModelParams, NNTrainParams, NNOptimParams, NNTransformerParams, Nets, Losses,
                 Activations, PrecisionPolicy, CompileSpec, dpo_train_step_factory, kd_train_step_factory, set_seed)
set_seed(0)
def attempt(label, fn):
    try: fn(); print(f"[ok]      {label}")
    except Exception as e: print(f"[refused] {label}: {type(e).__name__}: {str(e).splitlines()[0][:170]}")
X = torch.randn(64, 8); y = (X[:, 0] > 0).long(); ld = DataLoader(TensorDataset(X, y), batch_size=16)
mlp = lambda: NNModel(net_params=NNParams(input_dim=8, output_dim=2, hidden_dims=[8], dropout_prob=0.0, activation=Activations.RELU),
                      params=NNModelParams(net=Nets.FEED_FWD, loss=Losses.CROSS_ENTROPY))
tp = NNTransformerParams(input_dim=16, output_dim=16, vocab_size=16, n_layers=1, d_model=16, n_heads=2, max_seq_len=16, hidden_dims=None, dropout_prob=0.0)
lm = lambda **kw: NNModel(net_params=tp, params=NNModelParams(net=Nets.TRANSFORMER, loss=Losses.CROSS_ENTROPY, **kw))
pref = DataLoader(TensorDataset(torch.randint(2, 16, (8, 4)), torch.randint(2, 16, (8, 3)), torch.randint(2, 16, (8, 3))), batch_size=4)
acc2 = NNOptimParams.builder().adam(max_lr=1e-3).accumulate_grad(2).build()
attempt("same config trained twice without overwrite_existing", lambda: [mlp().train(params=NNTrainParams(n_epochs=1, train_loader=ld, seed=11)) for _ in range(2)])
attempt("DPO step factory + accumulate_grad_batches=2", lambda: (lambda p: p.train(params=NNTrainParams(n_epochs=1, train_loader=pref, optim=acc2, overwrite_existing=True), train_step_fn=dpo_train_step_factory(copy.deepcopy(p))))(lm()))
attempt("DPO step factory + bf16 policy", lambda: (lambda p: p.train(params=NNTrainParams(n_epochs=1, train_loader=pref, overwrite_existing=True), train_step_fn=dpo_train_step_factory(copy.deepcopy(p))))(lm(precision=PrecisionPolicy("bf16"))))
attempt("KD step factory + accumulate_grad_batches=2", lambda: mlp().train(params=NNTrainParams(n_epochs=1, train_loader=ld, optim=acc2, overwrite_existing=True), train_step_fn=kd_train_step_factory(mlp())))
attempt("compile= with a module= (custom) net", lambda: NNModel(module=nn.Linear(8, 2), params=NNModelParams(loss=Losses.CROSS_ENTROPY)).train(params=NNTrainParams(n_epochs=1, train_loader=ld, overwrite_existing=True), compile=CompileSpec()))
attempt("compile= with bf16", lambda: NNModel(net_params=NNParams(input_dim=8, output_dim=2, hidden_dims=[8], dropout_prob=0.0), params=NNModelParams(net=Nets.FEED_FWD, precision=PrecisionPolicy("bf16"))).train(params=NNTrainParams(n_epochs=1, train_loader=ld, overwrite_existing=True), compile=CompileSpec()))
attempt("fp16 policy on CPU", lambda: lm(precision=PrecisionPolicy("fp16")))
attempt("GenerativeNNModel.generate without tokenizer", lambda: GenerativeNNModel(net_params=tp, params=NNModelParams(net=Nets.TRANSFORMER)).generate("hi"))
attempt("TransformerNN with d_model % n_heads != 0", lambda: NNModel(net_params=NNTransformerParams(input_dim=16, output_dim=16, vocab_size=16, n_layers=1, d_model=18, n_heads=4, max_seq_len=8, hidden_dims=None, dropout_prob=0.0), params=NNModelParams(net=Nets.TRANSFORMER)))
attempt("save_pretrained on a module= (runtime-only) model", lambda: NNModel(module=nn.Linear(8, 2), params=NNModelParams(loss=Losses.CROSS_ENTROPY)).save_pretrained("/tmp/claude-0/-home-user-NNx/11f05a29-8365-5138-9342-787fd28b7c18/scratchpad/research/inventory/work/hub_x"))
```
Output:
```
[refused] same config trained twice without overwrite_existing: FileExistsError: run 6c0278ca0863c66da5fdb49b2e0bd015 already exists; set overwrite_existing=True or provide a distinct data_id to preserve the existing history
[refused] DPO step factory + accumulate_grad_batches=2: ValueError: dpo train_step_fn does not support gradient accumulation (NNOptimParams.accumulate_grad_batches=2). Set accumulate_grad_batches=1, or write a custom train_step_fn.
[refused] DPO step factory + bf16 policy: PrecisionUnsupportedError: dpo_train_step_factory.<locals>.step runs in full precision only (an imperative paradigm step built on finalize_step does not apply the bf16 policy); train it in fp32, or
[refused] KD step factory + accumulate_grad_batches=2: ValueError: distillation train_step_fn does not support gradient accumulation (NNOptimParams.accumulate_grad_batches=2). Set accumulate_grad_batches=1, or write a custom train_step_f
[refused] compile= with a module= (custom) net: ValueError: compile= covers the built-in non-graph nets only, got RuntimeModule(module='torch.nn.modules.linear.Linear', topology='1960982f023623376ac993c61c56ed65')
[refused] compile= with bf16: ValueError: compile= covers full-precision (fp32) forwards only; this run trains in bf16
[refused] fp16 policy on CPU: PrecisionUnsupportedError: fp16 runs as float16 autocast with a GradScaler on CUDA only; this device is 'cpu'. Use PrecisionPolicy('fp16', fallback='fp32') to train in full precision instead, or an
[refused] GenerativeNNModel.generate without tokenizer: ValueError: GenerativeNNModel.generate requires a tokenizer. Construct with `GenerativeNNModel(..., tokenizer=NNTokenizerParams.of(tk, path))`.
[refused] TransformerNN with d_model % n_heads != 0: ValueError: d_model=18 must be divisible by n_heads=4
[refused] save_pretrained on a module= (runtime-only) model: MissingModelFactoryError: save_pretrained needs a rebuildable module, but runtime:torch.nn.modules.linear.Linear is runtime-only (reconstructible=False); register a model factory (nnx.models.regis
```
- Device support: `Devices.CPU`, `MPS`, `CUDA` (`src/nnx/nn/enum/devices.py:8-11`). `Devices.get()` picks MPS > CUDA > CPU (`docs/quickstart.md:62`). Hardware evidence: CPU is tested in CI. MPS is "Verified on an MPS device" via a self-hosted Mac job (`docs/external-contracts.md:66`; `.github/workflows/mps.yml:28-30, 97-99`). CUDA FP16/BF16 is "**Unverified** — control-flow coverage, not hardware execution" (`docs/external-contracts.md:65, 68-78`). DDP+NCCL two-GPU (TC-11) and CUDA FP16 (TC-06) are composition rows with CUDA-only evidence tests (`docs/feature-composition.md:25, 29-30`).
- Torch floor `torch>=2.4` (`pyproject.toml:88`). 2.3 fails because of `torch.is_autocast_enabled(device_type)`, SDPA float-mask dtype rules and `weights_only` sidecar loading (`docs/external-contracts.md:62`). The floor lane runs torch 2.4.1 / torchvision 0.19.1 on Python 3.11 (`docs/external-contracts.md:60`).
- Single process by default: `ExperimentPlan.fit`, `nnx.search.search`, `Trainer.train` and `NNModel.train` without `distributed=DDP()` "train in one process and refuse a group of more than one rank" (`src/nnx/distributed.py:73-76`; `src/nnx/search.py:562`). DDP excludes "multi-node or elastic runs, FSDP / DeepSpeed, mixed precision, `compile=`, custom steps or objectives, history journals, graph neighbour sampling" and BatchNorm (`src/nnx/distributed.py:70-76`; `docs/comparison.md:215-224`).
- Paradigm step factories built on `finalize_step` (kd, feature_kd, simclr, mixup, cutmix, moe, jepa, dpo, diffusion, text-contrastive) do not support AMP or gradient accumulation (`src/nnx/_step_helpers.py:275-298`; `docs/concepts.md:698`). JEPA and diffusion have objective twins that do (`docs/quickstart-recipes.md:779-783`).
- The SimCLR sharp edge: a labeled `(X, Y)` batch is read as `(view1, view2)` (`src/nnx/paradigms/contrastive.py:117-121`).
- DPO needs a frozen `NNModel` reference outside the policy, right-padded `(prompt, chosen, rejected)` LongTensors, and a dedicated pad id (`src/nnx/paradigms/dpo.py:48-110`). No attention mask reaches `TransformerNN` (`src/nnx/lm_tasks.py:34-41`).
- `GenerativeNNModel` accepts only built-in `Nets.TRANSFORMER`, not registered or runtime modules (`src/nnx/nn/generative_nn_model.py:53-58`).
- Runtime-only `module=` models cannot `save_pretrained`, be bundled, or carry a `TransformRecipe` (`src/nnx/models.py:20-28`; `src/nnx/transforms.py:9-11`; idiom 17).
- Content-addressed runs land in `./runs/<id>` relative to the CWD. A repeated config needs `overwrite_existing=True` or a `data_id`/`salt` (`docs/quickstart.md:53`; `src/nnx/nn/nn_model.py:5183-5186`).
- `on_optimizer_update` fires only for objective runs (`src/nnx/nn/callbacks.py:60-66`; idiom 14).
- API inconsistency met in idiom 11: `ChoiceResult.top` is a property but `ChoiceResult.probabilities()` is a method (`src/nnx/decisions/schema.py:337-341`). `nnx.search.FloatParam`/`IntParam` are keyword-only dataclasses (idiom 10 first attempt raised `TypeError` on positional args).
- Scope statements in the docs themselves: diffusion is "teaching/research-scoped" (`docs/comparison.md:101`). The decoder is "TinyStories-class single-GPU LM, not a production inference path" (`src/nnx/nn/net/transformer_layers.py:13-15`). MoE is "Tutorial-grade" (`src/nnx/nn/moe.py:11-16`). GGUF is "experimental", and stock llama.cpp/Ollama/LM Studio cannot run it (`docs/capabilities.md:205-207`).
- Optional dependencies are import-guarded. A missing extra raises an ImportError naming it (`src/nnx/__init__.py:264-298`; `docs/external-contracts.md:22`).

### Inferences
- When porting research code, expect to replace imperative paradigm factories with `Objective` implementations whenever the original uses AMP or accumulation, which most modern LM, DPO and contrastive recipes do.
- The refusal-first design is a strength for reproducibility claims and a friction point for performance-oriented users: every new performance feature needs explicit composition rules and tests (`docs/feature-composition.md`).

### Gaps
- No Windows evidence was found in CI. I did not check whether Windows is supported.

## Q7. Packaging, CI matrix, tests

### Takeaway
NNx is a pure-Python setuptools package with Python ≥3.11 and torch ≥2.4. The core depends on numpy, pandas, scikit-learn, prettytable, pyyaml, tqdm and filelock. Every domain (vision, graph, plots, viz, quantize, hub, embeddings, lm, gguf-write, onnx*, optuna, jev, tensorboard, wandb) is an opt-in extra. CI covers Python 3.11–3.14 on Linux CPU with all extras, plus floor-deps, installed-profile, export-conformance, feature-composition and self-hosted MPS lanes. There is no CUDA lane. The suite collects 7,847 tests.

### Cited Findings
- Build backend: `setuptools.build_meta`, `setuptools==84.2.1` (`pyproject.toml:3-4`). Version `0.5.0`, managed by release-please (`pyproject.toml:21`). `requires-python = ">=3.11"` (`pyproject.toml:29`). Classifiers list 3.11–3.14 and "Development Status :: 3 - Alpha" (`pyproject.toml:69`). Ships `py.typed` (`pyproject.toml:216-220`).
- Core deps: `torch>=2.4, numpy>=1.24, pandas>=2.0, scikit-learn>=1.3, prettytable>=3.9, pyyaml>=6.0, tqdm>=4.66, filelock>=3.13` (`pyproject.toml:79-96`).
- Extras: `vision` (torchvision≥0.19), `graph` (torch_geometric≥2.4), `plots` (plotly), `domains`, `dev`, `tensorboard`, `notebook`, `wandb`, `onnx`, `onnx-dynamo` (+onnxscript), `onnx-runtime` (onnxruntime≥1.18), `viz` (torchinfo, captum, plotly), `viz-interactive` (netron), `quantize` (torchao≥0.17), `hub` (safetensors, huggingface_hub≥1.4), `embeddings` (faiss-cpu, sentence-transformers), `lm` (tokenizers, datasets), `gguf-write` (gguf≥0.19), `jev` (typesafe-sdk), `optuna` (optuna≥4,<6), `docs` (`pyproject.toml:103-205`).
- No compiled or native code: no C/C++/CUDA/Cython/Rust sources in the repo.
- CI (`.github/workflows/ci.yml`):
  - `lint-and-test` matrix Python 3.11/3.12/3.13/3.14 on `ubuntu-26.04`: `uv sync --frozen --all-extras`, ruff, ruff-format, pyright `--warnings`, `pytest -n logical --dist loadgroup` (coverage on 3.11), mkdocs `--strict` (`ci.yml:23-102`).
  - `feature-composition` (`ci.yml:112-152`).
  - `export-conformance` (ONNX Runtime CPU, must not skip) (`ci.yml:154-247`).
  - `installed-profiles`: wheel and sdist per extra profile on the floor and current torch (`ci.yml:249-351`).
  - `floor-deps`: torch 2.4.1, Python 3.11 (`ci.yml:352-413`).
  - Other workflows: `mps.yml` (self-hosted Apple silicon plus a hosted Linux gate that must fail), `docs.yml`, `security.yml`, `release.yml`, `release-please.yml`.
  - All CI runs on CPU; no CUDA runner is defined (grep of the workflows; `docs/external-contracts.md:65`).
- Tests: 194 `tests/test_*.py` files and 4,540 `def test_` functions. `pytest --collect-only` collects **7,847 tests in 36 s** (all extras installed). The floor lane historically ran "1714 passed, 70 skipped" for the core suite (`docs/external-contracts.md:60`).
- Examples: 57 example scripts (`examples/`), 26 numbered (01–26) plus offline workflows. Docs: `docs/api.md` is 18,758 lines and `docs/concepts.md` is 3,879 lines.

### Inferences
- With all extras the install footprint is large (sentence-transformers, faiss, torch_geometric, optuna and onnxruntime). The core install, however, is light and torch-only on the ML side, which suits an "NNx replaces research code" story where users add extras per method.
- With no CUDA CI lane, every GPU-performance improvement would need a new evidence lane, self-hosted like the MPS one, to meet the project's own evidence bar (`docs/feature-composition.md`).

### Gaps
- I did not run the full test suite (collection only). The pass/fail state at 5235014f in this environment is unverified.
- I did not open `docs.yml`, `security.yml` or the release workflows beyond their names.
