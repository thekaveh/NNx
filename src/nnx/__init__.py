"""nnx — lightweight PyTorch training / eval / visualization toolkit.

The core lives under `nnx.nn` (model, params, datasets, enums, nets,
callbacks); feature subpackages and modules such as `nnx.paradigms`,
`nnx.peft`, `nnx.calibration` and `nnx.distributed` sit beside it (see
`__all__`). The curated re-exports below give a flat surface for the most
common imports without forbidding the deep paths existing notebook code
relies on.
"""

from __future__ import annotations

from importlib import import_module as _import_module

# Underscore-aliased so neither symbol leaks into `nnx.*`: they are
# implementation details of the `__version__` lookup, not public nnx API.
from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
from importlib.metadata import version as _version
from typing import TYPE_CHECKING, Any

from . import _optional

try:
    __version__ = _version("thekaveh-nnx")
except _PackageNotFoundError:
    # Editable install before metadata exists, or run from the source tree
    # without installation. release-please updates this line through its
    # marker on every release; never edit the version by hand.
    __version__ = "0.5.0"  # x-release-please-version

from . import (
    abstention,
    benchmarking,
    bundles,
    calibration,
    capture,
    comparison,
    compilation,
    components,
    conformal,
    data_splits,
    distributed,
    ema,
    embeddings,
    graph_tasks,
    history,
    interop,
    link_tasks,
    lm_tasks,
    loggers,
    losses,
    merge,
    models,
    monitors,
    objectives,
    optimizers,
    plans,
    precision,
    prediction,
    preprocessing,
    provenance,
    prune,
    ranking,
    reference_models,
    result,
    search,
    streaming,
    tasks,
    transforms,
    viz,
)
from .compilation import CompileFailed, CompileRecord, CompileSpec
from .components import ComponentRegistry, ComponentRestoreError, ComponentSpec, ResumeStatus, StatefulComponent
from .diffusion import (
    DiffusionMLP,
    DiffusionObjective,
    FlowMatchingObjective,
    NoiseSchedule,
    NoiseSchedulers,
    TimeSampler,
    diffusion_objective,
    diffusion_train_step_factory,
    flow_matching_objective,
    ode_sample,
    sample,
)
from .ema import EMACallback, EMATeacher, MomentumSchedule

# Lower-level NNModel.train compatible factory for the embeddings path,
# promoted alongside the other 10 *_train_step_factory functions for
# uniform `nnx.<TAB>` discoverability. High-level `train_contrastive`
# and FAISS export stay under `nnx.embeddings.*` to keep the top-level
# surface focused on the train-step entry points users will most often
# reach for.
from .embeddings import text_contrastive_train_step_factory
from .finetune import (
    LoadPretrainedResult,
    NNParamGroupSpec,
    freeze,
    frozen,
    load_pretrained,
    unfreeze,
)

# LogitsProcessor chain — pure-torch, no optional deps; always available.
from .generation import (
    CustomStage,
    LogitsChain,
    LogitsChainBuilder,
    LogitsProcessor,
    LogitsStage,
    LogitsStageCodec,
    OrderedLogitsPipeline,
    RepetitionPenalty,
    SampleBatch,
    TemperatureScaling,
    TopKFilter,
    TopPFilter,
    apply_chain,
    register_logits_stage_codec,
    registered_logits_stage_codecs,
    sample_next_token,
    sample_next_tokens,
    unregister_logits_stage_codec,
)
from .loggers import CSVLogger, MLflowLogger
from .lr_finder import LRFinderResult, lr_finder
from .models import (
    KeywordInputs,
    MissingModelFactoryError,
    ModelSpec,
    PositionalInputs,
    RuntimeModule,
    register_model_factory,
    registered_model_factories,
    unregister_model_factory,
)
from .monitors import (
    MetricSpec,
    MonitorRecord,
    MonitorSpec,
    MonitorUnavailableError,
    register_metric,
    registered_metrics,
    unregister_metric,
)
from .nn.callbacks import (
    Callback,
    EarlyStopping,
    Logger,
    LRMonitor,
    ModelCheckpoint,
    TensorBoardCallback,
    WandbCallback,
)
from .nn.dataset.nn_dataset_base import NNDatasetBase
from .nn.dataset.nn_preference_dataset import NNPreferenceDataset, NNUnpairedPreferenceDataset
from .nn.dataset.nn_tabular_dataset import NNTabularDataset
from .nn.enum.activations import Activations
from .nn.enum.checkpoints import Checkpoints
from .nn.enum.devices import Devices
from .nn.enum.losses import Losses
from .nn.enum.nets import Nets
from .nn.enum.optims import Optims
from .nn.enum.schedulers import Schedulers
from .nn.generative_nn_model import GenerativeNNModel
from .nn.moe import MoELinear
from .nn.net.conv_nn import ConvNN
from .nn.net.feed_fwd_moe_nn import FeedFwdMoENN
from .nn.net.feed_fwd_nn import FeedFwdNN
from .nn.net.graph_nn_base import GraphNNBase
from .nn.net.transformer_layers import StaticKVCache
from .nn.net.transformer_nn import TransformerNN
from .nn.net.vit_nn import ViTBlock, ViTNN
from .nn.nn_model import (
    EvalStepContext,
    EvalStepFn,
    NNModel,
    PredictResult,
    TrainStepContext,
    TrainStepFn,
    default_train_step,
)
from .nn.params.nn_checkpoint import NNCheckpoint, NNCheckpointTransform, ResumePointError
from .nn.params.nn_conv_params import NNConvParams
from .nn.params.nn_evaluation_data_point import NNEvaluationDataPoint
from .nn.params.nn_iteration_data_point import NNIterationDataPoint
from .nn.params.nn_model_params import NNModelParams
from .nn.params.nn_moe_params import NNMoEParams
from .nn.params.nn_optim_params import NNOptimParams
from .nn.params.nn_optim_params_builder import NNOptimParamsBuilder
from .nn.params.nn_params import NNParams
from .nn.params.nn_run import NNRun, RunExistsError
from .nn.params.nn_scheduler_params import NNSchedulerParams
from .nn.params.nn_scheduler_params_builder import NNSchedulerParamsBuilder

# The tokenizer module guards its optional dependency internally, so these
# exports remain callable and raise a targeted installation error when used
# without the `lm` extra.
from .nn.params.nn_tokenizer_params import NNTokenizerParams, train_bpe
from .nn.params.nn_train_params import NNTrainParams
from .nn.params.nn_transformer_params import NNTransformerParams
from .nn.params.nn_transformer_params_builder import NNTransformerParamsBuilder
from .nn.params.nn_vit_params import NNViTParams
from .objectives import (
    KDObjective,
    LossTerm,
    Objective,
    ObjectiveContext,
    ObjectiveResult,
    StochasticObjective,
    SupervisedObjective,
    UpdateEvent,
    kd_objective,
    supervised_objective,
)
from .optimizers import (
    NNOptimFactoryParams,
    OptimizerFactorySpec,
    build_optimizer,
    register_optimizer_factory,
    registered_optimizer_factories,
    unregister_optimizer_factory,
)
from .paradigms import (
    DPO_LOSS_TYPES,
    DPOObjective,
    GRPOObjective,
    JEPAObjective,
    JEPAPredictor,
    JEPATrainStep,
    KTOObjective,
    LeJEPAObjective,
    LogitScaleBias,
    OnPolicyDistillObjective,
    SigLIPObjective,
    SIGReg,
    born_again_train,
    build_target_encoder,
    cutmix_train_step_factory,
    dpo_objective,
    dpo_train_step_factory,
    feature_kd_train_step_factory,
    grpo_objective,
    jepa_objective,
    jepa_train_step_factory,
    kd_train_step_factory,
    kto_objective,
    lejepa_objective,
    mixup_train_step_factory,
    moe_train_step_factory,
    nt_xent_loss,
    onpolicy_distill_objective,
    random_block_mask,
    response_logprobs,
    siglip_objective,
    sigmoid_contrastive_loss,
    simclr_train_step_factory,
    update_ema,
)
from .peft import (
    AdapterLayer,
    DoRALinear,
    IA3Linear,
    LoRALinear,
    PrefixTuner,
    PromptTuner,
    apply_dora_to,
    apply_ia3_to,
    apply_lora_to,
    disable_adapters,
    load_ia3_weights,
    load_lora_weights,
    load_prefix_weights,
    load_prompt_weights,
    merge_lora,
    save_ia3_weights,
    save_lora_weights,
    save_prefix_weights,
    save_prompt_weights,
    unmerge_lora,
)
from .plans import ExperimentPlan, FitResult
from .precision import PrecisionPolicy, PrecisionUnsupportedError, ResolvedPrecision, precision_support
from .prediction import (
    PredictionResult,
    PredictionValidationError,
    ProbabilitySpec,
    QuantilePrediction,
    prediction_from_logits,
)
from .quantize import QATLifecycleCallback, qat_train_step_factory, quantize_int8
from .reference_models import FrozenModel, freeze_reference
from .seeding import dataloader_worker_init_fn, env_snapshot, set_seed
from .streaming import MetricSnapshot, PredictionBatch, PredictionStream, StreamingMetrics, streaming_eval_step
from .surgery import (
    deepen,
    drop_layer,
    expand_embedding,
    low_rank_factorize,
    widen,
)
from .tasks import TaskAdapter, TaskMetricAccumulator, TaskSpec, TaskValidationError, task_adapter
from .trainer import NNTrainerParams, Trainer, TrainerStepContext, TrainerStepFn
from .trainer.params_builder import NNTrainerParamsBuilder
from .utils import Utils
from .vis_utils import VisUtils

# Domain names that need an extra (FEAT-031): resolved on first access, so a
# bare `import nnx` loads neither torch_geometric nor torchvision. Using one
# without its extra raises an ImportError naming it.
_LAZY_DOMAIN_NAMES = {
    "NNDataset": (".nn.dataset.nn_dataset", "torchvision"),
    "NNGraphDataset": (".nn.dataset.nn_graph_dataset", "torch_geometric"),
    "GraphAttNN": (".nn.net.graph_att_nn", "torch_geometric"),
    "GraphConvNN": (".nn.net.graph_conv_nn", "torch_geometric"),
    "GraphSageNN": (".nn.net.graph_sage_nn", "torch_geometric"),
}

# Submodules served on first access (FEAT-059): a bare `import nnx` loads
# neither nnx.decisions nor nnx.export_conformance. Neither needs an extra.
_LAZY_SUBMODULES = frozenset({"decisions", "export_conformance"})

if TYPE_CHECKING:
    from . import decisions, export_conformance
    from .nn.dataset.nn_dataset import NNDataset
    from .nn.dataset.nn_graph_dataset import NNGraphDataset
    from .nn.net.graph_att_nn import GraphAttNN
    from .nn.net.graph_conv_nn import GraphConvNN
    from .nn.net.graph_sage_nn import GraphSageNN


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        module = _import_module(f".{name}", __name__)
        globals()[name] = module  # resolved once
        return module
    entry = _LAZY_DOMAIN_NAMES.get(name)
    if entry is None:
        raise AttributeError(f"module 'nnx' has no attribute {name!r}")
    value = getattr(_import_module(entry[0], __name__), name)
    globals()[name] = value  # resolved once
    return value


def __dir__() -> list[str]:
    # Only names usable here: pydoc / inspect.getmembers call getattr on
    # every listed name and tolerate only AttributeError.
    usable = {name for name, (_, package) in _LAZY_DOMAIN_NAMES.items() if _optional.available(package)}
    return sorted(set(globals()) | usable | _LAZY_SUBMODULES)


__all__ = [
    # Orchestration
    "NNModel",
    "PredictResult",
    # Probability-aware prediction (opt-in; PredictResult is unchanged)
    "prediction",
    "ProbabilitySpec",
    "PredictionResult",
    "PredictionValidationError",
    "QuantilePrediction",
    "prediction_from_logits",
    # Checkpointable component state and resume status (FEAT-005)
    "components",
    "monitors",
    # Objectives over the shared update engine (FEAT-004)
    "objectives",
    "Objective",
    "ObjectiveContext",
    "ObjectiveResult",
    "StochasticObjective",
    "LossTerm",
    "UpdateEvent",
    "SupervisedObjective",
    "KDObjective",
    "supervised_objective",
    "kd_objective",
    "MetricSpec",
    "MonitorSpec",
    "MonitorRecord",
    "MonitorUnavailableError",
    "register_metric",
    "unregister_metric",
    "registered_metrics",
    "ComponentSpec",
    "ComponentRegistry",
    "ComponentRestoreError",
    "StatefulComponent",
    "ResumeStatus",
    # Frozen reference models saved once per run (FEAT-185)
    "reference_models",
    "FrozenModel",
    "freeze_reference",
    # Execution precision (opt-in via NNModelParams(precision=...); FEAT-028)
    "precision",
    "PrecisionPolicy",
    "ResolvedPrecision",
    "PrecisionUnsupportedError",
    "precision_support",
    # Opt-in torch.compile of the FP32 or BF16 forward of the built-in step or an objective
    # (train(compile=...); FEAT-029, FEAT-152)
    "compilation",
    "CompileSpec",
    "CompileRecord",
    "CompileFailed",
    # Bounded forward benchmarks and profiling (FEAT-029)
    "benchmarking",
    # Labelled ONNX export conformance records
    "export_conformance",
    # Single-node DDP under torchrun (train(distributed=...); FEAT-030)
    "distributed",
    # Budgeted experiment search through Optuna (the `optuna` extra; FEAT-033)
    "search",
    # Task adapters (opt-in via NNModelParams(task=...); FEAT-002)
    "tasks",
    "TaskSpec",
    "TaskAdapter",
    "TaskMetricAccumulator",
    "TaskValidationError",
    "task_adapter",
    # Pinball loss for quantile tasks (FEAT-205)
    "losses",
    "TrainStepContext",
    "TrainStepFn",
    "EvalStepContext",
    "EvalStepFn",
    "default_train_step",
    # Callbacks
    "Callback",
    "EarlyStopping",
    "LRMonitor",
    "ModelCheckpoint",
    "TensorBoardCallback",
    "WandbCallback",
    "Logger",
    "CSVLogger",
    "MLflowLogger",
    "EMACallback",
    # Params
    "NNParams",
    "NNConvParams",
    "NNMoEParams",
    "NNRun",
    "RunExistsError",
    "NNCheckpoint",
    "ResumePointError",
    "NNCheckpointTransform",
    "NNModelParams",
    "NNTrainParams",
    "NNOptimParams",
    "NNOptimParamsBuilder",
    "NNOptimFactoryParams",
    "NNSchedulerParams",
    "NNSchedulerParamsBuilder",
    "NNIterationDataPoint",
    "NNEvaluationDataPoint",
    # Enums
    "Activations",
    "Checkpoints",
    "Devices",
    "Losses",
    "Nets",
    "Optims",
    "Schedulers",
    # Networks
    "FeedFwdNN",
    "FeedFwdMoENN",
    "ConvNN",
    "GraphNNBase",
    "GraphConvNN",
    "GraphSageNN",
    "GraphAttNN",
    # Decoder-only transformer / LM path
    "generation",
    "TransformerNN",
    "StaticKVCache",
    "NNTransformerParams",
    "NNTransformerParamsBuilder",
    "NNTokenizerParams",
    "GenerativeNNModel",
    "train_bpe",
    "LogitsChain",
    "LogitsChainBuilder",
    "LogitsProcessor",
    "TemperatureScaling",
    "TopKFilter",
    "TopPFilter",
    "RepetitionPenalty",
    "apply_chain",
    "sample_next_token",
    "sample_next_tokens",
    "SampleBatch",
    # Ordered logits pipelines (FEAT-037)
    "OrderedLogitsPipeline",
    "LogitsStage",
    "CustomStage",
    "LogitsStageCodec",
    "register_logits_stage_codec",
    "unregister_logits_stage_codec",
    "registered_logits_stage_codecs",
    # Datasets
    "NNDataset",
    "NNGraphDataset",
    "NNTabularDataset",
    "NNDatasetBase",
    "NNPreferenceDataset",
    "NNUnpairedPreferenceDataset",
    # Helpers
    "Utils",
    "VisUtils",
    "viz",
    # Fine-tuning
    "finetune",
    "freeze",
    "unfreeze",
    "frozen",
    "load_pretrained",
    "LoadPretrainedResult",
    "NNParamGroupSpec",
    # Provider-neutral typed decisions (FEAT-009)
    "decisions",
    # Opt-in Result at fallible boundaries (FEAT-025)
    "result",
    # Versioned experiment provenance manifests (FEAT-019)
    "provenance",
    # Reproducible group, time and stratified splits (FEAT-017)
    "data_splits",
    # Train-fitted preprocessing and split transforms (FEAT-018)
    "preprocessing",
    # Fitted classifier calibration (FEAT-007)
    "calibration",
    # Activation statistics over named Linears (FEAT-194)
    "capture",
    # Abstention policies and risk-coverage evaluation (FEAT-008)
    "abstention",
    # Split-conformal prediction sets (FEAT-201)
    "conformal",
    # Portable, data-only run bundles (FEAT-015)
    "bundles",
    # Bounded training history with an append journal (FEAT-036)
    "history",
    # Replayable model transformation recipes (FEAT-016)
    "transforms",
    # Multi-seed experiment summaries and paired comparisons (FEAT-032)
    "comparison",
    # Immutable fluent experiment plans (FEAT-012)
    "plans",
    "ExperimentPlan",
    "FitResult",
    # Graph-level classification with explicit pooling and graph ids (FEAT-026)
    "graph_tasks",
    # Leakage-aware link and edge prediction (FEAT-027)
    "link_tasks",
    # Streaming prediction and mergeable metrics (FEAT-020)
    "streaming",
    "PredictionStream",
    "PredictionBatch",
    "StreamingMetrics",
    "MetricSnapshot",
    "streaming_eval_step",
    # Causal language-model task with token-weighted evaluation (FEAT-034)
    "lm_tasks",
    # Experiment loggers: the Logger base and CSVLogger (FEAT-161)
    "loggers",
    # Exponential moving averages of weights: EMA callback and teacher (FEAT-160)
    "ema",
    "EMATeacher",
    "MomentumSchedule",
    # Query-grouped ranking and retrieval evaluation (FEAT-035)
    "ranking",
    # Arbitrary modules and registered model factories (FEAT-006)
    "models",
    "ModelSpec",
    "RuntimeModule",
    "MissingModelFactoryError",
    "PositionalInputs",
    "KeywordInputs",
    "register_model_factory",
    "registered_model_factories",
    "unregister_model_factory",
    # Optimizer construction + registered factories
    "optimizers",
    "OptimizerFactorySpec",
    "build_optimizer",
    "register_optimizer_factory",
    "registered_optimizer_factories",
    "unregister_optimizer_factory",
    # Multi-optimizer Trainer
    "trainer",
    "Trainer",
    "TrainerStepContext",
    "TrainerStepFn",
    "NNTrainerParams",
    "NNTrainerParamsBuilder",
    # Diffusion
    "diffusion",
    "DiffusionMLP",
    "NoiseSchedule",
    "NoiseSchedulers",
    "diffusion_train_step_factory",
    "diffusion_objective",
    "DiffusionObjective",
    "flow_matching_objective",
    "FlowMatchingObjective",
    "TimeSampler",
    "ode_sample",
    "sample",
    # Training paradigms
    "paradigms",
    "kd_train_step_factory",
    "feature_kd_train_step_factory",
    "born_again_train",
    "simclr_train_step_factory",
    "nt_xent_loss",
    "sigmoid_contrastive_loss",
    "siglip_objective",
    "SigLIPObjective",
    "LogitScaleBias",
    "mixup_train_step_factory",
    "cutmix_train_step_factory",
    # I-JEPA (joint embedding predictive architecture)
    "jepa_train_step_factory",
    "jepa_objective",
    "JEPAObjective",
    "build_target_encoder",
    "update_ema",
    "random_block_mask",
    "JEPAPredictor",
    "JEPATrainStep",
    "ViTNN",
    "NNViTParams",
    "ViTBlock",
    "dpo_train_step_factory",
    # LeJEPA (multi-view invariance + SIGReg)
    "lejepa_objective",
    "LeJEPAObjective",
    "SIGReg",
    # On-policy RL (GRPO family) and on-policy distillation
    "grpo_objective",
    "GRPOObjective",
    "onpolicy_distill_objective",
    "OnPolicyDistillObjective",
    "response_logprobs",
    "DPOObjective",
    "dpo_objective",
    "DPO_LOSS_TYPES",
    "KTOObjective",
    "kto_objective",
    # Mixture-of-Experts
    "MoELinear",
    "moe_train_step_factory",
    # PEFT (LoRA + DoRA + IA3 + Prefix + Prompt + adapters)
    "peft",
    "LoRALinear",
    "apply_lora_to",
    "save_lora_weights",
    "load_lora_weights",
    "merge_lora",
    "unmerge_lora",
    "disable_adapters",
    "DoRALinear",
    "apply_dora_to",
    "IA3Linear",
    "apply_ia3_to",
    "save_ia3_weights",
    "load_ia3_weights",
    "PrefixTuner",
    "save_prefix_weights",
    "load_prefix_weights",
    "PromptTuner",
    "save_prompt_weights",
    "load_prompt_weights",
    "AdapterLayer",
    # Quantization (PTQ INT8 weight-only + QAT 8da4w via torchao)
    "quantize",
    "quantize_int8",
    "qat_train_step_factory",
    "QATLifecycleCallback",
    # Pruning (magnitude unstructured + 2:4 semi-structured)
    "prune",
    # Model merging: task arithmetic, TIES and DARE (FEAT-200)
    "merge",
    # Surgery (Net2Net + drop + low-rank + embedding)
    "surgery",
    "widen",
    "deepen",
    "drop_layer",
    "low_rank_factorize",
    "expand_embedding",
    # Embeddings (contrastive trainer + FAISS export)
    "embeddings",
    "text_contrastive_train_step_factory",
    # Interop (safetensors + experimental GGUF; bound so README's
    # `nnx.interop.write_gguf(...)` works after a plain `import nnx`)
    "interop",
    # Reproducibility
    "set_seed",
    "dataloader_worker_init_fn",
    "env_snapshot",
    "lr_finder",
    "LRFinderResult",
    # Metadata
    "__version__",
]

# `from nnx import *` exports a domain name only when its extra is installed.
if not _optional.available("torchvision"):
    __all__.remove("NNDataset")
if not _optional.available("torch_geometric"):
    __all__.remove("NNGraphDataset")
    __all__.remove("GraphAttNN")
    __all__.remove("GraphConvNN")
    __all__.remove("GraphSageNN")
