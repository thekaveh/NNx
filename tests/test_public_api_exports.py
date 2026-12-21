"""Regression tests for the curated public import facade."""

from __future__ import annotations

import collections
import functools
import importlib
import re
import types

import nnx
from tests._repo_files import repo_file


def test_core_public_exports_are_available_from_top_level():
    names = [
        "Activations",
        "Devices",
        "ConvNN",
        "FeedFwdNN",
        "FeedFwdMoENN",
        "StaticKVCache",
        "Losses",
        "NNModel",
        "NNModelParams",
        "NNConvParams",
        "NNMoEParams",
        "NNOptimFactoryParams",
        "NNOptimParams",
        "NNParams",
        "NNRun",
        "PredictionResult",
        "PredictionValidationError",
        "ProbabilitySpec",
        "QuantilePrediction",
        "NNSchedulerParams",
        "NNTrainParams",
        "Nets",
        "OptimizerFactorySpec",
        "Optims",
        "Schedulers",
        "Trainer",
        "Utils",
        "VisUtils",
        "build_optimizer",
        "default_train_step",
        "drop_layer",
        "freeze",
        "lr_finder",
        "prediction_from_logits",
        "register_optimizer_factory",
        "registered_optimizer_factories",
        "sample_next_token",
        "sample_next_tokens",
        "SampleBatch",
        "set_seed",
        "unregister_optimizer_factory",
        "widen",
    ]

    missing = [name for name in names if name not in nnx.__all__ or getattr(nnx, name, None) is None]
    assert missing == []


def test_specialized_public_facades_are_available_from_top_level():
    facades = [
        "abstention",
        "benchmarking",
        "bundles",
        "capture",
        "calibration",
        "comparison",
        "compilation",
        "conformal",
        "data_splits",
        "decisions",
        "distributed",
        "ema",
        "diffusion",
        "embeddings",
        "export_conformance",
        "finetune",
        "generation",
        "graph_tasks",
        "history",
        "interop",
        "link_tasks",
        "lm_tasks",
        "loggers",
        "losses",
        "merge",
        "optimizers",
        "paradigms",
        "plans",
        "prediction",
        "preprocessing",
        "provenance",
        "peft",
        "prune",
        "ranking",
        "quantize",
        "result",
        "search",
        "streaming",
        "surgery",
        "trainer",
        "transforms",
        "viz",
    ]

    missing = [name for name in facades if name not in nnx.__all__ or getattr(nnx, name, None) is None]
    assert missing == []


def test_decision_api_is_public_and_complete():
    from nnx import decisions

    expected = {
        "Choice",
        "Boolean",
        "Score",
        "Option",
        "ChoiceResult",
        "BooleanResult",
        "ScoreResult",
        "Capabilities",
        "DecisionProvider",
        "FixedHeadProvider",
        "validate_response",
        "UnsupportedCapability",
        "InvalidDecisionRequest",
        "InvalidDecisionResponse",
        "ProviderFailure",
    }
    assert expected <= set(decisions.__all__)
    assert all(getattr(decisions, name, None) is not None for name in decisions.__all__)


def test_data_splits_api_is_public_and_complete():
    from nnx import data_splits

    assert {"plan_split", "SplitManifest", "SplitIndices", "SplitError", "FORMAT"} <= set(data_splits.__all__)
    assert all(getattr(data_splits, name, None) is not None for name in data_splits.__all__)


def test_preprocessing_api_is_public_and_complete():
    from nnx import preprocessing

    expected = {"Standardizer", "SplitView", "describe_transform", "PreprocessingError", "FORMAT"}
    assert expected <= set(preprocessing.__all__)
    assert all(getattr(preprocessing, name, None) is not None for name in preprocessing.__all__)


def test_bundles_api_is_public_and_complete():
    from nnx import bundles

    expected = {
        "BUNDLE_FORMAT",
        "BUNDLE_VERSION",
        "BundleCapabilityError",
        "BundleError",
        "BundleInfo",
        "BundleIntegrityError",
        "BundleReconstructionError",
        "ReconstructedBundle",
        "export_bundle",
        "inspect_bundle",
        "reconstruct_bundle",
        "validate_bundle",
    }
    assert set(bundles.__all__) == expected
    assert all(getattr(bundles, name, None) is not None for name in bundles.__all__)
    assert "bundles" in nnx.__all__


def test_history_api_is_public_and_complete():
    from nnx import history

    expected = {
        "JOURNAL_FORMAT",
        "JOURNAL_VERSION",
        "HistoryCorruptionError",
        "HistoryJournal",
        "export_history_csv",
        "iter_history",
        "migrate_history",
    }
    assert set(history.__all__) == expected
    assert all(getattr(history, name, None) is not None for name in history.__all__)
    assert "history" in nnx.__all__


def test_transforms_api_is_public_and_complete():
    from nnx import transforms

    expected = {
        "RecipeError",
        "TransformOp",
        "TransformRecipe",
        "check_optimizer",
        "lora",
        "low_rank",
        "prune_mask",
        "quant_linear",
        "register_transform_op",
        "registered_transform_ops",
        "unregister_transform_op",
    }
    assert set(transforms.__all__) == expected
    assert all(getattr(transforms, name, None) is not None for name in transforms.__all__)
    assert "transforms" in nnx.__all__


def test_calibration_api_is_public_and_complete():
    from nnx import calibration

    expected = {
        "fit_temperature",
        "TemperatureCalibrator",
        "CalibrationFit",
        "CalibratedPrediction",
        "CalibrationReport",
        "CalibrationMetrics",
        "ReliabilityBin",
        "negative_log_likelihood",
        "brier_score",
        "reliability_bins",
        "expected_calibration_error",
        "model_fingerprint",
        "CalibrationError",
        "CalibrationFitError",
        "CalibrationMismatchError",
        "DEFAULT_EPSILON",
        "FORMAT",
        "fit_vector_scaling",
        "fit_matrix_scaling",
        "ScalingCalibrator",
        "ScalingFit",
        "adaptive_ece",
        "SCALING_KINDS",
    }
    assert expected <= set(calibration.__all__)
    assert all(getattr(calibration, name, None) is not None for name in calibration.__all__)


def test_abstention_api_is_public_and_complete():
    from nnx import abstention

    expected = {
        "AbstentionPolicy",
        "AbstentionResult",
        "Outcome",
        "AcceptedRows",
        "CoverageReport",
        "CoverageAccumulator",
        "CurvePoint",
        "ThresholdSelection",
        "SelectiveDecision",
        "select_threshold",
        "risk_coverage_curve",
        "scores",
        "decide",
        "AbstentionError",
        "AbstentionSchemaError",
        "FORMAT",
        "POLICY_KINDS",
        "REASONS",
        "BASES",
        "INPUT_FIELDS",
    }
    assert expected <= set(abstention.__all__)
    assert all(getattr(abstention, name, None) is not None for name in abstention.__all__)


def test_conformal_api_is_public_and_complete():
    from nnx import conformal

    expected = {
        "fit_conformal_sets",
        "ConformalSets",
        "PredictionSets",
        "conformal_rank",
        "ConformalError",
        "ConformalMismatchError",
        "FORMAT",
        "SCORES",
    }
    assert set(conformal.__all__) == expected
    assert all(getattr(conformal, name, None) is not None for name in conformal.__all__)


def test_plans_api_is_public_and_complete():
    import nnx
    from nnx import plans

    expected = {
        "ATTEMPT_SALT_PREFIX",
        "Diagnostic",
        "ExperimentPlan",
        "FitResult",
        "PlanError",
        "PlanValidation",
        "ProbeResult",
        "SplitMetrics",
    }
    assert set(plans.__all__) == expected
    assert all(getattr(plans, name, None) is not None for name in plans.__all__)
    assert nnx.ExperimentPlan is plans.ExperimentPlan and nnx.FitResult is plans.FitResult
    assert {"plans", "ExperimentPlan", "FitResult"} <= set(nnx.__all__)


def test_streaming_api_is_public_and_complete():
    import nnx
    from nnx import streaming

    expected = {
        "MetricMergeError",
        "MetricSnapshot",
        "PredictionBatch",
        "PredictionStream",
        "StreamClosedError",
        "StreamingMetrics",
        "concatenate_predictions",
        "streaming_eval_step",
    }
    assert set(streaming.__all__) == expected
    assert all(getattr(streaming, name, None) is not None for name in streaming.__all__)
    for name in ("PredictionStream", "PredictionBatch", "StreamingMetrics", "MetricSnapshot", "streaming_eval_step"):
        assert getattr(nnx, name) is getattr(streaming, name) and name in nnx.__all__
    assert "streaming" in nnx.__all__ and callable(nnx.NNModel.iter_predict)


def test_the_result_facade_exports_its_types_and_boundaries():
    """FEAT-025: ``nnx.result`` is opt-in — reached as a module, its names
    are not flattened into the top-level ``nnx`` namespace."""
    import nnx

    expected = {
        "BoundaryError",
        "Err",
        "Ok",
        "Result",
        "UnwrapError",
        "decide_result",
        "inspect_bundle_result",
        "validate_decision_request_result",
    }
    assert set(nnx.result.__all__) == expected
    assert all(hasattr(nnx.result, name) for name in expected)
    assert not {"Ok", "Err", "Result"} & set(nnx.__all__)


def test_nnx_all_and_every_exported_module_all_list_each_name_once():
    """FIX-205: no ``__all__`` repeats a name (``"loggers"`` was listed twice in ``nnx.__all__``)."""
    lists = {"nnx": nnx.__all__}
    for name in nnx.__all__:
        value = vars(nnx).get(name)  # a bound name only: no lazy import of a domain name
        if isinstance(value, types.ModuleType) and hasattr(value, "__all__"):
            lists[f"nnx.{name}"] = value.__all__
    repeated = {
        owner: sorted(name for name, count in collections.Counter(names).items() if count > 1)
        for owner, names in lists.items()
    }
    assert {owner: names for owner, names in repeated.items() if names} == {}


def _owning_module(path: str) -> tuple[types.ModuleType, list[str]]:
    """The longest importable module prefix of a dotted catalog path, and the names after it."""
    parts = path.split(".")
    for cut in range(len(parts), 0, -1):
        try:
            return importlib.import_module(".".join(parts[:cut])), parts[cut:]
        except ImportError:
            continue
    raise AssertionError(f"the catalog entry {path} names no importable module")


def test_every_catalogued_name_is_in_its_module_all():
    """FIX-205: a name the API reference documents as ``module.name``, or lists in ``members=``, is in that
    module's ``__all__`` when the module defines one, so the documented and the declared surfaces agree."""
    entry = re.compile(r"^@api\s+(\S+?)(?:\s+members=([A-Za-z0-9_,]*))?\s*$")  # scripts/docs/build_api_reference.py
    missing = []
    catalog = repo_file("scripts", "docs", "api_reference_catalog.txt")
    for line in catalog.read_text(encoding="utf-8").splitlines():
        match = entry.match(line)
        if match is None:
            continue
        module, rest = _owning_module(match.group(1))
        try:
            functools.reduce(getattr, rest, module)
        except (AttributeError, ImportError):
            continue  # a module behind an extra that is not installed here; the all-extras lane checks it
        exported = getattr(module, "__all__", None)
        if exported is None:
            continue
        names = rest[:1] if rest else [name for name in (match.group(2) or "").split(",") if name]
        missing += [f"{module.__name__}.{name}" for name in names if name not in exported]
    assert missing == []
