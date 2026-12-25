"""Training records pickled by NNx 0.2.3 restore whole.

Every pickle checkpoint carries an ``NNIterationDataPoint`` and its
``NNEvaluationDataPoint`` records. Both are frozen ``slots`` dataclasses,
and the dataclass-generated pickling stores their fields by position: a
0.2.3 pickle holds the 7 / 6 fields that release had. Restoring one with
the generated ``__setstate__`` left every field added since (``kind``,
``count``, ``status``, ``metrics``; ``train_summary``, ``selection``,
``update_count``) unset, so ``repr``, ``==``, ``deepcopy``, re-pickling,
safetensors export and bundle export raised ``AttributeError`` — and the
``runs/best`` election, which reads ``idp.selection``, silently skipped
every 0.2.3 run, so re-saving an upgraded best run removed the pointer.

The 0.2.3 layout is reproduced by truncating the current state to the
fields 0.2.3 had, exactly what its generated ``__getstate__`` wrote.

``NNRun`` and the training params pickled by NNx 0.5.0 restore whole too
(FIX-181): the fields added since 0.5.0 come after the fields 0.5.0 had, and
a 0.5.0 pickle restores the missing ones with their defaults. The 0.5.0
layout is reproduced by name, from the field order 0.5.0 had.

The dataset classes pickled by NNx 0.5.0 restore whole as well (FIX-222),
with the loader options added since at their defaults. Every release's field
order is pinned in a ``_FIELDS_<version>`` snapshot (CONTRIBUTING §7).
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import os
import pickle
from unittest import mock

import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import VisionDataset

import nnx.nn.params.nn_run as nn_run
from nnx import (
    Activations,
    CompileRecord,
    Devices,
    Losses,
    Nets,
    NNConvParams,
    NNDataset,
    NNModel,
    NNModelParams,
    NNMoEParams,
    NNOptimFactoryParams,
    NNOptimParams,
    NNParamGroupSpec,
    NNParams,
    NNPreferenceDataset,
    NNRun,
    NNSchedulerParams,
    NNTabularDataset,
    NNTrainerParams,
    NNTrainParams,
    NNTransformerParams,
    NNViTParams,
    Optims,
    ResolvedPrecision,
    ResumeStatus,
    Schedulers,
)
from nnx.nn.enum.checkpoints import Checkpoints
from nnx.nn.params.nn_checkpoint import NNCheckpoint, NNCheckpointTransform
from nnx.nn.params.nn_evaluation_data_point import NNEvaluationDataPoint
from nnx.nn.params.nn_iteration_data_point import NNIterationDataPoint

# Field counts of the 0.2.3 classes: f1, recall, accuracy, precision, loss,
# error, extra / lr, iter_idx, epoch_idx, batch_idx, train_edp, val_edp.
EDP_FIELDS_0_2_3 = 7
IDP_FIELDS_0_2_3 = 6
_PARAMS_0_2_3 = (
    "dropout_prob",
    "n_heads",
    "activation",
    "activations",
    "dropout_probs",
    "input_dim",
    "output_dim",
    "hidden_dims",
    "_dims",
)


@contextlib.contextmanager
def _pickled_as_0_2_3():
    edp_state = NNEvaluationDataPoint.__getstate__
    idp_state = NNIterationDataPoint.__getstate__
    with (
        mock.patch.object(NNEvaluationDataPoint, "__getstate__", lambda self: edp_state(self)[:EDP_FIELDS_0_2_3]),
        mock.patch.object(NNIterationDataPoint, "__getstate__", lambda self: idp_state(self)[:IDP_FIELDS_0_2_3]),
    ):
        yield


def _record(**extra: float) -> NNEvaluationDataPoint:
    return NNEvaluationDataPoint(f1=0.5, recall=0.5, accuracy=0.75, precision=0.5, loss=0.3, error=0.25, extra=extra)


def _idp() -> NNIterationDataPoint:
    return NNIterationDataPoint(
        lr=1e-3, iter_idx=3, epoch_idx=1, batch_idx=1, train_edp=_record(), val_edp=_record(top3=0.9)
    )


def test_a_0_2_3_record_restores_every_field_added_since():
    idp = _idp()
    with _pickled_as_0_2_3():
        blob = pickle.dumps(idp)
    restored = pickle.loads(blob)

    assert restored == idp
    assert (restored.train_summary, restored.selection, restored.update_count) == (None, None, None)
    for record in (restored.train_edp, restored.val_edp):
        assert (record.kind, record.count, record.status) == (None, None, None)
        assert dict(record.metrics) == {}
    assert repr(restored).startswith("NNIterationDataPoint(lr=0.001, iter_idx=3")  # raised on a half-built record
    assert copy.deepcopy(restored) == idp
    assert pickle.loads(pickle.dumps(restored)) == idp
    assert restored.state() == idp.state()
    assert hash(restored.val_edp) == hash(idp.val_edp)


def test_a_0_2_3_record_gets_its_own_empty_metrics_mapping():
    with _pickled_as_0_2_3():
        blob = pickle.dumps([_record(), _record()])
    first, second = pickle.loads(blob)
    assert first.metrics == second.metrics == {}
    assert first.metrics is not second.metrics  # a default_factory field is built per record


def test_a_current_record_round_trips_unchanged():
    idp = NNIterationDataPoint(
        lr=1e-3,
        iter_idx=3,
        epoch_idx=1,
        batch_idx=1,
        train_edp=NNEvaluationDataPoint(loss=0.5, kind="regression", count=4, status="ok", metrics={"mse": 0.5}),
        update_count=2,
    )
    restored = pickle.loads(pickle.dumps(idp))
    assert restored == idp and restored.update_count == 2 and restored.train_edp.metrics == {"mse": 0.5}


def test_a_record_lacking_a_required_field_is_refused():
    restored = NNIterationDataPoint.__new__(NNIterationDataPoint)
    with pytest.raises(TypeError, match="cannot restore NNIterationDataPoint: the pickle lacks 'train_edp'"):
        restored.__setstate__([1e-3, 3, 1, 1])


# The fields each class pickled inside a checkpoint had in NNx 0.2.3, in
# order. Pickles restore by position, so a field may only be appended.
_FIELDS_0_2_3 = {
    NNEvaluationDataPoint: ("f1", "recall", "accuracy", "precision", "loss", "error", "extra"),
    NNIterationDataPoint: ("lr", "iter_idx", "epoch_idx", "batch_idx", "train_edp", "val_edp"),
    NNModelParams: ("net", "device", "loss", "mixed_precision"),
    NNCheckpoint: (
        "net_params",
        "net_state",
        "model_params",
        "idp",
        "transforms",
        "training_state_id",
        "training_state_present",
    ),
    NNCheckpointTransform: ("name", "version", "options"),
    NNParams: _PARAMS_0_2_3,
    NNConvParams: (*_PARAMS_0_2_3, "conv_channels", "in_channels", "kernel_size", "stride", "padding", "pool_size"),
    NNMoEParams: (*_PARAMS_0_2_3, "num_experts", "top_k"),
    NNTransformerParams: (
        *_PARAMS_0_2_3,
        "vocab_size",
        "n_layers",
        "d_model",
        "max_seq_len",
        "ffn_mult",
        "rope_base",
        "tie_embeddings",
        "attn_dropout",
        "resid_dropout",
    ),
}


@pytest.mark.parametrize("cls", list(_FIELDS_0_2_3), ids=lambda cls: cls.__name__)
def test_checkpoint_classes_only_ever_append_fields(cls):
    names = tuple(spec.name for spec in dataclasses.fields(cls))
    assert names[: len(_FIELDS_0_2_3[cls])] == _FIELDS_0_2_3[cls]


# The fields every NNx dataset class starts with (NNDatasetBase), unchanged since 0.5.0.
_DATASET_BASE = ("name", "input_dim", "output_dim", "train_loader", "val_loader", "test_loader", "_state")

# The fields each frozen ``slots`` class a pickled NNRun or checkpoint holds
# had in NNx 0.5.0, in order (FIX-181), and those of the dataset classes
# (FIX-222). Pickles restore by position, so a field may only be appended:
# add new fields after the last one.
_FIELDS_0_5_0 = {
    NNRun: (
        "net",
        "train",
        "model",
        "trainer",
        "salt",
        "transforms",
        "_id",
        "_state",
        "idps",
        "resume_status",
        "provenance",
        "history",
        "precision",
        "compile",
    ),
    NNTrainParams: (
        "n_epochs",
        "scheduler",
        "optim",
        "seed",
        "data_id",
        "save_phase_checkpoints",
        "train_loader",
        "val_loader",
        "metrics",
        "monitor",
        "extra_metrics",
        "resume_from_run_id",
        "resume_from_checkpoint",
        "parent_run_id",
        "overwrite_existing",
        "resume_mode",
        "resume_epochs",
    ),
    NNTrainerParams: (
        "n_epochs",
        "optims",
        "schedulers",
        "seed",
        "data_id",
        "save_phase_checkpoints",
        "auto_step_schedulers",
        "overwrite_existing",
        "train_loader",
        "val_loader",
        "extra_metrics",
        "resume_from_run_id",
        "resume_from_checkpoint",
        "parent_run_id",
        "resume_mode",
        "metrics",
        "monitor",
    ),
    NNSchedulerParams: (
        "min_lr",
        "factor",
        "patience",
        "cooldown",
        "threshold",
        "kind",
        "step_size",
        "T_max",
        "max_lr",
        "total_steps",
        "warmup_steps",
        "clock",
    ),
    NNOptimParams: (
        "name",
        "max_lr",
        "weight_decay",
        "momentum",
        "grad_clip_norm",
        "accumulate_grad_batches",
        "param_groups",
        "eps",
    ),
    NNOptimFactoryParams: (
        "factory",
        "max_lr",
        "weight_decay",
        "grad_clip_norm",
        "accumulate_grad_batches",
        "param_groups",
    ),
    NNParamGroupSpec: ("name_pattern", "lr", "lr_multiplier", "weight_decay"),
    ResumeStatus: (
        "mode",
        "source_run_id",
        "source_checkpoint",
        "restored_components",
        "fresh_components",
        "source_epoch",
        "source_generation",
        "source_checkpoint_id",
        "attempt_token",
        "source_attempt_token",
    ),
    ResolvedPrecision: ("requested", "effective", "device_type", "source", "fallback_reason", "tf32", "covers"),
    CompileRecord: ("backend", "options", "on_failure", "torch_version", "effective", "graph_breaks", "restart"),
    NNModelParams: ("net", "device", "loss", "mixed_precision", "task", "precision"),
    NNParams: _PARAMS_0_2_3,
    NNConvParams: _FIELDS_0_2_3[NNConvParams],
    NNMoEParams: _FIELDS_0_2_3[NNMoEParams],
    NNTransformerParams: _FIELDS_0_2_3[NNTransformerParams],
    NNViTParams: (
        *_PARAMS_0_2_3,
        "image_size",
        "patch_size",
        "d_model",
        "n_layers",
        "in_channels",
        "ffn_mult",
        "attn_dropout",
        "resid_dropout",
    ),
    NNCheckpoint: _FIELDS_0_2_3[NNCheckpoint],
    NNCheckpointTransform: _FIELDS_0_2_3[NNCheckpointTransform],
    NNIterationDataPoint: (*_FIELDS_0_2_3[NNIterationDataPoint], "train_summary", "selection", "update_count"),
    NNEvaluationDataPoint: (*_FIELDS_0_2_3[NNEvaluationDataPoint], "kind", "count", "status", "metrics"),
    NNDataset: (
        *_DATASET_BASE,
        "ds_class",
        "root_dir",
        "download",
        "transform",
        "batch_sizes",
        "val_proportion",
        "seed",
        "train_transform",
        "eval_transform",
    ),
    NNPreferenceDataset: (
        *_DATASET_BASE,
        "prompts",
        "chosen",
        "rejected",
        "tokenizer",
        "max_prompt_len",
        "max_response_len",
        "pad_token_id",
        "batch_sizes",
        "val_proportion",
        "test_proportion",
        "name_override",
        "seed",
    ),
    NNTabularDataset: (
        *_DATASET_BASE,
        "df",
        "feature_cols",
        "target_col",
        "batch_sizes",
        "val_proportion",
        "test_proportion",
        "name_override",
        "feature_dtype",
        "target_dtype",
        "seed",
        "split",
        "id_col",
        "source_identity",
        "standardize",
        "standardizer",
    ),
}


@pytest.mark.parametrize("cls", list(_FIELDS_0_5_0), ids=lambda cls: cls.__name__)
def test_frozen_slots_classes_only_ever_append_fields_after_0_5_0(cls):
    names = tuple(spec.name for spec in dataclasses.fields(cls))
    assert names[: len(_FIELDS_0_5_0[cls])] == _FIELDS_0_5_0[cls]


# The loader options the three dataset classes appended after 0.5.0 (FEAT-148).
_LOADER_OPTIONS = ("n_workers", "pin_memory", "persistent_workers")

# The same classes' fields in NNx 0.6.0, in order (FIX-222): the 0.5.0 fields,
# then the fields 0.6.0 appended. A class 0.6.0 did not change keeps its 0.5.0
# entry. Read from the commit the release was cut from (CONTRIBUTING §7); a
# later release adds its own ``_FIELDS_<version>`` and guard, and never edits
# this one.
_FIELDS_0_6_0 = {
    **_FIELDS_0_5_0,
    NNRun: (*_FIELDS_0_5_0[NNRun], "fused_optimizers", "determinism", "objective"),
    NNTrainParams: (*_FIELDS_0_5_0[NNTrainParams], "determinism", "verbose"),
    NNTrainerParams: (*_FIELDS_0_5_0[NNTrainerParams], "determinism", "verbose"),
    NNSchedulerParams: (*_FIELDS_0_5_0[NNSchedulerParams], "decay_fraction", "decay_shape"),
    NNParamGroupSpec: (*_FIELDS_0_5_0[NNParamGroupSpec], "options"),
    NNTransformerParams: (
        *_FIELDS_0_5_0[NNTransformerParams],
        "causal",
        "qk_norm",
        "attn_gate",
        "n_kv_heads",
        "norm",
        "activation_checkpointing",
    ),
    NNDataset: (*_FIELDS_0_5_0[NNDataset], *_LOADER_OPTIONS),
    NNPreferenceDataset: (*_FIELDS_0_5_0[NNPreferenceDataset], *_LOADER_OPTIONS),
    NNTabularDataset: (*_FIELDS_0_5_0[NNTabularDataset], *_LOADER_OPTIONS),
}


@pytest.mark.parametrize("cls", list(_FIELDS_0_6_0), ids=lambda cls: cls.__name__)
def test_frozen_slots_classes_only_ever_append_fields_after_0_6_0(cls):
    names = tuple(spec.name for spec in dataclasses.fields(cls))
    assert names[: len(_FIELDS_0_6_0[cls])] == _FIELDS_0_6_0[cls]


# The same classes' fields in NNx 0.6.1, in order: that release changed none.
_FIELDS_0_6_1 = {**_FIELDS_0_6_0}


@pytest.mark.parametrize("cls", list(_FIELDS_0_6_1), ids=lambda cls: cls.__name__)
def test_frozen_slots_classes_only_ever_append_fields_after_0_6_1(cls):
    names = tuple(spec.name for spec in dataclasses.fields(cls))
    assert names[: len(_FIELDS_0_6_1[cls])] == _FIELDS_0_6_1[cls]


# The same classes' fields in NNx 0.6.2, in order: that release changed none.
_FIELDS_0_6_2 = {**_FIELDS_0_6_1}


@pytest.mark.parametrize("cls", list(_FIELDS_0_6_2), ids=lambda cls: cls.__name__)
def test_frozen_slots_classes_only_ever_append_fields_after_0_6_2(cls):
    names = tuple(spec.name for spec in dataclasses.fields(cls))
    assert names[: len(_FIELDS_0_6_2[cls])] == _FIELDS_0_6_2[cls]


# The classes a 0.5.0 pickle restored shifted or half-built before FIX-181.
_RESTORED_0_5_0 = (NNRun, NNTrainParams, NNTrainerParams, NNSchedulerParams, NNParamGroupSpec)


@contextlib.contextmanager
def _pickled_as_0_5_0():
    """Pickle each class as 0.5.0's generated ``__getstate__`` did: the values of its 0.5.0 fields, in that order."""
    with contextlib.ExitStack() as stack:
        for cls in _RESTORED_0_5_0:
            names = _FIELDS_0_5_0[cls]
            stack.enter_context(
                mock.patch.object(cls, "__getstate__", lambda self, names=names: [getattr(self, n) for n in names])
            )
        yield


def _group() -> NNParamGroupSpec:
    return NNParamGroupSpec(name_pattern="layers.*", lr_multiplier=0.5)


def _scheduler() -> NNSchedulerParams:
    return NNSchedulerParams(
        min_lr=0.0,
        factor=0.5,
        patience=1,
        cooldown=0,
        threshold=0.0,
        kind=Schedulers.STEP,
        step_size=3,
        clock="optimizer_update",
    )


def _optim() -> NNOptimParams:
    return NNOptimParams(name=Optims.SGD, max_lr=1e-2, momentum=0.0, weight_decay=0.0, param_groups=(_group(),))


def _train() -> NNTrainParams:
    return NNTrainParams(
        n_epochs=2,
        optim=_optim(),
        scheduler=_scheduler(),
        seed=7,
        overwrite_existing=True,
        resume_mode="stateful",
        resume_epochs="planned",
    )


def _trainer() -> NNTrainerParams:
    return NNTrainerParams(
        n_epochs=2,
        optims={"main": _optim()},
        schedulers={"main": _scheduler()},
        seed=7,
        overwrite_existing=True,
        resume_mode="stateful",
    )


def _run() -> NNRun:
    return NNRun(
        train=_train(),
        model=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
        net=NNParams(input_dim=6, output_dim=3, hidden_dims=[8], dropout_prob=0.0, activation=Activations.RELU),
        salt="s",
    )


_SAMPLES_0_5_0 = {
    NNRun: _run,
    NNTrainParams: _train,
    NNTrainerParams: _trainer,
    NNSchedulerParams: _scheduler,
    NNParamGroupSpec: _group,
}


@pytest.mark.parametrize("cls", _RESTORED_0_5_0, ids=lambda cls: cls.__name__)
def test_a_0_5_0_pickle_restores_every_field_in_place(cls):
    original = _SAMPLES_0_5_0[cls]()
    with _pickled_as_0_5_0():
        blob = pickle.dumps(original)
    restored = pickle.loads(blob)

    for spec in dataclasses.fields(cls):
        assert getattr(restored, spec.name) == getattr(original, spec.name), spec.name
    assert restored == original
    assert repr(restored) == repr(original)
    assert pickle.loads(pickle.dumps(restored)) == original
    added = [spec for spec in dataclasses.fields(cls) if spec.name not in _FIELDS_0_5_0[cls]]
    assert added and all(getattr(restored, spec.name) == spec.default for spec in added)
    if cls is NNRun:
        assert restored.id == original.id and restored.state() == original.state()


def test_a_current_pickle_keeps_the_fields_added_after_0_5_0():
    train = dataclasses.replace(_train(), determinism="fast", verbose=False)
    trainer = dataclasses.replace(_trainer(), determinism="seeded", verbose=False)
    wsd = NNSchedulerParams(
        min_lr=0.0,
        factor=0.5,
        patience=1,
        cooldown=0,
        threshold=0.0,
        kind=Schedulers.WSD,
        total_steps=10,
        warmup_steps=2,
        decay_fraction=0.2,
        decay_shape="cosine",
    )
    run = dataclasses.replace(
        _run(), objective={"name": "dpo"}, fused_optimizers={"default": False}, determinism="fast"
    )
    for value in (train, trainer, wsd, run, NNParamGroupSpec(name_pattern="*", options={"use_muon": True})):
        restored = pickle.loads(pickle.dumps(value))
        assert restored == value and repr(restored) == repr(value)
    assert pickle.loads(pickle.dumps(run)).objective == {"name": "dpo"}


def _train_tiny_run(tmp_path, monkeypatch) -> str:
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)
    loader = DataLoader(TensorDataset(torch.randn(8, 4), torch.randint(0, 2, (8,))), batch_size=4)
    model = NNModel(
        net_params=NNParams(input_dim=4, output_dim=2, hidden_dims=[4], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )
    params = NNTrainParams(
        n_epochs=2,
        train_loader=loader,
        val_loader=loader,
        optim=NNOptimParams(name=Optims.ADAM, max_lr=1e-2, momentum=(0.9, 0.999), weight_decay=0.0),
    )
    with _pickled_as_0_2_3():
        return model.train(params=params).id


def _best_target(tmp_path) -> str | None:
    best = tmp_path / "runs" / "best"
    if os.path.islink(best):
        return os.path.basename(os.readlink(best))
    return nn_run._read_best_pointer(str(best)) if os.path.lexists(best) else None


def test_a_run_written_by_0_2_3_stays_eligible_for_runs_best(tmp_path, monkeypatch):
    run_id = _train_tiny_run(tmp_path, monkeypatch)
    runs_root = str(tmp_path / "runs")

    assert nn_run._committed_best_checkpoint(runs_root, run_id, None) is not None
    assert nn_run._elect_best(runs_root, None) == run_id

    NNRun.load(run_id).save()  # re-saving the upgraded best run keeps the pointer
    assert _best_target(tmp_path) is not None
    assert os.path.basename(os.path.normpath(_best_target(tmp_path) or "")) == run_id


def test_a_checkpoint_written_by_0_2_3_exports_again(tmp_path, monkeypatch):
    pytest.importorskip("safetensors")
    run_id = _train_tiny_run(tmp_path, monkeypatch)

    checkpoint = NNCheckpoint.load(run=run_id, type=Checkpoints.LAST)
    assert checkpoint is not None
    checkpoint.to_file(str(tmp_path / "last.pt"))
    checkpoint.to_file(str(tmp_path / "last.safetensors"), format="safetensors")
    for path in ("last.pt", "last.safetensors"):
        reloaded = NNCheckpoint.from_file(str(tmp_path / path))
        assert reloaded is not None and reloaded.idp == checkpoint.idp

    from nnx.bundles import export_bundle, validate_bundle

    export_bundle(run_id, tmp_path / "bundle")
    assert validate_bundle(tmp_path / "bundle").verified


# --- FIX-222: the dataset classes pickled by 0.5.0 -----------------------------------------------


class _TinyVision(VisionDataset):
    """30 train / 12 test samples of shape (1, 4, 4) in 3 classes, built in memory."""

    classes = ["a", "b", "c"]

    def __init__(self, root, train=True, download=False, transform=None):
        super().__init__(root, transform=transform)
        n = 30 if train else 12
        self.data = torch.randn(n, 1, 4, 4, generator=torch.Generator().manual_seed(0 if train else 1))
        self.targets = torch.arange(n) % 3

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], int(self.targets[idx])


class _CharTokenizer:
    vocab_size = 16

    def encode(self, text: str) -> list[int]:
        return [2 + (ord(ch) % 13) for ch in text]


def _vision_dataset(root, **loader_options) -> NNDataset:
    return NNDataset(
        ds_class=_TinyVision, root_dir=str(root), download=False, batch_sizes=(4, 4, 4), seed=1, **loader_options
    )


def _preference_dataset(root, **loader_options) -> NNPreferenceDataset:
    return NNPreferenceDataset(
        prompts=["the cat"] * 10,
        chosen=["is warm"] * 10,
        rejected=["sat on"] * 10,
        tokenizer=_CharTokenizer(),
        max_prompt_len=8,
        max_response_len=8,
        batch_sizes=(4, 4, 4),
        seed=0,
        **loader_options,
    )


def _tabular_dataset(root, **loader_options) -> NNTabularDataset:
    frame = pd.DataFrame({"f1": [float(i) for i in range(20)], "label": [i % 2 for i in range(20)]})
    return NNTabularDataset(
        df=frame, feature_cols=["f1"], target_col="label", batch_sizes=(4, 4, 4), seed=1, **loader_options
    )


_DATASET_SAMPLES = {
    NNDataset: _vision_dataset,
    NNPreferenceDataset: _preference_dataset,
    NNTabularDataset: _tabular_dataset,
}


@pytest.mark.parametrize("cls", list(_DATASET_SAMPLES), ids=lambda cls: cls.__name__)
def test_a_0_5_0_dataset_pickle_restores_the_loader_options_with_defaults(cls, tmp_path):
    original = _DATASET_SAMPLES[cls](tmp_path)
    names = _FIELDS_0_5_0[cls]  # what 0.5.0's generated __getstate__ wrote: its own fields, in its order
    with mock.patch.object(cls, "__getstate__", lambda self: [getattr(self, name) for name in names]):
        blob = pickle.dumps(original)
    restored = pickle.loads(blob)

    assert [getattr(restored, name) for name in _LOADER_OPTIONS] == [0, False, False]
    assert restored.state() == original.state()
    assert "n_workers=0, pin_memory=False, persistent_workers=False" in repr(restored)  # raised on a half-built one
    assert len(restored.train_loader) == len(original.train_loader)
    again = pickle.loads(pickle.dumps(restored))
    assert again.state() == original.state()
    rebuilt = dataclasses.replace(restored)  # reads every init field, then builds the loaders again
    assert rebuilt.state() == original.state()


@pytest.mark.parametrize("cls", list(_DATASET_SAMPLES), ids=lambda cls: cls.__name__)
def test_a_current_dataset_pickle_keeps_its_loader_options(cls, tmp_path):
    original = _DATASET_SAMPLES[cls](tmp_path, n_workers=2, pin_memory=True, persistent_workers=True)
    restored = pickle.loads(pickle.dumps(original))

    assert [getattr(restored, name) for name in _LOADER_OPTIONS] == [2, True, True]
    assert restored.state() == original.state()
