"""FEAT-006: caller-owned modules train, predict and render through batch
adapters, unmodified.

``NNModel(module=...)`` wraps the instance itself (never a clone or a
re-initialization) and describes it with a runtime descriptor; positional
and keyword-input modules see their batches through ``PositionalInputs`` /
``KeywordInputs``. Checkpoint t-SNE and ``nnx.viz.summary`` take the same
adapters — or fail before touching data or the module — and leave a
borrowed module's identity, state keys and training modes unchanged.
"""

from __future__ import annotations

import random
import types
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn.modules.lazy import LazyModuleMixin
from torch.utils.data import DataLoader, Dataset, TensorDataset

from nnx import (
    KeywordInputs,
    Losses,
    MissingModelFactoryError,
    ModelSpec,
    Nets,
    NNModel,
    NNModelParams,
    NNOptimParams,
    NNRun,
    NNTrainParams,
    PositionalInputs,
    RuntimeModule,
    register_model_factory,
    unregister_model_factory,
)
from nnx.nn.enum.checkpoints import Checkpoints
from nnx.nn.params.nn_checkpoint import NNCheckpoint


class Classifier(nn.Module):
    def __init__(self, width: int = 8) -> None:
        super().__init__()
        self.body = nn.Sequential(nn.Linear(4, width), nn.ReLU(), nn.Linear(width, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class TwoInputs(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.left, self.right = nn.Linear(4, 2), nn.Linear(3, 2)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.left(a) + self.right(b)


class KeywordClassifier(nn.Module):
    """Takes named inputs only, like a Hugging Face-style encoder."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Linear(4, 8)
        self.norm = nn.BatchNorm1d(8)
        self.head = nn.Linear(8, 2)

    def forward(self, *, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.head(torch.relu(self.norm(self.embed(features * mask))))


class _Records(Dataset):
    def __init__(self, n: int = 12, seed: int = 0) -> None:
        generator = torch.Generator().manual_seed(seed)
        self.features = torch.randn(n, 4, generator=generator)
        self.mask = (torch.rand(n, 4, generator=generator) > 0.2).float()
        self.labels = (self.features[:, 0] > 0).long()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        return {"features": self.features[i], "mask": self.mask[i], "labels": self.labels[i]}


def _loader(seed: int = 0) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    X = torch.randn(12, 4, generator=generator)
    return DataLoader(TensorDataset(X, (X[:, 0] > 0).long()), batch_size=4)


def _params(train_loader, epochs: int = 2, **kwargs) -> NNTrainParams:
    return NNTrainParams(
        n_epochs=epochs,
        train_loader=train_loader,
        optim=NNOptimParams.builder().sgd(max_lr=0.05).build(),
        save_phase_checkpoints=False,
        **kwargs,
    )


@pytest.fixture(autouse=True)
def _workdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")


# --- batch adapters: train and predict, unmodified ---------------------------------------


def test_positional_modules_train_and_predict_unmodified():
    module = Classifier()
    before = {k: v.clone() for k, v in module.state_dict().items()}
    model = NNModel(module=module, params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    assert model.net is module and not hasattr(module, "unpack_batch")
    run = model.train(params=_params(_loader()))
    assert len(run.idps) == 6 and all(np.isfinite(idp.train_edp.loss) for idp in run.idps)
    assert any(not torch.equal(before[k], v) for k, v in module.state_dict().items())  # it trained
    X = torch.randn(5, 4)
    logits, classes = model.predict(X)
    assert logits.shape == (5, 2) and classes.shape == (5,)
    loader_logits = model.predict(DataLoader(TensorDataset(X), batch_size=2)).logits
    np.testing.assert_allclose(loader_logits, logits, rtol=1e-6, atol=1e-7)
    assert model.evaluate(_loader(1)).error is not None

    two = NNModel(module=TwoInputs(), params=NNModelParams(), batch_adapter=PositionalInputs(2))
    batches = [(torch.randn(4, 4), torch.randn(4, 3), torch.tensor([0, 1, 0, 1])) for _ in range(2)]
    two.train(params=_params(batches, epochs=1))
    assert two.predict((torch.randn(3, 4), torch.randn(3, 3))).logits.shape == (3, 2)


def test_keyword_modules_train_and_predict_through_keyword_inputs():
    module = KeywordClassifier()
    adapter = KeywordInputs(("features", "mask"), target="labels")
    model = NNModel(module=module, params=NNModelParams(loss=Losses.CROSS_ENTROPY), batch_adapter=adapter)
    run = model.train(params=_params(DataLoader(_Records(), batch_size=4), val_loader=DataLoader(_Records(6, 1), 3)))
    assert run.idps[-1].val_edp is not None and np.isfinite(run.idps[-1].val_edp.loss)
    records = _Records(5, 2)
    inputs = {"features": records.features, "mask": records.mask}
    by_mapping = model.predict(inputs).logits
    by_loader = model.predict(DataLoader(records, batch_size=2)).logits  # labels ignored
    np.testing.assert_allclose(by_loader, by_mapping, rtol=1e-6, atol=1e-7)
    assert module.training  # predict restored the training mode


def test_adapters_reject_batches_they_cannot_split():
    with pytest.raises(ValueError, match="expects batches of 1 input"):
        PositionalInputs().split((torch.zeros(1), torch.zeros(1), torch.zeros(1)))
    with pytest.raises(KeyError, match="missing input"):
        KeywordInputs(("features",)).split({"mask": torch.zeros(1)})
    with pytest.raises(TypeError, match="mapping batches"):
        KeywordInputs(("features",)).split((torch.zeros(1),))
    with pytest.raises(ValueError, match="distinct from the inputs"):
        KeywordInputs(("labels",), target="labels")

    class Dict(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(4, 2)

        def forward(self, x):
            return {"logits": self.linear(x)}

    model = NNModel(module=Dict(), params=NNModelParams())
    with pytest.raises(TypeError, match="not a tensor"):
        model.predict(torch.zeros(2, 4))
    with pytest.raises(ValueError, match="no target"):
        NNModel(module=Classifier(), params=NNModelParams()).evaluate([(torch.zeros(2, 4),)])


# --- wrapping never clones; factories seed and restore --------------------------------------


def test_wrapping_never_clones_or_reinitializes_and_leaves_the_rng_alone():
    module = Classifier()
    tensors = {k: v.clone() for k, v in module.state_dict().items()}
    random.seed(3)
    np.random.seed(3)
    torch.manual_seed(3)
    states = (random.getstate(), np.random.get_state()[1].copy(), torch.get_rng_state())
    model = NNModel(module=module, params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    assert model.net is module
    assert all(torch.equal(tensors[k], v) for k, v in module.state_dict().items())
    assert random.getstate() == states[0] and np.array_equal(np.random.get_state()[1], states[1])
    assert torch.equal(torch.get_rng_state(), states[2])
    descriptor = model.params.net
    assert isinstance(descriptor, RuntimeModule) and descriptor == RuntimeModule.of(module)
    assert model.net_params is None and descriptor.reconstructible is False


def test_wrapping_rejects_mixed_or_mismatched_descriptors():
    with pytest.raises(ValueError, match="net_params .* or module="):
        NNModel(net_params=object(), params=NNModelParams(), module=Classifier())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="NNModelParams.net must be None"):
        NNModel(params=NNModelParams(net=Nets.FEED_FWD), module=Classifier())
    with pytest.raises(ValueError, match="does not match the descriptor"):
        NNModel(params=NNModelParams(net=RuntimeModule.of(Classifier(16))), module=Classifier())
    with pytest.raises(MissingModelFactoryError, match="runtime-only"):
        NNModel(params=NNModelParams(net=RuntimeModule.of(Classifier())))
    with pytest.raises(TypeError, match="torch.nn.Module"):
        NNModel(params=NNModelParams(), module="net")  # type: ignore[arg-type]


def test_runtime_checkpoints_reload_only_into_a_supplied_module():
    model = NNModel(module=Classifier(), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    run = model.train(params=_params(_loader(), epochs=1))
    checkpoint = NNCheckpoint.load(run=run.id, type=Checkpoints.LAST)
    assert checkpoint is not None and checkpoint.reconstructible is False
    with pytest.raises(MissingModelFactoryError, match="pass module="):
        NNModel.from_checkpoint(checkpoint)
    with pytest.raises(ValueError, match="does not match the descriptor"):
        NNModel.from_checkpoint(checkpoint, module=Classifier(16))
    fresh = Classifier()
    reloaded = NNModel.from_checkpoint(checkpoint, module=fresh)
    assert reloaded.net is fresh
    X = torch.randn(4, 4)
    np.testing.assert_array_equal(reloaded.predict(X).logits, model.predict(X).logits)


# --- visualization: adapters or preflight errors -------------------------------------------------


@pytest.fixture
def keyword_spec():
    register_model_factory("tests.keyword", 1, lambda config: KeywordClassifier())
    try:
        yield ModelSpec("tests.keyword", 1)
    finally:
        unregister_model_factory("tests.keyword", 1)


class _CountingLoader:
    def __init__(self, batches):
        self.batches, self.reads = batches, 0

    def __iter__(self):
        for batch in self.batches:
            self.reads += 1
            yield batch


def _fake_tsne(monkeypatch):
    from nnx import vis_utils

    captured: dict = {}

    class FakeTSNE:
        def __init__(self, **kwargs):
            pass

        def fit_transform(self, X):
            captured["rows"] = len(X)
            return np.zeros((len(X), 2))

    monkeypatch.setattr(vis_utils, "TSNE", FakeTSNE)
    return captured


def test_checkpoint_tsne_uses_registries_and_adapters_or_fails_first(monkeypatch, keyword_spec):
    from nnx.vis_utils import VisUtils

    captured = _fake_tsne(monkeypatch)
    adapter = KeywordInputs(("features", "mask"))
    registered = NNModel(params=NNModelParams(net=keyword_spec), batch_adapter=adapter)
    run = registered.train(params=_params(DataLoader(_Records(), batch_size=4), epochs=1))
    checkpoint = NNCheckpoint.load(run=run.id, type=Checkpoints.LAST)
    assert checkpoint is not None
    loader = DataLoader(_Records(8, 3), batch_size=4)
    ds = types.SimpleNamespace(output_dim=2, test_loader=loader)
    VisUtils.two_dim_tsne_checkpoint_logits(checkpoint, ds, n_samples=6, renderer=None, batch_adapter=adapter)
    assert captured["rows"] == 6

    wrapped = NNModel(module=Classifier(), params=NNModelParams())
    run = wrapped.train(params=_params(_loader(), epochs=1))
    runtime_checkpoint = NNCheckpoint.load(run=run.id, type=Checkpoints.LAST)
    assert runtime_checkpoint is not None
    counting = _CountingLoader(list(_loader(4)))
    ds = types.SimpleNamespace(output_dim=2, test_loader=counting)
    with pytest.raises(MissingModelFactoryError):
        VisUtils.two_dim_tsne_checkpoint_logits(runtime_checkpoint, ds, n_samples=6, renderer=None)
    assert counting.reads == 0  # failed before any data was read

    borrowed = Classifier()
    borrowed.train()
    borrowed.body[1].eval()  # mixed modes must survive
    keys = list(borrowed.state_dict())
    VisUtils.two_dim_tsne_checkpoint_logits(runtime_checkpoint, ds, n_samples=6, renderer=None, module=borrowed)
    assert captured["rows"] == 6 and list(borrowed.state_dict()) == keys
    assert borrowed.training and borrowed.body[0].training and not borrowed.body[1].training


def test_summary_takes_adapter_inputs_or_fails_before_touching_the_module():
    pytest.importorskip("torchinfo")
    from nnx.viz import summary

    module = KeywordClassifier()
    module.train()
    module.norm.eval()  # torchinfo alone would flip this back to train
    keys = list(module.state_dict())
    model = NNModel(module=module, params=NNModelParams(), batch_adapter=KeywordInputs(("features", "mask")))
    batch = next(iter(DataLoader(_Records(), batch_size=4)))
    stats = summary(model, batch=batch)
    assert stats.total_params == sum(p.numel() for p in module.parameters())
    assert model.net is module and list(module.state_dict()) == keys
    assert module.training and module.embed.training and not module.norm.training
    with pytest.raises(ValueError, match="keyword inputs"):
        summary(model, input_size=(2, 4))
    with pytest.raises(ValueError, match="not both"):
        summary(model, batch=batch, input_size=(2, 4))
    positional = summary(NNModel(module=Classifier(), params=NNModelParams()), batch=next(iter(_loader())))
    assert positional.total_params == sum(p.numel() for p in Classifier().parameters())


# --- review hardening ------------------------------------------------------------------------


def test_paradigm_steps_and_objectives_split_batches_through_the_adapter(keyword_spec):
    from nnx import kd_objective, kd_train_step_factory, mixup_train_step_factory

    register_model_factory("tests.plain_linear", 1, lambda config: nn.Linear(4, 2))  # no unpack_batch
    try:
        spec = ModelSpec("tests.plain_linear", 1)
        teacher = NNModel(params=NNModelParams(net=spec))
        for step in (mixup_train_step_factory(alpha=0.2), kd_train_step_factory(teacher, alpha=0.5)):
            student = NNModel(params=NNModelParams(net=spec))
            run = student.train(params=_params(_loader(), epochs=1, data_id=f"{id(step)}"), train_step_fn=step)
            assert all(np.isfinite(idp.train_edp.loss) for idp in run.idps)
        student = NNModel(params=NNModelParams(net=spec))
        student.train(params=_params(_loader(), epochs=1, data_id="objective"), objective=kd_objective(teacher))
        keyword = NNModel(params=NNModelParams(net=keyword_spec), batch_adapter=KeywordInputs(("features", "mask")))
        with pytest.raises(ValueError, match="one positional input"):
            keyword.train(
                params=_params(DataLoader(_Records(), batch_size=4), epochs=1), train_step_fn=mixup_train_step_factory()
            )
    finally:
        unregister_model_factory("tests.plain_linear", 1)


def test_lazy_modules_wrap_train_and_reload_into_a_fresh_lazy_module():
    def lazy() -> nn.Module:
        return nn.Sequential(nn.LazyLinear(8), nn.ReLU(), nn.Linear(8, 2))

    model = NNModel(module=lazy(), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    run = model.train(params=_params(_loader(), epochs=1))
    checkpoint = NNCheckpoint.load(run=run.id, type=Checkpoints.LAST)
    assert checkpoint is not None
    reloaded = NNModel.from_checkpoint(checkpoint, module=lazy())
    X = torch.randn(3, 4)
    np.testing.assert_array_equal(reloaded.predict(X).logits, model.predict(X).logits)


def test_modules_with_their_own_unpack_batch_keep_the_prediction_shortcuts():
    class Unpacking(Classifier):
        def unpack_batch(self, batch):
            x, y = batch
            return x, y  # a bare tensor input, not a tuple

    model = NNModel(module=Unpacking(), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    model.train(params=_params(_loader(), epochs=1))  # the bare input is one input, never split into rows
    X = torch.randn(5, 4)
    by_loader = model.predict(DataLoader(TensorDataset(X), batch_size=2)).logits  # 1-element batches
    np.testing.assert_allclose(by_loader, model.predict(X).logits, rtol=1e-6, atol=1e-7)


def test_runtime_run_ids_see_layer_hyperparameters():
    def run_id(dropout: float) -> str:
        module = nn.Sequential(nn.Linear(4, 8), nn.Dropout(dropout), nn.Linear(8, 2))
        model = NNModel(module=module, params=NNModelParams())
        return model.params.net.topology

    assert run_id(0.1) == run_id(0.1) and run_id(0.1) != run_id(0.5)


class _MixedAdapter(PositionalInputs):
    """Positional features plus a keyword mask."""

    def split(self, batch):
        return (batch["features"],), {"mask": batch["mask"]}, batch.get("labels")


class _MaskedClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 2)

    def forward(self, features, *, mask):
        return self.linear(features * mask)


def test_checkpoint_tsne_keeps_positional_and_keyword_inputs(monkeypatch):
    from nnx.vis_utils import VisUtils

    captured = _fake_tsne(monkeypatch)
    model = NNModel(module=_MaskedClassifier(), params=NNModelParams(), batch_adapter=_MixedAdapter())
    run = model.train(params=_params(DataLoader(_Records(), batch_size=4), epochs=1))
    checkpoint = NNCheckpoint.load(run=run.id, type=Checkpoints.LAST)
    assert checkpoint is not None
    ds = types.SimpleNamespace(output_dim=2, test_loader=DataLoader(_Records(8, 5), batch_size=4))
    VisUtils.two_dim_tsne_checkpoint_logits(
        checkpoint, ds, n_samples=7, renderer=None, module=_MaskedClassifier(), batch_adapter=_MixedAdapter()
    )
    assert captured["rows"] == 7


def test_a_materialized_lazy_module_resumes_statefully_from_last():
    # LAST is written after the fit: its optimizer topology has the materialized shapes.
    def lazy() -> nn.Module:
        return nn.Sequential(nn.LazyLinear(8), nn.ReLU(), nn.Linear(8, 2))

    module = lazy()
    run = NNModel(module=module, params=NNModelParams(loss=Losses.CROSS_ENTROPY)).train(params=_params(_loader()))
    resumed = lazy()
    resumed(torch.randn(1, 4))  # materialize before a warm resume, as documented
    model = NNModel(module=resumed, params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    warm = model.train(params=_params(_loader(), epochs=3, resume_from_run_id=run.id, resume_mode="stateful"))
    assert warm.resume_status is not None and warm.resume_status.mode == "stateful"


# --- lazy modules: one descriptor rule across materialization (#562) -----------------------------


def _lazy(width: int = 8, dropout: float = 0.0) -> nn.Module:
    return nn.Sequential(nn.LazyLinear(width), nn.Dropout(dropout), nn.ReLU(), nn.Linear(width, 2))


def _dry_run(module: nn.Module, *shape: int) -> nn.Module:
    module(torch.zeros(1, *(shape or (4,))))  # torch's recommended dry run materializes the lazy layers
    return module


def _is_uninitialized(module: nn.Module) -> bool:
    return any(nn.parameter.is_lazy(tensor) for tensor in module.state_dict().values())


def _train_lazy(module: nn.Module, **kwargs) -> tuple[NNModel, NNCheckpoint, str]:
    model = NNModel(module=module, params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    run = model.train(params=_params(_loader(), epochs=1, **kwargs))
    checkpoint = NNCheckpoint.load(run=run.id, type=Checkpoints.LAST)
    assert checkpoint is not None
    return model, checkpoint, run.id


def test_lazy_runs_reload_into_the_trained_module_and_into_fresh_instances():
    model_a, ckpt_a, _ = _train_lazy(_lazy())  # wrapped uninitialized
    model_b, ckpt_b, _ = _train_lazy(_dry_run(_lazy()), data_id="dry")  # wrapped after a dry run
    X = torch.randn(5, 4)
    for model, checkpoint, module in (
        (model_a, ckpt_a, model_a.net),
        (model_a, ckpt_a, _lazy()),
        (model_b, ckpt_b, _lazy()),
        (model_b, ckpt_b, _dry_run(_lazy())),
    ):
        reloaded = NNModel.from_checkpoint(checkpoint, module=module)
        assert reloaded.net is module
        np.testing.assert_array_equal(reloaded.predict(X).logits, model.predict(X).logits)
        # the reloaded module is materialized and matches its descriptor exactly
        assert not _is_uninitialized(module) and RuntimeModule.of(module) == reloaded.params.net
        assert reloaded.params.net == checkpoint.model_params.net  # the materialized descriptor it was checked against


def test_a_trained_lazy_module_rewraps_and_renders_its_checkpoint_tsne(monkeypatch):
    from nnx.vis_utils import VisUtils

    captured = _fake_tsne(monkeypatch)
    model, checkpoint, _ = _train_lazy(_lazy())
    assert model.params.net == RuntimeModule.of(model.net)  # refreshed once the module materialized
    assert checkpoint.model_params.net == model.params.net
    rewrapped = NNModel(module=model.net, params=model.params)
    assert rewrapped.net is model.net
    ds = types.SimpleNamespace(output_dim=2, test_loader=_loader(3))
    VisUtils.two_dim_tsne_checkpoint_logits(checkpoint, ds, n_samples=6, renderer=None, module=model.net)
    assert captured["rows"] == 6


def test_a_model_checkpoint_callback_describes_the_materialized_lazy_module():
    from nnx import ModelCheckpoint

    model = NNModel(module=_lazy(), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    run = model.train(params=_params(_loader(), epochs=1), callbacks=[ModelCheckpoint(epochs=[0], tag="snap")])
    snapshot = NNCheckpoint.from_file(f"runs/{run.id}/checkpoints/snap_e0.pt")
    assert snapshot is not None and snapshot.model_params.net == RuntimeModule.of(model.net)
    reloaded = NNModel.from_checkpoint(snapshot, module=model.net)
    assert reloaded.net is model.net


def test_lazy_run_ids_follow_the_documented_materialization_rule():
    def run_id(module: nn.Module, data_id: str) -> str:
        return (
            NNModel(module=module, params=NNModelParams(loss=Losses.CROSS_ENTROPY))
            .train(params=_params(_loader(), epochs=1, data_id=data_id, overwrite_existing=True))
            .id
        )

    uninitialized = NNModel(module=_lazy(), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    expected = NNRun(train=_params(_loader(), epochs=1, data_id="a"), model=uninitialized.params, net=None).id
    assert run_id(_lazy(), "a") == expected  # training keeps the run id reserved at wrap time
    dense = nn.Sequential(nn.Linear(4, 8), nn.Dropout(0.0), nn.ReLU(), nn.Linear(8, 2))
    # after a dry run, a lazy net has the run id of the equivalent dense net
    assert run_id(_dry_run(_lazy()), "b") == run_id(dense, "b")
    # wrapped before vs after materialization: two run ids, and a refusal that says so
    assert run_id(_lazy(), "c") != run_id(_dry_run(_lazy()), "c")
    materialized = NNModel(module=_dry_run(_lazy()), params=NNModelParams(loss=Losses.CROSS_ENTROPY)).params
    with pytest.raises(ValueError, match="before vs after materialization gets a different run id") as refused:
        NNModel(module=_lazy(), params=materialized)
    assert "dry-run forward" in str(refused.value)
    # uninitialized lazy nets for different input widths share a descriptor (documented: use data_id / salt)
    assert RuntimeModule.of(_lazy()) == RuntimeModule.of(_lazy())
    assert RuntimeModule.of(_dry_run(_lazy(), 4)) != RuntimeModule.of(_dry_run(_lazy(), 6))


def test_a_descriptor_taken_before_materialization_names_the_lazy_remedy():
    before = NNModel(module=_lazy(), params=NNModelParams(loss=Losses.CROSS_ENTROPY)).params
    with pytest.raises(ValueError, match="does not match the descriptor") as refused:
        NNModel(module=_dry_run(_lazy()), params=before)
    message = str(refused.value)
    assert "lazy" in message and "materializ" in message and "fresh, unmaterialized instance" in message
    assert NNModel(module=_lazy(), params=before).params == before  # an uninitialized instance still matches


def test_lazy_reloads_refuse_other_shapes_classes_and_hyperparameters_before_loading():
    class Other(nn.Sequential):
        pass

    _, checkpoint, _ = _train_lazy(_dry_run(_lazy()))
    shapes = nn.Sequential(nn.LazyLinear(8), nn.Dropout(0.0), nn.ReLU(), nn.Linear(8, 3))
    with pytest.raises(ValueError, match="does not match the saved weights"):
        NNModel.from_checkpoint(checkpoint, module=shapes)
    other = Other(nn.LazyLinear(8), nn.Dropout(0.0), nn.ReLU(), nn.Linear(8, 2))
    with pytest.raises(ValueError, match="does not match the descriptor"):
        NNModel.from_checkpoint(checkpoint, module=other)
    dropout = _lazy(dropout=0.5)
    with pytest.raises(ValueError, match="does not match the descriptor") as refused:
        NNModel.from_checkpoint(checkpoint, module=dropout)
    assert "once its lazy layers materialize" in str(refused.value)
    head = nn.Sequential(nn.Linear(4, 8), nn.Dropout(0.0), nn.ReLU(), nn.LazyLinear(3))
    _, dense_checkpoint, _ = _train_lazy(
        nn.Sequential(nn.Linear(4, 8), nn.Dropout(0.0), nn.ReLU(), nn.Linear(8, 2)), data_id="dense"
    )
    with pytest.raises(ValueError, match="does not match the descriptor"):
        NNModel.from_checkpoint(dense_checkpoint, module=head)
    for module in (shapes, other, dropout, head):
        assert _is_uninitialized(module)  # refused before any weight loaded


def test_only_a_lazy_reloads_weight_check_names_attached_submodules():
    import dataclasses

    probe = {"probe.weight": torch.zeros(3)}  # a top-level submodule the training run attached
    dense = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    _, checkpoint, _ = _train_lazy(dense, data_id="dense")
    attached = dataclasses.replace(checkpoint, net_state={**checkpoint.net_state, **probe})
    wider = nn.Sequential(nn.Linear(4, 9), nn.ReLU(), nn.Linear(9, 2))
    # a non-lazy descriptor mismatch is refused as is: excluding the probe would not help
    for excluded in ((), ("probe",)):
        with pytest.raises(ValueError, match="does not match the descriptor") as refused:
            NNModel.from_checkpoint(attached, module=wider, exclude_submodules=excluded)
        assert "exclude_submodules" not in str(refused.value) and "lazy" not in str(refused.value)
    # a lazy module checked against the saved weights is told what to exclude
    model, checkpoint, _ = _train_lazy(_dry_run(_lazy()), data_id="lazy")
    attached = dataclasses.replace(checkpoint, net_state={**checkpoint.net_state, **probe})
    module = _lazy()
    with pytest.raises(ValueError, match=r"exclude_submodules=\('probe',\)"):
        NNModel.from_checkpoint(attached, module=module)
    assert _is_uninitialized(module)
    reloaded = NNModel.from_checkpoint(attached, module=module, exclude_submodules=("probe",))
    X = torch.randn(5, 4)
    np.testing.assert_array_equal(reloaded.predict(X).logits, model.predict(X).logits)


def test_a_checkpoint_described_before_materialization_reloads_into_a_fresh_instance():
    import dataclasses

    model, checkpoint, _ = _train_lazy(_lazy())
    # what a checkpoint written before #562 holds: the descriptor taken at wrap time
    before = dataclasses.replace(checkpoint.model_params, net=RuntimeModule.of(_lazy()))
    older = dataclasses.replace(checkpoint, model_params=before)
    module = _lazy()
    reloaded = NNModel.from_checkpoint(older, module=module)
    X = torch.randn(5, 4)
    np.testing.assert_array_equal(reloaded.predict(X).logits, model.predict(X).logits)
    assert reloaded.params.net == RuntimeModule.of(module) == model.params.net  # described as materialized
    assert NNModel(module=module, params=reloaded.params).net is module


def _lazy_batchnorm() -> nn.Module:
    # a lazy norm layer's batch counter is the one tensor torch's lazy layers create that is not lazy
    return nn.Sequential(nn.LazyLinear(8), nn.LazyBatchNorm1d(), nn.ReLU(), nn.Linear(8, 2))


def _top_level_lazy() -> nn.Module:
    return nn.LazyLinear(2)


def _first_lazy_linear(module: nn.Module) -> nn.Module:
    return next(sub for sub in module.modules() if isinstance(sub, nn.Linear))


@pytest.mark.parametrize("build", [_lazy, _lazy_batchnorm, _top_level_lazy], ids=["linear", "batchnorm", "top-level"])
def test_a_loaded_lazy_module_against_a_descriptor_taken_before_materialization_names_the_lazy_remedy(build):
    import dataclasses

    model, checkpoint, _ = _train_lazy(build())
    wrap_time = NNModel(module=build(), params=NNModelParams(loss=Losses.CROSS_ENTROPY)).params
    older = dataclasses.replace(
        checkpoint, model_params=dataclasses.replace(checkpoint.model_params, net=wrap_time.net)
    )

    def loaded() -> nn.Module:
        module = build()
        module.load_state_dict(checkpoint.net_state)  # weights in, not yet a forward
        return module

    for reload in (
        lambda module: NNModel(module=module, params=wrap_time),
        lambda module: NNModel.from_checkpoint(older, module=module),
    ):
        module = loaded()
        with pytest.raises(ValueError, match="does not match the descriptor") as refused:
            reload(module)
        message = str(refused.value)
        assert "before vs after materialization" in message and "fresh, unmaterialized instance" in message
        assert "hyperparameters or shapes differ" not in message
        lazy = _first_lazy_linear(module)
        assert type(lazy) is nn.LazyLinear and hasattr(lazy, "_initialize_hook")  # left as given
    # the remedy: a fresh instance still matches the wrap-time descriptor and reloads the weights
    assert NNModel(module=build(), params=wrap_time).params == wrap_time
    reloaded = NNModel.from_checkpoint(older, module=build())
    X = torch.randn(5, 4)
    np.testing.assert_array_equal(reloaded.predict(X).logits, model.predict(X).logits)


def test_a_loaded_lazy_module_with_other_hyperparameters_does_not_blame_saved_weights():
    _, checkpoint, _ = _train_lazy(_lazy())
    # without saved weights, a real mismatch is not blamed on them
    materialized = NNModel(module=_dry_run(_lazy()), params=NNModelParams(loss=Losses.CROSS_ENTROPY)).params
    dropout = _lazy(dropout=0.5)
    dropout.load_state_dict(checkpoint.net_state)
    with pytest.raises(ValueError, match="once its lazy layers materialize") as refused:
        NNModel(module=dropout, params=materialized)
    assert "saved weights" not in str(refused.value)


def test_an_uninitialized_module_cannot_match_a_materialized_descriptor_without_weights():
    materialized = NNModel(module=_dry_run(_lazy()), params=NNModelParams(loss=Losses.CROSS_ENTROPY)).params
    module = _lazy()
    with pytest.raises(ValueError, match="lazy layers that are not materialized") as refused:
        NNModel(module=module, params=materialized)
    assert "dry-run forward" in str(refused.value) and "from_checkpoint" in str(refused.value)
    assert _is_uninitialized(module)
    # loaded weights (not yet a forward) are enough: the wrap completes the materialization
    module.load_state_dict(_dry_run(_lazy()).state_dict())
    assert NNModel(module=module, params=materialized).params == materialized
    assert RuntimeModule.of(module) == materialized.net


class _ImageLoader:
    @staticmethod
    def of(shape: tuple[int, ...]) -> DataLoader:
        generator = torch.Generator().manual_seed(0)
        X = torch.randn(12, *shape, generator=generator)
        return DataLoader(TensorDataset(X, (X.flatten(1)[:, 0] > 0).long()), batch_size=4)


_LAZY_CONV_AND_NORM_CASES = [
    (
        lambda: nn.Sequential(nn.LazyConv1d(4, 3, groups=2), nn.LazyBatchNorm1d(), nn.Flatten(), nn.LazyLinear(2)),
        (2, 6),
    ),
    (
        # in_channels (4) differs from out_channels / groups (3): the
        # transposed weight (4, 3, k, k) tells its two dimensions apart
        lambda: nn.Sequential(
            nn.LazyConvTranspose2d(6, 2, groups=2),
            nn.LazyInstanceNorm2d(affine=True),
            nn.Flatten(),
            nn.LazyLinear(2),
        ),
        (4, 3, 3),
    ),
    (
        # running statistics only: they give num_features
        lambda: nn.Sequential(nn.LazyConv1d(4, 3), nn.LazyBatchNorm1d(affine=False), nn.Flatten(), nn.LazyLinear(2)),
        (2, 6),
    ),
    (
        # no tensors at all: nothing to load, and num_features stays 0 as in a dry run
        lambda: nn.Sequential(
            nn.LazyConv1d(4, 3),
            nn.LazyBatchNorm1d(affine=False, track_running_stats=False),
            nn.Flatten(),
            nn.LazyLinear(2),
        ),
        (2, 6),
    ),
]
_LAZY_CONV_AND_NORM_IDS = [
    "conv1d-batchnorm",
    "convtranspose2d-instancenorm",
    "conv1d-batchnorm-stats",
    "conv1d-batchnorm-bare",
]
_LAZY_CONV_AND_NORM_NETS = pytest.mark.parametrize(
    ("build", "shape"), _LAZY_CONV_AND_NORM_CASES, ids=_LAZY_CONV_AND_NORM_IDS
)
# torch's own forward fails on a loaded affine LazyInstanceNorm (num_features stays 0): dry-run it before loading
_LOADED_THEN_FORWARDED_NETS = pytest.mark.parametrize(
    ("build", "shape"),
    [
        case
        for case, id_ in zip(_LAZY_CONV_AND_NORM_CASES, _LAZY_CONV_AND_NORM_IDS, strict=True)
        if "instancenorm" not in id_
    ],
    ids=[id_ for id_ in _LAZY_CONV_AND_NORM_IDS if "instancenorm" not in id_],
)


@_LAZY_CONV_AND_NORM_NETS
def test_lazy_conv_and_norm_layers_reload_into_fresh_instances(build, shape):
    module = build()
    module(torch.zeros(2, *shape))
    model = NNModel(module=module, params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    run = model.train(params=_params(_ImageLoader.of(shape), epochs=1))
    checkpoint = NNCheckpoint.load(run=run.id, type=Checkpoints.LAST)
    assert checkpoint is not None
    fresh = build()
    reloaded = NNModel.from_checkpoint(checkpoint, module=fresh)
    assert RuntimeModule.of(fresh) == model.params.net
    X = torch.randn(3, *shape)
    np.testing.assert_allclose(reloaded.predict(X).logits, model.predict(X).logits, rtol=1e-6, atol=1e-6)


@_LOADED_THEN_FORWARDED_NETS
@pytest.mark.parametrize("load", ["module", "layers"])
def test_lazy_weights_loaded_after_the_wrap_reload_into_fresh_instances(build, shape, load):
    """Torch's own first forward on loaded weights leaves a lazy conv's
    in_channels and a norm's num_features at 0; NNx sets them as a dry run
    does when it describes the module afresh, so such a run reloads into
    fresh instances (#562). The wrap leaves the module as given."""
    source = build()
    source(torch.zeros(2, *shape))  # a dry run
    module = build()
    if load == "layers":  # one layer before the wrap, the others after it, layer by layer
        module[0].load_state_dict(source[0].state_dict())
    hooks = [(len(sub._forward_pre_hooks), len(sub._forward_hooks)) for sub in module.modules()]
    model = NNModel(module=module, params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    assert [(len(sub._forward_pre_hooks), len(sub._forward_hooks)) for sub in module.modules()] == hooks
    assert model.params.net == RuntimeModule.of(model.net)
    if load == "module":
        model.net.load_state_dict(source.state_dict())
    else:
        for layer, weights in list(zip(model.net, source, strict=True))[1:]:
            layer.load_state_dict(weights.state_dict())
    run = model.train(params=_params(_ImageLoader.of(shape), epochs=1))
    assert repr(model.net) == repr(source)  # described as the dry run
    checkpoint = NNCheckpoint.load(run=run.id, type=Checkpoints.LAST)
    assert checkpoint is not None
    assert checkpoint.model_params.net == model.params.net == RuntimeModule.of(model.net) == RuntimeModule.of(source)
    X = torch.randn(3, *shape)
    for module in (build(), model.net):
        reloaded = NNModel.from_checkpoint(checkpoint, module=module)
        assert RuntimeModule.of(module) == checkpoint.model_params.net  # materialized in the run's form
        np.testing.assert_allclose(reloaded.predict(X).logits, model.predict(X).logits, rtol=1e-6, atol=1e-6)


def test_a_top_level_lazy_layer_reloads_rewraps_and_is_described_as_materialized():
    # nn.LazyLinear switches its class to nn.Linear when it materializes
    model_a, ckpt_a, _ = _train_lazy(nn.LazyLinear(2))  # wrapped uninitialized
    model_b, ckpt_b, _ = _train_lazy(_dry_run(nn.LazyLinear(2)), data_id="dry")  # wrapped after a dry run
    assert model_a.params.net == RuntimeModule.of(model_a.net) == ckpt_a.model_params.net
    assert model_a.params.net.module == "torch.nn.modules.linear.Linear"
    X = torch.randn(5, 4)
    for model, checkpoint, module in (
        (model_a, ckpt_a, model_a.net),
        (model_a, ckpt_a, nn.LazyLinear(2)),
        (model_b, ckpt_b, nn.LazyLinear(2)),
        (model_b, ckpt_b, _dry_run(nn.LazyLinear(2))),
    ):
        reloaded = NNModel.from_checkpoint(checkpoint, module=module)
        assert reloaded.net is module and type(module) is nn.Linear
        np.testing.assert_array_equal(reloaded.predict(X).logits, model.predict(X).logits)
        assert RuntimeModule.of(module) == reloaded.params.net
    assert NNModel(module=model_a.net, params=model_a.params).net is model_a.net
    # a descriptor taken before materialization names the lazy remedy, not just two hashes
    before = NNModel(module=nn.LazyLinear(2), params=NNModelParams(loss=Losses.CROSS_ENTROPY)).params
    with pytest.raises(ValueError, match="fresh, unmaterialized instance"):
        NNModel(module=_dry_run(nn.LazyLinear(2)), params=before)
    with pytest.raises(ValueError, match="lazy layers that are not materialized"):
        NNModel(module=nn.LazyLinear(2), params=model_a.params)
    with pytest.raises(ValueError, match="does not match the descriptor"):
        NNModel.from_checkpoint(ckpt_a, module=nn.LazyLinear(3))


class _LazyScale(LazyModuleMixin, nn.Module):
    """A lazy layer torch does not ship: NNx cannot tell what its forward infers."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.parameter.UninitializedParameter()

    def initialize_parameters(self, x: torch.Tensor) -> None:
        if self.has_uninitialized_params():
            with torch.no_grad():
                self.weight.materialize((x.shape[-1],))
                self.weight.fill_(1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.weight


def test_a_custom_lazy_layer_keeps_its_wrap_time_descriptor():
    def build() -> nn.Module:
        return nn.Sequential(_LazyScale(), nn.Linear(4, 2))

    model, checkpoint, _ = _train_lazy(build())
    # nothing could check a fresh instance against a materialized descriptor, so none is taken
    assert checkpoint.model_params.net == model.params.net == RuntimeModule.of(build())
    fresh = build()
    reloaded = NNModel.from_checkpoint(checkpoint, module=fresh)
    X = torch.randn(5, 4)
    np.testing.assert_array_equal(reloaded.predict(X).logits, model.predict(X).logits)
    # a run wrapped after a dry run reloads into a dry-run instance; the refusal says so
    _, dry_checkpoint, _ = _train_lazy(_dry_run(build()), data_id="dry")
    with pytest.raises(ValueError, match="before passing it as module=") as refused:
        NNModel.from_checkpoint(dry_checkpoint, module=build())
    assert "NNModel.from_checkpoint(" not in str(refused.value) and "torch does not ship" in str(refused.value)
    # and the run wrapped uninitialized does not reload into a dry-run instance: the refusal names the remedy
    with pytest.raises(ValueError, match="does not match the descriptor") as refused:
        NNModel.from_checkpoint(checkpoint, module=_dry_run(build()))
    assert "fresh, unmaterialized instance" in str(refused.value)
    assert "not materialized yet" not in str(refused.value)
    assert NNModel.from_checkpoint(dry_checkpoint, module=_dry_run(build())).params == dry_checkpoint.model_params


def test_a_materialized_lazy_model_trains_again_under_its_materialized_run_id():
    params = _params(_loader(), epochs=1, overwrite_existing=True)
    model = NNModel(module=_lazy(), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    first = model.train(params=params).id
    second = model.train(params=params).id
    dry = NNModel(module=_dry_run(_lazy()), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    # documented: once materialized, the model is described (and its later runs keyed) as a dry-run-wrapped one
    assert first != second == NNRun(train=params, model=dry.params, net=None).id


def test_a_refused_lazy_reload_leaves_the_module_unmaterialized():
    _, checkpoint, _ = _train_lazy(_dry_run(_lazy()))
    fresh = _lazy()
    with pytest.raises(TypeError, match="batch_adapter"):
        NNModel.from_checkpoint(checkpoint, module=fresh, batch_adapter=object())  # type: ignore[arg-type]
    assert _is_uninitialized(fresh) and type(fresh[0]) is nn.LazyLinear

    # the refused reload's saved weights do not reach a later constructor, even when a subclass's
    # constructor fails before NNModel's could consume them
    class Refuses(NNModel):
        def __init__(self, **kwargs) -> None:
            raise RuntimeError("refused before NNModel.__init__")

    with pytest.raises(RuntimeError, match="before NNModel"):
        Refuses.from_checkpoint(checkpoint, module=fresh)
    with pytest.raises(ValueError, match="lazy layers that are not materialized"):
        NNModel(module=fresh, params=checkpoint.model_params)
    loaded = _lazy()
    loaded.load_state_dict(checkpoint.net_state)  # weights in, not yet a forward
    with pytest.raises(TypeError, match="batch_adapter"):
        NNModel(module=loaded, params=checkpoint.model_params, batch_adapter=object())  # type: ignore[arg-type]
    assert type(loaded[0]) is nn.LazyLinear and hasattr(loaded[0], "_initialize_hook")


@pytest.mark.parametrize("materialize", ["predict", "evaluate", "forward"])
def test_a_lazy_module_materialized_outside_training_is_described_as_materialized(materialize):
    model = NNModel(module=_lazy(), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    if materialize == "predict":
        model.predict(torch.randn(3, 4))
    elif materialize == "evaluate":
        model.evaluate(_loader())
    else:
        model.net(torch.randn(3, 4))  # a direct call of the wrapped module
    assert model.params.net == RuntimeModule.of(model.net)
    assert NNModel(module=model.net, params=model.params).net is model.net
    params = _params(_loader(), epochs=1)
    dry = NNModel(module=_dry_run(_lazy()), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    # the module had materialized when train() started: the run takes the materialized id
    assert model.train(params=params).id == NNRun(train=params, model=dry.params, net=None).id


def test_a_lazy_layer_the_forward_never_reaches_keeps_the_wrap_time_descriptor():
    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.body = nn.LazyLinear(2)
            self.unused = nn.LazyLinear(3)  # never called by forward

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.body(x)

    model = NNModel(module=Net(), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    wrap_time = model.params.net
    model.predict(torch.randn(3, 4))
    # documented: the module has not fully materialized, so its descriptor is not taken afresh
    assert model.params.net == wrap_time != RuntimeModule.of(model.net)


class _Unreached(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.body = nn.LazyLinear(2)
        self.unused = nn.LazyLinear(3)  # never called by forward

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


def test_a_run_with_a_lazy_layer_the_forward_never_reached_names_the_fresh_instance_remedy():
    model, checkpoint, _ = _train_lazy(_Unreached())
    assert not checkpoint.transforms
    with pytest.raises(ValueError, match="never reached") as refused:
        NNModel.from_checkpoint(checkpoint, module=model.net)
    message = str(refused.value)
    assert "fresh, unmaterialized instance" in message and "recorded transforms" not in message
    with pytest.raises(ValueError, match="forward path") as refused:
        NNModel(module=model.net, params=model.params)
    assert "fresh, unmaterialized instance" in str(refused.value)
    other = _Unreached()
    other.body = nn.LazyLinear(3)  # a fresh instance that really differs: the refusal says so too
    with pytest.raises(ValueError, match="hyperparameters or shapes differ"):
        NNModel.from_checkpoint(checkpoint, module=other)
    reloaded = NNModel.from_checkpoint(checkpoint, module=_Unreached())  # the remedy
    X = torch.randn(5, 4)
    np.testing.assert_array_equal(reloaded.predict(X).logits, model.predict(X).logits)


def test_a_dry_run_wrapped_run_with_a_lazy_layer_the_forward_never_reached_names_the_dry_run_remedy():
    model, checkpoint, _ = _train_lazy(_dry_run(_Unreached()))
    with pytest.raises(ValueError, match="dry-run the same way"):
        NNModel.from_checkpoint(checkpoint, module=_Unreached())
    X = torch.randn(5, 4)
    for module in (_dry_run(_Unreached()), model.net):
        reloaded = NNModel.from_checkpoint(checkpoint, module=module)
        np.testing.assert_array_equal(reloaded.predict(X).logits, model.predict(X).logits)


def test_a_materialized_lazy_modules_descriptor_stays_fixed_after_it_is_taken():
    """Taken afresh once: an edit after that is the caller's change, as for a dense module."""
    model = NNModel(module=_lazy(), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    model.predict(torch.randn(3, 4))
    materialized = model.params.net
    assert materialized == RuntimeModule.of(model.net)
    model.net[1].p = 0.5  # a layer hyperparameter edited after materialization
    assert model.params.net == materialized != RuntimeModule.of(model.net)


def test_a_net_of_another_class_put_in_while_lazy_keeps_the_wrap_time_descriptor():
    class Other(nn.Sequential):
        pass

    model = NNModel(module=_lazy(), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    wrap_time = model.params.net
    model.net = Other(nn.Linear(4, 8), nn.Dropout(0.0), nn.ReLU(), nn.Linear(8, 2))  # the same state keys
    assert model.params.net == wrap_time


def test_a_lazy_module_whose_state_keys_change_before_it_materializes_keeps_the_wrap_time_descriptor():
    model = NNModel(module=_lazy(), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    wrap_time = model.params.net
    model.net.register_buffer("probe", torch.zeros(1))  # a change to the state keys: not materialization
    model.predict(torch.randn(3, 4))
    assert model.params.net == wrap_time


def test_a_pending_lazy_layer_replaced_before_the_first_forward_still_refreshes_the_descriptor():
    """A lazy layer re-created after the wrap (same state keys) is the one the
    forward materializes, so params describe the trained module (#562)."""
    model = NNModel(
        module=nn.Sequential(nn.LazyLinear(8), nn.ReLU(), nn.LazyLinear(2)),
        params=NNModelParams(loss=Losses.CROSS_ENTROPY),
    )
    assert model.params.net is not None  # a read while every lazy layer is pending
    model.net[2] = nn.LazyLinear(2)  # a re-created head: the same state keys
    run = model.train(params=_params(_loader(), epochs=1))
    assert model.params.net == RuntimeModule.of(model.net)
    checkpoint = NNCheckpoint.load(run=run.id, type=Checkpoints.LAST)
    assert checkpoint is not None
    assert NNModel.from_checkpoint(checkpoint, module=model.net).net is model.net
    assert NNModel(module=model.net, params=model.params).net is model.net


def test_a_replaced_lazy_conv_loaded_after_the_wrap_reloads_into_fresh_instances():
    """A lazy layer put in after the wrap and loaded there materializes as
    torch leaves a loaded layer; the run still reloads into fresh instances
    (#562)."""

    def build() -> nn.Module:
        return nn.Sequential(nn.LazyConv1d(4, 3), nn.Flatten(), nn.LazyLinear(2))

    source = _dry_run(build(), 2, 6)
    model = NNModel(module=build(), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    assert model.params.net is not None
    model.net[0] = nn.LazyConv1d(4, 3)  # a re-created layer: the same state keys
    model.net.load_state_dict(source.state_dict())
    run = model.train(params=_params(_ImageLoader.of((2, 6)), epochs=1))
    checkpoint = NNCheckpoint.load(run=run.id, type=Checkpoints.LAST)
    assert checkpoint is not None and checkpoint.model_params.net == RuntimeModule.of(model.net)
    reloaded = NNModel.from_checkpoint(checkpoint, module=build())
    X = torch.randn(3, 2, 6)
    np.testing.assert_allclose(reloaded.predict(X).logits, model.predict(X).logits, rtol=1e-6, atol=1e-6)


class _Deep(nn.Module):
    """``depth`` dense layers on the forward path, a lazy head, and a lazy
    layer the forward reaches only once ``reach`` is set."""

    def __init__(self, depth: int) -> None:
        super().__init__()
        self.body = nn.Sequential(*(nn.Linear(4, 4) for _ in range(depth)))
        self.out = nn.LazyLinear(2)
        self.unused = nn.LazyLinear(3)
        self.reach = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.body(x)
        return self.out(h) + self.unused(h)[:, :2] if self.reach else self.out(h)


@pytest.mark.parametrize("depth", [2, 200])
def test_a_params_read_with_a_lazy_layer_the_forward_never_reaches_visits_no_module(monkeypatch, depth):
    """While a lazy layer stays pending, a params read checks only the lazy
    layers NNx saw, at their places: its work does not grow with the module."""
    model = NNModel(module=_Deep(depth), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    wrap_time = model.params.net
    model.predict(torch.randn(3, 4))
    visits = [0]
    named_modules = nn.Module.named_modules

    def counted(self, *args, **kwargs):
        for item in named_modules(self, *args, **kwargs):
            visits[0] += 1
            yield item

    monkeypatch.setattr(nn.Module, "named_modules", counted)
    for _ in range(50):
        assert model.params.net == wrap_time
    assert visits[0] == 0


def test_a_lazy_layer_reached_after_reads_that_skipped_the_walk_refreshes_the_descriptor():
    model = NNModel(module=_Deep(2), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    wrap_time = model.params.net
    model.predict(torch.randn(3, 4))
    assert model.params.net == wrap_time
    model.net.reach = True
    model.predict(torch.randn(3, 4))
    assert model.params.net == RuntimeModule.of(model.net) != wrap_time


def test_a_pending_lazy_layer_replaced_after_reads_that_skipped_the_walk_is_seen():
    """A layer put in place of a lazy layer NNx saw pending is seen at the
    next read, as a walk of the module sees it."""
    model = NNModel(module=_Deep(2), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    wrap_time = model.params.net
    model.predict(torch.randn(3, 4))
    assert model.params.net == wrap_time  # `unused` stays pending
    model.net.unused = nn.Linear(4, 3)  # the same state keys, and nothing pending now
    assert model.params.net == RuntimeModule.of(model.net) != wrap_time


def test_a_loaded_lazy_conv_put_in_place_of_a_materialized_one_is_settled():
    """A lazy layer re-created where one had materialized, after a walk that
    found other layers pending, is still seen and settled (#562)."""

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv, self.flat = nn.LazyConv1d(4, 3), nn.Flatten()
            self.head, self.extra = nn.LazyLinear(2), nn.LazyLinear(2)
            self.reach = False

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.flat(self.conv(x))
            return self.head(h) + self.extra(h) if self.reach else self.head(h)

    model = NNModel(module=Net(), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    X = torch.randn(3, 2, 6)
    model.predict(X)  # conv and head materialize; extra stays pending
    model.net.head = nn.Linear(16, 2)  # the same state keys: the next read walks the module
    assert model.params.net is not None
    model.net.conv = nn.LazyConv1d(4, 3)  # where a materialized lazy layer was
    model.net.conv.load_state_dict({"weight": torch.randn(4, 2, 3), "bias": torch.zeros(4)})
    assert model.params.net is not None  # a read before its first forward
    model.net.reach = True
    model.predict(X)  # torch's forward on loaded weights leaves in_channels at 0
    assert model.net.conv.in_channels == 2  # settled as a dry run sets it
    assert model.params.net == RuntimeModule.of(model.net)


class _SwapNet(nn.Module):
    """A dense conv to swap for a lazy one, a lazy head, and a lazy layer the
    forward reaches only once ``reach`` is set."""

    def __init__(self) -> None:
        super().__init__()
        self.conv, self.flat = nn.Conv1d(2, 4, 3), nn.Flatten()
        self.head, self.extra = nn.LazyLinear(2), nn.LazyLinear(2)
        self.reach = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.flat(self.conv(x))
        return self.head(h) + self.extra(h) if self.reach else self.head(h)


def _swap_in_a_loaded_lazy_conv(model: NNModel) -> None:
    # At a name NNx never recorded, while `extra` stays pending.
    model.net.conv = nn.LazyConv1d(4, 3)
    model.net.conv.load_state_dict({"weight": torch.randn(4, 2, 3), "bias": torch.zeros(4)})


def test_a_loaded_lazy_layer_swapped_in_where_none_was_lazy_is_settled_when_reached_later():
    """A module registered after the wrap makes the next read walk the module,
    so a loaded lazy conv swapped in for a dense one is seen pending, and
    settled once the last lazy layer materializes (#562)."""
    model = NNModel(module=_SwapNet(), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    X = torch.randn(3, 2, 6)
    model.predict(X)  # head materializes; extra stays pending
    _swap_in_a_loaded_lazy_conv(model)
    model.predict(X)  # conv materializes alone; extra stays pending
    model.net.reach = True
    model.predict(X)
    assert model.net.conv.in_channels == 2  # torch's forward on loaded weights leaves 0
    assert model.params.net == RuntimeModule.of(model.net)


def test_a_loaded_lazy_layer_swapped_in_where_none_was_lazy_is_settled_by_the_next_predict():
    model = NNModel(module=_SwapNet(), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    X = torch.randn(3, 2, 6)
    model.predict(X)
    _swap_in_a_loaded_lazy_conv(model)
    model.net.reach = True
    model.predict(X)  # conv and extra materialize in the same forward
    assert model.net.conv.in_channels == 2
    assert model.params.net == RuntimeModule.of(model.net)


def _count_walks(monkeypatch) -> list[int]:
    """Count the walks of a module for pending lazy layers from here on."""
    import nnx.nn.nn_model as nn_model

    walks = [0]
    pending = nn_model._pending_lazy_modules

    def counted(module):
        walks[0] += 1
        return pending(module)

    monkeypatch.setattr(nn_model, "_pending_lazy_modules", counted)
    return walks


def test_training_with_a_lazy_layer_the_forward_never_reaches_walks_the_module_at_no_batch(monkeypatch):
    """train() reads params about twice per batch: none of those reads walks
    the module, since nothing is registered per batch."""
    model = NNModel(module=_Deep(2), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    model.predict(torch.randn(3, 4))
    walks = _count_walks(monkeypatch)
    run = model.train(params=_params(_loader()))
    assert len(run.idps) == 6 and walks[0] == 0


class _Slicing(nn.Module):
    """A forward that slices a ModuleList, which registers its layers in a new
    ModuleList at every call, and a lazy layer the forward never reaches."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(4, 4) for _ in range(3))
        self.out, self.unused = nn.LazyLinear(2), nn.LazyLinear(3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers[:-1]:
            x = layer(x)
        return self.out(self.layers[-1](x))


def test_a_forward_that_slices_a_module_list_walks_the_module_at_no_batch(monkeypatch):
    """Only a registration that brings a pending lazy layer makes a read walk
    the module again: the dense layers a slice registers bring none."""
    model = NNModel(module=_Slicing(), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    wrap_time = model.params.net
    model.predict(torch.randn(3, 4))
    walks = _count_walks(monkeypatch)
    run = model.train(params=_params(_loader()))
    assert len(run.idps) == 6 and walks[0] == 0
    assert model.params.net == wrap_time  # `unused` stays pending


def test_a_loaded_lazy_layer_swapped_in_inside_torch_compile_is_settled_when_reached_later():
    """A registration traced by torch.compile lands on the module without a
    count dynamo could guard on: it still makes the next read walk the module,
    so the swapped-in lazy conv is seen pending and settled (#562)."""
    model = NNModel(module=_SwapNet(), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    X = torch.randn(3, 2, 6)
    model.predict(X)  # head materializes; extra stays pending
    layer = nn.LazyConv1d(4, 3)
    layer.load_state_dict({"weight": torch.randn(4, 2, 3), "bias": torch.zeros(4)})

    @torch.compile(backend="eager")
    def swap(net: nn.Module, layer: nn.Module, x: torch.Tensor) -> torch.Tensor:
        net.conv = layer
        return x + 1

    try:
        swap(model.net, layer, torch.zeros(1))
    finally:
        torch._dynamo.reset()
    assert model.net.conv is layer
    model.predict(X)  # conv materializes alone; extra stays pending
    model.net.reach = True
    model.predict(X)
    assert model.net.conv.in_channels == 2  # torch's forward on loaded weights leaves 0
    assert model.params.net == RuntimeModule.of(model.net)


def test_the_registration_hook_is_installed_only_for_a_pending_lazy_module():
    """NNx counts module registrations with a process-wide torch hook only once
    it wraps a module with a pending lazy layer: a fresh interpreter that trains,
    predicts with and copies a dense and a dry-run lazy model has none."""
    import os
    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent(
        """
        import copy, os, pickle, tempfile
        import torch
        import torch.nn.modules.module as torch_module
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
        import nnx.models
        from nnx import Losses, NNModel, NNModelParams, NNOptimParams, NNTrainParams

        os.chdir(tempfile.mkdtemp())
        X = torch.randn(8, 4)
        loader = DataLoader(TensorDataset(X, (X[:, 0] > 0).long()), batch_size=4)
        dry_run = nn.Sequential(nn.LazyLinear(2))
        dry_run(X)
        for module in (nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2)), dry_run):
            model = NNModel(module=module, params=NNModelParams(loss=Losses.CROSS_ENTROPY))
            assert model.params.net is not None
            model.predict(X)
            model.train(
                params=NNTrainParams(
                    n_epochs=1,
                    train_loader=loader,
                    optim=NNOptimParams.builder().sgd(max_lr=0.05).build(),
                    save_phase_checkpoints=False,
                )
            )
            assert pickle.loads(pickle.dumps(model)).params == copy.deepcopy(model).params
        assert nnx.models._REGISTRATION_HOOK == [], nnx.models._REGISTRATION_HOOK
        assert not torch_module._global_module_registration_hooks
        NNModel(module=nn.Sequential(nn.LazyLinear(2)), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
        assert nnx.models._REGISTRATION_HOOK and torch_module._global_module_registration_hooks
        """
    )
    run = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env={**os.environ, "NNX_TQDM_DISABLE": "1"},
    )
    assert run.returncode == 0, run.stderr


def test_the_wrap_adds_no_hook_to_a_lazy_module():
    """Nothing of NNx is put on a caller's module (#562): it scripts, compiles
    and pickles as torch alone leaves it."""
    net = _lazy()
    before = [
        (len(sub._forward_pre_hooks), len(sub._forward_hooks), len(sub._load_state_dict_post_hooks))
        for sub in net.modules()
    ]
    model = NNModel(module=net, params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    after = [
        (len(sub._forward_pre_hooks), len(sub._forward_hooks), len(sub._load_state_dict_post_hooks))
        for sub in net.modules()
    ]
    assert after == before
    net(torch.zeros(1, 4))  # a direct forward
    assert model.params.net == RuntimeModule.of(net)
    torch.jit.script(net)  # no NNx hook to trip it


def test_params_stays_in_the_instance_dict_for_pickles_across_versions():
    """params became a property in #562 but keeps its instance-dict entry, so
    pickles load in older and newer nnx alike."""
    import pickle

    model = NNModel(module=Classifier(), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    assert model.__dict__["params"] is model.params and "_params" not in model.__dict__
    loaded = pickle.loads(pickle.dumps(model))
    assert loaded.params == model.params
    assert loaded.predict(torch.zeros(2, 4)).classes.shape == (2,)


def test_mock_patch_object_restores_params():
    from unittest import mock

    model = NNModel(module=Classifier(), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    original = model.params
    with mock.patch.object(model, "params", replace(original, mixed_precision=True)):
        assert model.params.mixed_precision
    assert model.params == original
    del model.params
    with pytest.raises(AttributeError):
        _ = model.params


class _WithHead(NNModel):
    """A subclass that adapts the module it is given before NNModel wraps it."""

    def __init__(self, *, params: NNModelParams, module: nn.Module, **kwargs) -> None:
        super().__init__(params=params, module=nn.Sequential(module, nn.ReLU(), nn.Linear(8, 2)), **kwargs)


@pytest.mark.parametrize("backbone", [lambda: nn.Linear(4, 8), lambda: nn.LazyLinear(8)], ids=["dense", "lazy"])
def test_a_subclass_that_adapts_its_module_reloads_through_from_checkpoint(backbone):
    """from_checkpoint checks the module the constructor wraps, not the one
    the caller passed: a subclass that adapts it reloads as before #562."""
    model = _WithHead(params=NNModelParams(loss=Losses.CROSS_ENTROPY), module=backbone())
    run = model.train(params=_params(_loader(), epochs=1))
    checkpoint = NNCheckpoint.load(run=run.id, type=Checkpoints.LAST)
    assert checkpoint is not None
    reloaded = _WithHead.from_checkpoint(checkpoint, module=backbone())
    X = torch.randn(5, 4)
    np.testing.assert_array_equal(reloaded.predict(X).logits, model.predict(X).logits)


class _WithTeacher(NNModel):
    """A subclass that builds another model before NNModel wraps its own."""

    def __init__(self, *, params: NNModelParams, module: nn.Module, **kwargs) -> None:
        self.teacher = NNModel(module=_lazy(), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
        super().__init__(params=params, module=module, **kwargs)


def test_from_checkpoints_saved_weights_reach_only_the_model_it_builds():
    model = _WithTeacher(params=NNModelParams(loss=Losses.CROSS_ENTROPY), module=_lazy())
    run = model.train(params=_params(_loader(), epochs=1))
    checkpoint = NNCheckpoint.load(run=run.id, type=Checkpoints.LAST)
    assert checkpoint is not None
    reloaded = _WithTeacher.from_checkpoint(checkpoint, module=_lazy())  # a fresh lazy instance
    X = torch.randn(5, 4)
    np.testing.assert_array_equal(reloaded.predict(X).logits, model.predict(X).logits)
    assert _is_uninitialized(reloaded.teacher.net)  # the teacher saw none of them


def test_a_wrapped_lazy_module_compiles_with_fullgraph():
    model = NNModel(module=_lazy(), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    compiled = torch.compile(model.net, backend="eager", fullgraph=True)  # still lazy: dynamo traces its first forward
    assert compiled(torch.zeros(2, 4)).shape == (2, 2)
    assert model.params.net == RuntimeModule.of(model.net)


def test_a_top_level_lazy_norm_loaded_after_the_wrap_reloads_into_a_fresh_instance():
    source = nn.LazyBatchNorm1d()
    source(torch.randn(3, 4))
    model = NNModel(module=nn.LazyBatchNorm1d(), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    model.net.load_state_dict(source.state_dict())
    run = model.train(params=_params(_loader(), epochs=1))
    checkpoint = NNCheckpoint.load(run=run.id, type=Checkpoints.LAST)
    assert checkpoint is not None
    reloaded = NNModel.from_checkpoint(checkpoint, module=nn.LazyBatchNorm1d())
    X = torch.randn(5, 4)
    np.testing.assert_allclose(reloaded.predict(X).logits, model.predict(X).logits, rtol=1e-6, atol=1e-6)


def test_a_reload_refused_for_a_dtype_names_it():
    model = NNModel(module=_lazy(), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    model.net(torch.zeros(1, 4))
    model.net.double()
    checkpoint = NNCheckpoint(idp=None, model_params=model.params, net_params=None, net_state=model.net.state_dict())
    with pytest.raises(ValueError, match="torch.float64, unlike the module: cast it the same way"):
        NNModel.from_checkpoint(checkpoint, module=_lazy())
    NNModel.from_checkpoint(checkpoint, module=_lazy().double())


def _deep_lazy(n_conv: int = 12) -> nn.Module:
    layers: list[nn.Module] = [layer for _ in range(n_conv) for layer in (nn.LazyConv1d(3, 1), nn.ReLU())]
    return nn.Sequential(*layers, nn.Flatten(), nn.LazyLinear(2))


@pytest.mark.parametrize("load", ["before-wrap", "after-wrap", "partly"])
def test_a_deep_lazy_net_with_loaded_weights_reloads_into_fresh_instances(load):
    """More than ten lazy layers, a conv stack torch leaves at in_channels 0
    once loaded and a LazyLinear head it fills in: NNx describes the whole
    module in its dry-run form, so any layer mix reloads (#562)."""
    source = _dry_run(_deep_lazy(), 2, 6)
    module = _deep_lazy()
    if load == "before-wrap":
        module.load_state_dict(source.state_dict())
    model = NNModel(module=module, params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    if load == "after-wrap":
        model.net.load_state_dict(source.state_dict())
    if load == "partly":  # half the convs loaded, the rest and the head left to the first forward
        for index in range(0, 12, 2):
            model.net[index].load_state_dict(source[index].state_dict())
    run = model.train(params=_params(_ImageLoader.of((2, 6)), epochs=1))
    checkpoint = NNCheckpoint.load(run=run.id, type=Checkpoints.LAST)
    assert checkpoint is not None and checkpoint.model_params.net == RuntimeModule.of(source)
    X = torch.randn(3, 2, 6)
    for target in (_deep_lazy(), model.net):
        reloaded = NNModel.from_checkpoint(checkpoint, module=target)
        np.testing.assert_allclose(reloaded.predict(X).logits, model.predict(X).logits, rtol=1e-6, atol=1e-6)
    assert NNModel(module=model.net, params=model.params).params == model.params


class _WithShadow(NNModel):
    """A subclass that keeps a same-descriptor shadow of its model (an EMA copy, say)."""

    def __init__(self, *, params: NNModelParams, module: nn.Module, shadow_first: bool = True, **kwargs) -> None:
        import copy

        if shadow_first:
            self.shadow = NNModel(module=copy.deepcopy(module), params=params)
        super().__init__(params=params, module=module, **kwargs)
        if not shadow_first:
            self.shadow = NNModel(module=copy.deepcopy(self.net), params=params)


@pytest.mark.parametrize("shadow_first", [True, False], ids=["before-super", "after-super"])
def test_a_subclass_with_a_shadow_model_reloads_into_a_fresh_lazy_instance(shadow_first):
    model = _WithShadow(params=NNModelParams(loss=Losses.CROSS_ENTROPY), module=_lazy(), shadow_first=shadow_first)
    run = model.train(params=_params(_loader(), epochs=1))
    checkpoint = NNCheckpoint.load(run=run.id, type=Checkpoints.LAST)
    assert checkpoint is not None

    class Reload(_WithShadow):
        def __init__(self, **kwargs) -> None:
            super().__init__(shadow_first=shadow_first, **kwargs)

    reloaded = Reload.from_checkpoint(checkpoint, module=_lazy())
    X = torch.randn(5, 4)
    np.testing.assert_array_equal(reloaded.predict(X).logits, model.predict(X).logits)


def test_describing_a_lazy_module_never_runs_a_parametrization():
    """A spectral-norm layer's weight read runs a power iteration in training
    mode: describing the module must not read it (#562)."""
    from torch.nn.utils import parametrizations

    def build() -> nn.Module:
        return nn.Sequential(nn.LazyLinear(8), nn.ReLU(), parametrizations.spectral_norm(nn.Linear(8, 2)))

    torch.manual_seed(0)
    model = NNModel(module=build(), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    model.net(torch.randn(3, 4))
    u = model.net[2].parametrizations.weight[0]._u.clone()
    assert model.params.net == RuntimeModule.of(model.net)
    assert torch.equal(model.net[2].parametrizations.weight[0]._u, u)
    run = model.train(params=_params(_loader(), epochs=1))
    checkpoint = NNCheckpoint.load(run=run.id, type=Checkpoints.LAST)
    assert checkpoint is not None
    reloaded = NNModel.from_checkpoint(checkpoint, module=build())
    saved = checkpoint.net_state["2.parametrizations.weight.0._u"]
    assert torch.equal(reloaded.net[2].parametrizations.weight[0]._u, saved)


def test_only_lazy_layers_nnx_saw_pending_are_settled():
    """A layer that was never lazy (a Linear(0, n) placeholder given its
    weight later), or a lazy layer torch materialized before the wrap, keeps
    its attributes (#562)."""
    torch.manual_seed(0)
    side = nn.Linear(0, 8)
    side.weight = nn.Parameter(torch.zeros(8, 4))
    early = nn.LazyConv1d(3, 1)
    early.load_state_dict({"weight": torch.zeros(3, 2, 1), "bias": torch.zeros(3)})
    early(torch.zeros(1, 2, 6))  # torch's form: in_channels 0
    module = nn.ModuleDict({"side": side, "early": early, "lazy": nn.LazyLinear(2)})
    model = NNModel(module=module, params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    module["lazy"](torch.zeros(1, 4))
    assert model.params.net == RuntimeModule.of(module)  # taken afresh
    assert side.in_features == 0 and early.in_channels == 0  # left as they were
    assert module["lazy"].in_features == 4


def test_a_runtime_checkpoint_without_module_still_names_the_missing_module_first():
    _, checkpoint, _ = _train_lazy(_dry_run(_lazy()))
    with pytest.raises(MissingModelFactoryError):
        NNModel.from_checkpoint(checkpoint, exclude_submodules=("bogus",))


def test_a_shallower_lazy_module_gets_the_plain_refusal_not_the_exclude_hint():
    def build(depth: int) -> nn.Module:
        layers: list[nn.Module] = [layer for _ in range(depth) for layer in (nn.LazyLinear(4), nn.ReLU())]
        return nn.Sequential(*layers, nn.LazyLinear(2))

    _, checkpoint, _ = _train_lazy(build(3))
    with pytest.raises(ValueError, match="does not match the descriptor") as refused:
        NNModel.from_checkpoint(checkpoint, module=build(2))
    assert "exclude_submodules" not in str(refused.value)


class _OwnParams(NNModel):
    """A subclass that keeps params behind its own property."""

    @property
    def params(self) -> NNModelParams:
        return self._own

    @params.setter
    def params(self, value: NNModelParams) -> None:
        self._own = value


def test_a_subclass_with_its_own_params_property_trains_and_reloads_a_lazy_run():
    model = _OwnParams(params=NNModelParams(loss=Losses.CROSS_ENTROPY), module=_lazy())
    run = model.train(params=_params(_loader(), epochs=1))
    checkpoint = NNCheckpoint.load(run=run.id, type=Checkpoints.LAST)
    assert checkpoint is not None
    reloaded = _OwnParams.from_checkpoint(checkpoint, module=_lazy())
    X = torch.randn(5, 4)
    np.testing.assert_array_equal(reloaded.predict(X).logits, model.predict(X).logits)


def test_a_copy_given_another_net_keeps_the_shared_params():
    """quantize_int8 shares params with a copy whose net it replaces: the copy
    does not describe its own net afresh (#562)."""
    import copy

    model = NNModel(module=_lazy(), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    model.net(torch.zeros(1, 4))  # materialized, params not read yet
    sibling = copy.copy(model)
    sibling.net = _dry_run(_lazy(width=6))
    assert sibling.params is model.__dict__["params"]
    assert model.params.net == RuntimeModule.of(model.net)  # the original still takes its own afresh


def test_a_reloads_module_refusals_come_before_its_exclude_submodules_refusal():
    _, checkpoint, _ = _train_lazy(_dry_run(_lazy()))
    with pytest.raises(ValueError, match="does not match the descriptor"):
        NNModel.from_checkpoint(checkpoint, module=_dry_run(_lazy(width=6)), exclude_submodules=("bogus",))
    with pytest.raises(TypeError, match="module must be a torch.nn.Module"):
        NNModel.from_checkpoint(checkpoint, module="not a module", exclude_submodules=("bogus",))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="exclude_submodules names"):
        NNModel.from_checkpoint(checkpoint, module=_lazy(), exclude_submodules=("bogus",))


def test_a_lazy_norm_layer_without_tensors_materializes_at_the_first_forward():
    def build() -> nn.Module:
        return nn.Sequential(
            nn.LazyConv1d(4, 3),
            nn.LazyBatchNorm1d(affine=False, track_running_stats=False),
            nn.Flatten(),
            nn.LazyLinear(2),
        )

    module = build()
    model = NNModel(module=module, params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    # the norm layer has nothing to load, so the wrap leaves it lazy while the others are
    assert type(module[1]) is nn.LazyBatchNorm1d and model.params.net == RuntimeModule.of(module)
    assert NNModel(module=module, params=model.params).net is module
    model.predict(torch.randn(3, 2, 6))
    assert type(module[1]) is nn.BatchNorm1d
    assert model.params.net == RuntimeModule.of(module) == RuntimeModule.of(_dry_run(build(), 2, 6))


def test_a_run_loaded_and_forwarded_before_the_wrap_reloads_into_a_module_prepared_the_same_way():
    def build() -> nn.Module:
        return nn.Sequential(nn.LazyConv1d(4, 3), nn.LazyBatchNorm1d(), nn.Flatten(), nn.LazyLinear(2))

    source = _dry_run(build(), 2, 6)

    def prepared() -> nn.Module:
        module = build()
        module.load_state_dict(source.state_dict())
        module.eval()
        module(torch.zeros(1, 2, 6))  # torch's forward on loaded weights leaves in_channels / num_features at 0
        return module.train()

    model = NNModel(module=prepared(), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    run = model.train(params=_params(_ImageLoader.of((2, 6)), epochs=1))
    checkpoint = NNCheckpoint.load(run=run.id, type=Checkpoints.LAST)
    assert checkpoint is not None
    # NNx never described that module as materialized: torch left its in_channels / num_features at 0
    fresh = build()
    with pytest.raises(ValueError, match="prepare this module the same way") as refused:
        NNModel.from_checkpoint(checkpoint, module=fresh)
    assert "loaded and then ran a forward before it was wrapped" in str(refused.value)
    assert _is_uninitialized(fresh)
    reloaded = NNModel.from_checkpoint(checkpoint, module=prepared())  # the remedy named
    X = torch.randn(3, 2, 6)
    np.testing.assert_allclose(reloaded.predict(X).logits, model.predict(X).logits, rtol=1e-6, atol=1e-6)


def test_a_lazy_module_with_loaded_weights_is_wrapped_as_given():
    source = _dry_run(_lazy())
    loaded = _lazy()
    loaded.load_state_dict(source.state_dict())  # weights in, not yet a forward
    model = NNModel(module=loaded, params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    assert type(loaded[0]) is nn.LazyLinear and hasattr(loaded[0], "_initialize_hook")  # left as given
    assert model.params.net == RuntimeModule.of(loaded)
    run = model.train(params=_params(_loader(), epochs=1))
    assert model.params.net == RuntimeModule.of(model.net)  # taken afresh once materialized
    checkpoint = NNCheckpoint.load(run=run.id, type=Checkpoints.LAST)
    assert checkpoint is not None
    reloaded = NNModel.from_checkpoint(checkpoint, module=_lazy())
    X = torch.randn(3, 4)
    np.testing.assert_array_equal(reloaded.predict(X).logits, model.predict(X).logits)
    # a module whose own loaded weights check out against the materialized descriptor is wrapped in its form
    again = _lazy()
    again.load_state_dict(checkpoint.net_state)
    assert NNModel(module=again, params=model.params).params == model.params
    assert RuntimeModule.of(again) == model.params.net


def test_a_lazy_reload_without_weights_to_check_names_its_cause():
    from nnx.nn.params.nn_checkpoint import NNCheckpointTransform

    _, checkpoint, _ = _train_lazy(_dry_run(_lazy()))
    # a non-recipe transform (torchao_qat, say): the saved weights fit only the transformed module
    transformed = NNCheckpoint(
        idp=checkpoint.idp,
        model_params=checkpoint.model_params,
        net_params=None,
        net_state=checkpoint.net_state,
        transforms=(NNCheckpointTransform(name="callback_own", version=1, options={}),),
    )
    fresh = _lazy()
    with pytest.raises(ValueError, match="lazy layers that are not materialized") as refused:
        NNModel.from_checkpoint(transformed, module=fresh)
    message = str(refused.value)
    assert "recorded transforms" in message and "dry-run forward" in message
    assert "torch does not ship" not in message  # nn.LazyLinear is one torch ships
    assert _is_uninitialized(fresh)


def test_to_onnx_refuses_a_mapping_example_before_writing(tmp_path):
    model = NNModel(module=nn.Linear(4, 2), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    path = tmp_path / "model.onnx"
    for example in ({"features": torch.randn(2, 4)}, (torch.randn(2, 4), {"mask": torch.ones(2)})):
        with pytest.raises(TypeError, match="positional tensor inputs only"):
            model.to_onnx(str(path), example)
    assert not path.exists()


def test_an_eval_step_fn_runs_in_eval_mode_and_the_modes_come_back():
    from nnx import NNEvaluationDataPoint

    seen = []

    def evaluate(ctx):
        seen.append(ctx.model.net.training)
        return NNEvaluationDataPoint(loss=1.0)

    module = nn.Sequential(nn.Linear(4, 8), nn.Dropout(0.5), nn.Linear(8, 2))
    model = NNModel(module=module, params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    model.train(params=_params(_loader(), val_loader=_loader(1)), eval_step_fn=evaluate)
    assert seen == [False, False]
    assert all(m.training for m in module.modules())  # the training modes came back


def test_an_unbaked_pruned_runtime_module_trains_keeps_its_mask_and_resumes():
    from nnx.prune import magnitude_prune

    module = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    magnitude_prune(module, 0.5, bake=False)
    model = NNModel(module=module, params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    run = model.train(params=_params(_loader()))
    assert float((module[0].weight == 0).float().mean()) == pytest.approx(0.5)
    warm = model.train(params=_params(_loader(), epochs=3, resume_from_run_id=run.id, resume_mode="stateful"))
    assert warm.resume_status is not None and warm.resume_status.mode == "stateful"
    assert float((module[0].weight == 0).float().mean()) == pytest.approx(0.5)


def _writable_spy(monkeypatch):
    # Torch warns about a read-only array once per process, so assert on the
    # conversion itself rather than on that warning.
    seen = []
    from_numpy = torch.from_numpy

    def spy(array):
        seen.append(array.flags.writeable)
        return from_numpy(array)

    monkeypatch.setattr(torch, "from_numpy", spy)
    X = np.random.default_rng(0).standard_normal((3, 4)).astype(np.float32)
    X.flags.writeable = False  # what pandas' .to_numpy() returns
    model = NNModel(module=nn.Linear(4, 2), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    return seen, model, X


def test_predict_hands_torch_a_writable_array(monkeypatch):
    seen, model, X = _writable_spy(monkeypatch)
    model.predict(X)
    assert seen and all(seen)


def test_onnx_exports_hand_torch_a_writable_array(tmp_path, monkeypatch):
    pytest.importorskip("onnx")
    from nnx.viz import netron_export

    seen, model, X = _writable_spy(monkeypatch)
    model.to_onnx(str(tmp_path / "model.onnx"), X)
    netron_export(model, str(tmp_path / "netron.onnx"), X)
    assert len(seen) >= 2 and all(seen)


def test_a_parametrized_runtime_module_trains_and_resumes():
    # The advice the train-time refusal gives for a registered net.
    module = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    torch.nn.utils.parametrizations.weight_norm(module[0])
    model = NNModel(module=module, params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    run = model.train(params=_params(_loader()))
    warm = model.train(params=_params(_loader(), epochs=3, resume_from_run_id=run.id, resume_mode="stateful"))
    assert warm.resume_status is not None and warm.resume_status.mode == "stateful"


def test_registering_a_half_built_module_after_a_lazy_wrap_does_not_raise():
    """The registration hook runs at every registration in the process, so it
    must not raise where torch alone accepts one: a module whose __init__
    never ran nn.Module.__init__ has no _modules to scan."""
    from nnx.models import _module_registrations

    class Half(nn.Module):
        def __init__(self):  # deliberately skips nn.Module.__init__
            pass

    _module_registrations()  # installs the hook, as a pending lazy wrap does
    before = _module_registrations()
    nn.Module().half = Half()
    assert _module_registrations() != before  # counted, since NNx cannot tell


def test_lazy_tracking_pickles_as_the_attributes_older_nnx_reads():
    import pickle

    from nnx.nn.nn_model import _LazyTracker

    model = NNModel(module=_lazy(), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    assert isinstance(model._lazy, _LazyTracker)
    state = model.__getstate__()
    assert "_lazy" not in state
    assert state["_lazy_wrap_keys"] == model._lazy.keys and state["_lazy_wrapped"] is model.net
    loaded = pickle.loads(pickle.dumps(model))
    assert isinstance(loaded._lazy, _LazyTracker) and loaded._lazy.wrapped is loaded.net
    loaded.net(torch.zeros(1, 4))
    assert loaded.params.net == RuntimeModule.of(loaded.net) and loaded._lazy is None


def test_a_pickle_without_the_later_lazy_attributes_still_refreshes():
    model = NNModel(module=_lazy(), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
    state = model.__getstate__()
    for name in ("_lazy_places", "_lazy_stamp", "_lazy_wrapped"):  # absent from earlier pickles
        del state[name]
    restored = object.__new__(NNModel)
    restored.__setstate__(state)
    assert restored._lazy is not None and restored._lazy.places == {} and restored._lazy.wrapped is None
    restored.net(torch.zeros(1, 4))
    assert restored.params.net == RuntimeModule.of(restored.net) and restored._lazy is None


def test_a_wrapped_module_is_fingerprinted_once(monkeypatch):
    params = NNModelParams(net=RuntimeModule.of(Classifier()), loss=Losses.CROSS_ENTROPY)
    calls = []
    original = RuntimeModule.of.__func__

    def counting(cls, module):
        calls.append(module)
        return original(cls, module)

    monkeypatch.setattr(RuntimeModule, "of", classmethod(counting))
    NNModel(module=Classifier(), params=params)
    assert len(calls) == 1
