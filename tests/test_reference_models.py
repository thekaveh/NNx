"""FEAT-185: frozen reference models, frozen apart from the policy and
checkpointed once per run."""

from __future__ import annotations

import copy
import glob
import os
import warnings
from dataclasses import replace

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

import nnx
from nnx import ComponentRegistry, ComponentRestoreError, FrozenModel, NNModel, freeze_reference
from nnx.nn.enum.activations import Activations
from nnx.nn.enum.devices import Devices
from nnx.nn.enum.losses import Losses
from nnx.nn.enum.nets import Nets
from nnx.nn.enum.optims import Optims
from nnx.nn.params.nn_model_params import NNModelParams
from nnx.nn.params.nn_optim_params import NNOptimParams
from nnx.nn.params.nn_params import NNParams
from nnx.nn.params.nn_train_params import NNTrainParams
from nnx.reference_models import _state_digest


def _model(seed: int = 0) -> NNModel:
    torch.manual_seed(seed)
    return NNModel(
        net_params=NNParams(input_dim=4, output_dim=2, hidden_dims=[8], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )


def _params(n_epochs: int, **changes) -> NNTrainParams:
    torch.manual_seed(0)
    loader = DataLoader(TensorDataset(torch.randn(16, 4), torch.randint(0, 2, (16,))), batch_size=8)
    params = NNTrainParams(
        n_epochs=n_epochs,
        train_loader=loader,
        val_loader=None,
        optim=NNOptimParams(name=Optims.ADAM, max_lr=1e-2, momentum=(0.9, 0.999), weight_decay=0.0),
        overwrite_existing=True,
    )
    return replace(params, **changes)


def _sidecar_components(run_id: str) -> list[dict]:
    """The component state of every training-state sidecar the run wrote."""
    found = []
    for path in glob.glob(os.path.join("runs", run_id, "**", "*.opt.*"), recursive=True):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(payload, dict) and isinstance(payload.get("components"), dict):
            found.append(payload["components"])
    return found


def test_freeze_reference_freezes_and_refuses_a_shared_reference():
    policy, reference = _model(), _model(1)
    assert freeze_reference(reference, policy=policy) is reference
    assert not any(p.requires_grad for p in reference.net.parameters()) and not reference.net.training
    assert all(p.requires_grad for p in policy.net.parameters())

    module = torch.nn.Linear(2, 2)
    assert freeze_reference(module) is module and not module.weight.requires_grad

    shared = _model(2)
    with pytest.raises(
        ValueError, match=r"the reference model must not be part of model\.net \(it is model\.net itself\)"
    ):
        freeze_reference(shared, policy=shared)
    assert all(p.requires_grad for p in shared.net.parameters())
    with pytest.raises(TypeError, match="freeze_reference needs model to be an NNModel or a torch.nn.Module, got str"):
        freeze_reference("ref")  # type: ignore[type-var]


def test_frozen_model_refuses_bad_arguments():
    with pytest.raises(ValueError, match="FrozenModel save must be 'once', 'every' or 'never', got 'always'"):
        FrozenModel(_model(), save="always")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="slug"):
        FrozenModel(_model(), name="dpo reference")
    with pytest.raises(TypeError, match="FrozenModel needs model to be an NNModel or a torch.nn.Module, got NoneType"):
        FrozenModel(None)  # type: ignore[arg-type]


def test_save_once_writes_the_weights_once_and_each_sidecar_only_their_digest(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    reference = freeze_reference(_model(1))
    frozen = FrozenModel(reference)
    run = _model().train(params=_params(3), components=[frozen])

    files = glob.glob(os.path.join("runs", run.id, "components", "*.pt"))
    assert files == [os.path.join("runs", run.id, "components", "reference.pt")]
    saved = torch.load(files[0], weights_only=True)
    assert saved["digest"] == frozen.digest()
    for key, value in reference.net.state_dict().items():
        assert torch.equal(saved["state_dict"][key], value), key
    sidecars = _sidecar_components(run.id)
    assert len(sidecars) >= 3
    for components in sidecars:
        assert components["reference"]["state"] == {"digest": frozen.digest(), "save": "once", "run_id": run.id}


def test_save_every_keeps_the_weights_in_every_sidecar_and_never_keeps_none(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    every = _model().train(params=_params(2), components=[FrozenModel(_model(1), save="every")])
    assert all("state_dict" in c["reference"]["state"] for c in _sidecar_components(every.id))
    never = _model().train(params=_params(2), components=[FrozenModel(_model(1), save="never")])
    assert all(set(c["reference"]["state"]) == {"digest", "save"} for c in _sidecar_components(never.id))
    assert not os.path.exists(os.path.join("runs", every.id, "components"))
    assert not os.path.exists(os.path.join("runs", never.id, "components"))


@pytest.mark.parametrize("save", ["once", "every"])
def test_a_resume_restores_a_changed_reference_from_its_saved_copy(save, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    reference = _model(1)
    first = _model().train(params=_params(1), components=[FrozenModel(reference, save=save)])

    drifted = _model(7)  # different weights: the resume puts the saved ones back
    resumed = FrozenModel(drifted, save=save)
    _model().train(params=_params(2, resume_from_run_id=first.id), components=[resumed])
    for key, value in reference.net.state_dict().items():
        assert torch.equal(drifted.net.state_dict()[key], value), key
    assert resumed.digest() == FrozenModel(reference).digest()


def test_a_changed_reference_with_no_saved_copy_is_refused_before_anything_is_restored(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    first = _model().train(params=_params(1), components=[FrozenModel(_model(1), save="never")])
    with pytest.raises(ComponentRestoreError, match="the reference weights differ from the ones the checkpoint"):
        _model().train(
            params=_params(2, resume_from_run_id=first.id), components=[FrozenModel(_model(7), save="never")]
        )
    # The same weights resume.
    _model().train(params=_params(2, resume_from_run_id=first.id), components=[FrozenModel(_model(1), save="never")])


def test_a_saved_weights_file_that_is_gone_or_altered_is_reported(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    first = _model().train(params=_params(1), components=[FrozenModel(_model(1))])
    path = os.path.join("runs", first.id, "components", "reference.pt")
    payload = torch.load(path, weights_only=True)
    payload["state_dict"] = {k: v + 1 for k, v in payload["state_dict"].items()}
    torch.save(payload, path)
    with pytest.raises(
        ComponentRestoreError, match=r"its saved weights cannot be read back: .*reference\.pt holds weights"
    ):
        _model().train(params=_params(2, resume_from_run_id=first.id), components=[FrozenModel(_model(7))])
    os.remove(path)
    with pytest.raises(ComponentRestoreError, match="its saved weights cannot be read back"):
        _model().train(params=_params(2, resume_from_run_id=first.id), components=[FrozenModel(_model(7))])


@pytest.mark.parametrize("damage", ["truncated", "empty", "text", "zeros"])
def test_a_saved_weights_file_torch_cannot_read_is_reported(damage, tmp_path, monkeypatch):
    """torch.load raises RuntimeError, EOFError, KeyError or UnpicklingError on these; the resume reports each
    as the component's problem, and nothing is restored."""
    monkeypatch.chdir(tmp_path)
    first = _model().train(params=_params(1), components=[FrozenModel(_model(1))])
    path = os.path.join("runs", first.id, "components", "reference.pt")
    with open(path, "rb") as file:
        whole = file.read()
    with open(path, "wb") as file:
        file.write({"truncated": whole[: len(whole) // 2], "empty": b"", "text": b"hello", "zeros": b"\0" * 64}[damage])
    other = _model(7)
    before = _state_digest(other.net.state_dict())
    with pytest.raises(
        ComponentRestoreError,
        match=r"'reference'.*its saved weights cannot be read back: .*reference\.pt is not a readable FrozenModel",
    ):
        _model().train(params=_params(2, resume_from_run_id=first.id), components=[FrozenModel(other)])
    assert _state_digest(other.net.state_dict()) == before


def test_an_object_registers_its_nested_components():
    class Owner:  # an objective-like object that is not a component itself
        def __init__(self, reference):
            self.reference = FrozenModel(reference, name="owner.reference")
            self.__nnx_components__ = (self.reference,)

    owner = Owner(_model(1))
    assert ComponentRegistry.discover(owner).names == ("owner.reference",)
    assert ComponentRegistry.discover(None, explicit=[owner.reference]).names == ("owner.reference",)
    assert ComponentRegistry.discover([owner, owner]).names == ("owner.reference",)
    assert nnx.components.NESTED_COMPONENTS == "__nnx_components__"


def test_frozen_model_is_exported():
    assert nnx.FrozenModel is nnx.reference_models.FrozenModel
    assert nnx.freeze_reference is nnx.reference_models.freeze_reference
    assert {"reference_models", "FrozenModel", "freeze_reference"} <= set(nnx.__all__)
    assert copy.deepcopy(FrozenModel(_model())).name == "reference"


def test_an_overwritten_run_gets_its_weights_file_again(tmp_path, monkeypatch):
    """overwrite_existing removes runs/<id>/; the same FrozenModel writes its file again."""
    monkeypatch.chdir(tmp_path)
    frozen = FrozenModel(_model(1))
    first = _model().train(params=_params(1), components=[frozen])
    second = _model().train(params=_params(1), components=[frozen])
    assert first.id == second.id
    assert os.path.isfile(os.path.join("runs", second.id, "components", "reference.pt"))


def test_a_failed_restore_gives_the_reference_its_own_weights_back(tmp_path, monkeypatch):
    """A component restored after the reference fails to load: the restore
    rolls back, and the reference gets its pre-call weights back."""

    class Failing:
        def component_spec(self):
            return nnx.ComponentSpec("test.failing", version=1)

        def component_state(self):
            return {"ok": True}

        def load_component_state(self, state, *, version):
            if self.fail:
                raise RuntimeError("load failed")

    monkeypatch.chdir(tmp_path)
    failing = Failing()
    failing.fail = False
    first = _model().train(params=_params(1), components=[FrozenModel(_model(1)), failing])

    drifted = _model(7)
    before = {k: v.clone() for k, v in drifted.net.state_dict().items()}
    failing.fail = True
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(RuntimeError, match="load failed"):
            _model().train(params=_params(2, resume_from_run_id=first.id), components=[FrozenModel(drifted), failing])
    for key, value in drifted.net.state_dict().items():
        assert torch.equal(value, before[key]), key


def _wide_model(seed: int = 7) -> NNModel:
    torch.manual_seed(seed)
    return NNModel(
        net_params=NNParams(input_dim=4, output_dim=5, hidden_dims=[8], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )


@pytest.mark.parametrize(
    ("saved", "live"), [("once", "once"), ("once", "never"), ("every", "every"), ("every", "once")]
)
def test_a_reference_of_another_architecture_is_refused_before_anything_is_restored(saved, live, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    first = _model().train(params=_params(1), components=[FrozenModel(_model(1), save=saved)])
    other = _wide_model()
    before = {k: v.clone() for k, v in other.net.state_dict().items()}
    with pytest.raises(ComponentRestoreError, match=r"do not fit this reference.*reshaped: "):
        _model().train(params=_params(2, resume_from_run_id=first.id), components=[FrozenModel(other, save=live)])
    for key, value in other.net.state_dict().items():
        assert torch.equal(value, before[key]), key


@pytest.mark.parametrize("save", ["once", "every", "never"])
def test_a_load_that_fails_part_way_can_be_rolled_back(save):
    """The replaced weights are kept before the load writes any tensor."""
    component = FrozenModel(_wide_model(), save=save)
    before = {k: v.clone() for k, v in component.model.net.state_dict().items()}
    snapshot = copy.deepcopy(component.component_state())
    weights = _model(1).net.state_dict()
    with pytest.raises(RuntimeError, match="size mismatch"):
        component.load_component_state({"digest": _state_digest(weights), "state_dict": weights}, version=1)
    component.load_component_state(snapshot, version=1)
    for key, value in component.model.net.state_dict().items():
        assert torch.equal(value, before[key]), key


# --- FIX-179: a FrozenModel reused across runs records each run's weights ---


def _digest(model: NNModel) -> str:
    return _state_digest(model.net.state_dict())


def _two_rounds(save: str, sync: str = "load_state_dict") -> tuple[FrozenModel, NNModel, NNModel, NNModel, NNModel]:
    """Run A, then the reference takes the policy's weights (iterative DPO),
    then run B with the same FrozenModel. ``sync`` is how it takes them:
    ``"load_state_dict"``, ``"data"`` (each parameter's ``.data.copy_``, the
    way TRL's ``SyncRefModelCallback`` writes) or ``"replace_net"``
    (``reference.net = copy.deepcopy(policy.net)``). Returns the FrozenModel,
    the reference, a copy of its round-1 weights and the two runs."""
    policy, reference = _model(), freeze_reference(_model(1))
    frozen = FrozenModel(reference, save=save)  # type: ignore[arg-type]
    round_1 = copy.deepcopy(reference)
    run_a = policy.train(params=_params(1), components=[frozen], salt="a")
    if sync == "data":
        for target, source in zip(reference.net.parameters(), policy.net.parameters(), strict=True):
            target.data.copy_(source.data)  # does not bump the tensor's _version
    elif sync == "replace_net":
        reference.net = copy.deepcopy(policy.net)
        freeze_reference(reference, policy=policy)
    else:
        with torch.no_grad():
            reference.net.load_state_dict(policy.net.state_dict())
    run_b = policy.train(params=_params(1), components=[frozen], salt="b")
    return frozen, reference, round_1, run_a, run_b


@pytest.mark.parametrize("save", ["once", "every", "never"])
def test_a_reused_frozen_model_records_the_weights_of_each_run(save, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    frozen, reference, round_1, run_a, run_b = _two_rounds(save)
    assert _digest(reference) != _digest(round_1)
    assert frozen.digest() == _digest(reference)
    for run, expected in ((run_a, _digest(round_1)), (run_b, _digest(reference))):
        sidecars = _sidecar_components(run.id)
        assert sidecars and all(c["reference"]["state"]["digest"] == expected for c in sidecars)
    if save == "once":
        payload = torch.load(os.path.join("runs", run_b.id, "components", "reference.pt"), weights_only=True)
        assert payload["digest"] == _state_digest(payload["state_dict"]) == _digest(reference)


def test_a_resume_of_the_second_run_takes_its_reference_and_restores_it_over_the_first(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _, reference, round_1, _, run_b = _two_rounds("once")
    same = copy.deepcopy(reference)
    resumed = _model().train(params=_params(2, resume_from_run_id=run_b.id), components=[FrozenModel(same)], salt="b")
    assert resumed.resume_status is not None and "reference" in resumed.resume_status.restored_components
    assert _digest(same) == _digest(reference)
    stale = copy.deepcopy(round_1)
    _model().train(params=_params(2, resume_from_run_id=run_b.id), components=[FrozenModel(stale)], salt="b")
    assert _digest(stale) == _digest(reference)  # run B's weights, put back from run B's file


def test_a_reused_frozen_model_without_a_saved_copy_refuses_the_first_runs_reference(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _, reference, round_1, _, run_b = _two_rounds("never")
    with pytest.raises(ComponentRestoreError, match="the reference weights differ from the ones the checkpoint"):
        _model().train(
            params=_params(2, resume_from_run_id=run_b.id),
            components=[FrozenModel(copy.deepcopy(round_1), save="never")],
            salt="b",
        )
    _model().train(
        params=_params(2, resume_from_run_id=run_b.id),
        components=[FrozenModel(copy.deepcopy(reference), save="never")],
        salt="b",
    )


def test_a_frozen_model_reused_in_process_sees_weights_changed_after_its_last_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    frozen, reference, round_1, _, run_b = _two_rounds("once")
    round_2 = _digest(reference)
    with torch.no_grad():
        reference.net.load_state_dict(round_1.net.state_dict())
    _model().train(params=_params(2, resume_from_run_id=run_b.id), components=[frozen], salt="b")
    assert _digest(reference) == round_2  # run B's weights, put back from run B's file


# --- FIX-219: the weights file is hashed in full, and a replaced net is followed ---


def test_a_reference_synced_through_data_between_runs_records_its_weights(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    frozen, reference, round_1, _, run_b = _two_rounds("once", sync="data")
    assert _digest(reference) != _digest(round_1)
    payload = torch.load(os.path.join("runs", run_b.id, "components", "reference.pt"), weights_only=True)
    assert payload["digest"] == _state_digest(payload["state_dict"]) == _digest(reference)
    sidecars = _sidecar_components(run_b.id)
    assert sidecars and all(c["reference"]["state"]["digest"] == _digest(reference) for c in sidecars)
    assert frozen.digest() == _digest(reference)
    # Run B resumes with the reference it trained against, and gives it back to a stale one.
    same = copy.deepcopy(reference)
    resumed = _model().train(params=_params(2, resume_from_run_id=run_b.id), components=[FrozenModel(same)], salt="b")
    assert resumed.resume_status is not None and "reference" in resumed.resume_status.restored_components
    assert _digest(same) == _digest(reference)
    stale = copy.deepcopy(round_1)
    _model().train(params=_params(2, resume_from_run_id=run_b.id), components=[FrozenModel(stale)], salt="b")
    assert _digest(stale) == _digest(reference)


@pytest.mark.parametrize("save", ["once", "every", "never"])
def test_a_frozen_model_follows_a_replaced_reference_net(save, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    frozen, reference, round_1, _, run_b = _two_rounds(save, sync="replace_net")
    assert _digest(reference) != _digest(round_1)
    assert frozen.digest() == _digest(reference)
    sidecars = _sidecar_components(run_b.id)
    assert sidecars and all(c["reference"]["state"]["digest"] == _digest(reference) for c in sidecars)
    if save == "once":
        payload = torch.load(os.path.join("runs", run_b.id, "components", "reference.pt"), weights_only=True)
        assert payload["digest"] == _state_digest(payload["state_dict"]) == _digest(reference)
    if save != "never":  # a resume puts run B's reference back into a stale one
        stale = copy.deepcopy(round_1)
        _model().train(
            params=_params(2, resume_from_run_id=run_b.id),
            components=[FrozenModel(stale, save=save)],  # type: ignore[arg-type]
            salt="b",
        )
        assert _digest(stale) == _digest(reference)
