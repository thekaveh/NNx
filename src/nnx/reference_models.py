"""Frozen reference models: freeze one, and checkpoint it once per run.

Preference and RL objectives (DPO, KTO, GRPO) score the policy against a
**reference model**: a frozen copy of the policy taken before training.
:func:`freeze_reference` freezes one (every parameter
``requires_grad=False``, eval mode) and, given the policy, first refuses a
reference that shares parameters with it.

:class:`FrozenModel` makes the reference part of the run's checkpointed
state (``nnx.components``). With ``save="once"`` (the default) its weights
are written once per run, to ``runs/<run_id>/components/<name>.pt``, and
every checkpoint stores only their SHA-256 digest; a stateful resume
restores them from that file when the live reference differs. With
``save="every"`` every checkpoint holds a full copy (the cost of passing a
plain component today), and with ``save="never"`` only the digest is
stored, so a resume refuses a reference whose weights differ.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any, Literal, Optional, TypeVar, Union

import torch

from ._step_helpers import freeze_apart, freeze_module
from .components import ComponentSpec
from .models import check_state_schema
from .nn.nn_model import NNModel
from .nn.params.nn_checkpoint import _atomic_torch_save
from .nn.params.nn_run import _runs_root, _validate_run_id

__all__ = ["FrozenModel", "freeze_reference"]

_ModelT = TypeVar("_ModelT", bound=Union[NNModel, torch.nn.Module])
_SAVE_MODES = ("once", "every", "never")
_FILE_FORMAT = 1
_COMPONENTS_DIR = "components"  # under runs/<run_id>/
_REFERENCE_REMEDY = "pass a reference kept apart from the policy (copy.deepcopy(policy) before training)"


def _net_of(model: object, argument: str, owner: str) -> torch.nn.Module:
    """``model.net`` for an ``NNModel``, ``model`` itself for a module."""
    if isinstance(model, NNModel):
        return model.net
    if isinstance(model, torch.nn.Module):
        return model
    raise TypeError(f"{owner} needs {argument} to be an NNModel or a torch.nn.Module, got {type(model).__name__}")


def freeze_reference(model: _ModelT, *, policy: Optional[Union[NNModel, torch.nn.Module]] = None) -> _ModelT:
    """Freeze ``model`` as a reference model and return it.

    Sets ``requires_grad=False`` on every parameter of ``model.net`` (or of
    ``model`` itself, for a ``torch.nn.Module``) and puts it in eval mode.
    With ``policy``, first refuses a reference that is the policy's net,
    is registered inside it or shares a parameter with it: freezing it
    would freeze the network being trained. Nothing is frozen when it
    raises.

    Args:
        model: the reference, an ``NNModel`` or a ``torch.nn.Module``.
        policy: the model being trained, checked against ``model`` when
            given.

    Returns:
        ``model``, now frozen.

    Raises:
        TypeError: if ``model`` or ``policy`` is not an ``NNModel`` or a
            ``torch.nn.Module``.
        ValueError: if ``model`` is, is part of, or shares a parameter
            with ``policy``'s net.
    """
    net = _net_of(model, "model", "freeze_reference")
    if policy is None:
        freeze_module(net)
        return model
    freeze_apart(_net_of(policy, "policy", "freeze_reference"), net, role="reference model", remedy=_REFERENCE_REMEDY)
    net.eval()
    return model


def _state_digest(state_dict: Mapping[str, Any]) -> str:
    """SHA-256 of a state dict: the digest ``nnx.benchmarking`` gives a
    net's weights (every tensor by name, dtype, shape and content)."""
    import hashlib

    from .benchmarking import _feed_digest

    digest = hashlib.sha256()
    for name, value in sorted(state_dict.items()):
        digest.update(name.encode("utf-8"))
        _feed_digest(digest, value)
    return digest.hexdigest()


def _weights_key(state_dict: Mapping[str, Any]) -> Optional[tuple[Any, ...]]:
    """What changes when a tensor of ``state_dict`` is written in place (its
    ``_version``) or replaced (its storage and shape): the key the cached
    digest is checked against (FIX-179). ``None`` when an entry has no
    version or storage (an inference or wrapper tensor, a non-tensor extra
    state), so the digest is recomputed on every use."""
    key = []
    for name, value in state_dict.items():
        if not isinstance(value, torch.Tensor):
            return None
        try:
            key.append((name, value._version, value.data_ptr(), value.shape))
        except RuntimeError:
            return None
    return tuple(key)


class FrozenModel:
    """A frozen reference model as checkpointed component state, saved once per run.

    Pass it in ``components=[...]`` (or expose it from an objective's
    ``__nnx_components__``). The digest of the reference's weights is
    cached until one of its tensors is written in place or replaced, so a
    ``FrozenModel`` reused for another run after its weights changed (an
    iterative DPO round) records the new weights. The reference must not
    change during a run; it may change between runs. A write through
    ``.data`` keeps the cache within a run, but with ``save="once"`` the
    weights file of each run is hashed in full when it is written, so that
    run records the weights it holds. With ``save="every"`` or ``"never"``,
    change weights with ``load_state_dict`` or in-place ops under
    ``torch.no_grad()``. For an ``NNModel`` the reference is ``model.net``
    as it is at each use: a net assigned to ``model.net`` later is followed.

    Args:
        model: the reference, an ``NNModel`` or a ``torch.nn.Module``.
            ``FrozenModel`` does not freeze it: call
            :func:`freeze_reference` (objectives do it in ``check_run``).
        name: the component name (a filename-safe slug, unique in the
            run). Default ``"reference"``.
        save: ``"once"`` (default) writes the weights to
            ``runs/<run_id>/components/<name>.pt`` once per run and stores
            only the digest in each checkpoint; ``"every"`` stores the
            weights in every checkpoint; ``"never"`` stores only the
            digest.

    Raises:
        TypeError: if ``model`` is not an ``NNModel`` or a
            ``torch.nn.Module``.
        ValueError: if ``name`` is not a filename-safe slug or ``save`` is
            not ``"once"``, ``"every"`` or ``"never"``.
    """

    def __init__(
        self,
        model: Union[NNModel, torch.nn.Module],
        *,
        name: str = "reference",
        save: Literal["once", "every", "never"] = "once",
    ) -> None:
        _net_of(model, "model", "FrozenModel")  # refuses anything but an NNModel or a module
        if save not in _SAVE_MODES:
            raise ValueError(f"FrozenModel save must be 'once', 'every' or 'never', got {save!r}")
        self.model = model
        self.save = save
        self._spec = ComponentSpec(name, version=1)
        self._digest: Optional[str] = None
        self._digest_key: Optional[tuple[Any, ...]] = None  # _weights_key of the state self._digest hashes
        self._run_id: Optional[str] = None  # the run whose file holds the weights ("once")
        # (digest, CPU copy) of the weights the last load replaced: a rolled-back restore puts them back.
        self._replaced: Optional[tuple[str, dict[str, torch.Tensor]]] = None

    @property
    def _net(self) -> torch.nn.Module:
        """The reference's net as it is now: an ``NNModel`` whose ``net`` was
        replaced is followed (FIX-219)."""
        return _net_of(self.model, "model", "FrozenModel")

    @property
    def name(self) -> str:
        return self._spec.name

    def digest(self) -> str:
        """SHA-256 hex digest of the reference's current weights (cached until a tensor changes)."""
        return self._digest_of(self._net.state_dict())

    def _digest_of(self, state_dict: Mapping[str, Any]) -> str:
        """The digest of ``state_dict``, the reference's current state; reuses
        the cached one while every tensor is unchanged (FIX-179)."""
        key = _weights_key(state_dict)
        if self._digest is None or key is None or key != self._digest_key:
            self._digest = _state_digest(state_dict)
            self._digest_key = key
        return self._digest

    # -- StatefulComponent ------------------------------------------------

    def component_spec(self) -> ComponentSpec:
        return self._spec

    def component_state(self) -> dict[str, Any]:
        state: dict[str, Any] = {"digest": self.digest(), "save": self.save}
        if self.save == "every":
            state["state_dict"] = self._net.state_dict()
        elif self.save == "once":
            state["run_id"] = self._run_id
        return state

    def check_component_state(self, state: Mapping[str, Any], *, version: int) -> list[str]:
        saved = state.get("digest") if isinstance(state, Mapping) else None
        if not isinstance(saved, str):
            return ["malformed saved state: it has no weights digest"]
        if saved == self.digest():
            return []
        weights = state.get("state_dict")
        source = state.get("run_id")
        if weights is None and source is not None:
            try:
                weights = self._read_file(source, saved)
            except (OSError, ValueError) as exc:
                return [f"its saved weights cannot be read back: {exc}"]
        if weights is not None:
            try:
                check_state_schema(self._net, weights, what="its saved weights do not fit this reference")
            except ValueError as exc:
                return [
                    f"{exc}: pass a reference with the architecture of the checkpoint's, or resume with "
                    "resume_mode='weights_only'"
                ]
            return []
        return [
            f"the reference weights differ from the ones the checkpoint was trained with (saved digest "
            f"{saved[:12]}, live {self.digest()[:12]}) and the checkpoint holds no copy of them "
            "(save='never'): pass the same reference model, or resume with resume_mode='weights_only'"
        ]

    def load_component_state(self, state: Mapping[str, Any], *, version: int) -> None:
        saved = state["digest"]
        if saved == self.digest():
            return
        if state.get("state_dict") is not None:
            weights = state["state_dict"]
        elif self._replaced is not None and self._replaced[0] == saved:
            weights = self._replaced[1]  # a rolled-back restore: the weights the last load replaced
        else:
            weights = self._read_file(state["run_id"], saved)
        # Before the load, which copies the tensors that fit even when it then raises: a rollback needs these.
        self._replaced = (
            self.digest(),
            {k: v.detach().to("cpu", copy=True) for k, v in self._net.state_dict().items()},
        )
        self._digest = None  # recomputed from the loaded weights on next use
        self._net.load_state_dict(weights)

    # -- the once-per-run file --------------------------------------------

    def write_component_files(self, run_id: str, runs_root: str) -> None:
        """Write the weights to ``<runs_root>/<run_id>/components/<name>.pt``
        once per run (``save="once"`` only)."""
        if self.save != "once":
            return
        directory = os.path.join(runs_root, run_id, _COMPONENTS_DIR)
        path = os.path.join(directory, f"{self.name}.pt")
        if self._run_id == run_id and os.path.isfile(path):
            return
        os.makedirs(directory, exist_ok=True)
        state_dict = self._net.state_dict()
        # Hashed in full, once per run: a write through .data since the last run does not change the cache
        # key, and this file and the run's checkpoints must name the weights written here (FIX-219).
        self._digest, self._digest_key = _state_digest(state_dict), _weights_key(state_dict)
        payload = {
            "nnx_frozen_model": _FILE_FORMAT,
            "name": self.name,
            "digest": self._digest,
            "state_dict": state_dict,
        }
        _atomic_torch_save(payload, path)
        self._run_id = run_id

    def _read_file(self, run_id: object, digest: str) -> dict[str, Any]:
        """The weights saved by run ``run_id``, refused unless their digest is ``digest``."""
        if not isinstance(run_id, str):
            raise ValueError(f"malformed saved state: run_id must be a run id string, got {run_id!r}")
        path = os.path.join(_runs_root(), _validate_run_id(run_id), _COMPONENTS_DIR, f"{self.name}.pt")
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except OSError:
            raise  # a missing or unreadable file says so itself
        except Exception as error:  # damaged bytes raise RuntimeError, EOFError, KeyError, UnpicklingError, ...
            reason = f"{type(error).__name__}: {error}".splitlines()[0]
            raise ValueError(f"{path} is not a readable FrozenModel weights file ({reason})") from error
        if not isinstance(payload, Mapping) or not isinstance(payload.get("state_dict"), Mapping):
            raise ValueError(f"{path} is not a FrozenModel weights file")
        found = _state_digest(payload["state_dict"])
        if found != digest:
            raise ValueError(f"{path} holds weights with digest {found[:12]}, not the saved {digest[:12]}")
        return dict(payload["state_dict"])
