"""Arbitrary modules and registered model factories.

``NNModel`` builds its network from one of three **descriptors**, stored in
``NNModelParams.net``:

- a built-in :class:`~nnx.Nets` member plus ``NNParams`` — the default path,
  unchanged;
- a :class:`ModelSpec` naming a **registered factory** — portable: the
  factory is looked up by ``id`` / ``version`` and called with the spec's
  JSON-like ``config``, so checkpoints, Hub artifacts and runs rebuild the
  module without pickling code::

      from nnx.models import ModelSpec, register_model_factory

      register_model_factory("my.encoder", 1, lambda config: Encoder(**config))
      model = NNModel(params=NNModelParams(net=ModelSpec("my.encoder", 1, {"width": 16}), loss=Losses.MEAN_SQUARED_ERROR))

  Construction runs under ``torch.manual_seed(spec.seed)`` with the ambient
  RNG state captured and restored, so the same spec always initializes the
  same weights and never shifts the caller's random streams;
- a caller-owned ``nn.Module`` instance — ``NNModel(module=encoder,
  params=NNModelParams(loss=...))``. The module is wrapped, never cloned or
  re-initialized (``model.net is encoder``); its descriptor is a
  :class:`RuntimeModule` (class name and a parameter-topology fingerprint)
  marked ``reconstructible=False``. Such a model trains and checkpoints
  normally, but a portable save (safetensors checkpoint, ``save_pretrained``)
  fails with :class:`MissingModelFactoryError`, and reloading its weights
  needs the module again (``NNModel.from_checkpoint(ckpt, module=...)``).

Non-built-in modules see their batches through a **batch adapter**:
:class:`PositionalInputs` (``(x1, ..., xn, y)`` tuples → ``module(x1, ...,
xn)``) or :class:`KeywordInputs` (mapping batches → ``module(**inputs)``).
A module that already defines ``unpack_batch`` keeps using it. The adapter
is runtime-only — it is never serialized and does not change run ids.
"""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Optional, cast

import torch
from torch import nn
from torch.nn.modules.lazy import LazyModuleMixin
from torch.nn.modules.module import register_module_module_registration_hook

from ._config import _SLUG, _freeze_config, _thaw_config
from ._validation import plain_str, require_count
from .nn.enum.nets import Nets

if TYPE_CHECKING:
    from .nn.params.nn_model_params import NNModelParams
    from .nn.params.nn_params import NNParams

__all__ = [
    "BatchAdapter",
    "KeywordInputs",
    "MissingModelFactoryError",
    "ModelFactory",
    "ModelSpec",
    "PositionalInputs",
    "RuntimeModule",
    "build_module",
    "module_topology",
    "register_model_factory",
    "registered_model_factories",
    "resolve_model_factory",
    "unregister_model_factory",
]

ModelFactory = Callable[[Mapping[str, Any]], nn.Module]
"""``factory(config) -> torch.nn.Module``."""

_REGISTRY: dict[tuple[str, int], ModelFactory] = {}
# A caller-supplied registry consulted before _REGISTRY for one reconstruction
# (nnx.bundles.reconstruct_bundle(factories=...), which requires the rebuilt
# spec itself to be supplied; a factory's own nested builds may still use
# the process registry).
_SUPPLIED: contextvars.ContextVar[Optional[Mapping[tuple[str, int], ModelFactory]]] = contextvars.ContextVar(
    "nnx_supplied_model_factories", default=None
)


@contextlib.contextmanager
def _supplied_factories(factories: Optional[Mapping[tuple[str, int], ModelFactory]]) -> Iterator[None]:
    """Resolve model factories from ``factories`` first inside the block
    (``None``: the process registry only)."""
    token = _SUPPLIED.set(None if factories is None else dict(factories))
    try:
        yield
    finally:
        _SUPPLIED.reset(token)


class MissingModelFactoryError(ValueError):
    """A module cannot be rebuilt: its factory is not registered, or it is a
    runtime-only module (``reconstructible=False``) that no factory
    describes."""


def _require_id(value: object, *, owner: str) -> str:
    if not isinstance(value, str) or _SLUG.fullmatch(value) is None:
        raise ValueError(
            f"{owner} requires id to be a non-empty string of letters, digits, '_', '.' or '-' "
            f"(starting with a letter or digit), got {value!r}"
        )
    return plain_str(value)  # a numpy.str_ id is stored as the plain str (#515)


# --- descriptors ---------------------------------------------------------------


class ModelSpec:
    """Stable, serializable reference to a registered model factory.

    ``id`` and ``version`` name the factory; ``config`` is handed to it
    read-only and must be JSON-like (``None``, ``bool``, ``int``, finite
    ``float``, ``str``, lists and string-keyed mappings); ``seed`` is the
    ``torch.manual_seed`` construction runs under. The spec never holds the
    callable, so it round-trips through ``run.yaml``, checkpoints and Hub
    configs. Immutable; equal specs have equal ``state()``.
    """

    __slots__ = ("id", "version", "config", "seed")
    kind = "registered"
    reconstructible = True
    id: str
    version: int
    config: Mapping[str, Any]
    seed: int

    def __init__(self, id: str, version: int = 1, config: Optional[Mapping[str, Any]] = None, *, seed: int = 0):
        owner = "ModelSpec"
        object.__setattr__(self, "id", _require_id(id, owner=owner))
        object.__setattr__(self, "version", require_count(version, "version", owner=owner, minimum=1))
        if config is None:
            config = {}
        if not isinstance(config, Mapping):
            raise TypeError(f"ModelSpec config must be a str-keyed mapping, got {type(config).__name__}")
        object.__setattr__(self, "config", _freeze_config(config, "", owner=owner))
        object.__setattr__(self, "seed", require_count(seed, "seed", owner=owner, minimum=0, maximum=2**32 - 1))

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"ModelSpec is immutable; cannot set {name!r}")

    def __reduce__(self):
        return (_model_spec, (self.id, self.version, _thaw_config(self.config), self.seed))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ModelSpec):
            return NotImplemented
        return _canonical(self.state()) == _canonical(other.state())

    def __hash__(self) -> int:
        return hash(_canonical(self.state()))

    def __repr__(self) -> str:
        return (
            f"ModelSpec(id={self.id!r}, version={self.version}, config={_thaw_config(self.config)!r}, seed={self.seed})"
        )

    def __str__(self) -> str:
        return f"{self.id}@v{self.version}"

    def state(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "id": self.id,
            "version": self.version,
            "config": _thaw_config(self.config),
            "seed": self.seed,
        }

    @staticmethod
    def from_state(state: Mapping[str, Any]) -> ModelSpec:
        return ModelSpec(state["id"], state["version"], state.get("config") or {}, seed=state.get("seed", 0))


def _model_spec(id: str, version: int, config: Mapping[str, Any], seed: int) -> ModelSpec:
    return ModelSpec(id, version, config, seed=seed)


class RuntimeModule:
    """Descriptor of a caller-owned module that no factory describes.

    ``module`` is the class's qualified name and ``topology`` a fingerprint
    of its parameter and buffer names, shapes and dtypes and of its
    ``repr`` (layer hyperparameters such as dropout rates) — never of
    weight values. Like a built-in net, the run id therefore reflects the
    architecture, not the weights: two differently-initialized instances of
    one architecture share a run id, so give them distinct ``data_id`` /
    ``salt`` values. ``reconstructible`` is always ``False``: the weights
    can only be loaded back into a module the caller supplies again.

    Lazy layers (``nn.LazyLinear`` and the like) change the topology when
    they materialize at their first forward, so a lazy module gets one
    descriptor before and another after (a run's id comes from the
    descriptor when ``train()`` starts). An uninitialized lazy layer records
    no shape: uninitialized lazy nets that will see different input widths
    share a descriptor and a run id, so give them distinct ``data_id`` /
    ``salt`` values (or dry-run them first). Once the wrapped module has
    materialized (its first forward, in training, ``predict``, ``evaluate``
    or a direct call), ``NNModel`` takes its descriptor afresh at the next
    read of its ``params``, so checkpoints and later runs use the
    materialized descriptor. That descriptor is the module's ``repr`` at
    that read, other state a custom ``repr`` shows included. A lazy layer
    the forward never reaches keeps the module at its wrap-time descriptor,
    so keep every lazy layer on the forward path, and so do state keys
    changed after the wrap (a submodule or tensor attached before the first
    forward): dry-run the module before wrapping it to avoid this. NNx puts
    no hook on the module. Torch's own first forward on weights loaded
    before it leaves ``in_channels`` / ``num_features`` of lazy conv and
    norm layers at 0 (and ``in_features`` of ``nn.LazyLinear`` on older
    torch); when ``NNModel`` takes the descriptor afresh it sets them as a
    dry run does, on the lazy layers it saw pending, so the module is
    described in its dry-run form. A module whose lazy layers hold loaded
    weights does not match a descriptor taken before materialization; a
    fresh, unmaterialized instance does. A reload checks an uninitialized
    lazy module against a materialized descriptor with the saved weights
    (their names and shapes first, then the topology they materialize), and
    nothing loads on a refusal. A module holding a lazy layer torch does not
    ship keeps its wrap-time descriptor: only a forward reveals what such a
    layer infers.
    """

    __slots__ = ("module", "topology")
    kind = "runtime"
    reconstructible = False
    module: str
    topology: str

    def __init__(self, module: str, topology: str) -> None:
        if not isinstance(module, str) or not module:
            raise ValueError(f"RuntimeModule.module must be a non-empty string, got {module!r}")
        if not isinstance(topology, str) or not topology:
            raise ValueError(f"RuntimeModule.topology must be a non-empty string, got {topology!r}")
        object.__setattr__(self, "module", module)
        object.__setattr__(self, "topology", topology)

    @classmethod
    def of(cls, module: nn.Module) -> RuntimeModule:
        """The descriptor of ``module`` (its class and topology)."""
        if not isinstance(module, nn.Module):
            raise TypeError(f"expected a torch.nn.Module, got {type(module).__name__}")
        return cls(_qualified(type(module)), module_topology(module))

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"RuntimeModule is immutable; cannot set {name!r}")

    def __reduce__(self):
        return (RuntimeModule, (self.module, self.topology))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RuntimeModule):
            return NotImplemented
        return (self.module, self.topology) == (other.module, other.topology)

    def __hash__(self) -> int:
        return hash((self.module, self.topology))

    def __repr__(self) -> str:
        return f"RuntimeModule(module={self.module!r}, topology={self.topology!r})"

    def __str__(self) -> str:
        return f"runtime:{self.module}"

    def state(self) -> dict[str, Any]:
        return {"kind": self.kind, "module": self.module, "topology": self.topology, "reconstructible": False}

    @staticmethod
    def from_state(state: Mapping[str, Any]) -> RuntimeModule:
        return RuntimeModule(state["module"], state["topology"])


def descriptor_from_state(state: Any) -> Any:
    """Decode a non-built-in ``NNModelParams.net`` state by its ``kind``."""
    if not isinstance(state, Mapping):
        raise ValueError(f"model descriptor state must be a mapping, got {type(state).__name__}")
    kind = state.get("kind")
    if kind == ModelSpec.kind:
        return ModelSpec.from_state(state)
    if kind == RuntimeModule.kind:
        return RuntimeModule.from_state(state)
    raise ValueError(f"unknown model descriptor kind {kind!r} (expected 'registered' or 'runtime')")


def _canonical(state: Mapping[str, Any]) -> str:
    return json.dumps(state, sort_keys=True)


def module_topology(module: nn.Module) -> str:
    """Fingerprint of ``module``'s state-dict names, shapes and dtypes plus
    its ``repr`` (layer hyperparameters). Uninitialized lazy parameters
    (``nn.LazyLinear`` before its first forward) count by name only, and a
    lazy layer's ``repr`` changes when it materializes: the fingerprint of a
    lazy module differs before and after its first forward, and the one
    taken before does not see the input width the layers will infer."""
    tensors = {name: value for name, value in module.state_dict().items() if isinstance(value, torch.Tensor)}
    return _fingerprint(tensors, {name: state_shape(value) for name, value in tensors.items()}, repr(module))


def _fingerprint(tensors: Mapping[str, torch.Tensor], shapes: Mapping[str, Any], text: str) -> str:
    layout = [
        [name, None if shapes[name] is None else list(shapes[name]), str(value.dtype)]
        for name, value in tensors.items()
    ]
    return hashlib.md5(json.dumps([layout, text]).encode("utf-8")).hexdigest()


def _pending_lazy_modules(module: nn.Module) -> list[tuple[str, nn.Module]]:
    """The lazy submodules still waiting for their first forward: torch
    removes their initialization hook when they materialize."""
    return [(name, cast(nn.Module, sub)) for name, sub in module.named_modules() if _is_pending_lazy(sub)]


def _is_pending_lazy(sub: nn.Module) -> bool:
    """Whether ``sub`` is a lazy layer still waiting for its first forward."""
    return isinstance(sub, LazyModuleMixin) and hasattr(sub, "_initialize_hook")


def _submodule_at(module: nn.Module, name: str) -> Optional[nn.Module]:
    """The submodule of ``module`` that ``named_modules`` names ``name``
    (``""``: ``module`` itself), looked up along that path only: ``None``
    when no module is there."""
    found: Optional[nn.Module] = module
    for atom in name.split(".") if name else ():
        found = None if found is None else found._modules.get(atom)
    return found


@dataclass
class _RegistrationStamp:
    """_module_registrations' state: ``token``, this process's own (a stamp
    copied or unpickled with a model never equals one taken here); ``count``;
    and ``traced``, whether a registration was made while tracing."""

    token: object
    count: int
    traced: bool


_REGISTRATIONS = _RegistrationStamp(token=object(), count=0, traced=False)
# The registration hook, once installed.
_REGISTRATION_HOOK: list[Any] = []


def _count_registration(parent: nn.Module, name: str, sub: Optional[nn.Module]) -> None:
    # While dynamo or export traces, a constant store only: reading the count
    # there would make a compiled forward that builds a container (slicing a
    # ModuleList, say) guard on it and recompile at every call. The registration
    # may still land on the real module, so _module_registrations counts it at
    # its next call. Out of tracing, only a registration that brings a pending
    # lazy layer counts: any other can add none. A plain increment under the
    # GIL: the stamp only has to change.
    if torch.compiler.is_compiling():
        _REGISTRATIONS.traced = True
        return
    try:
        brings = sub is not None and any(_is_pending_lazy(m) for m in sub.modules())
    except Exception:  # a hook on every registration in the process never raises; count when unsure
        brings = True
    if brings:
        _REGISTRATIONS.count += 1


def _module_registrations() -> tuple[object, int]:
    """A stamp that changes at every submodule registration in this
    process that brings a pending lazy layer (``setattr``, ``add_module`` /
    ``register_module`` and the containers' ``__setitem__`` / ``append`` of
    a module whose subtree holds one), and after any registration made
    while ``torch.compile`` or ``torch.export`` traced. Torch's global
    module registration hook counts them, installed at the first call; it
    returns ``None``, so it changes no module. A write straight into
    ``_modules`` (``insert``, hand-written code) leaves the stamp as it was."""
    if not _REGISTRATION_HOOK:
        _REGISTRATION_HOOK.append(register_module_module_registration_hook(_count_registration))
    if _REGISTRATIONS.traced:
        _REGISTRATIONS.traced = False
        _REGISTRATIONS.count += 1
    return (_REGISTRATIONS.token, _REGISTRATIONS.count)


def _has_pending_lazy(module: nn.Module) -> bool:
    """Whether ``module`` holds a lazy layer that has not materialized yet
    (uninitialized parameters, or weights loaded before its first forward)."""
    return bool(_pending_lazy_modules(module))


def _qualified(kind: type) -> str:
    return f"{kind.__module__}.{kind.__qualname__}"


def _materialized_class_name(name: str) -> str:
    """The qualified class a lazy class named ``name`` switches to at its
    first forward (its ``cls_to_become``); ``name`` for any other class."""
    pending = list(LazyModuleMixin.__subclasses__())
    while pending:
        kind = pending.pop()
        if _qualified(kind) == name:
            final = getattr(kind, "cls_to_become", None)
            return name if final is None else _qualified(final)
        pending.extend(kind.__subclasses__())
    return name


def _same_class_once_materialized(name: str, other: str) -> bool:
    """Whether the classes named ``name`` and ``other`` are the same once
    lazy layers materialize: a top-level ``nn.LazyLinear`` becomes an
    ``nn.Linear`` at its first forward."""
    return name == other or _materialized_class_name(name) == _materialized_class_name(other)


def _lazy_layers_emulable(module: nn.Module) -> bool:
    """Whether every lazy layer of ``module`` still to materialize is one
    whose dry-run inference NNx can tell from its parameter shapes (the lazy
    layers torch ships); a custom lazy layer reveals it only at a forward."""
    return all(_known_lazy(sub) for _, sub in _pending_lazy_modules(module))


# The lazy layer families torch ships, whose dry-run inference NNx emulates.
# getattr: these are private torch names a future release may remove (not a
# guard for torch versions below the floor).
_LAZY_CONV: Optional[type] = getattr(nn.modules.conv, "_LazyConvXdMixin", None)
_LAZY_NORM: Optional[type] = getattr(nn.modules.batchnorm, "_LazyNormBase", None)


def _known_lazy(sub: nn.Module) -> bool:
    return isinstance(sub, nn.LazyLinear) or any(
        kind is not None and isinstance(sub, kind) for kind in (_LAZY_CONV, _LAZY_NORM)
    )


def _dry_run_value(kind: str, shape_of: Callable[[str], Optional[tuple[int, ...]]], layer: nn.Module) -> Optional[int]:
    """What a dry-run forward sets as ``kind`` (``"in_features"``,
    ``"in_channels"`` or ``"num_features"``) on a lazy ``layer``, read from
    its tensor shapes (``shape_of(name)``: ``None`` when the layer holds no
    such tensor): ``weight[-1]``; ``weight[0]`` for a transposed conv, else
    ``weight[1] * groups``; ``weight[0]``, else ``running_mean[0]``. ``None``
    when the tensor that gives it is absent."""
    weight = shape_of("weight")
    if kind == "num_features":
        held = weight if weight is not None else shape_of("running_mean")
        return None if held is None else held[0]
    if weight is None:
        return None
    if kind == "in_features":
        return weight[-1]
    return weight[0] if bool(layer.transposed) else weight[1] * cast(int, layer.groups)


def _inferred_attributes(sub: nn.Module, shapes: Mapping[str, Optional[tuple[int, ...]]]) -> Optional[dict[str, int]]:
    """What a dry-run forward sets on the pending lazy layer ``sub``, read
    from its parameter shapes (``shapes``: its own tensor names): ``None``
    for a lazy layer torch does not ship, whose inference NNx cannot tell."""
    if isinstance(sub, nn.LazyLinear):
        kind = "in_features"
    elif _LAZY_CONV is not None and isinstance(sub, _LAZY_CONV):
        kind = "in_channels"
    elif _LAZY_NORM is not None and isinstance(sub, _LAZY_NORM):
        value = _dry_run_value("num_features", shapes.get, sub)
        # Without affine weights or running statistics nothing materializes:
        # the dry run leaves num_features at 0 as well.
        return {} if value is None else {"num_features": value}
    else:
        return None
    value = _dry_run_value(kind, shapes.get, sub)
    return None if value is None else {kind: value}
    return None


def _shapes_once_loaded(
    module: nn.Module, state: Mapping[str, Any]
) -> Optional[tuple[dict[str, torch.Tensor], dict[str, tuple[int, ...]]]]:
    """``module``'s tensors and the shapes they have once ``state`` (saved
    weights, matching it under :func:`check_state_schema`) is loaded:
    ``None`` when a lazy parameter's shape is given by neither."""
    tensors = {name: value for name, value in module.state_dict().items() if isinstance(value, torch.Tensor)}
    shapes: dict[str, tuple[int, ...]] = {}
    for name, value in tensors.items():
        shape = state_shape(value)
        if shape is None:
            saved = state.get(name)
            shape = state_shape(saved) if isinstance(saved, torch.Tensor) else None
            if shape is None:
                return None
        shapes[name] = shape
    return tensors, shapes


def _materialized_topology(module: nn.Module, state: Mapping[str, Any]) -> Optional[str]:
    """The :func:`module_topology` that ``module`` would have once ``state``
    is loaded and its lazy layers are materialized as by a dry-run forward,
    computed without changing ``module``. ``None`` when that cannot be told:
    a lazy parameter the state does not give a shape for, or a lazy layer
    torch does not ship (only a forward reveals what it infers)."""
    loaded = _shapes_once_loaded(module, state)
    plan = None if loaded is None else _materialization_plan(module, loaded[1])
    if loaded is None or plan is None:
        return None
    with _materialized_view(plan):
        text = repr(module)
    return _fingerprint(loaded[0], loaded[1], text)


# The layer families torch's lazy layers become, whose attributes a dry run
# infers from the input. getattr: these are private torch names a future
# release may remove; an absent one is skipped.
_CONV: Optional[type] = getattr(nn.modules.conv, "_ConvNd", None)
_NORM: Optional[type] = getattr(nn.modules.batchnorm, "_NormBase", None)


def _held_shape(layer: nn.Module, name: str) -> Optional[tuple[int, ...]]:
    """The shape of ``layer``'s own tensor ``name`` (a parameter, or the
    original under a ``parametrize`` parametrization, or a buffer), read
    without running a parametrization: ``None`` when it has none or it is
    uninitialized."""
    parametrizations = getattr(layer, "parametrizations", None)
    if parametrizations is not None and name in parametrizations:
        value = parametrizations[name].original
    else:
        value = layer._parameters.get(name, layer._buffers.get(name))
    return None if not isinstance(value, torch.Tensor) or nn.parameter.is_lazy(value) else tuple(value.shape)


def _left_by_a_loaded_forward(layer: nn.Module) -> dict[str, int]:
    """The attributes torch's own first forward left at 0 on the lazy layer
    ``layer`` (now materialized) because its weights were loaded before it
    (``in_channels`` / ``num_features`` of conv and norm layers,
    ``in_features`` of ``nn.Linear`` on older torch), with the value a dry
    run sets, read from the layer's tensors."""
    if isinstance(layer, nn.Linear):
        key = "in_features"
    elif _CONV is not None and isinstance(layer, _CONV):
        key = "in_channels"
    elif _NORM is not None and isinstance(layer, _NORM):
        key = "num_features"
    else:
        return {}
    if getattr(layer, key) != 0:  # checked first: the tensors are read only for a 0
        return {}
    value = _dry_run_value(key, lambda name: _held_shape(layer, name), layer)
    return {key: value} if value else {}


def _settle_loaded_lazy_layers(layers: Iterable[nn.Module]) -> None:
    """Set on each of ``layers`` (lazy layers NNx saw pending, now
    materialized) what torch's own forward on loaded weights left at 0 and a
    dry run sets (#562), so the module is described as a dry-run one: these
    attributes change no output (only the ``repr``, and InstanceNorm's
    input-width check, which then passes). Layers that were never lazy, or
    had materialized before NNx saw them, are not touched."""
    for layer in layers:
        for key, value in _left_by_a_loaded_forward(layer).items():
            setattr(layer, key, value)


def _unmaterialized_topology(module: nn.Module) -> Optional[str]:
    """The :func:`module_topology` of a fresh, unmaterialized instance of
    ``module``, whose lazy layers still to materialize may hold loaded
    weights (``load_state_dict`` before any forward): their lazy tensors
    count by name only, as before any load. ``None`` when a lazy layer torch
    does not ship is pending: NNx cannot tell which of its tensors are lazy."""
    if not _lazy_layers_emulable(module):
        return None
    tensors = {name: value for name, value in module.state_dict().items() if isinstance(value, torch.Tensor)}
    shapes = {name: state_shape(value) for name, value in tensors.items()}
    for name, sub in _pending_lazy_modules(module):
        prefix = f"{name}." if name else ""
        # Every tensor torch's lazy layers create is lazy, except the norm
        # layers' batch counter.
        own = [key for key, _ in (*sub.named_parameters(recurse=False), *sub.named_buffers(recurse=False))]
        for key in own:
            if key != "num_batches_tracked" and prefix + key in shapes:
                shapes[prefix + key] = None
    return _fingerprint(tensors, shapes, repr(module))


_Plan = list[tuple[nn.Module, dict[str, int], Optional[type]]]


def _materialization_plan(module: nn.Module, shapes: Mapping[str, Optional[tuple[int, ...]]]) -> Optional[_Plan]:
    plan: _Plan = []
    for name, sub in _pending_lazy_modules(module):
        prefix = f"{name}." if name else ""
        own = {key[len(prefix) :]: shape for key, shape in shapes.items() if key.startswith(prefix)}
        inferred = _inferred_attributes(sub, own)
        if inferred is None:
            return None
        plan.append((sub, inferred, getattr(sub, "cls_to_become", None)))
    return plan


@contextlib.contextmanager
def _materialized_view(plan: _Plan) -> Iterator[None]:
    """Present each planned lazy layer as materialized (its inferred
    attributes and final class) for the duration, then restore it."""
    saved = [(sub, type(sub), {key: getattr(sub, key) for key in inferred}) for sub, inferred, _ in plan]
    try:
        for sub, inferred, final in plan:
            for key, value in inferred.items():
                setattr(sub, key, value)
            if final is not None:
                sub.__class__ = final
        yield
    finally:
        for sub, kind, attributes in saved:
            sub.__class__ = kind
            for key, value in attributes.items():
                setattr(sub, key, value)


def _dry_run_materialization(module: nn.Module) -> Optional[_Plan]:
    """How a dry-run forward would materialize ``module``'s pending lazy
    layers from the weights they hold: ``None`` while one is uninitialized
    or is a lazy layer torch does not ship."""
    loaded = _shapes_once_loaded(module, {})
    return None if loaded is None else _materialization_plan(module, loaded[1])


def _finish_materialization(plan: _Plan) -> None:
    """Materialize the planned lazy layers for good, as their first forward
    would: set the planned attributes, drop torch's lazy hooks and switch to
    the final class (what torch's ``_infer_parameters`` does once a layer is
    initialized). Only after every check, on weights already loaded."""
    for sub, inferred, final in plan:
        for key, value in inferred.items():
            setattr(sub, key, value)
        for hook in ("_initialize_hook", "_load_hook"):
            getattr(sub, hook).remove()
            delattr(sub, hook)
        if final is not None:
            sub.__class__ = final


def state_shape(value: torch.Tensor) -> Optional[tuple[int, ...]]:
    """A tensor's shape, or ``None`` for an uninitialized lazy parameter."""
    return None if nn.parameter.is_lazy(value) else tuple(value.shape)


_shape = state_shape  # the old private name, kept importable


def reshaped_keys(
    source: Mapping[str, Any], target: Mapping[str, Any], keys: Iterable[str]
) -> list[tuple[str, tuple[int, ...], tuple[int, ...]]]:
    """``(key, source shape, target shape)`` for each of ``keys`` whose
    source and target values both have a shape (:func:`state_shape`: an
    uninitialized lazy tensor has none and matches any) and the shapes
    differ, in ``keys`` order. Loaders call it before ``load_state_dict``,
    which would copy every other tensor before raising.
    """
    found: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = []
    for key in keys:
        source_shape, target_shape = state_shape(source[key]), state_shape(target[key])
        if source_shape is not None and target_shape is not None and source_shape != target_shape:
            found.append((key, source_shape, target_shape))
    return found


def _state_schema(state: Mapping[str, Any]) -> dict[str, Optional[tuple[int, ...]]]:
    return {name: state_shape(value) for name, value in state.items() if isinstance(value, torch.Tensor)}


def check_state_schema(module: nn.Module, state: Mapping[str, Any], *, what: str) -> None:
    """Raise before loading when ``state`` does not match ``module``'s
    parameter names and shapes (an uninitialized lazy parameter matches any
    shape — loading materializes it)."""
    expected, actual = _state_schema(module.state_dict()), _state_schema(state)
    missing = sorted(set(expected) - set(actual))
    unexpected = sorted(set(actual) - set(expected))
    reshaped = sorted(
        name
        for name in set(expected) & set(actual)
        if expected[name] is not None and actual[name] is not None and expected[name] != actual[name]
    )
    if not (missing or unexpected or reshaped):
        return
    details = "; ".join(
        f"{label}: {', '.join(names[:5])}{' …' if len(names) > 5 else ''}"
        for label, names in (("missing", missing), ("unexpected", unexpected), ("reshaped", reshaped))
        if names
    )
    raise ValueError(f"{what}: the rebuilt module's topology does not match the saved weights ({details})")


# --- registry ------------------------------------------------------------------


def register_model_factory(id: str, version: int, factory: ModelFactory, *, replace: bool = False) -> None:
    """Register ``factory`` under ``(id, version)`` for this process.

    ``factory(config)`` receives a :class:`ModelSpec`'s read-only config and
    must return a ``torch.nn.Module``. Registering an existing
    ``(id, version)`` raises unless ``replace=True``; bump ``version`` when
    the factory's architecture changes, so saved weights are never loaded
    into a different topology.
    """
    owner = "register_model_factory"
    key = (_require_id(id, owner=owner), require_count(version, "version", owner=owner, minimum=1))
    if not callable(factory):
        raise TypeError(f"register_model_factory requires a callable factory, got {type(factory).__name__}")
    if key in _REGISTRY and not replace:
        raise ValueError(
            f"model factory {key[0]}@v{key[1]} is already registered; pass replace=True to override it, "
            "or register a new version"
        )
    _REGISTRY[key] = factory


def unregister_model_factory(id: str, version: int) -> bool:
    """Remove ``(id, version)``; returns whether it was registered. Runs and
    checkpoints that reference it still load their metadata — only
    rebuilding the module needs the registration."""
    return _REGISTRY.pop((id, version), None) is not None


def registered_model_factories() -> tuple[tuple[str, int], ...]:
    """Sorted ``(id, version)`` pairs currently registered."""
    return tuple(sorted(_REGISTRY))


def resolve_model_factory(spec: ModelSpec) -> ModelFactory:
    """Look ``spec`` up in the registry. Never imports anything: an
    unregistered id or version raises :class:`MissingModelFactoryError`
    naming what is registered."""
    if not isinstance(spec, ModelSpec):
        raise TypeError(f"expected a ModelSpec, got {type(spec).__name__}")
    supplied = _SUPPLIED.get()
    factory = None if supplied is None else supplied.get((spec.id, spec.version))
    if factory is not None:
        return factory
    factory = _REGISTRY.get((spec.id, spec.version))
    if factory is not None:
        return factory
    versions = sorted(version for fid, version in _REGISTRY if fid == spec.id)
    if versions:
        registered = ", ".join(f"v{version}" for version in versions)
        raise MissingModelFactoryError(
            f"model factory {spec} is not registered (registered versions of {spec.id!r}: {registered})"
        )
    raise MissingModelFactoryError(
        f"model factory {spec} is not registered; call nnx.models.register_model_factory({spec.id!r}, "
        f"{spec.version}, factory) in this process before building or loading it"
    )


def build_module(spec: ModelSpec) -> nn.Module:
    """Build ``spec``'s module: resolve the factory (failing before anything
    runs when it is unknown), then call it with Python's ``random``, NumPy
    and torch all seeded from ``spec.seed`` and the ambient RNG states
    restored afterwards."""
    factory = resolve_model_factory(spec)
    import random

    import numpy as np

    from .seeding import _capture_rng_state, _restore_rng_state

    rng_state = _capture_rng_state(None)
    try:
        random.seed(spec.seed)
        np.random.seed(spec.seed)
        torch.manual_seed(spec.seed)
        module = factory(spec.config)
    finally:
        _restore_rng_state(rng_state, None)
    if not isinstance(module, nn.Module):
        raise TypeError(f"model factory {spec} returned {type(module).__name__}, not a torch.nn.Module")
    return module


# --- batch adapters --------------------------------------------------------------


class BatchAdapter:
    """How a non-built-in module sees a batch.

    :meth:`split` returns ``(args, kwargs, target)``: the module is called as
    ``module(*args, **kwargs)`` and ``target`` (``None`` when the batch has
    none, e.g. for prediction) is what the loss scores. :meth:`output`
    turns the module's raw return value into the output tensor; the default
    requires a tensor. Subclass either to support other layouts.
    """

    def split(self, batch: Any) -> tuple[tuple[Any, ...], dict[str, Any], Any]:  # pragma: no cover - abstract
        raise NotImplementedError

    def output(self, raw: Any) -> torch.Tensor:
        if isinstance(raw, torch.Tensor):
            return raw
        raise TypeError(
            f"the module returned {type(raw).__name__}, not a tensor; use a BatchAdapter whose output() "
            "extracts the output tensor"
        )


class PositionalInputs(BatchAdapter):
    """Positional inputs: a batch ``(x1, ..., xn, y)`` calls
    ``module(x1, ..., xn)`` and scores ``y``; ``(x1, ..., xn)`` or a bare
    tensor has no target."""

    def __init__(self, n_inputs: int = 1) -> None:
        self.n_inputs = require_count(n_inputs, "n_inputs", owner="PositionalInputs", minimum=1)

    def __repr__(self) -> str:
        return f"PositionalInputs(n_inputs={self.n_inputs})"

    def split(self, batch: Any) -> tuple[tuple[Any, ...], dict[str, Any], Any]:
        if isinstance(batch, torch.Tensor):
            if self.n_inputs != 1:
                raise ValueError(f"PositionalInputs(n_inputs={self.n_inputs}) got a single tensor batch")
            return (batch,), {}, None
        if isinstance(batch, Sequence) and not isinstance(batch, str):
            items = tuple(batch)
            if len(items) == self.n_inputs + 1:
                return items[: self.n_inputs], {}, items[self.n_inputs]
            if len(items) == self.n_inputs:
                return items, {}, None
            raise ValueError(
                f"PositionalInputs(n_inputs={self.n_inputs}) expects batches of {self.n_inputs} input(s) plus an "
                f"optional target, got {len(items)} item(s)"
            )
        raise TypeError(f"PositionalInputs expects a tensor or a sequence batch, got {type(batch).__name__}")


class KeywordInputs(BatchAdapter):
    """Keyword inputs: a mapping batch calls ``module(**{name: batch[name]
    for name in inputs})`` and scores ``batch[target]`` (``None`` when the
    key is absent or ``target=None``)."""

    def __init__(self, inputs: Sequence[str], target: Optional[str] = "labels") -> None:
        names = tuple(inputs) if not isinstance(inputs, str) else (inputs,)
        if not names or not all(isinstance(name, str) and name for name in names):
            raise ValueError(f"KeywordInputs needs at least one non-empty input name, got {inputs!r}")
        if len(set(names)) != len(names):
            raise ValueError(f"KeywordInputs input names must be unique, got {names!r}")
        if target is not None and (not isinstance(target, str) or not target or target in names):
            raise ValueError(f"KeywordInputs target must be a non-empty name distinct from the inputs, got {target!r}")
        self.inputs = names
        self.target = target

    def __repr__(self) -> str:
        return f"KeywordInputs(inputs={self.inputs!r}, target={self.target!r})"

    def split(self, batch: Any) -> tuple[tuple[Any, ...], dict[str, Any], Any]:
        if not isinstance(batch, Mapping):
            raise TypeError(f"KeywordInputs expects mapping batches, got {type(batch).__name__}")
        missing = [name for name in self.inputs if name not in batch]
        if missing:
            raise KeyError(f"batch is missing input(s) {missing} (has {sorted(batch)})")
        kwargs = {name: batch[name] for name in self.inputs}
        target = batch.get(self.target) if self.target is not None else None
        return (), kwargs, target


class _UnpackBatch(BatchAdapter):
    """A module's own ``unpack_batch(batch) -> ((x1, ...), y)``."""

    def __init__(self, module: nn.Module) -> None:
        self._unpack: Callable[[Any], Any] = cast(Any, module).unpack_batch

    def split(self, batch: Any) -> tuple[tuple[Any, ...], dict[str, Any], Any]:
        inputs, target = self._unpack(batch)
        return _as_inputs(inputs), {}, target


def _as_inputs(inputs: Any) -> tuple[Any, ...]:
    """``unpack_batch`` returns a tuple of inputs; a bare tensor (or other
    single input) is one input, never split into rows."""
    return tuple(inputs) if isinstance(inputs, (tuple, list)) else (inputs,)


def default_batch_adapter(module: nn.Module) -> BatchAdapter:
    """``module.unpack_batch`` when the module defines it, else one
    positional input."""
    if callable(getattr(module, "unpack_batch", None)):
        return _UnpackBatch(module)
    return PositionalInputs(1)


def _resolve_net_descriptor(
    net_params: Optional[NNParams],
    params: NNModelParams,
    module: Optional[torch.nn.Module],
    *,
    state: Optional[Callable[[], Mapping[str, Any]]] = None,
    reloading: bool = False,
    explain_state: Optional[Callable[[ValueError, torch.nn.Module], Optional[Exception]]] = None,
    descriptor: Optional[RuntimeModule] = None,
) -> NNModelParams:
    """Check how a model's network is described (FEAT-006) and return the
    params to keep — with a wrapped module's :class:`RuntimeModule`
    descriptor filled in. ``state`` (``from_checkpoint``'s saved weights,
    read only when needed; ``reloading`` there) lets a lazy ``module`` match a descriptor taken
    after materialization once they are checked against it (#562);
    ``explain_state`` explains that check's refusal, never a descriptor
    mismatch. Nothing here changes ``module``: the caller materializes it
    after its own checks."""
    net = params.net
    if module is not None:
        if not isinstance(module, torch.nn.Module):
            raise TypeError(f"module must be a torch.nn.Module, got {type(module).__name__}")
        if net_params is not None:
            raise ValueError("pass net_params (a built-in net) or module= (a caller-owned module), not both")
        descriptor = RuntimeModule.of(module) if descriptor is None else descriptor
        if net is None:
            return replace(params, net=descriptor)
        if isinstance(net, RuntimeModule):
            if net != descriptor:
                _match_lazy_module(net, descriptor, module, state, reloading=reloading, explain_state=explain_state)
            return params
        raise ValueError(
            f"module= wraps a caller-owned module, so NNModelParams.net must be None (or that module's "
            f"RuntimeModule descriptor), got {net}"
        )
    if isinstance(net, Nets):
        if net_params is None:
            raise ValueError("net_params must not be None")
        return params
    if isinstance(net, ModelSpec):
        if net_params is not None:
            raise ValueError(f"a registered ModelSpec ({net}) builds from its own config; pass net_params=None")
        return params
    if isinstance(net, RuntimeModule):
        raise MissingModelFactoryError(
            f"{net} is a runtime-only module (reconstructible=False) that no factory can build; pass module= "
            f"(a {net.module} with the same topology)"
        )
    raise ValueError(
        "NNModelParams.net is required: a Nets member, a registered nnx.models.ModelSpec, or pass module= to "
        "wrap a torch.nn.Module"
    )


_LAZY_RULE = (
    "a lazy layer (nn.LazyLinear and the like) changes the topology when it materializes at its first forward, "
    "so a run started before vs after materialization gets a different run id"
)


def _descriptor_mismatch(
    descriptor: RuntimeModule,
    net: RuntimeModule,
    *,
    after_load: Optional[str] = None,
    loaded: Optional[str] = None,
    lazy: bool = True,
) -> str:
    """The refusal of a module whose descriptor differs from ``net``; one of
    the same class may differ only by lazy materialization, so the message
    states that rule and its remedies (#562) — unless ``lazy`` is false: the
    saved weights already rule that out. ``after_load`` names the weights a
    lazy module was compared after materializing from; ``loaded`` (``"wrap"``
    or ``"reload"``) refuses a module whose lazy layers hold loaded weights
    for a descriptor taken before materialization."""
    message = (
        f"module {descriptor.module} (topology {descriptor.topology}) does not match the descriptor "
        f"{net.module} (topology {net.topology})"
    )
    if not lazy or not _same_class_once_materialized(descriptor.module, net.module):
        return message
    if loaded is not None:
        remedy = (
            "Reload into a fresh, unmaterialized instance instead"
            if loaded == "reload"
            else "Pass a fresh, unmaterialized instance instead, or reload a checkpoint into one with "
            "NNModel.from_checkpoint(checkpoint, module=...)"
        )
        return (
            f"{message}: the descriptor was taken before its lazy layers materialized, but they hold loaded "
            f"weights (load_state_dict before any forward), so they count as materialized: {_LAZY_RULE}. {remedy}"
        )
    if after_load is not None:
        return (
            f"{message}, even once its lazy layers materialize from {after_load} as a dry run would: the layer "
            "hyperparameters, shapes or dtypes differ, or the descriptor's module was not described as "
            "materialized by NNx: it had weights loaded and then ran a forward before it was wrapped (torch's "
            "forward on loaded weights leaves the in_channels / num_features of lazy conv and norm layers at 0), "
            "or it holds a lazy layer its forward never reached. For those, prepare this module the same way: "
            "load the run's weights into it (load_state_dict), and for the former run one forward, before passing "
            "it"
        )
    return (
        f"{message}. If the net has lazy layers: {_LAZY_RULE}. Reload a checkpoint whose descriptor was taken "
        "before materialization into a fresh, unmaterialized instance, and wrap a module for a descriptor taken "
        "after it once a dry-run forward (module(example_input)) has materialized it"
    )


def _match_lazy_module(
    net: RuntimeModule,
    descriptor: RuntimeModule,
    module: torch.nn.Module,
    weights: Optional[Callable[[], Mapping[str, Any]]],
    *,
    reloading: bool,
    explain_state: Optional[Callable[[ValueError, torch.nn.Module], Optional[Exception]]] = None,
) -> None:
    """Accept ``module`` for the descriptor ``net`` it does not match exactly
    only when it is the same class once materialized, with lazy layers still
    to materialize, and materializing them from ``weights`` (or from the
    weights they already hold) — checked against the module first — gives
    exactly ``net``, as a dry run would (NNx describes a materialized lazy
    module in that form). Anything else is refused; ``explain_state``
    explains only the refusal of that check. Only checks: the caller loads
    the weights and finishes the materialization (#562)."""
    if not _same_class_once_materialized(descriptor.module, net.module) or not _has_pending_lazy(module):
        # A materialized module whose shapes or names differ from the saved
        # weights differs by more than lazy materialization.
        lazy = True
        if weights is not None:
            # Only for the message: a refusal of the saved weights themselves
            # (exclude_submodules) is from_checkpoint's, after this one.
            with contextlib.suppress(ValueError, TypeError):
                lazy = _fits_state(module, weights())
        raise ValueError(_descriptor_mismatch(descriptor, net, lazy=lazy))
    state = None if weights is None else weights()
    if state is not None:
        try:
            check_state_schema(module, state, what=f"checkpoint of {net}")
        except ValueError as error:
            explained = explain_state(error, module) if explain_state is not None else None
            if explained is not None:
                own = {name for name, _ in module.named_children()} | {
                    key for key in module.state_dict() if "." not in key
                }
                trimmed = {key: value for key, value in state.items() if key.split(".", 1)[0] in own}
                if _fits_state(module, trimmed) and _materialized_topology(module, trimmed) == net.topology:
                    raise explained from error
                # Excluding the attached names would not help: the architecture differs.
                raise ValueError(_descriptor_mismatch(descriptor, net, lazy=False)) from error
            raise
    topology = _materialized_topology(module, state or {})
    if topology is None:
        dry_run = "materialize it with a dry-run forward (module(example_input)) before passing it as module="
        if not _lazy_layers_emulable(module):
            remedy = f"Lazy layers torch does not ship infer their attributes only at a forward, so {dry_run}"
        elif reloading and state is not None:
            # The run's module never fully materialized, so it kept the
            # descriptor it was wrapped with.
            remedy = (
                "The saved weights hold uninitialized tensors for its lazy layers: a lazy layer the forward never "
                "reached during that run, which kept the descriptor it was wrapped with. Reload into a module "
                "prepared as the run's was when wrapped: a fresh, unmaterialized instance if it was wrapped "
                "uninitialized, or one dry-run the same way (module(example_input)) if it was dry-run first, or "
                "into the trained module. If such a module is refused too, the layer hyperparameters or shapes "
                "differ. Keep every lazy layer on the forward path"
            )
        elif reloading:
            # from_checkpoint gives no weights to check once the checkpoint
            # recorded transforms: they fit only the transformed topology.
            remedy = (
                "The saved weights do not give the shapes of its lazy layers (a checkpoint with recorded "
                f"transforms holds the transformed module's weights), so {dry_run}"
            )
        else:
            remedy = (
                "Materialize it with a dry-run forward (module(example_input)) or load the run's weights into it "
                "(load_state_dict) before wrapping it, or reload a checkpoint into it with "
                "NNModel.from_checkpoint(checkpoint, module=...), which materializes it from the saved weights. A "
                "lazy layer the forward never reaches stays unmaterialized, and so does "
                "the descriptor of a run with one: pass a fresh, unmaterialized instance for it, and keep every lazy "
                "layer on the forward path"
            )
        raise ValueError(
            f"module {descriptor.module} has lazy layers that are not materialized yet, so it cannot be compared "
            f"with the descriptor {net.module} (topology {net.topology}): {_LAZY_RULE}. {remedy}"
        )
    if topology != net.topology:
        if _unmaterialized_topology(module) == net.topology:
            # A fresh instance of this module matches: the descriptor was taken
            # before materialization, and these lazy layers hold loaded weights.
            raise ValueError(_descriptor_mismatch(descriptor, net, loaded="reload" if reloading else "wrap"))
        materialized = RuntimeModule(_materialized_class_name(descriptor.module), topology)
        source = "its loaded weights" if state is None else "the saved weights"
        message = _descriptor_mismatch(materialized, net, after_load=source)
        cast_to = _saved_dtypes(module, state or {})
        if cast_to:
            message += (
                f". The saved weights are {cast_to}, unlike the module: cast it the same way (module.to(dtype)) "
                "before reloading"
            )
        raise ValueError(message)


def _saved_dtypes(module: torch.nn.Module, state: Mapping[str, Any]) -> str:
    """The dtypes of the saved tensors whose dtype differs from the
    module's, for a refusal; empty when none does."""
    own = module.state_dict()
    return ", ".join(
        sorted(
            {
                str(value.dtype)
                for key, value in state.items()
                if isinstance(value, torch.Tensor)
                and isinstance(own.get(key), torch.Tensor)
                and value.dtype != own[key].dtype
            }
        )
    )


def _fits_state(module: torch.nn.Module, state: Mapping[str, Any]) -> bool:
    try:
        check_state_schema(module, state, what="")
    except ValueError:
        return False
    return True


@dataclass(frozen=True)
class _LazyReload:
    """``from_checkpoint``'s saved weights (``None`` once transforms were
    recorded: they fit only the transformed topology) and the explanation of
    their check's refusal, for the module= check of the constructor it calls
    (#562): that check runs on the module the constructor is given, which a
    subclass may have adapted from the caller's. Only a constructor given
    ``net``, the checkpoint's descriptor, uses them: another model a
    subclass builds on the way is none of from_checkpoint's business."""

    net: RuntimeModule
    weights: Optional[Callable[[], Mapping[str, Any]]]
    explain_state: Callable[[ValueError, torch.nn.Module], Optional[Exception]]


_LAZY_RELOAD: contextvars.ContextVar[Optional[_LazyReload]] = contextvars.ContextVar("nnx_lazy_reload", default=None)
