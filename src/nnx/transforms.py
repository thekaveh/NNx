"""Replayable model transformation recipes.

A :class:`TransformRecipe` is an ordered, immutable list of topology
operations on explicit ``nn.Linear`` targets of ``model.net``:

- :func:`lora` — wrap each target in a :class:`~nnx.peft.LoRALinear`
  (base frozen, ``lora_A`` / ``lora_B`` trainable);
- :func:`low_rank` — replace each target by its rank-``k`` SVD factors
  ``nn.Sequential(Linear(in, k, bias=False), Linear(k, out))``;
- :func:`prune_mask` — replace each target by a :class:`~nnx.prune.MaskedLinear` that keeps
  its weight's current zeros through training;
- :func:`quant_linear` — replace each target by a
  :class:`~nnx.quantize.QuantizedLinear` holding its weight as integer codes
  with a scale and zero point per group of input columns.

:func:`register_transform_op` adds an operation of your own: a function
that replaces one ``nn.Linear`` target, registered under an id and a
version, which a recipe then records and a reload replays like the
built-in ones.

Each operation records its ``id``, ``version``, ``targets`` and ``config``
and their order. A recipe needs a model NNx can rebuild — built-in ``Nets``
or a registered ``ModelSpec``; a runtime-only ``module=`` is refused.
:meth:`TransformRecipe.validate` checks a model against the whole recipe —
every target present, an ``nn.Linear``, registered once, no target inside
another operation's subtree, no hook of its own on the target of any
operation but ``lora``, a registered one included (the replacement would
drop it; a LoRA wrapper calls its base, so a ``lora`` target keeps its
hooks), no version this NNx does not know, no optimizer holding a parameter
the recipe replaces — and mutates nothing;
:meth:`TransformRecipe.materialize` then either changes the given model in
place (``materialization="in_place"``, the default) or builds a fresh,
randomly initialized registered base from its descriptor (``"fresh"``), and
records the operations on the model it returns.

Recorded operations travel with every checkpoint (pickle and safetensors),
Hub save and run bundle (``nnx.bundles``, whose export refuses any other
recorded transform — a callback's own operation, say — naming its index
and id) as :class:`~nnx.nn.params.nn_checkpoint.NNCheckpointTransform`
entries, and fold into the run id of a run that trains them and into
``ExperimentManifest.for_model``.
``NNModel.from_checkpoint`` / ``from_pretrained`` replay them on a freshly
built base **before** loading the saved tensors: the low-rank factors are
allocated in their recorded shape and loaded — SVD is never rerun — and
LoRA wrappers are rebuilt around the fresh base layers. A raw state dict or
an adapter-only export carries no recipe and cannot rebuild the topology
alone.

Build an optimizer *after* materializing a recipe: an optimizer built
before holds the replaced parameters, and :func:`check_optimizer` (or
``validate(model, optimizers=...)``) refuses it with a rebuild
instruction. A recipe model's live topology must stay exactly its base plus
its recipe: ``NNModel.train`` and ``Trainer.train`` refuse anything else
(and ``NNModel.train`` still refuses unrecorded low-rank surgery on an
untransformed model, as before).
"""

from __future__ import annotations

import math
import numbers
import weakref
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, Optional

import torch
from torch import nn
from torch.nn.parameter import UninitializedBuffer, UninitializedParameter
from torch.nn.utils import parametrize

from ._frozen import thaw_json
from ._module_paths import WEIGHT_READING_PARENTS, registrations
from ._reparameterization import UNNAMED, legacy_reparameterized_paths, qualified_name
from ._validation import require_count
from .models import ModelSpec, RuntimeModule, _require_id, _UnpackBatch
from .nn.enum.devices import Devices
from .nn.params.nn_checkpoint import NNCheckpointTransform
from .peft.ia3 import IA3Linear
from .peft.lora import LoRALinear
from .prune.masked import MaskedLinear
from .seeding import _global_rng_kept, _global_rng_state, _restore_rng_state
from .surgery._utils import get_module, refuse_hooked, refuse_parametrized, set_module
from .surgery.low_rank import _allocate_factors, low_rank_factorize
from .utils import _capture_training_modes, _restore_training_modes

if TYPE_CHECKING:
    from .nn.callbacks import Callback
    from .nn.nn_model import NNModel

__all__ = [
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
]

LORA = "lora"
LOW_RANK = "low_rank"
PRUNE_MASK = "prune_mask"
QUANT_LINEAR = "quant_linear"
_VERSIONS = {LORA: (1,), LOW_RANK: (1,), PRUNE_MASK: (1,), QUANT_LINEAR: (1,)}
# The config keys each operation records.
_CONFIG_KEYS = {
    LORA: {"r", "alpha", "dropout"},
    LOW_RANK: {"rank", "method"},
    PRUNE_MASK: set(),
    QUANT_LINEAR: {"bits", "group_size"},
}
# The torchao QAT conversion QATLifecycleCallback records (nnx.quantize.qat): not a recipe
# operation, but replayed by NNModel.from_checkpoint / from_pretrained as well.
QAT_TRANSFORM = ("torchao_qat", 1)
_GLOB_CHARACTERS = set("*?[]")


@dataclass(frozen=True)
class _RegisteredOp:
    apply_fn: Callable[..., nn.Module]
    check_config: Optional[Callable[[Mapping[str, Any]], Iterable[str]]]


# Operations registered in this process (FEAT-196), by (id, version).
_REGISTERED: dict[tuple[str, int], _RegisteredOp] = {}


def _versions(op_id: Any) -> tuple[int, ...]:
    """The versions of ``op_id`` this process replays: a built-in
    operation's, or the registered ones; empty for an unknown id."""
    if op_id in _VERSIONS:
        return _VERSIONS[op_id]
    return tuple(sorted(version for registered, version in _REGISTERED if registered == op_id))


def _known_operations() -> list[str]:
    return sorted({*_VERSIONS, *(op_id for op_id, _ in _REGISTERED)})


def _registration(op: TransformOp) -> _RegisteredOp:
    """The registration of a recorded operation that is not a built-in one."""
    registered = _REGISTERED.get((op.id, op.version))
    if registered is None:
        raise ValueError(
            f"recipe operation {op.id}@v{op.version} is not registered in this process; register it with "
            "nnx.transforms.register_transform_op"
        )
    return registered


_Problem = tuple[Optional[int], str, Optional[str], str]
_Shape = tuple[Optional[int], ...]
# Per model, the parameters its recipe made stale for an optimizer: the
# layers a low-rank operation replaced, or the source of a fresh
# materialization. Weak on both sides, so nothing is kept alive.
_SUPERSEDED: weakref.WeakKeyDictionary[Any, dict[int, weakref.ref]] = weakref.WeakKeyDictionary()


class RecipeError(ValueError):
    """A recipe that does not fit a model, or a malformed operation.
    ``problems`` lists ``(operation index, operation id, target, reason)``;
    the message names each."""

    def __init__(self, problems: Sequence[_Problem]) -> None:
        self.problems = tuple(problems)
        super().__init__("; ".join(_describe(*problem) for problem in self.problems))


def _describe(index: Optional[int], op_id: str, target: Optional[str], reason: str) -> str:
    where = f"recipe operation {index} ({op_id})" if index is not None else f"recipe operation ({op_id})"
    return f"{where}, target {target!r}: {reason}" if target is not None else f"{where}: {reason}"


class _FrozenConfig(Mapping):
    """An operation's read-only config: hashable, picklable, comparable to
    a plain dict. Not :class:`nnx._config._FrozenConfig`, which keeps
    insertion order and is unhashable (a registered object's spec config);
    both keep their names, which pickles store."""

    __slots__ = ("_items",)

    def __init__(self, values: Mapping[str, Any]) -> None:
        self._items = tuple(sorted((str(key), _frozen(value)) for key, value in values.items()))

    def __getitem__(self, key: str) -> Any:
        for name, value in self._items:
            if name == key:
                return value
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return (name for name, _ in self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __hash__(self) -> int:
        return hash(self._items)

    def __repr__(self) -> str:
        return repr(dict(self._items))

    def __reduce__(self) -> tuple[Any, ...]:
        return (_FrozenConfig, (dict(self._items),))


def _frozen(value: Any) -> Any:
    if isinstance(value, Mapping):
        return _FrozenConfig(value)
    if isinstance(value, (list, tuple)):
        return tuple(_frozen(v) for v in value)
    return value


def _python_numbers(value: Any) -> Any:
    """``value`` with every NumPy (or other non-builtin) integer as the plain
    ``int`` and every other real as the plain ``float``, in lists and
    mappings too, so a registered operation's config records as JSON."""
    if isinstance(value, Mapping):
        return {key: _python_numbers(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_python_numbers(item) for item in value]
    if isinstance(value, numbers.Integral) and not isinstance(value, (bool, int)):
        return int(value)
    if isinstance(value, numbers.Real) and not isinstance(value, (numbers.Integral, float)):
        return float(value)
    return value


_plain = thaw_json


@dataclass(frozen=True)
class TransformOp:
    """One recorded operation: ``id`` (``"lora"``, ``"low_rank"``,
    ``"prune_mask"`` or ``"quant_linear"``), ``version``, the explicit
    ``targets`` (dotted paths under ``model.net``) and an immutable
    ``config``. Build one with :func:`lora`, :func:`low_rank`,
    :func:`prune_mask` or :func:`quant_linear`, or with the id and version
    of an operation :func:`register_transform_op` registered. A whole-number
    ``version`` (``numpy.int64(1)``, ``1.0``) is stored as the plain ``int``."""

    id: str
    targets: tuple[str, ...]
    config: Mapping[str, Any] = field(default_factory=dict)
    version: int = 1

    def __post_init__(self) -> None:
        if isinstance(self.targets, (str, bytes)):
            raise TypeError(f"targets must be a sequence of module paths, got the string {self.targets!r}")
        object.__setattr__(self, "targets", tuple(self.targets))
        version = self.version  # 1, np.int64(1) and 1.0 are one recipe, with one run id
        if isinstance(version, numbers.Real) and not isinstance(version, bool) and _finite(version):
            if version == int(version):
                object.__setattr__(self, "version", int(version))
        config = dict(self.config)
        # A NumPy integer count (a grid over np.arange) is the plain int.
        for key in ("r", "rank", "bits", "group_size"):
            value = config.get(key)
            if isinstance(value, numbers.Integral) and not isinstance(value, bool):
                config[key] = int(value)
        if not isinstance(self.id, str) or self.id not in _VERSIONS:
            # A registered operation's config: NumPy numbers (a grid value) as the plain int or float.
            config = {key: _python_numbers(value) for key, value in config.items()}
        if self.id == LORA:
            # alpha=4 and alpha=4.0 are one recipe, with one run id; a NumPy
            # real (a grid value) is the plain float.
            for key in ("alpha", "dropout"):
                value = config.get(key)
                if isinstance(value, numbers.Real) and not isinstance(value, bool) and type(value) is not float:
                    if _finite(value):  # a huge int stays as given, for the validator to refuse
                        config[key] = float(value)
        object.__setattr__(self, "config", _FrozenConfig(config))

    def state(self) -> dict[str, Any]:
        """The JSON-ready form a checkpoint records (``options`` of its
        :class:`~nnx.nn.params.nn_checkpoint.NNCheckpointTransform`)."""
        return {"targets": list(self.targets), **_plain(self.config)}

    def checkpoint_transform(self) -> NNCheckpointTransform:
        return NNCheckpointTransform(name=self.id, version=self.version, options=self.state())

    @staticmethod
    def from_checkpoint_transform(transform: NNCheckpointTransform) -> TransformOp:
        """The operation a checkpoint recorded; malformed options raise a
        :class:`RecipeError`."""
        try:
            if not isinstance(transform.options, Mapping):
                raise TypeError(f"options must be a mapping, got {type(transform.options).__name__}")
            options = dict(transform.options)
            targets = options.pop("targets", ())
            if isinstance(targets, (str, bytes)) or not all(isinstance(t, str) for t in targets):
                raise TypeError("targets must be a list of module paths")
            return TransformOp(id=transform.name, targets=tuple(targets), config=options, version=transform.version)
        except (TypeError, ValueError) as error:
            raise RecipeError([(None, str(transform.name), None, f"malformed recorded options: {error}")]) from None


def lora(*targets: str, r: int = 8, alpha: float = 16.0, dropout: float = 0.0) -> TransformOp:
    """Wrap each ``nn.Linear`` at ``targets`` in a
    :class:`~nnx.peft.LoRALinear` (``r``, ``alpha``, ``dropout`` as for
    ``apply_lora_to``). Targets are explicit module paths, not globs."""
    return TransformOp(id=LORA, targets=tuple(targets), config={"r": r, "alpha": alpha, "dropout": dropout})


def low_rank(*targets: str, rank: int, method: str = "svd") -> TransformOp:
    """Replace each ``nn.Linear`` at ``targets`` by its rank-``rank``
    factorization (``nnx.surgery.low_rank_factorize``). A target with a
    hook of its own is refused, as ``low_rank_factorize`` refuses it, and so
    is a target with a quantized torchao weight."""
    return TransformOp(id=LOW_RANK, targets=tuple(targets), config={"rank": rank, "method": method})


def prune_mask(*targets: str) -> TransformOp:
    """Replace each ``nn.Linear`` at ``targets`` by a
    :class:`~nnx.prune.MaskedLinear` that keeps its weight's current zeros:
    the mask is ``weight != 0`` when the operation is materialized, and a
    reload restores the saved mask. Targets are explicit module paths, not
    globs; :func:`nnx.prune.keep_masks` builds this operation from globs. A
    target with a hook of its own, an unbaked prune mask or a
    parametrization is refused, as for :func:`low_rank`; so is a quantized
    torchao weight, which cannot be masked."""
    return TransformOp(id=PRUNE_MASK, targets=tuple(targets), config={})


def quant_linear(*targets: str, bits: int = 4, group_size: int = 128) -> TransformOp:
    """Replace each ``nn.Linear`` at ``targets`` by a
    :class:`~nnx.quantize.QuantizedLinear` holding its weight as
    ``bits``-bit round-to-nearest codes (``bits`` in 2, 3, 4, 8) with a scale
    and zero point per ``group_size`` input columns. Targets are explicit
    module paths, not globs. A target whose ``in_features`` is not a
    multiple of ``group_size``, with a hook of its own, with a quantized
    torchao weight, or with a complex weight, is refused."""
    return TransformOp(id=QUANT_LINEAR, targets=tuple(targets), config={"bits": bits, "group_size": group_size})


def register_transform_op(
    id: str,
    version: int,
    apply_fn: Callable[..., nn.Module],
    *,
    check_config: Optional[Callable[[Mapping[str, Any]], Iterable[str]]] = None,
    replace: bool = False,
) -> None:
    """Register a recipe operation under ``(id, version)`` for this process,
    so ``TransformOp(id=id, targets=..., config=..., version=version)``
    validates, materializes, records and replays like a built-in one.

    ``apply_fn(linear, config, *, allocate_only)`` returns the module that
    replaces one ``nn.Linear`` target. With ``allocate_only=False``
    (:meth:`TransformRecipe.materialize`) it applies the operation to the
    target's current weights, without changing ``linear`` itself (a failed
    materialization puts it back). With ``allocate_only=True`` (a reload, and
    NNx's own topology checks) it builds the same submodules with the same
    tensor names and shapes, whose values the saved tensors then replace:
    it must not read the weight's values, since the target may be on the
    meta device; build new tensors on ``linear.weight.device``. ``config`` is
    the operation's read-only config: JSON-like values under string keys
    (lists arrive as tuples), ``"targets"`` excepted.
    ``check_config(config)`` returns the config's problems as messages (none
    when it is valid). A target with a hook of its own is refused, since the
    replacement would drop it. Registering an existing ``(id, version)``
    raises unless ``replace=True``; register a new version when the module
    ``apply_fn`` builds changes, so saved weights are never loaded into a
    different topology. A checkpoint or Hub artifact that records the
    operation reloads only in a process that registered it."""
    owner = "register_transform_op"
    op_id = _require_id(id, owner=owner)  # the rule model factory ids follow
    if op_id in _VERSIONS or op_id == QAT_TRANSFORM[0]:
        raise ValueError(f"{owner}: {op_id!r} is a built-in operation of nnx.transforms; register another id")
    key = (op_id, require_count(version, "version", owner=owner, minimum=1))
    if not callable(apply_fn):
        raise TypeError(f"{owner} requires a callable apply_fn, got {type(apply_fn).__name__}")
    if check_config is not None and not callable(check_config):
        raise TypeError(f"{owner} requires check_config to be callable or None, got {type(check_config).__name__}")
    if key in _REGISTERED and not replace:
        raise ValueError(
            f"transform operation {key[0]}@v{key[1]} is already registered; pass replace=True to override it, "
            "or register a new version"
        )
    _REGISTERED[key] = _RegisteredOp(apply_fn, check_config)


def unregister_transform_op(id: str, version: int) -> bool:
    """Remove ``(id, version)``; returns whether it was registered. Models
    that already carry the operation keep it; only validating, materializing
    and reloading it need the registration."""
    return _REGISTERED.pop((id, version), None) is not None


def registered_transform_ops() -> tuple[tuple[str, int], ...]:
    """Sorted ``(id, version)`` pairs registered in this process (the
    built-in ``lora``, ``low_rank``, ``prune_mask`` and ``quant_linear`` are not listed)."""
    return tuple(sorted(_REGISTERED))


def _json_problem(value: Any, where: str) -> Optional[str]:
    """Why ``value`` is not JSON-like (strings, finite numbers, booleans,
    ``None``, and lists or string-keyed mappings of them), or ``None``."""
    if value is None or isinstance(value, (str, bool)):
        return None
    if isinstance(value, numbers.Real):
        return None if _finite(value) else f"{where} is not a finite number: {value!r}"
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            problem = _json_problem(item, f"{where}[{index}]")
            if problem is not None:
                return problem
        return None
    if isinstance(value, Mapping):  # keys are strings: _FrozenConfig stores them so
        for key, item in value.items():
            problem = _json_problem(item, f"{where}[{key!r}]")
            if problem is not None:
                return problem
        return None
    return f"{where} is a {type(value).__name__}, which a checkpoint cannot record"


def _finite(number: Any) -> bool:
    """A finite real a float can hold (a huge int cannot)."""
    try:
        return math.isfinite(number)
    except OverflowError:
        return False


def _config_problems(index: Optional[int], op: TransformOp) -> list[_Problem]:
    """Operation-level problems, independent of any model."""
    problems: list[_Problem] = []

    def problem(reason: str, target: Optional[str] = None) -> None:
        problems.append((index, op.id, target, reason))

    if not _versions(op.id):
        problem(
            f"unknown operation; this NNx replays {_known_operations()} (register another with "
            "nnx.transforms.register_transform_op)"
        )
        return problems
    if isinstance(op.version, bool) or not isinstance(op.version, int) or op.version not in _versions(op.id):
        problem(f"unknown version {op.version!r}; this NNx replays versions {list(_versions(op.id))}")
        return problems
    if not op.targets:
        problem("names no target")
    for target in op.targets:
        if not isinstance(target, str):
            problem(f"targets must be explicit dotted module paths, got a {type(target).__name__}")
        elif not target or "" in target.split(".") or set(target) & _GLOB_CHARACTERS:
            problem("targets must be explicit dotted module paths (no globs)", target)
    paths = [target for target in op.targets if isinstance(target, str)]
    if len(set(paths)) != len(paths):
        problem("names a target twice")
    if op.id not in _VERSIONS:  # a registered operation: the version check above found it
        registered = _registration(op)
        if "targets" in op.config:
            problem("config must not have a 'targets' key: a checkpoint records the targets under it")
        json_problem = _json_problem(_plain(op.config), "config")
        if json_problem is not None:
            problem(json_problem)
        elif registered.check_config is not None:
            for reason in registered.check_config(op.config):
                problem(str(reason))
        return problems
    expected = _CONFIG_KEYS[op.id]
    if set(op.config) != expected:
        problem(f"config must have exactly {sorted(expected)}, got {sorted(op.config)}")
        return problems
    if op.id == LORA:
        r, alpha, dropout = op.config["r"], op.config["alpha"], op.config["dropout"]
        if isinstance(r, bool) or not isinstance(r, int) or r < 1:
            problem(f"r must be a positive integer, got {r!r}")
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not _finite(alpha) or alpha <= 0:
            problem(f"alpha must be a finite positive number, got {alpha!r}")
        if isinstance(dropout, bool) or not isinstance(dropout, (int, float)) or not 0 <= dropout < 1:
            problem(f"dropout must be in [0, 1), got {dropout!r}")
    elif op.id == LOW_RANK:
        rank, method = op.config["rank"], op.config["method"]
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
            problem(f"rank must be a positive integer, got {rank!r}")
        if method != "svd":
            problem(f"method must be 'svd', got {method!r}")
    elif op.id == QUANT_LINEAR:
        from .quantize.qlinear import _BITS  # cycle: nnx.quantize

        bits, group_size = op.config["bits"], op.config["group_size"]
        if isinstance(bits, bool) or not isinstance(bits, int) or bits not in _BITS:
            problem(f"bits must be one of {list(_BITS)}, got {bits!r}")
        if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
            problem(f"group_size must be a positive integer, got {group_size!r}")
    return problems


def _within(path: str, root: str) -> bool:
    return path == root or path.startswith(root + ".")


@dataclass(frozen=True)
class TransformRecipe:
    """An ordered, immutable list of :class:`TransformOp`.

    ``materialization`` says what :meth:`materialize` does: ``"in_place"``
    (the default) transforms the given model itself — its trained weights
    are what LoRA wraps and SVD factorizes; ``"fresh"`` builds a fresh,
    randomly initialized registered base from the given model's descriptor
    and transforms that, leaving the given model untouched. The operations
    are copied: changing the list they came from changes nothing here.
    """

    operations: tuple[TransformOp, ...]
    materialization: Literal["fresh", "in_place"] = "in_place"

    def __post_init__(self) -> None:
        operations = tuple(self.operations)
        object.__setattr__(self, "operations", operations)
        problems: list[_Problem] = []
        for index, op in enumerate(operations):
            if not isinstance(op, TransformOp):
                problems.append(
                    (
                        index,
                        type(op).__name__,
                        None,
                        "is not a TransformOp (build one with lora/low_rank/prune_mask/quant_linear, or a registered id)",
                    )
                )
            else:
                problems.extend(_config_problems(index, op))
        if self.materialization not in ("fresh", "in_place"):
            reason = f"materialization must be 'fresh' or 'in_place', got {self.materialization!r}"
            problems.append((None, "recipe", None, reason))
        if problems:
            raise RecipeError(problems)

    def checkpoint_transforms(self) -> tuple[NNCheckpointTransform, ...]:
        """The operations as checkpoint transforms, in order."""
        return tuple(op.checkpoint_transform() for op in self.operations)

    def validate(self, model: NNModel, *, optimizers: Iterable[torch.optim.Optimizer] = ()) -> None:
        """Check the whole recipe as :meth:`materialize` would — against
        ``model`` in place, or against the fresh base ``model`` describes —
        mutating nothing, and raise one :class:`RecipeError` naming every
        problem. ``optimizers`` are checked for an in-place materialization
        (a fresh base's parameters belong to no existing optimizer)."""
        if self.materialization == "fresh":
            _check_source(model, fresh=True)

            # Checked against the base materialize would build — built here
            # and discarded, leaving the global random streams untouched.
            with _global_rng_kept():
                base = _fresh_base(model, dry_run=True)
            _validate(base.net, self.operations, (), ())
        else:
            _check_source(model, fresh=False)
            recorded = _recorded_operations(model)
            # The model must already be its descriptor plus its recorded
            # recipe, or nothing recorded on it could ever be rebuilt.
            drift = model._topology_drift()
            preexisting: list[_Problem] = [] if drift is None else [(None, "recipe", None, drift)]
            _validate(
                model.net,
                self.operations,
                recorded,
                list(optimizers),
                problems=preexisting,
                lazy=model._lazy_base_keys(),
            )

    def materialize(self, model: NNModel, *, optimizers: Iterable[torch.optim.Optimizer] = ()) -> NNModel:
        """Validate the whole recipe (as :meth:`validate`), then apply it —
        to ``model`` itself (``"in_place"``, returned) or to a fresh
        registered base built from ``model``'s descriptor (``"fresh"``,
        returned). The operations are recorded on the returned model, so
        its checkpoints and Hub saves rebuild the same topology.
        Transactional: a failure leaves the model — and the global random
        streams a fresh base or a LoRA initialization draws from — as they
        were."""
        streams = _global_rng_state()
        replaced: list[tuple[str, nn.Module]] = []
        try:
            if self.materialization == "fresh":
                _check_source(model, fresh=True)
                target = _fresh_base(model)  # built once, then checked as validate would
                _validate(target.net, self.operations, (), ())
            else:
                self.validate(model, optimizers=optimizers)
                target = model
            # Building a LoRA wrapper freezes its base and sets modes, so a
            # rollback also restores every flag and mode as it was.
            flags = [(p, p.requires_grad) for p in target.net.parameters()]
            modes = _capture_training_modes(target.net)
            try:
                for op in self.operations:
                    for path in op.targets:
                        original = get_module(target.net, path)
                        set_module(target.net, path, _build(op, original, allocate_only=False))
                        replaced.append((path, original))
            except BaseException:
                for path, original in reversed(replaced):
                    set_module(target.net, path, original)
                # Modes first: a module's own train() may change flags,
                # which are then set exactly as they were. A failing hook
                # must not hide the original error or skip the flags.
                try:
                    _restore_training_modes(modes)
                except Exception:
                    for module, training in modes:
                        module.training = training
                finally:
                    for parameter, requires_grad in flags:
                        parameter.requires_grad_(requires_grad)
                raise
        except BaseException:
            _restore_rng_state(streams, None)
            raise
        target._topology_transforms = (*target._topology_transforms, *self.checkpoint_transforms())
        # What an optimizer built before this materialization holds and
        # check_optimizer refuses: the replaced low-rank layers, or the
        # whole source of a fresh base.
        superseded = list(model.net.parameters()) if target is not model else []
        superseded += [p for _, original in replaced for p in original.parameters()]
        live = {id(p) for p in target.net.parameters()}
        gone = {id(p): weakref.ref(p) for p in superseded if id(p) not in live}
        if gone:
            _SUPERSEDED.setdefault(target, {}).update(gone)
        return target


def _recorded_operations(model: Any) -> tuple[TransformOp, ...]:
    """The recipe operations already recorded on a model; any other
    recorded transform (a train-end QAT conversion) refuses a recipe."""
    return _recorded_operations_in(getattr(model, "_topology_transforms", ()))


def _recorded_operations_in(transforms: Iterable[NNCheckpointTransform]) -> tuple[TransformOp, ...]:
    """:func:`_recorded_operations` of the recorded ``transforms`` themselves."""
    recorded = tuple(transforms)
    foreign = [t for t in recorded if not _versions(t.name)]
    if foreign:
        reason = (
            f"the model already carries the topology transform {foreign[0].name!r}; apply recipes to a model before "
            "any train-end transform"
        )
        raise RecipeError([(None, "recipe", None, reason)])
    return tuple(TransformOp.from_checkpoint_transform(t) for t in recorded)


def _check_source(model: NNModel, *, fresh: bool) -> None:
    """A recipe needs a model NNx can rebuild; a fresh materialization
    builds a plain ``NNModel`` from the descriptor of an untransformed one."""
    from .nn.nn_model import NNModel  # cycle: nnx.nn.nn_model

    if isinstance(model.params.net, RuntimeModule):
        # Its descriptor pins the untransformed module and nothing can
        # rebuild it, so a recipe could never be replayed.
        reason = (
            f"{model.params.net} is a runtime-only module (module=), which nothing can rebuild: build the model "
            "from Nets or a registered ModelSpec, or use nnx.peft / nnx.surgery directly"
        )
        raise RecipeError([(None, "recipe", None, reason)])
    if not fresh:
        return
    problems: list[_Problem] = []
    if getattr(model, "_topology_transforms", ()):
        problems.append(
            (None, "recipe", None, "a fresh materialization starts from an untransformed model's descriptor")
        )
    if type(model) is not NNModel:
        problems.append(
            (
                None,
                "recipe",
                None,
                f"a fresh materialization builds an NNModel; use 'in_place' for a {type(model).__name__}",
            )
        )
    if problems:
        raise RecipeError(problems)


def _fresh_base(model: NNModel, *, dry_run: bool = False) -> NNModel:
    """The plain ``NNModel`` a fresh materialization transforms; a
    ``dry_run`` (``validate``) builds it on the CPU — the topology is
    device-independent — so a check never allocates on an accelerator."""
    from .nn.nn_model import NNModel  # cycle: nnx.nn.nn_model

    params = replace(model.params, device=Devices.CPU) if dry_run else model.params
    adapter = getattr(model, "_batch_adapter", None)
    # A caller's batch adapter carries over; the default one is bound to the
    # old module, so the fresh model derives its own.
    kwargs = {"batch_adapter": adapter} if adapter is not None and not isinstance(adapter, _UnpackBatch) else {}
    if isinstance(params.net, ModelSpec):
        return NNModel(params=params, **kwargs)
    return NNModel(params=params, net_params=model.net_params, **kwargs)


def _registration_paths(net: nn.Module) -> dict[int, list[str]]:
    """Every dotted path each module object is registered under."""
    paths: dict[int, list[str]] = {}
    for path, _, _, child in registrations(net):
        paths.setdefault(id(child), []).append(path)
    return paths


def _weight_reading_parents(net: nn.Module) -> dict[str, str]:
    """Paths whose parent reads the child's weight directly, with that parent's type."""
    return {
        path: type(parent).__name__
        for path, parent, _, _ in registrations(net)
        if isinstance(parent, WEIGHT_READING_PARENTS)
    }


def _validate(
    net: nn.Module,
    operations: Sequence[TransformOp],
    recorded: Sequence[TransformOp],
    optimizers: Sequence[Any],
    *,
    indexed: bool = True,
    replay: bool = False,
    problems: Sequence[_Problem] = (),
    lazy: Collection[str] = (),
) -> None:
    """Raise one :class:`RecipeError` naming every problem of
    ``operations`` on ``net``, after any ``problems`` already found.
    ``lazy`` — the base tensors a rebuild leaves uninitialized, for an
    in-place materialization — refuses a target a rebuild could not
    replay on. ``replay`` — rebuilding a saved model's recorded topology —
    skips the ``low_rank`` hook check: the saved factors carry no hook, so
    a hook the base's factory registers is dropped as it was when saved."""
    problems = list(problems)
    paths = _registration_paths(net)
    weight_readers = _weight_reading_parents(net)
    owners = [(op, path) for op in recorded for path in op.targets]
    for position, op in enumerate(operations):
        index = position if indexed else None
        problems.extend(_config_problems(index, op))
        for slot, path in enumerate(op.targets):
            if not isinstance(path, str):
                continue
            for other in op.targets[:slot]:
                if isinstance(other, str) and path != other and (_within(path, other) or _within(other, path)):
                    problems.append((index, op.id, path, f"overlaps target {other!r} of the same operation"))
            for owner_op, owner_path in owners:
                if _within(path, owner_path) or _within(owner_path, path):
                    reason = f"is inside the subtree {owner_path!r} another operation ({owner_op.id}) transforms"
                    problems.append((index, op.id, path, reason))
            try:
                module = net.get_submodule(path)
            except AttributeError:
                problems.append((index, op.id, path, "no such module in model.net"))
                continue
            if f"{path}.weight" in lazy:
                reason = "was an uninitialized lazy layer when the model was built, so a rebuild could not replay it"
                problems.append((index, op.id, path, reason))
                continue
            if type(module) is not nn.Linear:
                problems.append((index, op.id, path, f"is a {type(module).__name__}; only nn.Linear is supported"))
                continue
            if path in weight_readers:  # as the apply_*_to helpers refuse it
                reason = f"belongs to a {weight_readers[path]}, which reads its weight directly"
                problems.append((index, op.id, path, reason))
                continue
            aliases = paths.get(id(module), [])
            if len(aliases) > 1:
                problems.append((index, op.id, path, f"the same nn.Linear is registered under {aliases}"))
            # A LoRA wrapper calls its base, so its hooks still run.
            if op.id != LORA and not replay:
                replacement = {
                    LOW_RANK: "the materialized factors",
                    PRUNE_MASK: "the MaskedLinear",
                    QUANT_LINEAR: "the QuantizedLinear",
                }.get(op.id, "the module the registered operation builds")
                try:
                    refuse_parametrized(module, "the nn.Linear")
                    refuse_hooked(module, "the nn.Linear", replacement)
                except ValueError as refused:
                    problems.append((index, op.id, path, str(refused)))
            if op.id in (PRUNE_MASK, LOW_RANK, QUANT_LINEAR):
                from .peft.dora import _is_torchao_tensor  # local: nnx.peft imports nnx.transforms

                if _is_torchao_tensor(module.weight):
                    why = {
                        PRUNE_MASK: "which cannot be masked: prune before you quantize",
                        LOW_RANK: "which this operation does not read: factor before you quantize",
                        QUANT_LINEAR: "which cannot be quantized again: quantize the float model",
                    }[op.id]
                    problems.append((index, op.id, path, f"has a quantized torchao weight, {why}"))
                if op.id == QUANT_LINEAR and module.weight.is_complex():
                    problems.append((index, op.id, path, "has a complex weight, which quant_linear cannot quantize"))
            if op.id == QUANT_LINEAR and not _config_problems(index, op):
                from .quantize.qlinear import _check_layout  # cycle: nnx.quantize

                try:
                    _check_layout(module.in_features, op.config["bits"], op.config["group_size"])
                except ValueError as refused:
                    problems.append((index, op.id, path, str(refused)))
                weight = module.weight
                if (
                    not replay
                    and weight.device.type != "meta"
                    and not _is_torchao_tensor(weight)  # refused above, as an operation that reads its values
                    and not bool(weight.detach().isfinite().all())
                ):
                    problems.append((index, op.id, path, "has non-finite weights, which cannot be quantized"))
            if op.id not in _VERSIONS and not _config_problems(index, op):
                # A dry run on the meta device: what apply_fn refuses for this
                # shape is reported before anything is replaced.
                try:
                    _registered_layout(op, tuple(module.weight.shape), module.bias is not None)
                except (TypeError, ValueError) as refused:
                    problems.append((index, op.id, path, f"{op.id}@v{op.version} refuses it: {refused}"))
            if op.id == LOW_RANK and isinstance(op.config.get("rank"), int):
                limit = min(module.in_features, module.out_features)
                if op.config["rank"] > limit:
                    problems.append((index, op.id, path, f"rank {op.config['rank']} exceeds min(in, out) = {limit}"))
        owners.extend((op, path) for path in op.targets if isinstance(path, str))
    for number, optimizer in enumerate(optimizers):
        held = {id(p) for group in optimizer.param_groups for p in group["params"]}
        for position, op in enumerate(operations):
            for path in op.targets:
                try:
                    module = net.get_submodule(path)
                except (AttributeError, TypeError):
                    continue
                if any(id(p) in held for p in module.parameters()):
                    reason = (
                        f"optimizer {number} holds this target's parameters — build the optimizer after "
                        "materializing the recipe (e.g. nnx.optimizers.build_optimizer(model.net, ...))"
                    )
                    problems.append((position if indexed else None, op.id, path, reason))
    if problems:
        raise RecipeError(problems)


def _build(op: TransformOp, linear: nn.Module, *, allocate_only: bool) -> nn.Module:
    """The replacement for one target: a fresh application, or — when
    rebuilding a saved model whose tensors are loaded next — just the
    recorded topology (no SVD, no meaningful values)."""
    assert isinstance(linear, nn.Linear)  # validated: only nn.Linear targets

    if op.id not in _VERSIONS:
        registered = _registration(op)
        if allocate_only:
            # The values are overwritten by the saved ones, so a rebuild leaves the global random streams alone.
            with _global_rng_kept():
                built = registered.apply_fn(linear, op.config, allocate_only=True)
        else:
            built = registered.apply_fn(linear, op.config, allocate_only=False)
        if not isinstance(built, nn.Module):
            raise TypeError(
                f"transform operation {op.id}@v{op.version}: apply_fn returned a {type(built).__name__}, "
                "not an nn.Module"
            )
        return built

    if op.id == QUANT_LINEAR:
        from .quantize.qlinear import QuantizedLinear  # cycle: nnx.quantize

        bits, group_size = op.config["bits"], op.config["group_size"]
        if not allocate_only:
            return QuantizedLinear.from_float(linear, bits=bits, group_size=group_size)
        # All-zero buffers of the recorded layout; the saved codes, scales and zeros are loaded next.
        return QuantizedLinear(
            linear.in_features,
            linear.out_features,
            bits=bits,
            group_size=group_size,
            bias=linear.bias is not None,
            device=linear.weight.device,
        ).train(linear.training)

    if op.id == PRUNE_MASK:
        # The mask is the weight's zeros; on a rebuild the saved mask is loaded next.
        return MaskedLinear.from_linear(linear)

    if op.id == LORA:

        def wrap() -> nn.Module:
            return LoRALinear(linear, r=op.config["r"], alpha=op.config["alpha"], dropout=op.config["dropout"])

        if not allocate_only:
            return wrap()

        # The adapter's initial values are overwritten by the saved ones, so
        # a rebuild leaves the global random streams where they were.
        with _global_rng_kept():
            return wrap()
    if not allocate_only:
        return low_rank_factorize(linear, rank=op.config["rank"], method=op.config["method"])

    factors = _allocate_factors(linear, op.config["rank"])
    with torch.no_grad():  # defined values (zeros) where a non-strict load leaves a factor out
        for parameter in factors.parameters():
            parameter.zero_()
    return factors


def _replayable(transform: NNCheckpointTransform) -> bool:
    """Whether ``transform`` is a recipe operation this process replays: a
    built-in one, or one registered with :func:`register_transform_op`."""
    return bool(_versions(transform.name))


def _is_qat_conversion(transform: NNCheckpointTransform) -> bool:
    """Whether ``transform`` is the torchao QAT conversion (:data:`QAT_TRANSFORM`)."""
    return (transform.name, transform.version) == QAT_TRANSFORM


def _unportable_transform(transforms: Sequence[NNCheckpointTransform]) -> Optional[str]:
    """Why the first recorded transform NNx cannot replay from data alone
    (``"topology transform <index> (<id> version <v>) ..."``), or ``None``.
    Recipe operations (FEAT-016) of a known version and the torchao QAT
    conversion replay; any other id is an operation only its producer can
    rebuild — a callback's own train-end transform, say."""
    for index, transform in enumerate(transforms):
        where = f"topology transform {index} ({transform.name!r} version {transform.version})"
        if _replayable(transform):
            if transform.version not in _versions(transform.name):
                return f"{where} has a version this NNx does not know"
            try:
                TransformOp.from_checkpoint_transform(transform)
            except RecipeError as error:
                return f"{where} has malformed options: {error}"
        elif not _is_qat_conversion(transform):
            return (
                f"{where} is not an operation NNx can replay; only its producer can rebuild it (a recipe "
                "operation of your own must be registered with nnx.transforms.register_transform_op in this process)"
            )
    return None


def _snapshot_transforms(transforms: Iterable[NNCheckpointTransform]) -> tuple[NNCheckpointTransform, ...]:
    """The transforms a checkpoint written during training records: a
    recipe model's full list (a recipe followed by a train-end conversion
    such as QAT, when a converted model trains again), so the tag replays
    its topology; nothing for a model without a recipe, as before."""
    transforms = tuple(transforms)
    return transforms if _recipe_transforms(transforms) else ()


def _recipe_transforms(transforms: Iterable[NNCheckpointTransform]) -> tuple[NNCheckpointTransform, ...]:
    """The recorded recipe operations among a model's transforms."""
    return tuple(t for t in transforms if _replayable(t))


def _replay_on(
    net: nn.Module, transform: NNCheckpointTransform, recorded: Iterable[NNCheckpointTransform] = ()
) -> NNCheckpointTransform:
    """Rebuild one recorded operation's topology on ``net`` (a freshly built
    base, with the transforms ``recorded`` replayed on it already) before its
    saved tensors are loaded; return the operation's canonical transform for
    the caller to record."""
    op = TransformOp.from_checkpoint_transform(transform)
    _validate(net, (op,), _recorded_operations_in(recorded), (), indexed=False, replay=True)
    for path in op.targets:
        set_module(net, path, _build(op, get_module(net, path), allocate_only=True))
    return op.checkpoint_transform()


def _replay(model: NNModel, transform: NNCheckpointTransform) -> None:
    """Rebuild one recorded operation's topology on a freshly built base
    before its saved tensors are loaded (``from_checkpoint`` /
    ``from_pretrained``)."""
    replayed = _replay_on(model.net, transform, getattr(model, "_topology_transforms", ()))
    model._topology_transforms = (*model._topology_transforms, replayed)


def _canonical_transforms(transforms: Iterable[NNCheckpointTransform]) -> tuple[NNCheckpointTransform, ...]:
    """Recorded transforms with each recipe operation in its canonical
    form (integer LoRA numbers as floats), as a materialized recipe records
    them — so a reloaded model keeps the run id the recipe gives."""
    return tuple(
        TransformOp.from_checkpoint_transform(t).checkpoint_transform() if _replayable(t) else t for t in transforms
    )


def _registered_layout(op: TransformOp, weight: Optional[_Shape], has_bias: bool) -> Optional[nn.Module]:
    """The module a registered operation puts at an ``nn.Linear`` target of
    this weight shape, built on the meta device (no memory, no random
    draws); ``None`` when the base does not give the shape."""
    if weight is None or len(weight) != 2 or None in weight:
        return None
    out_features, in_features = weight
    assert out_features is not None and in_features is not None
    with _global_rng_kept():
        linear = nn.Linear(in_features, out_features, bias=has_bias, device="meta")
    return _build(op, linear, allocate_only=True)


def _expected_state(
    base: Mapping[str, Any], operations: Sequence[TransformOp]
) -> tuple[dict[str, Optional[_Shape]], list[str]]:
    """``{key: shape}`` of a base's tensors after the recorded recipe
    ``operations`` — a shape is ``None``, or a dimension of it is, where the
    base does not give it (an uninitialized lazy parameter) — and the
    recorded targets the base has no layer for."""
    state: dict[str, Optional[_Shape]] = dict(base)
    absent: list[str] = []
    for op in operations:
        for path in op.targets:
            if f"{path}.weight" not in state:
                # Added by unrecorded surgery: a rebuild from the base could
                # not find it.
                absent.append(f"{op.id} target {path!r} is not a layer of the base")
                continue
            weight = state.pop(f"{path}.weight", None)
            has_bias = f"{path}.bias" in state
            bias = state.pop(f"{path}.bias", None)
            out_features, in_features = weight if weight is not None else (None, None)
            if op.id not in _VERSIONS:
                layout = _registered_layout(op, weight, has_bias)
                if layout is None:
                    absent.append(f"{op.id} target {path!r} has no known shape in the base")
                    continue
                for key, shape in _state_shapes(layout.state_dict()).items():
                    state[f"{path}.{key}"] = shape
            elif op.id == PRUNE_MASK:
                state[f"{path}.weight"] = weight
                if has_bias:
                    state[f"{path}.bias"] = bias
                state[f"{path}.mask"] = weight
            elif op.id == QUANT_LINEAR:
                from .quantize.qlinear import _per_byte  # cycle: nnx.quantize

                bits, group_size = op.config["bits"], op.config["group_size"]
                groups = None if in_features is None else in_features // group_size
                state[f"{path}.codes"] = (out_features, None if in_features is None else in_features // _per_byte(bits))
                state[f"{path}.scales"] = (out_features, groups)
                state[f"{path}.zeros"] = (out_features, groups)
                if has_bias:
                    state[f"{path}.bias"] = bias
            elif op.id == LORA:
                r = op.config["r"]
                state[f"{path}.lora_A"] = (r, in_features)
                state[f"{path}.lora_B"] = (out_features, r)
                state[f"{path}.base.weight"] = weight
                if has_bias:
                    state[f"{path}.base.bias"] = bias
            else:
                rank = op.config["rank"]
                # A dimension the base does not give stays None (an
                # uninitialized lazy layer), but the recorded rank is checked.
                state[f"{path}.0.weight"] = (rank, in_features)
                state[f"{path}.1.weight"] = (out_features, rank)
                if has_bias:
                    state[f"{path}.1.bias"] = bias
    return state, absent


def _state_shapes(state: Mapping[str, Any]) -> dict[str, Optional[tuple[int, ...]]]:
    """``{key: shape}`` of a state's tensors; ``None`` for an uninitialized
    lazy parameter or buffer, whose shape is not known yet."""
    return {
        key: None if isinstance(value, (UninitializedParameter, UninitializedBuffer)) else tuple(value.shape)
        for key, value in state.items()
        if isinstance(value, torch.Tensor)
    }


def _module_types(root: nn.Module) -> dict[str, type]:
    """``{registration path: class}`` of every module under ``root`` (the root
    is ``""``): a pending lazy module counts as the class it becomes, a
    parametrized module as its class before parametrization, and the modules
    a parametrization adds are left out."""
    types: dict[str, type] = {}
    hidden: list[str] = []
    for path, module in root.named_modules(remove_duplicate=False):
        if any(path == prefix or path.startswith(f"{prefix}.") for prefix in hidden):
            continue
        if parametrize.is_parametrized(module):
            hidden.append(f"{path}.parametrizations" if path else "parametrizations")
        become: Optional[type] = getattr(module, "cls_to_become", None)  # set on a pending lazy module only
        types[path] = become if become is not None else parametrize.type_before_parametrizations(module)
    return types


def _replacement_types(op: TransformOp, base: type, layout: Optional[nn.Module] = None) -> dict[str, type]:
    """``{sub-path: class}`` of the module a replay of ``op`` puts at one of
    its targets (``""`` is the target itself), whose base class is ``base``;
    ``layout`` is that module for a registered operation."""
    if layout is not None:
        # Every name, as _module_types reads the live net: a submodule registered twice is two paths.
        return {path: type(module) for path, module in layout.named_modules(remove_duplicate=False)}
    if op.id == LORA:
        dropout = nn.Dropout if op.config["dropout"] > 0 else nn.Identity
        return {"": LoRALinear, "base": base, "lora_dropout": dropout}
    if op.id == LOW_RANK:
        return {"": nn.Sequential, "0": nn.Linear, "1": nn.Linear}
    if op.id == PRUNE_MASK:
        return {"": MaskedLinear}
    if op.id == QUANT_LINEAR:
        from .quantize.qlinear import QuantizedLinear  # cycle: nnx.quantize

        return {"": QuantizedLinear}
    raise ValueError(f"no module classes are known for recipe operation {op.id!r}")  # every replayable op has a branch


def _expected_types(
    base: Mapping[str, type], operations: Sequence[TransformOp], shapes: Mapping[str, Optional[_Shape]]
) -> dict[str, type]:
    """``{registration path: class}`` of a freshly built base after the
    recorded recipe ``operations``; ``shapes`` are the base's tensor shapes,
    which a registered operation's module is built from."""
    types = dict(base)
    for op in operations:
        for path in op.targets:
            layer = types.get(path)
            if layer is None:
                continue  # _topology_problems reports a target the base does not have
            for stale in [key for key in types if key.startswith(f"{path}.")]:
                del types[stale]
            layout = None
            if op.id not in _VERSIONS:
                layout = _registered_layout(op, shapes.get(f"{path}.weight"), f"{path}.bias" in shapes)
                if layout is None:
                    continue  # _topology_problems reports a target whose shape the base does not give
            for sub, cls in _replacement_types(op, layer, layout).items():
                types[f"{path}.{sub}" if sub else path] = cls
    return types


def _module_type_problems(
    live: Mapping[str, type], expected: Mapping[str, type], *, untracked_peft: bool = False
) -> list[str]:
    """How the ``live`` module classes differ from the ``expected`` ones: a
    swapped class, a missing module, or a module added below a top-level
    module a fresh build has. A new top-level submodule (an attached
    auxiliary, such as a JEPA predictor) is not a difference. With
    ``untracked_peft``, neither is an NNx LoRA, DoRA or IA3 wrapper around
    a layer of the expected class: loading its checkpoint is refused by
    tensor name (``_refuse_unrecorded_recipe_state``)."""
    wrapped = [
        path
        for path, cls in live.items()
        if untracked_peft
        and path
        and issubclass(cls, (LoRALinear, IA3Linear))
        and live.get(f"{path}.base") is expected.get(path)
    ]

    def exempt(path: str) -> bool:
        return any(path == top or path.startswith(f"{top}.") for top in wrapped)

    tops = {path.split(".", 1)[0] for path in expected if path}
    problems: list[str] = []
    for path, cls in expected.items():
        if exempt(path):
            continue
        name = path or "the root module"
        got = live.get(path)
        if got is None:
            problems.append(f"{name} is missing (a fresh build has a {cls.__qualname__})")
        elif got is not cls:
            problems.append(f"{name} is a {got.__qualname__}, a fresh build has a {cls.__qualname__}")
    for path in sorted(set(live) - set(expected)):
        if exempt(path) or path.split(".", 1)[0] not in tops:
            continue
        problems.append(f"{path} is a {live[path].__qualname__} a fresh build does not have")
    return problems


def _topology_problems(
    net: nn.Module, base_state: Mapping[str, Optional[_Shape]], transforms: Sequence[NNCheckpointTransform]
) -> list[str]:
    """How ``net`` differs from its base plus the recorded recipe: tensor
    names, the shapes the recipe and the base fix, and each target's
    module and configuration."""
    if not all(_replayable(t) for t in transforms):
        return []  # a train-end transform (QAT) rebuilds its own topology
    operations = [TransformOp.from_checkpoint_transform(t) for t in transforms]
    expected, absent = _expected_state(base_state, operations)
    if absent:
        return absent
    actual = _state_shapes(net.state_dict())
    problems: list[str] = []
    unexpected, missing = sorted(set(actual) - set(expected)), sorted(set(expected) - set(actual))
    if unexpected or missing:
        problems.append(f"unexpected tensors {unexpected[:5]}, missing {missing[:5]}")
    for key, shape in expected.items():
        live = actual.get(key)
        if live is None or shape is None:
            continue
        if len(shape) != len(live) or any(
            want is not None and want != got for want, got in zip(shape, live, strict=False)
        ):
            problems.append(f"{key} has shape {live}, its recipe and base give {shape}")
    for op in operations:
        for path in op.targets:
            try:
                module = net.get_submodule(path)
            except AttributeError:
                continue  # reported as missing tensors
            if op.id == LORA:
                dropout = getattr(getattr(module, "lora_dropout", None), "p", 0.0)
                if not isinstance(module, LoRALinear) or (module.r, module.alpha, dropout, module.use_rslora) != (
                    op.config["r"],
                    op.config["alpha"],
                    op.config["dropout"],
                    False,
                ):
                    problems.append(f"{path} is not the LoRA wrapper its recipe records ({dict(op.config)})")
            elif op.id not in _VERSIONS:
                layout = _registered_layout(op, base_state.get(f"{path}.weight"), f"{path}.bias" in base_state)
                if layout is not None and type(module) is not type(layout):
                    problems.append(
                        f"{path} is a {type(module).__name__}, but its registered operation {op.id}@v{op.version} "
                        f"builds a {type(layout).__name__}"
                    )
            elif op.id == PRUNE_MASK:
                if type(module) is not MaskedLinear:
                    problems.append(f"{path} is not the MaskedLinear its recipe records")
            elif op.id == QUANT_LINEAR:
                from .quantize.qlinear import QuantizedLinear  # cycle: nnx.quantize

                if type(module) is not QuantizedLinear or (module.bits, module.group_size) != (
                    op.config["bits"],
                    op.config["group_size"],
                ):
                    problems.append(f"{path} is not the QuantizedLinear its recipe records ({dict(op.config)})")
            elif not (isinstance(module, nn.Sequential) and len(module) == 2):
                problems.append(f"{path} is not the low-rank factor pair its recipe records")
    return problems


def check_optimizer(model: NNModel, optimizer: torch.optim.Optimizer) -> None:
    """Refuse an optimizer built before the model's recipe: one holding
    parameters the recipe replaced (a low-rank operation's layers, or the
    model a fresh materialization started from), or holding a LoRA
    target's frozen base weights but none of the adapter built around them
    — whenever it was built, since the adapter would never train. An
    optimizer built afterwards over the trainable parameters — all, a
    subset, with parameters outside ``model.net``, or BitFit-style over
    unfrozen base tensors — passes."""
    held = [p for group in optimizer.param_groups for p in group["params"]]
    held_ids = {id(p) for p in held}
    record = _SUPERSEDED.get(model, {})
    stale = sum(1 for p in held if (ref := record.get(id(p))) is not None and ref() is p)
    unadapted: list[str] = []
    for transform in _recipe_transforms(getattr(model, "_topology_transforms", ())):
        op = TransformOp.from_checkpoint_transform(transform)
        if op.id != LORA:
            continue
        for path in op.targets:
            try:
                wrapper = get_module(model.net, path)
            except (AttributeError, KeyError):
                raise ValueError(
                    f"the model's topology differs from its recorded recipe: {op.id} target {path!r} is gone "
                    "(unrecorded surgery?)"
                ) from None
            base, adapter = (
                getattr(wrapper, "base", None),
                (getattr(wrapper, "lora_A", None), getattr(wrapper, "lora_B", None)),
            )
            # Built before the recipe, an optimizer holds the base weights the
            # wrapper froze; one built after holds the adapter too, or only
            # base tensors deliberately unfrozen again (BitFit-style).
            holds_base = isinstance(base, nn.Module) and any(
                id(p) in held_ids and not p.requires_grad for p in base.parameters()
            )
            if holds_base and not any(isinstance(p, nn.Parameter) and id(p) in held_ids for p in adapter):
                unadapted.append(path)
    reasons = []
    if stale:
        reasons.append(f"it holds {stale} parameters its recipe replaced, so it was built before the recipe")
    if unadapted:
        reasons.append(f"it holds the frozen base but none of the adapter of {unadapted}, which would never train")
    if reasons:
        raise ValueError(
            f"this optimizer does not fit the model's current topology: {'; '.join(reasons)} — build it over the "
            "trainable parameters after materializing the recipe, e.g. nnx.optimizers.build_optimizer(model.net, "
            "optim_params)"
        )


def _topology_preflight(model: Any, *, nnx_updates: bool) -> None:
    """The reconstructible-topology preflight of both ``train()`` methods
    (#508, #536), before any run is reserved: when NNx owns the update
    (``NNModel.train``'s default step, or an objective in either loop) or
    the model carries a recipe (FEAT-016), the run's checkpoints must be
    reconstructible from the params and recorded recipe. A custom step
    owns its topology."""
    if nnx_updates or _recipe_transforms(model._topology_transforms):
        model._assert_reconstructible_topology()
        model._warn_live_hooks()  # FIX-160: the checkpoints will not store them


def _collect_checkpoint_transforms(callbacks: list[Callback]) -> tuple[NNCheckpointTransform, ...]:
    # on_train_end runs in reverse callback order, so persist transforms in
    # that same order for deterministic topology replay during reconstruction.
    return tuple(transform for callback in reversed(callbacks) for transform in callback.checkpoint_transforms())


def _replay_checkpoint_transform(
    net: torch.nn.Module, transform: NNCheckpointTransform, recorded: Sequence[NNCheckpointTransform]
) -> Optional[NNCheckpointTransform]:
    """Rebuild one recorded transform's topology on ``net``, after the
    transforms ``recorded`` (already replayed on it): a recipe operation
    (FEAT-016), whose canonical form is returned for the caller to record,
    or the torchao QAT conversion, which records nothing here (``None``)."""
    if _replayable(transform):
        # FEAT-016: a recorded recipe operation — its topology is rebuilt
        # (low-rank factors allocated, never re-factorized) before the
        # saved tensors are loaded.
        return _replay_on(net, transform, recorded)
    if _is_qat_conversion(transform):
        from .quantize.qat import _replay_conversion  # cycle: nnx.quantize.qat

        try:
            qat_config = transform.options["qat_config"]
            groupsize = transform.options["groupsize"]
        except KeyError as error:
            raise ValueError(f"invalid torchao_qat checkpoint transform: missing option {error.args[0]!r}") from error
        _replay_conversion(net, qat_config, groupsize)
        return None

    raise ValueError(
        f"unsupported checkpoint transform {transform.name!r} version {transform.version}: an operation of a "
        "newer NNx (upgrade NNx, or load it with the producer's compatible version), a recipe operation of your own "
        "that this process has not registered (call nnx.transforms.register_transform_op first), or a callback's "
        "own transform, which only its producer can rebuild"
    )


def _replay_transforms_on(
    net: torch.nn.Module,
    transforms: Sequence[NNCheckpointTransform],
    recorded: Sequence[NNCheckpointTransform] = (),
) -> tuple[NNCheckpointTransform, ...]:
    """Replay a checkpoint's recorded transforms on ``net`` in order — before
    any saved tensor is loaded — naming the transform that cannot be replayed;
    return ``recorded`` followed by the recipe operations replayed, in
    canonical form."""
    replayed = tuple(recorded)
    for index, transform in enumerate(transforms):
        try:
            canonical = _replay_checkpoint_transform(net, transform, replayed)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"topology transform {index} ({transform.name!r} version {transform.version}) cannot be replayed: "
                f"{error}"
            ) from error
        if canonical is not None:
            replayed = (*replayed, canonical)
    return replayed


def _replay_transforms(model: NNModel, transforms: Sequence[NNCheckpointTransform]) -> None:
    """Replay a checkpoint's recorded transforms on ``model.net`` (see
    :func:`_replay_transforms_on`) and record the recipe operations."""
    model._topology_transforms = _replay_transforms_on(model.net, transforms, model._topology_transforms)


def _parametrized_prefix(key: str) -> str:
    """Where a parametrization moves ``key`` (``X.name`` ->
    ``X.parametrizations.name.original*``; a top-level ``name`` has no ``X.``)."""
    head, _, name = key.rpartition(".")
    return f"{head}.parametrizations.{name}.original" if head else f"parametrizations.{name}.original"


def _reparameterizing_hooks(net: torch.nn.Module, base_keys: set[str]) -> tuple[set[str], set[str]]:
    """The tensors (``X.base.weight``) an unbaked prune mask and a legacy
    ``weight_norm`` / ``spectral_norm`` recompute in a forward pre-hook,
    found by hook type wherever they sit (below a PEFT wrapper too), unless
    the descriptor's own net carries that reparameterization."""
    masked: set[str] = set()
    normed: set[str] = set()
    masked_at, normed_at = legacy_reparameterized_paths(net)
    for pairs, found, own in ((masked_at, masked, ("_mask",)), (normed_at, normed, ("_g", "_orig"))):
        for path, name in pairs:
            if name == UNNAMED:
                continue
            key = qualified_name(path, name)
            if not any(f"{key}{suffix}" in base_keys for suffix in own):
                found.add(key)
    return masked, normed


def _replaced_layers(state_keys: Iterable[str], base_keys: Iterable[str]) -> tuple[list[str], list[str]]:
    """The base layers ``X`` a state holds as LoRA wrappers (``X.base.weight``
    or ``X.lora_A``) and as low-rank factors (``X.0.weight`` and
    ``X.1.weight``) instead of ``X.weight`` — the topology an nnx.transforms
    recipe (FEAT-016) records and unrecorded surgery leaves behind."""
    keys = set(state_keys)
    lora_layers: list[str] = []
    low_rank_layers: list[str] = []
    for key in base_keys:
        if not key.endswith(".weight") or key in keys:
            continue
        layer = key[: -len(".weight")]
        if f"{layer}.lora_A" in keys or f"{layer}.base.weight" in keys:
            lora_layers.append(layer)
        if f"{layer}.0.weight" in keys and f"{layer}.1.weight" in keys:
            low_rank_layers.append(layer)
    return lora_layers, low_rank_layers


def _check_trained_recipe(
    model: NNModel,
    trained_recipe: Sequence[NNCheckpointTransform],
    declared: Sequence[NNCheckpointTransform] = (),
) -> None:
    """Refuse, before a checkpoint is written, a model whose topology no
    checkpoint of this run could rebuild (FEAT-016): recipe operations a
    callback applied or declared during training (a recipe is materialized
    before training — the one the run id records), or unrecorded surgery
    on a recipe model. A train-end transform callbacks declared (QAT)
    rebuilds its own topology, so drift is not checked against it."""
    live = _recipe_transforms(model._topology_transforms)
    late = [t for t in declared if _replayable(t)]
    if live != tuple(trained_recipe) or late:
        added = live[len(trained_recipe) :] if live[: len(trained_recipe)] == tuple(trained_recipe) else live
        raise ValueError(
            "a transformation recipe is materialized before training, but recipe operations "
            f"{[t.state() for t in (*added, *late)]} were applied or declared during it, which no checkpoint could "
            "resume — materialize the nnx.transforms.TransformRecipe before calling train() (refused before this "
            "checkpoint was written; the run's earlier checkpoints are kept)"
        )
    if trained_recipe and all(_replayable(t) for t in declared):
        drift = model._topology_drift()
        if drift is not None:
            raise ValueError(
                f"{drift}; refused before the checkpoint is written (the run's earlier checkpoints are kept) — apply "
                "topology changes through nnx.transforms.TransformRecipe before training"
            )


def _final_transforms(
    model: NNModel, callbacks: list[Callback], trained_recipe: Sequence[NNCheckpointTransform]
) -> tuple[tuple[NNCheckpointTransform, ...], bool]:
    """The transforms the final LAST records — the model's own followed by
    those its callbacks applied at train end — and whether that LAST keeps
    the pre-transform state for resuming. A recipe recorded before training
    (FEAT-016) is the live topology already, so it alone keeps none; the
    model is checked first (:func:`_check_trained_recipe`)."""
    declared = _collect_checkpoint_transforms(callbacks)
    _check_trained_recipe(model, trained_recipe, declared)
    final = (*model._topology_transforms, *declared)
    return final, any(not _replayable(t) for t in final)


def _refuse_unrecorded_recipe_state(net_state: Mapping[str, Any], base_state: Mapping[str, Any]) -> None:
    if any(_replaced_layers(net_state, base_state)):
        raise ValueError(
            "the weights come from a transformed topology (NNx PEFT wrappers such as LoRA, DoRA or IA3, or low-rank factors) but record no "
            "transformation recipe: a raw state dict or an adapter-only export cannot rebuild the topology alone — "
            "for wrappers added by apply_lora_to, apply_dora_to or apply_ia3_to, apply the same wrappers with the same options "
            "(r, alpha, use_rslora) to a fresh model; for a recipe's LoRA or low-rank factors, materialize the same "
            "nnx.transforms.TransformRecipe on a fresh model; then load the weights into it"
        )
