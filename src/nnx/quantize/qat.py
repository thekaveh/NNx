"""Quantization-aware training (QAT) via ``torchao``.

QAT inserts *fake-quant* ops during the forward pass so the network
sees rounding noise while it trains, then converts to a fully-quantized
model at the end. Compared to PTQ (:func:`nnx.quantize_int8`), QAT
typically recovers most of the accuracy lost to aggressive low-bit
schemes (e.g., int4 weights, int8 dynamic activations) at the cost of
one additional training run.

The integration is intentionally thin:

- :func:`qat_train_step_factory` returns a :class:`TrainStepFn`. The
  per-batch step is unchanged from the user's base step (or the default
  supervised step) — the fake-quant ops live inside the module
  hierarchy, so the standard forward/backward already exercises them.
- :class:`QATLifecycleCallback` does the heavy lifting on the training
  boundaries:

  * ``on_train_begin``: ``quantize_(model.net, QATConfig(base_config,
    step="prepare"))`` — swap every eligible ``nn.Linear`` for its
    fake-quantized counterpart, in place.
  * ``on_train_end``: ``quantize_(model.net, QATConfig(base_config,
    step="convert"))`` — replace the fake-quantized linears with
    truly-quantized ones (int4 weight codes, int8 dynamic activations),
    then store each as a torchao ``Int8DynActInt4WeightLinear`` with plain
    tensors, so the converted net saves and reloads.

The two pieces are companions: dropping the callback while keeping the
factory yields a normal FP32 training run; the factory is only useful
*with* the callback in :meth:`NNModel.train`'s callbacks list.

Currently the only supported config is the standard "8da4w" recipe
(int8 dynamic per-token activations, int4 grouped per-channel weights):
``torchao.quantization.qat.QATConfig`` around
``Int8DynamicActivationIntxWeightConfig(weight_dtype=torch.int4,
weight_granularity=PerGroup(groupsize))``. It needs torchao 0.17 or later.
Other configs will land here as future PRs.

Install the ``torchao`` runtime dependency with::

    pip install thekaveh-nnx[quantize]
"""

from __future__ import annotations

from collections.abc import Callable
from types import ModuleType
from typing import TYPE_CHECKING, Any, Optional

import torch
from torch import nn
from torch.torch_version import TorchVersion

from .._module_paths import joined_paths, listed_paths, registrations
from .._optional import require
from .._validation import require_count, shown
from ..nn.callbacks import Callback
from ..nn.nn_model import TrainStepFn, default_train_step
from ..transforms import QAT_TRANSFORM
from ._checks import replacement_problem, weight_reader

if TYPE_CHECKING:  # pragma: no cover — type-checking-only imports.
    from ..nn.nn_model import _CallbackContext
    from ..nn.params.nn_checkpoint import NNCheckpointTransform


# Supported QAT recipe shortcuts. Keeping this as a small tuple (rather
# than an enum) lets future configs land as one-line additions without
# touching call sites that already pass the string literal.
_SUPPORTED_CONFIGS: tuple[str, ...] = ("8da4w",)


def _check_groupsize(groupsize: object) -> int:
    """``groupsize`` as a plain ``int`` > 0 (NumPy integers included).

    Fail fast: groupsize is the int4 weight grouping width. A negative value
    builds a silently mis-quantized model (torchao accepts it), and 0
    surfaces only as a cryptic ZeroDivisionError deep inside
    prepare()/model.train(). Validated in ``_base_config`` — the single
    chokepoint QATLifecycleCallback, qat_train_step_factory and a
    checkpoint's replay route through. The plain ``int`` is what the checkpoint transform's options
    (JSON in safetensors metadata) store."""
    return require_count(
        groupsize,
        "groupsize",
        # Owner-neutral: the callback, qat_train_step_factory and a QAT
        # checkpoint's replay (NNModel load) all validate through here.
        owner="torchao QAT",
        minimum=0,
        exclusive_min=True,
        domain_message=f"groupsize must be a positive int, got {shown(groupsize)}",
    )


# The torchao release whose QATConfig, Int8DynamicActivationIntxWeightConfig,
# IntxUnpackedToInt8Tensor and Int8DynActInt4WeightLinear this module uses
# (the ``quantize`` extra's floor in pyproject.toml).
_TORCHAO_FLOOR = "0.17"


def _torchao_quantization() -> ModuleType:
    """``torchao.quantization`` once torchao is installed at :data:`_TORCHAO_FLOOR` or later.

    Raises:
        ImportError: torchao is missing (the message names the
            ``quantize`` extra), or older than the floor.
    """
    torchao = require("torchao", "QAT")
    found = getattr(torchao, "__version__", "0")
    if TorchVersion(found) < _TORCHAO_FLOOR:
        raise ImportError(
            f"QAT needs torchao>={_TORCHAO_FLOOR} (QATConfig), found {found}: pip install -U 'torchao>={_TORCHAO_FLOOR}'"
        )
    return require("torchao.quantization", "QAT")


def _base_config(qat_config: str, *, groupsize: int = 32) -> Any:
    """The torchao post-training config a QAT recipe shortcut fake-quantizes
    toward and converts with.

    Centralized so the factory, the callback and a checkpoint's replay share
    one source of truth for *which* recipe ``qat_config`` maps to. Raises
    ImportError with a pointer to the pip extra when torchao is missing or
    older than :data:`_TORCHAO_FLOOR`, and ValueError when the recipe name
    isn't recognized.
    """
    groupsize = _check_groupsize(groupsize)
    ao = _torchao_quantization()
    if qat_config == "8da4w":
        # int8 dynamic per-token activations + int4 grouped per-channel
        # weights — the standard torchao recipe. groupsize=32 is small
        # enough to fit toy nets in the test suite (width 64 is divisible
        # by 32) while still being a real-world setting for production
        # models.
        return ao.Int8DynamicActivationIntxWeightConfig(
            # torch.int4 exists on every torch torchao 0.17 runs on (>= 2.11);
            # torch's type stubs omit it.
            weight_dtype=torch.int4,  # pyright: ignore[reportAttributeAccessIssue]
            weight_granularity=ao.PerGroup(groupsize),
        )
    raise ValueError(f"unknown qat_config {qat_config!r}; supported: {_SUPPORTED_CONFIGS}")


def _quantize(
    net: nn.Module, base_config: Any, step: str, filter_fn: Optional[Callable[[nn.Module, str], bool]] = None
) -> None:
    """Run one QATConfig step (``"prepare"`` or ``"convert"``) on ``net`` in
    place. torchao visits each distinct child of a parent once, so a layer the
    parent holds under several names is swapped under the first of them only:
    the other names then get the same replacement. Each replacement takes
    the replaced layer's train / eval mode."""
    ao = _torchao_quantization()
    qat_config = require("torchao.quantization.qat", "QAT").QATConfig(base_config, step=step)
    slots = [(parent, attr, child) for _, parent, attr, child in registrations(net)]
    ao.quantize_(net, qat_config, filter_fn=filter_fn)
    replacements = {
        (id(parent), id(child)): getattr(parent, attr)
        for parent, attr, child in slots
        if getattr(parent, attr) is not child
    }
    for parent, attr, child in slots:
        if (id(parent), id(child)) in replacements:
            setattr(parent, attr, replacements[id(parent), id(child)].train(child.training))


def _swappable(groupsize: int) -> Callable[[nn.Module, str], bool]:
    """The Linears QAT swaps: every ``nn.Linear`` (subclasses included) whose
    ``in_features`` ``groupsize`` divides — the selection of the torchao
    quantizer NNx used before QATConfig, so old checkpoints rebuild the
    same layers. torchao never replaces the root module it is given."""
    return lambda module, fqn: isinstance(module, nn.Linear) and module.in_features % groupsize == 0


def _int8da_int4w_linear(
    in_features: int, out_features: int, *, bias: bool, groupsize: int, precision: torch.dtype
) -> nn.Module:
    """An empty torchao ``Int8DynActInt4WeightLinear``: plain buffers
    ``weight`` (int8, ``(out, in)``), ``scales`` and ``zeros`` (float32,
    ``(out, in // groupsize)``) and ``bias``, the layout every QAT checkpoint
    stores."""
    ao = _torchao_quantization()
    return ao.Int8DynActInt4WeightLinear(
        in_features,
        out_features,
        bias=bias,
        groupsize=groupsize,
        precision=precision,
        scales_precision=torch.float32,
    )


def _to_plain_buffers(net: nn.Module, groupsize: int) -> None:
    """Replace each Linear that QATConfig's convert step left with an
    ``IntxUnpackedToInt8Tensor`` weight by an ``Int8DynActInt4WeightLinear``
    holding the same codes, scales and zero points as plain tensors, so the
    converted net saves to safetensors and the Hub and reloads through
    :func:`_replay_conversion`. The forward is unchanged: both dequantize
    ``(code - zero) * scale`` per group and quantize activations per token."""
    ao = _torchao_quantization()
    built: dict[int, nn.Module] = {}
    for _, parent, attr, child in list(registrations(net)):
        if not isinstance(child, nn.Linear):
            continue
        weight: Any = child.weight
        if not isinstance(weight, ao.IntxUnpackedToInt8Tensor):
            continue
        if id(child) not in built:
            plain = _int8da_int4w_linear(
                child.in_features,
                child.out_features,
                bias=child.bias is not None,
                groupsize=groupsize,
                precision=weight.dtype,
            )
            plain.weight = weight.qdata.detach().clone()
            plain.scales = weight.scale.detach().to(torch.float32).clone()
            plain.zeros = weight.zero_point.detach().to(torch.float32).clone()
            if child.bias is not None:
                plain.bias = child.bias
            built[id(child)] = plain.train(child.training)
        setattr(parent, attr, built[id(child)])


def _replay_conversion(net: nn.Module, qat_config: str, groupsize: int) -> None:
    """Rebuild a converted QAT topology on a freshly built ``net`` before its
    saved tensors load: every Linear :func:`_swappable` selects becomes an
    empty ``Int8DynActInt4WeightLinear``. No quantization runs, so the
    replay is the same for a checkpoint converted by torchao's former
    ``Int8DynActInt4WeightQATQuantizer`` and for one converted through
    ``QATConfig``: both store ``weight`` (int8), ``scales``, ``zeros`` and
    ``bias`` under the same keys."""
    _base_config(qat_config, groupsize=groupsize)  # validates both options and torchao
    swappable = _swappable(groupsize)

    def visit(module: nn.Module) -> None:
        replacements: dict[int, nn.Module] = {}  # one per child: a parent may hold it under several names
        for name, child in list(module._modules.items()):
            if child is None:
                continue
            if not swappable(child, name):
                visit(child)
                continue
            if id(child) not in replacements:
                assert isinstance(child, nn.Linear)
                replacement = _int8da_int4w_linear(
                    child.in_features,
                    child.out_features,
                    bias=child.bias is not None,
                    groupsize=groupsize,
                    precision=child.weight.dtype,
                )
                if child.bias is not None:
                    # The fresh layer's bias Parameter, as the converted layer
                    # holds the trained one: still trainable after a reload.
                    replacement.bias = child.bias
                replacements[id(child)] = replacement.train(child.training)
            setattr(module, name, replacements[id(child)])

    visit(net)


def _refuse_bypassed_linears(net: nn.Module, groupsize: int) -> None:
    """Refuse, before ``prepare`` changes anything, a Linear that QAT would
    swap but whose parent reads its weight instead of calling it (FIX-059):

    - the base of a :class:`~nnx.peft.DoRALinear`, and
      ``nn.MultiheadAttention.out_proj``: never called, so training would
      skip its fake quantization and the converted forward would fail;
    - ``linear1`` / ``linear2`` of a torch ``TransformerEncoderLayer`` that
      can take the eval fast path (``batch_first``, a relu or gelu activation,
      an even head count; see :func:`~nnx.quantize._checks.weight_reader`): called in
      training, but the fast path reads their weights directly, so the
      converted net's eval forward would fail.

    A ``TransformerDecoderLayer`` (no fast path) and an encoder layer that
    can never take it call ``linear1`` / ``linear2``, so QAT fake-quantizes
    and converts them as any other Linear.

    A Linear QAT swaps is one :func:`_swappable` selects: an ``nn.Linear``
    whose ``in_features`` ``groupsize`` divides. A Linear it leaves alone is
    not refused. Every registration path is checked, so an aliased layer is
    named wherever it is read, the first ``nnx._module_paths.MAX_LISTED_PATHS`` of them listed."""
    dora_layers: list[str] = []
    read: list[str] = []
    never_called = fast_path = False
    for path, parent, attr, child in registrations(net):
        if not isinstance(child, nn.Linear) or child.in_features % groupsize:
            continue
        reader = weight_reader(parent, attr)
        if reader == "DoRALinear":
            owner = path[: -len(".base")] if path.endswith(".base") else "(the net itself)"
            if owner not in dora_layers:
                dora_layers.append(owner)
        elif reader is not None:
            read.append(f"{path} (read by its parent {reader})")
            never_called |= reader == "MultiheadAttention"
            fast_path |= reader == "TransformerEncoderLayer"
    if dora_layers:
        layers = f"layer {dora_layers[0]}" if len(dora_layers) == 1 else f"layers {listed_paths(dora_layers)}"
        raise TypeError(
            f"QAT cannot prepare the base of the DoRA {layers}: DoRA reads its base's weight and never calls the "
            "base, so it would bypass the fake-quantized layer QAT swaps in and fail on the converted one. Use "
            "LoRA (nnx.peft.apply_lora_to), which calls its base layer, for a layer QAT prepares. Nothing was "
            "modified."
        )
    reasons: list[str] = []
    if never_called:
        reasons.append(
            "MultiheadAttention reads out_proj's weight and never calls it, so training would skip its fake "
            "quantization and the converted forward would fail"
        )
    if fast_path:
        reasons.append(
            "a TransformerEncoderLayer that can take torch's eval fast path (batch_first, a relu or gelu "
            "activation, an even head count) calls linear1 / linear2 in training, but that fast path reads their "
            "weights directly, so the converted net's eval forward would fail"
        )
    if reasons:
        listed = joined_paths(read)
        raise ValueError(f"QAT cannot prepare {listed}: {'; '.join(reasons)}. Nothing was modified.")


def _refuse_altered_linears(net: nn.Module, groupsize: int) -> None:
    """Refuse, before ``prepare`` changes anything, a Linear QAT would swap
    whose mask, own ``forward``, parametrization or hook the swap would drop:
    torchao builds the fake-quantized layer from the weight and bias alone."""
    swappable = _swappable(groupsize)
    for path, _, attr, child in registrations(net):
        if isinstance(child, nn.Linear) and swappable(child, attr):
            problem = replacement_problem(path, child, "QAT")
            if problem is not None:
                raise ValueError(f"QAT cannot prepare this net: {problem}. Nothing was modified.")


def qat_train_step_factory(
    base_step: Optional[TrainStepFn] = None,
    qat_config: str = "8da4w",
) -> TrainStepFn:
    """Return a :class:`TrainStepFn` that runs ``base_step`` against a
    fake-quantized model.

    The returned step is the *same* as ``base_step`` (or
    :func:`default_train_step` when ``base_step`` is None) — fake-quant
    insertion happens once, via :class:`QATLifecycleCallback`, on
    ``on_train_begin``. The per-batch forward/backward then exercises
    those fake-quant ops automatically through the standard module
    forward.

    Why split the work between a factory and a callback?

    - The factory validates ``qat_config`` early (at construction time)
      so misconfigurations surface before the data loader spins up.
    - The callback owns the lifecycle: ``prepare`` at start, ``convert``
      at end. Bundling that into the per-batch step would re-check the
      module state every iteration and complicate gradient flow.

    Both pieces are needed in :meth:`NNModel.train`::

        callback = QATLifecycleCallback(qat_config="8da4w")
        step_fn  = qat_train_step_factory(qat_config="8da4w")
        model.train(params=..., callbacks=[callback], train_step_fn=step_fn)

    Args:
        base_step: optional underlying training step to wrap. ``None``
            (the default) uses :func:`default_train_step` — the standard
            supervised forward/backward. Pass a custom step here to
            combine QAT with e.g. knowledge distillation or mixup; the
            fake-quant ops live in the model graph, so any standard
            step picks them up transparently.
        qat_config: shortcut for the torchao QAT recipe. Currently only
            ``"8da4w"`` is supported (int8 dynamic activations + int4
            grouped weights). Validated eagerly so a typo doesn't
            propagate to the callback.

    Returns:
        a :class:`TrainStepFn` ready to pass to
        ``NNModel.train(..., train_step_fn=...)``.

    Raises:
        ValueError: if ``qat_config`` is not in
            :data:`_SUPPORTED_CONFIGS`.
        ImportError: if ``torchao`` is not installed, or is older than
            0.17.
    """
    # Validate eagerly — fail at factory construction time so the
    # caller's `model.train(...)` invocation doesn't blow up two minutes
    # into a long-running data load.
    _base_config(qat_config)

    return base_step if base_step is not None else default_train_step


class QATLifecycleCallback(Callback):
    """Manage the torchao ``prepare`` / ``convert`` lifecycle around training.

    Add to ``callbacks=[...]`` in :meth:`NNModel.train`. On train begin,
    swaps every eligible :class:`torch.nn.Linear` in ``model.net`` for
    its fake-quantized counterpart (the model now learns to be robust
    to int4/int8 rounding). On train end, the fake-quantized linears
    are converted to actually-quantized ones — the resulting model is
    suitable for inference / export.

    The mutation is **in place** on ``model.net``: after training,
    ``model.net`` IS the converted model. The callback exposes the
    torchao post-training config it fake-quantizes toward as
    ``self.base_config`` (an ``Int8DynamicActivationIntxWeightConfig``), and
    tracks the prepare/convert phase via ``self.is_prepared`` and
    ``self.is_converted`` for downstream inspection. Between the two phases
    the swapped layers are torchao ``FakeQuantizedLinear`` modules; after
    convert they are ``Int8DynActInt4WeightLinear`` modules holding int8
    ``weight`` codes and float32 ``scales`` and ``zeros``.

    QAT refuses, before ``prepare`` changes anything, a net where it would
    swap a Linear whose parent reads its weight instead of calling it: the
    base of a :class:`~nnx.peft.DoRALinear` (use LoRA there) and
    ``nn.MultiheadAttention.out_proj``, which are never called, so training
    would skip their fake quantization; and ``linear1`` / ``linear2`` of a
    torch ``TransformerEncoderLayer`` that can take the eval fast path
    (``batch_first``, a relu or gelu activation, an even head count), which
    reads their weights, so the converted net's eval forward would fail.

    QAT rebuilds each swapped Linear from its weight and bias. So it also
    refuses, before ``prepare``, a swapped Linear that is more than that:

    - a kept prune mask (:class:`~nnx.prune.MaskedLinear`): call
      :func:`nnx.prune.bake_masks` first. QAT then trains the pruned entries
      again, since nothing holds them at zero;
    - an ``nn.Linear`` subclass or instance with its own ``forward`` (a
      subclass that keeps ``nn.Linear.forward`` is swapped);
    - a parametrization, a legacy ``weight_norm`` / ``spectral_norm`` or an
      unbaked prune mask;
    - a forward or backward hook or pre-hook on the Linear itself, one that
      only observes included, since it would stop running. A hook on a LoRA or
      IA3 wrapper, or on a layer QAT leaves alone, stays.

    A fit that fails before its first update gets its unprepared net back,
    unconverted.

    A completed conversion also contributes a versioned checkpoint transform
    containing ``qat_config`` and ``groupsize``. The final ``LAST`` checkpoint
    persists that recipe, so :meth:`NNModel.from_checkpoint` can rebuild the
    converted torchao topology before loading its quantized tensors.

    Args:
        qat_config: torchao recipe shortcut. See
            :func:`qat_train_step_factory`.
        groupsize: group size of the int4 weight quantization. 32 is the
            default — small enough to apply to toy nets in tests
            (where hidden_dim=64) while being a real-world setting.
            Larger groupsizes (128, 256) give better compression at
            the cost of accuracy.
    """

    def __init__(self, qat_config: str = "8da4w", *, groupsize: int = 32):
        self.qat_config = qat_config
        # Resolve the config eagerly so a torchao ImportError or a
        # bad config name surfaces at callback construction, not on
        # ``on_train_begin`` (which would otherwise crash mid-train).
        # ``_base_config`` validates groupsize; the plain ``int`` is
        # stored for the checkpoint transform's options.
        self.base_config = _base_config(qat_config, groupsize=groupsize)
        self.groupsize = int(groupsize)
        self.is_prepared: bool = False
        self.is_converted: bool = False
        self._swapped: list[tuple[nn.Module, str, nn.Module]] = []

    def on_train_begin(self, ctx: _CallbackContext) -> None:
        """Insert fake-quant ops into ``ctx.model.net`` in place.

        Raises:
            TypeError: if QAT would swap the base of a
                :class:`~nnx.peft.DoRALinear`, which reads its base's weight
                and never calls it. Use LoRA for a layer QAT prepares.
            ValueError: if QAT would swap ``nn.MultiheadAttention.out_proj``
                (never called) or ``linear1`` / ``linear2`` of a
                ``TransformerEncoderLayer`` that can take the eval fast path
                (which reads them), or a Linear with a kept or unbaked prune
                mask, its own ``forward``, a parametrization, a legacy norm or
                a hook, which the swap would drop; or if it would swap
                nothing. The net is unchanged after each refusal.
        """
        # Idempotency guard: re-running prepare on an already-prepared
        # net would corrupt the linear-wrapping. Real-world training
        # loops don't hit this, but a callback shared across two
        # back-to-back ``model.train()`` calls would.
        if self.is_prepared:
            return
        net = ctx.model.net
        _refuse_bypassed_linears(net, self.groupsize)
        _refuse_altered_linears(net, self.groupsize)
        slots = {(id(parent), attr): (parent, attr, child) for _, parent, attr, child in registrations(net)}
        before = [type(module) for module in net.modules()]
        _quantize(net, self.base_config, "prepare", filter_fn=_swappable(self.groupsize))
        if [type(module) for module in net.modules()] == before:
            # No Linear was swapped: a "QAT" run would silently train plain FP32.
            raise ValueError(
                f"QAT prepared nothing: no child nn.Linear of this net was eligible (groupsize={self.groupsize} "
                "must divide its in_features, and a net that is itself one nn.Linear has no child to swap)"
            )
        # The layers prepare replaced, kept until convert so that a fit that
        # fails before its first update gets them back (on_train_end).
        self._swapped = [
            (parent, attr, child) for parent, attr, child in slots.values() if getattr(parent, attr) is not child
        ]
        self.is_prepared = True

    def on_train_end(self, ctx: _CallbackContext) -> None:
        """Convert fake-quant ops in ``ctx.model.net`` to true int4/int8 modules.

        After this returns, ``ctx.model.net`` produces real quantized
        outputs and is suitable for inference / ONNX export. The model
        is no longer trainable through the usual FP32 optimizer path —
        a fresh training session on the same NNModel would need a new
        QATLifecycleCallback.

        A fit that fails before its first update (``ctx.failed_before_update``:
        a later callback's ``on_train_begin`` raising, say) trained nothing, so
        it is not converted: the layers ``prepare`` replaced are put back, and
        ``is_prepared`` and ``is_converted`` are both ``False`` again.
        """
        # Symmetric idempotency guard, paired with ``on_train_begin``.
        if self.is_converted:
            return
        if not self.is_prepared:
            # No prepare ever ran — converting an FP32 model is a no-op
            # that would still mutate state-flags misleadingly. Bail.
            return
        swapped, self._swapped = self._swapped, []
        if getattr(ctx, "failed_before_update", False):
            # The original layers share their weight and bias with the
            # fake-quantized ones, which no update has changed.
            for parent, attr, child in swapped:
                setattr(parent, attr, child)
            self.is_prepared = False
            return
        _quantize(ctx.model.net, self.base_config, "convert")
        _to_plain_buffers(ctx.model.net, self.groupsize)
        self.is_converted = True

    def checkpoint_transforms(self) -> tuple[NNCheckpointTransform, ...]:
        """Describe the completed conversion so checkpoint loaders can replay it."""
        if not self.is_converted:
            return ()

        from ..nn.params.nn_checkpoint import NNCheckpointTransform

        return (
            NNCheckpointTransform(
                name=QAT_TRANSFORM[0],
                version=QAT_TRANSFORM[1],
                options={"qat_config": self.qat_config, "groupsize": self.groupsize},
            ),
        )
