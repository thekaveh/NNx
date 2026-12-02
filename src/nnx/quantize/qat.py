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

  * ``on_train_begin``: ``quantizer.prepare(model.net)`` — swap every
    eligible ``nn.Linear`` for its fake-quantized counterpart, in place.
  * ``on_train_end``: ``quantizer.convert(model.net)`` — replace the
    fake-quantized linears with truly-quantized ones (int4 weights
    packed, int8 activations) for inference.

The two pieces are companions: dropping the callback while keeping the
factory yields a normal FP32 training run; the factory is only useful
*with* the callback in :meth:`NNModel.train`'s callbacks list.

Currently the only supported config is the standard "8da4w" recipe
(int8 dynamic per-token activations, int4 grouped per-channel weights)
backed by ``torchao.quantization.qat.Int8DynActInt4WeightQATQuantizer``.
Other configs will land here as future PRs.

Install the ``torchao`` runtime dependency with::

    pip install thekaveh-nnx[quantize]
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from torch import nn

from .._validation import require_count, shown
from ..nn.callbacks import Callback
from ..nn.nn_model import TrainStepFn, default_train_step
from ..peft._targets import _MAX_LISTED_PATHS, _listed, _registrations
from ..peft.dora import DoRALinear
from ..transforms import QAT_TRANSFORM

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
    builds a silently mis-quantized model (the quantizer accepts it), and 0
    surfaces only as a cryptic ZeroDivisionError deep inside
    prepare()/model.train(). Validated in ``_build_quantizer`` — the single
    chokepoint both QATLifecycleCallback and qat_train_step_factory route
    through. The plain ``int`` is what the checkpoint transform's options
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


def _build_quantizer(qat_config: str, *, groupsize: int = 32):
    """Resolve a config shortcut to a torchao quantizer instance.

    Centralized so the factory and the callback share one source of
    truth for *which* recipe ``qat_config`` maps to. Raises ImportError
    with a pointer to the pip extra when torchao isn't installed and
    ValueError when the recipe name isn't recognized.
    """
    groupsize = _check_groupsize(groupsize)
    try:
        from torchao.quantization.qat import Int8DynActInt4WeightQATQuantizer
    except ImportError as e:  # pragma: no cover — opt-in extra
        raise ImportError(
            "QAT requires torchao. Install with `pip install thekaveh-nnx[quantize]` "
            "(or `pip install 'torchao>=0.17'` directly)."
        ) from e

    if qat_config == "8da4w":
        # int8 dynamic per-token activations + int4 grouped per-channel
        # weights — the standard torchao recipe. groupsize=32 is small
        # enough to fit toy nets in the test suite (width 64 is divisible
        # by 32) while still being a real-world setting for production
        # models.
        return Int8DynActInt4WeightQATQuantizer(groupsize=groupsize)

    raise ValueError(f"unknown qat_config {qat_config!r}; supported: {_SUPPORTED_CONFIGS}")


def _takes_eval_fast_path(layer: nn.TransformerEncoderLayer) -> bool:
    """Whether torch's eval fast path can ever run ``layer``: the
    preconditions of ``TransformerEncoderLayer.forward`` (torch 2.4 to 2.13)
    that its configuration fixes, not its input. A layer that fails one, such
    as a ``tanh`` activation or an odd head count, always calls ``linear1`` /
    ``linear2``."""
    attn = layer.self_attn
    return bool(
        attn.batch_first
        and attn.in_proj_bias is not None
        and attn._qkv_same_embed_dim
        and getattr(layer, "activation_relu_or_gelu", 0)
        and layer.norm1.eps == layer.norm2.eps
        and attn.num_heads % 2 == 0
    )


def _refuse_bypassed_linears(net: nn.Module, groupsize: int) -> None:
    """Refuse, before ``prepare`` changes anything, a Linear that QAT would
    swap but whose parent reads its weight instead of calling it (FIX-059):

    - the base of a :class:`~nnx.peft.DoRALinear`, and
      ``nn.MultiheadAttention.out_proj``: never called, so training would
      skip its fake quantization and the converted forward would fail;
    - ``linear1`` / ``linear2`` of a torch ``TransformerEncoderLayer`` that
      can take the eval fast path (``batch_first``, a relu or gelu activation,
      an even head count; see :func:`_takes_eval_fast_path`): called in
      training, but the fast path reads their weights directly, so the
      converted net's eval forward would fail.

    A ``TransformerDecoderLayer`` (no fast path) and an encoder layer that
    can never take it call ``linear1`` / ``linear2``, so QAT fake-quantizes
    and converts them as any other Linear.

    A Linear QAT swaps is one the 8da4w quantizer selects: an ``nn.Linear``
    whose ``in_features`` ``groupsize`` divides. A Linear it leaves alone is
    not refused. Every registration path is checked, so an aliased layer is
    named wherever it is read, the first ``_MAX_LISTED_PATHS`` of them listed."""
    dora_layers: list[str] = []
    read: list[str] = []
    never_called = fast_path = False
    for path, parent, attr, child in _registrations(net):
        if not isinstance(child, nn.Linear) or child.in_features % groupsize:
            continue
        if isinstance(parent, DoRALinear) and attr == "base":
            owner = path[: -len(".base")] if path.endswith(".base") else "(the net itself)"
            if owner not in dora_layers:
                dora_layers.append(owner)
        elif isinstance(parent, nn.MultiheadAttention):
            read.append(f"{path} (read by its parent MultiheadAttention)")
            never_called = True
        elif isinstance(parent, nn.TransformerEncoderLayer) and _takes_eval_fast_path(parent):
            read.append(f"{path} (read by its parent TransformerEncoderLayer)")
            fast_path = True
    if dora_layers:
        layers = f"layer {dora_layers[0]}" if len(dora_layers) == 1 else f"layers {_listed(dora_layers)}"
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
        extra = len(read) - _MAX_LISTED_PATHS
        listed = ", ".join(read[:_MAX_LISTED_PATHS]) + (f", … and {extra} more" if extra > 0 else "")
        raise ValueError(f"QAT cannot prepare {listed}: {'; '.join(reasons)}. Nothing was modified.")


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
        ImportError: if ``torchao`` is not installed.
    """
    # Validate eagerly — fail at factory construction time so the
    # caller's `model.train(...)` invocation doesn't blow up two minutes
    # into a long-running data load.
    _build_quantizer(qat_config)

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
    quantizer instance as ``self.quantizer`` for callers who want to
    pickle quantizer-specific state alongside their checkpoint, and
    tracks the prepare/convert phase via ``self.is_prepared`` and
    ``self.is_converted`` for downstream inspection.

    QAT refuses, before ``prepare`` changes anything, a net where it would
    swap a Linear whose parent reads its weight instead of calling it: the
    base of a :class:`~nnx.peft.DoRALinear` (use LoRA there) and
    ``nn.MultiheadAttention.out_proj``, which are never called, so training
    would skip their fake quantization; and ``linear1`` / ``linear2`` of a
    torch ``TransformerEncoderLayer`` that can take the eval fast path
    (``batch_first``, a relu or gelu activation, an even head count), which
    reads their weights, so the converted net's eval forward would fail. A
    fit that fails before its first update gets its unprepared net back,
    unconverted.

    A completed conversion also contributes a versioned checkpoint transform
    containing ``qat_config`` and ``groupsize``. The final ``LAST`` checkpoint
    persists that recipe, so :meth:`NNModel.from_checkpoint` can rebuild the
    converted torchao topology before loading its quantized tensors.

    Args:
        qat_config: torchao recipe shortcut. See
            :func:`qat_train_step_factory`.
        groupsize: group size for the int4 weight quantizer. 32 is the
            default — small enough to apply to toy nets in tests
            (where hidden_dim=64) while being a real-world setting.
            Larger groupsizes (128, 256) give better compression at
            the cost of accuracy.
    """

    def __init__(self, qat_config: str = "8da4w", *, groupsize: int = 32):
        self.qat_config = qat_config
        # Resolve the quantizer eagerly so a torchao ImportError or a
        # bad config name surfaces at callback construction, not on
        # ``on_train_begin`` (which would otherwise crash mid-train).
        # ``_build_quantizer`` validates groupsize; the plain ``int`` is
        # stored for the checkpoint transform's options.
        self.quantizer = _build_quantizer(qat_config, groupsize=groupsize)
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
                (which reads them), or if it would swap nothing. The net is
                unchanged after each refusal.
        """
        # Idempotency guard: re-running prepare on an already-prepared
        # net would corrupt the linear-wrapping. Real-world training
        # loops don't hit this, but a callback shared across two
        # back-to-back ``model.train()`` calls would.
        if self.is_prepared:
            return
        net = ctx.model.net
        _refuse_bypassed_linears(net, self.groupsize)
        slots = {(id(parent), attr): (parent, attr, child) for _, parent, attr, child in _registrations(net)}
        before = [type(module) for module in net.modules()]
        self.quantizer.prepare(net)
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
        self.quantizer.convert(ctx.model.net)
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
