"""A causal language-model task: declared alignment, masks and valid-token
normalization.

A next-token step written by hand flattens ``(B, T, V)`` logits before any
mask exists, divides by the batch count when it accumulates and returns
placeholder classification fields. :class:`CausalLMTask` declares instead:

- **alignment** — ``"shift_inputs"``: a batch is token ids ``(B, T)`` (or
  ``(ids, loss_mask)``) and the task shifts once, predicting token ``t + 1``
  from tokens ``<= t``; ``"pre_shifted"``: a batch is ``(inputs, targets)``
  (or ``(inputs, targets, loss_mask)``) already aligned, never shifted again;
- the **vocabulary** size and axis (the logits' last axis), the **ignore**
  id (``-100``) and an optional **padding** id, an optional per-position
  **loss mask** (a loss mask is never an attention mask), label
  **smoothing** for the objective, and the task **version**.

The ignore id, the padding id and the loss mask select one set of **valid
positions** — the objective's denominator, the NLL and the token accuracy
all use exactly those. Shapes, dtypes, lengths and every non-ignored id are
checked before any forward pass.

- :meth:`CausalLMTask.objective` — an objective: one ``"token_ce"``
  term per microbatch, the (smoothed) cross-entropy **sum** over valid
  positions with the valid count as its denominator, so accumulation
  windows normalize by the window's valid tokens. An all-masked microbatch
  contributes nothing, and an all-masked window takes no optimizer or
  scaler step (its gradients are cleared; schedulers still advance once per
  epoch on the default epoch clock, or once per committed update on the
  ``optimizer_update`` clock, and a plateau scheduler skips an epoch whose validation record is
  unavailable). The task configuration is
  checkpointed component state (``"lm.causal_task"``): a resume with another
  configuration is refused before the first resumed update.
- :meth:`CausalLMTask.eval_step` — an ``eval_step_fn``: the epoch's
  **unsmoothed** NLL is the total valid-token negative log likelihood over
  the valid-token count (independent of batching and right padding; the
  model never receives the attention mask, so a mapping batch whose
  ``attention_mask`` shows left padding is refused; ``pad_id`` alone does not
  detect left padding, so right-pad the batch), perplexity is
  ``exp(NLL)`` (``+inf`` when it overflows, never a clipped finite value) and
  token accuracy is the top-1 rate. They are the record's ``loss`` and its
  ``metrics`` ``nll`` / ``perplexity`` / ``token_accuracy``; an epoch whose
  every position is masked is reported unavailable (no loss, no metrics).
  No classification field is fabricated.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional

import torch

from ._dtypes import full_precision
from ._validation import require_integer
from .components import ComponentSpec
from .monitors import _refuse_extra_metrics
from .objectives import LossTerm, Objective, ObjectiveContext, ObjectiveResult

try:  # private torch helpers: a torch change may remove them, and that must not break ``import nnx``
    from torch._C._functorch import is_batchedtensor as _is_batchedtensor
    from torch._C._functorch import is_legacy_batchedtensor as _is_legacy_batchedtensor
except ImportError:  # decided once here: without the probes, every backward is out of place
    _BATCHED_PROBES: Optional[tuple[Any, Any]] = None
else:
    _BATCHED_PROBES = (_is_batchedtensor, _is_legacy_batchedtensor)

__all__ = [
    "ALIGNMENTS",
    "CausalLMEval",
    "CausalLMObjective",
    "CausalLMTask",
    "LMTaskError",
    "perplexity",
]

ALIGNMENTS = ("shift_inputs", "pre_shifted")
TASK_VERSION = 1
KIND = "causal_lm"


class LMTaskError(ValueError):
    """A task configuration or a batch the task rejects."""


_BIDIRECTIONAL_REFUSAL = (
    "CausalLMTask trains and scores next-token prediction, which needs a causal net: with "
    "NNTransformerParams(causal=False) position t attends to token t + 1, the target it predicts. "
    "Train a bidirectional net with an objective of your own."
)


def _refuse_bidirectional(model: Any) -> None:
    """Refuse a model whose net sees the token it predicts (FEAT-168 (#1216)): the
    built-in net's ``net_params``, or the net's own ``params`` for a
    registered (``ModelSpec``) or ``module=`` net, say ``causal=False`` (FIX-200)."""
    net_params = getattr(model, "net_params", None)
    own_params = getattr(getattr(model, "net", None), "params", None)
    if getattr(net_params, "causal", True) is False or getattr(own_params, "causal", True) is False:
        raise LMTaskError(_BIDIRECTIONAL_REFUSAL)


def _integer(value: Any, what: str) -> int:
    return require_integer(value, what, error=LMTaskError)


def _token_nll(flat: torch.Tensor, chosen: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(logsumexp, per-token NLL)`` of ``(n, V)`` logits, in float32 or
    wider: half precision would round confident tokens' NLL to 0."""
    x = full_precision(flat)
    lse = torch.logsumexp(x, dim=-1)
    return lse, lse - x.gather(1, chosen.unsqueeze(1)).squeeze(1)


class _TokenNLL(torch.autograd.Function):
    """:func:`_token_nll` as ``(per-token NLL, logsumexp)``, the NLL
    differentiable in the logits. Its backward writes ``(softmax - one_hot)
    * grad`` into one ``(n, V)`` buffer in float32 or wider, the gradient
    itself (cast once more to the logits' dtype for half-precision logits),
    where autograd's own logsumexp and gather backward peak at four; under
    ``create_graph`` or for a batched gradient it runs out of place, and so
    for every gradient when torch no longer provides the private batched-tensor
    probes (``_BATCHED_PROBES`` is ``None``), which costs memory, not correctness. Its
    ``setup_context``, ``jvp`` and generated vmap rule keep ``torch.func``
    transforms and forward-mode AD working, as on ``cross_entropy``
    (Dynamo does not trace a custom ``jvp``, so ``torch.compile`` breaks
    the graph here and runs it eagerly)."""

    generate_vmap_rule = True

    @staticmethod
    def forward(flat: torch.Tensor, chosen: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lse, per_token = _token_nll(flat, chosen)
        return per_token, lse

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        (flat, chosen), (_, lse) = inputs, output
        ctx.mark_non_differentiable(lse)
        ctx.save_for_backward(flat, chosen, lse)
        ctx.save_for_forward(flat, chosen, lse)

    @staticmethod
    def backward(ctx: Any, *grads: torch.Tensor) -> tuple[torch.Tensor, None]:
        flat, chosen, lse = ctx.saved_tensors
        grad, index = grads[0].unsqueeze(1), chosen.unsqueeze(1)
        batched = _BATCHED_PROBES is None or any(probe(grads[0]) for probe in _BATCHED_PROBES)
        # Out of place under create_graph=True, so the gradient has a derivative too, and for a batched incoming
        # gradient (is_grads_batched, a vectorized jacobian, vmap over autograd.grad), whose batch an in-place
        # write cannot hold.
        if torch.is_grad_enabled() or batched:
            out = torch.softmax(flat.to(lse.dtype), dim=-1) * grad
            return (out - torch.zeros_like(out).scatter(1, index, grad)).to(flat.dtype), None
        out = torch.sub(flat, lse.unsqueeze(1)).exp_().mul_(grad)  # softmax * grad, in lse's dtype
        return out.scatter_add_(1, index, -grad).to(flat.dtype), None  # minus grad at each target

    @staticmethod
    def jvp(ctx: Any, flat_t: torch.Tensor, _: None) -> tuple[torch.Tensor, None]:
        flat, chosen, lse = ctx.saved_tensors
        tangent = flat_t.to(lse.dtype)  # the NLL's tangent, in its dtype: softmax . tangent - tangent[target]
        dot = (torch.softmax(flat.to(lse.dtype), dim=-1) * tangent).sum(dim=-1)
        return dot - tangent.gather(1, chosen.unsqueeze(1)).squeeze(1), None


def perplexity(nll: Optional[float]) -> Optional[float]:
    """``exp(nll)``; ``+inf`` when it overflows (never a clipped value)."""
    if nll is None:
        return None
    try:
        return math.exp(nll)
    except OverflowError:
        return math.inf


@dataclass(frozen=True)
class CausalLMTask:
    """A next-token prediction task.

    Args:
        vocab_size: the vocabulary size; the logits' class axis must have
            exactly this width.
        alignment: ``"shift_inputs"`` (the task shifts token ids once) or
            ``"pre_shifted"`` (batches carry aligned inputs and targets).
        ignore_id: the target id that marks a position as not scored.
        pad_id: an optional padding id: target positions holding it are not
            scored either (input positions may hold it).
        smoothing: label smoothing for the **objective** only, in ``[0, 1)``;
            reported NLL and perplexity are always unsmoothed.
        vocab_axis: the logits' vocabulary axis (``-1``, the last).
        tokenizer: an optional declared tokenizer identity (for example the
            tokenizer file's digest), checkpointed with the task.
        version: the task schema version.
        z_loss: the weight of the z-loss term ``logsumexp(logits) ** 2`` per
            valid position (PaLM, arXiv:2204.02311), finite and ``>= 0``;
            ``0`` (default) adds no term and changes nothing.
    """

    vocab_size: int
    alignment: str = "shift_inputs"
    ignore_id: int = -100
    pad_id: Optional[int] = None
    smoothing: float = 0.0
    vocab_axis: int = -1
    tokenizer: Optional[str] = None
    version: int = TASK_VERSION
    z_loss: float = 0.0

    def __post_init__(self) -> None:
        vocab = _integer(self.vocab_size, "vocab_size")
        if vocab < 2:
            raise LMTaskError(f"vocab_size must be at least 2, got {vocab}")
        if self.alignment not in ALIGNMENTS:
            raise LMTaskError(f"alignment must be one of {ALIGNMENTS}, got {self.alignment!r}")
        object.__setattr__(self, "alignment", str(self.alignment))  # builtin str: weights_only-safe state
        ignore = _integer(self.ignore_id, "ignore_id")
        if 0 <= ignore < vocab:
            raise LMTaskError(f"ignore_id {ignore} is a real token id (vocabulary 0..{vocab - 1}); use a negative id")
        if self.pad_id is not None:
            pad = _integer(self.pad_id, "pad_id")
            if not 0 <= pad < vocab:
                raise LMTaskError(f"pad_id {pad} is outside the vocabulary 0..{vocab - 1}")
            object.__setattr__(self, "pad_id", pad)  # a builtin int: checkpoint state stays weights_only-safe
        smoothing = self.smoothing
        if isinstance(smoothing, bool) or not isinstance(smoothing, numbers.Real) or not 0.0 <= smoothing < 1.0:
            raise LMTaskError(f"smoothing must be in [0, 1), got {smoothing!r}")
        object.__setattr__(self, "smoothing", float(smoothing))
        z_loss = self.z_loss
        if (
            isinstance(z_loss, bool)
            or not isinstance(z_loss, numbers.Real)
            or not math.isfinite(z_loss)
            or z_loss < 0.0
        ):
            raise LMTaskError(f"z_loss must be a finite number >= 0, got {z_loss!r}")
        object.__setattr__(self, "z_loss", float(z_loss))
        if isinstance(self.vocab_axis, bool) or self.vocab_axis not in (-1,):
            raise LMTaskError(f"vocab_axis must be -1 (the logits' last axis), got {self.vocab_axis!r}")
        object.__setattr__(self, "vocab_axis", -1)
        if self.tokenizer is not None and (not isinstance(self.tokenizer, str) or not self.tokenizer):
            raise LMTaskError(f"tokenizer must be a non-empty identity string or None, got {self.tokenizer!r}")
        if self.tokenizer is not None:
            object.__setattr__(self, "tokenizer", str(self.tokenizer))
        if isinstance(self.version, bool) or self.version != TASK_VERSION:
            raise LMTaskError(f"this NNx supports causal-LM task version {TASK_VERSION}, got {self.version!r}")
        object.__setattr__(self, "version", TASK_VERSION)
        object.__setattr__(self, "vocab_size", vocab)
        object.__setattr__(self, "ignore_id", ignore)

    # ---------- identity ----------

    def state(self) -> dict[str, Any]:
        state: dict[str, Any] = {
            "kind": KIND,
            "version": self.version,
            "vocab_size": self.vocab_size,
            "alignment": self.alignment,
            "ignore_id": self.ignore_id,
            "pad_id": self.pad_id,
            "smoothing": self.smoothing,
            "vocab_axis": self.vocab_axis,
            "tokenizer": self.tokenizer,
        }
        if self.z_loss:  # FEAT-158: omitted at 0.0, so existing task states and checkpoints compare equal
            state["z_loss"] = self.z_loss
        return state

    @staticmethod
    def from_state(state: Mapping[str, Any]) -> CausalLMTask:
        if not isinstance(state, Mapping) or state.get("kind") != KIND:
            raise LMTaskError(f"not a causal-LM task state: {state!r}")
        known = {
            "kind",
            "version",
            "vocab_size",
            "alignment",
            "ignore_id",
            "pad_id",
            "smoothing",
            "vocab_axis",
            "z_loss",
        }
        unknown = sorted(set(state) - known - {"tokenizer"})
        if unknown:
            raise LMTaskError(f"a causal-LM task state has unknown keys {unknown}")
        if "vocab_size" not in state:
            raise LMTaskError("a causal-LM task state needs its 'vocab_size'")
        return CausalLMTask(**{k: state[k] for k in known - {"kind"} if k in state}, tokenizer=state.get("tokenizer"))

    # ---------- batches ----------

    def split(self, batch: Any) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """``(inputs, targets, loss_mask)`` for one batch, aligned once (see
        the module docstring), with shapes, dtypes and ids checked.

        ``"shift_inputs"`` takes token ids ``(B, T)``, ``(ids,)``, ``(ids,
        loss_mask)`` with a boolean mask, or a mapping ``{"input_ids",
        "labels"?, "loss_mask"?}`` — HuggingFace-style ``labels`` sit at the
        ids' positions (unshifted, ``ignore_id`` where not scored) and are
        shifted with them. ``"pre_shifted"`` takes ``(inputs, targets[,
        loss_mask])`` or a mapping ``{"inputs", "targets", "loss_mask"?}``.
        A loss mask (boolean, or 0/1 except in the ``(ids, loss_mask)``
        tuple) covers the ids (``"shift_inputs"``) or the targets
        (``"pre_shifted"``). A mapping's ``attention_mask`` aligns the same
        way (the ids, or the targets when pre-shifted). It is never a loss
        mask, but a position it pads that would still be scored is refused,
        and so is padding before a real token (left or interior padding): the
        model never receives the mask. Without one the task cannot detect
        left padding (``pad_id`` only masks pad targets), so right-pad the
        batch."""
        if isinstance(batch, Mapping):
            return self._split_mapping(batch)
        if isinstance(batch, torch.Tensor):
            parts: tuple[Any, ...] = (batch,)
        elif isinstance(batch, Sequence) and not isinstance(batch, (str, bytes)):
            parts = tuple(batch)
        else:
            raise LMTaskError(f"a causal-LM batch is a tensor, a tuple or a mapping, got {type(batch).__name__}")
        if self.alignment == "shift_inputs":
            if len(parts) not in (1, 2):
                raise LMTaskError(
                    "alignment='shift_inputs' takes token ids, (ids,) or (ids, loss_mask); got "
                    f"{len(parts)} parts — pass alignment='pre_shifted' for (inputs, targets) batches"
                )
            mask = parts[1] if len(parts) == 2 else None
            if mask is not None and not (isinstance(mask, torch.Tensor) and mask.dtype == torch.bool):
                # An integer second part is ambiguous with targets: refused, never guessed.
                raise LMTaskError(
                    "alignment='shift_inputs' reads (ids, loss_mask) with a boolean mask; for (inputs, targets) "
                    "batches pass alignment='pre_shifted', and pass a 0/1 integer mask as "
                    "{'input_ids': ..., 'loss_mask': ...}"
                )
            return self._shifted(parts[0], None, mask)
        if len(parts) not in (2, 3):
            raise LMTaskError(
                f"alignment='pre_shifted' takes (inputs, targets) or (inputs, targets, loss_mask); got {len(parts)} parts"
            )
        return self._aligned(parts[0], parts[1], parts[2] if len(parts) == 3 else None)

    def _split_mapping(self, batch: Mapping[str, Any]) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        keys = set(batch)
        if self.alignment == "shift_inputs":
            unknown = sorted(keys - {"input_ids", "labels", "loss_mask", "attention_mask"})
            if "input_ids" not in keys or unknown:
                raise LMTaskError(
                    "alignment='shift_inputs' reads a mapping {'input_ids', 'labels'?, 'loss_mask'?}; "
                    f"got keys {sorted(keys)}"
                    + (" — pass alignment='pre_shifted' for inputs/targets" if unknown else "")
                )
            inputs, targets, loss_mask = self._shifted(batch["input_ids"], batch.get("labels"), batch.get("loss_mask"))
            self._padding_unscored(batch.get("attention_mask"), targets, loss_mask, shift=True)
            return inputs, targets, loss_mask
        unknown = sorted(keys - {"inputs", "targets", "loss_mask", "attention_mask"})
        if not {"inputs", "targets"} <= keys or unknown:
            hint = (
                " — {'input_ids', 'labels'} is HuggingFace-style (labels unshifted): pass alignment='shift_inputs'"
                if "input_ids" in keys
                else ""
            )
            raise LMTaskError(
                f"alignment='pre_shifted' reads a mapping {{'inputs', 'targets', 'loss_mask'?}}; got keys {sorted(keys)}"
                + hint
            )
        inputs, targets, loss_mask = self._aligned(batch["inputs"], batch["targets"], batch.get("loss_mask"))
        self._padding_unscored(batch.get("attention_mask"), targets, loss_mask, shift=False)
        return inputs, targets, loss_mask

    def _padding_unscored(
        self, attention_mask: Any, targets: torch.Tensor, loss_mask: Optional[torch.Tensor], *, shift: bool
    ) -> None:
        """An attention mask is never a loss mask, but a position it zeroes
        that would still be scored is refused (padding scored as tokens).
        The model never receives the mask, so padding before a real token
        (left padding) is refused too: real tokens would attend to it."""
        if attention_mask is None:
            return
        if not isinstance(attention_mask, torch.Tensor):
            raise LMTaskError(f"attention_mask must be a tensor, got {type(attention_mask).__name__}")
        if attention_mask.ndim != 2:  # checked before the shift slices a second axis
            raise LMTaskError(f"attention_mask {tuple(attention_mask.shape)} does not fit the batch's tokens")
        padded = attention_mask == 0
        if bool((padded[:, :-1] & ~padded[:, 1:]).any()):
            raise LMTaskError(
                "attention_mask has padding before a real token (left or interior padding); the model never "
                "receives the mask, so real tokens would attend to the padding: right-pad the batch"
            )
        if shift:
            padded = padded[:, 1:]
        if padded.shape != targets.shape:
            raise LMTaskError(f"attention_mask {tuple(attention_mask.shape)} does not fit the batch's tokens")
        scored = self.valid(targets, loss_mask).to(padded.device) & padded
        if bool(scored.any()):
            raise LMTaskError(
                f"{int(scored.sum())} padded position(s) (attention_mask 0) would be scored: declare pad_id, mark "
                "them with labels=ignore_id or pass a loss_mask — an attention mask is never used as a loss mask"
            )

    def _shifted(
        self, ids: Any, labels: Any, loss_mask: Any
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        ids = self._ids(ids, "token ids")
        if ids.shape[1] < 2:
            raise LMTaskError(f"alignment='shift_inputs' needs sequences of at least 2 tokens, got {ids.shape[1]}")
        if labels is None:
            source = ids
        else:
            source = self._ids(labels, "labels")
            if source.shape != ids.shape:
                raise LMTaskError(f"labels {tuple(source.shape)} must have the ids' shape {tuple(ids.shape)}")
        inputs, targets = ids[:, :-1], source[:, 1:]
        mask = None if loss_mask is None else self._mask(loss_mask, ids.shape)[:, 1:]  # scores the target positions
        return self._checked(inputs, targets, mask)

    def _aligned(
        self, inputs: Any, targets: Any, loss_mask: Any
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        inputs = self._ids(inputs, "inputs")
        targets = self._ids(targets, "targets")
        if inputs.shape != targets.shape:
            raise LMTaskError(
                f"pre-shifted inputs {tuple(inputs.shape)} and targets {tuple(targets.shape)} differ in shape"
            )
        if inputs.shape[1] < 1:
            raise LMTaskError("pre-shifted windows need at least one position")
        mask = None if loss_mask is None else self._mask(loss_mask, targets.shape)
        return self._checked(inputs, targets, mask)

    def _checked(
        self, inputs: torch.Tensor, targets: torch.Tensor, loss_mask: Optional[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        bad_inputs = (inputs < 0) | (inputs >= self.vocab_size)
        if bool(bad_inputs.any()):
            raise LMTaskError(f"input ids must be in 0..{self.vocab_size - 1}; found {inputs[bad_inputs][:5].tolist()}")
        scored = targets != self.ignore_id
        bad_targets = scored & ((targets < 0) | (targets >= self.vocab_size))
        if bool(bad_targets.any()):
            raise LMTaskError(
                f"non-ignored target ids must be in 0..{self.vocab_size - 1} (ignore_id={self.ignore_id}); "
                f"found {targets[bad_targets][:5].tolist()}"
            )
        return inputs, targets, loss_mask

    @staticmethod
    def _ids(value: Any, what: str) -> torch.Tensor:
        if not isinstance(value, torch.Tensor):
            raise LMTaskError(f"{what} must be a tensor, got {type(value).__name__}")
        if value.dtype not in (torch.int64, torch.int32, torch.int16, torch.uint8, torch.int8):
            raise LMTaskError(f"{what} must be integer token ids, got dtype {value.dtype}")
        if value.ndim != 2:
            raise LMTaskError(f"{what} must be (batch, length), got shape {tuple(value.shape)}")
        return value.long()

    @staticmethod
    def _mask(value: Any, shape: torch.Size) -> torch.Tensor:
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != tuple(shape):
            got = tuple(value.shape) if isinstance(value, torch.Tensor) else type(value).__name__
            raise LMTaskError(f"the loss mask must be a tensor of shape {tuple(shape)}, got {got}")
        if value.dtype != torch.bool:
            if value.is_floating_point() or not bool(((value == 0) | (value == 1)).all()):
                raise LMTaskError("the loss mask must be boolean or 0/1 integers")
            value = value.bool()
        return value

    def valid(self, targets: torch.Tensor, loss_mask: Optional[torch.Tensor]) -> torch.Tensor:
        """The scored positions: not ``ignore_id``, not ``pad_id`` and, when
        given, inside the loss mask."""
        valid = targets != self.ignore_id
        if self.pad_id is not None:
            valid &= targets != self.pad_id
        if loss_mask is not None:
            valid &= loss_mask.to(valid.device)
        return valid

    def logits(self, model: Any, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """The model's logits ``(B, T, V)`` for ``inputs``, checked."""
        _refuse_bidirectional(model)
        inputs = inputs.to(model.device)
        session = getattr(model, "_compile_session", None)  # FEAT-152: a compiled fit's forward
        raw = model.net(inputs) if session is None else session.forward(inputs)
        logits = getattr(raw, "logits", None)
        if logits is None:
            adapter = getattr(model, "_batch_adapter", None)  # a registered module's own output rule (FEAT-006)
            try:
                logits = raw if adapter is None else adapter.output(raw)
            except TypeError as error:
                raise LMTaskError(f"the model must return floating logits: {error}") from error
        if not isinstance(logits, torch.Tensor) or not logits.is_floating_point():
            raise LMTaskError(f"the model must return floating logits, got {type(logits).__name__}")
        expected = (*targets.shape, self.vocab_size)
        if tuple(logits.shape) != expected:
            raise LMTaskError(
                f"logits of shape {tuple(logits.shape)} do not fit targets {tuple(targets.shape)} and "
                f"vocab_size={self.vocab_size}: expected {expected}"
            )
        return logits

    def token_sums(
        self, logits: torch.Tensor, targets: torch.Tensor, valid: torch.Tensor, *, with_ce: bool = True
    ) -> tuple[torch.Tensor, float, int, int]:
        """``(smoothed CE sum (differentiable), unsmoothed NLL sum, correct,
        valid count)`` over the valid positions; flattened once, here.
        ``with_ce=False`` (evaluation) skips the cross-entropy pass and
        returns an empty sum in its place.

        Cost: a batch whose every position is scored is read through a view
        of the logits; a partially masked one copies its ``(n, V)`` scored
        rows, so an unscored row (NaN logits, say) never enters the softmax.
        With ``smoothing=0`` the loss is the unsmoothed NLL itself, and one
        differentiable pass, ``logsumexp(x) - x[target]`` in float32 or
        wider, gives both: half-precision logits, under autocast or not,
        are widened to float32 for it, as the NLL always was, and its
        backward fills one ``(n, V)`` buffer in float32 or wider, the
        gradient itself (cast once more to the logits' dtype for
        half-precision logits); second derivatives, batched gradients,
        ``torch.func`` transforms and forward-mode AD run through it as
        through the cross-entropy. Label smoothing keeps the cross-entropy
        for the loss and adds a no-grad pass of the same NLL, which is also
        evaluation's (``with_ce=False``) only pass. The accuracy is an
        argmax."""
        targets = targets.to(logits.device)
        valid = valid.to(logits.device)
        n = int(valid.sum())
        if n == 0:  # an empty sum keeps the graph and stays finite whatever the logits hold
            return logits.reshape(-1)[:0].sum(), 0.0, 0, 0
        # Every position scored: a view, no (n, V) copy. Logits or targets whose shape does not fit the mask fall
        # through to the indexing, which refuses them.
        if n == valid.numel() and logits.shape[:-1] == valid.shape == targets.shape:
            flat, chosen = logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)
        else:
            flat, chosen = logits[valid], targets[valid]  # (n, V): unscored rows stay out of the softmax
        if with_ce and not self.smoothing:
            # The NLL's own formula, not cross_entropy: on a CPU, its float32
            # kernel loses precision on confident tokens, and under MPS
            # autocast it runs log_softmax in half precision.
            per_token = _TokenNLL.apply(flat, chosen)[0]
            ce = per_token.sum()
        else:
            ce = (
                torch.nn.functional.cross_entropy(flat, chosen, reduction="sum", label_smoothing=self.smoothing)
                if with_ce
                else flat.reshape(-1)[:0].sum()
            )
            with torch.no_grad():
                per_token = _token_nll(flat.detach(), chosen)[1]
        with torch.no_grad():
            # Per-token NLL in (at least) float32 — no full-vocabulary
            # float64 copy — summed in float64.
            nll = float(per_token.detach().cpu().double().sum())  # MPS has no float64
            correct = int((flat.detach().argmax(dim=-1) == chosen).sum())
        return ce, nll, correct, n

    # ---------- training and evaluation ----------

    def z_sum(self, logits: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """The z-loss sum ``sum_t logsumexp(logits_t) ** 2`` over the valid
        positions (differentiable). Half-precision logits are widened to
        float32 first; float32 and float64 logits are used as they are.
        Cost: one ``(n, V)`` copy of the scored rows."""
        rows = full_precision(logits[valid.to(logits.device)])
        return torch.logsumexp(rows, dim=-1).pow(2).sum()

    def objective(self, *, nonfinite: str = "fail") -> CausalLMObjective:
        return CausalLMObjective(self, nonfinite=nonfinite)

    def eval_step(self) -> CausalLMEval:
        return CausalLMEval(self)


def _record(
    *, loss: Optional[float], nll: float, correct: int, n: int, with_perplexity: bool, z_loss: Optional[float] = None
) -> Any:
    from .nn.params.nn_evaluation_data_point import NNEvaluationDataPoint

    if n == 0:  # every position masked: unavailable, never a fabricated value
        return NNEvaluationDataPoint(kind=KIND, count=0, status="empty")
    mean = nll / n
    metrics = {"nll": mean, "token_accuracy": correct / n}
    if with_perplexity:
        metrics["perplexity"] = perplexity(mean)  # type: ignore[assignment]
    if z_loss is not None:  # FEAT-158: the unweighted per-token z-loss, only when the task sets z_loss
        metrics["z_loss"] = z_loss
    return NNEvaluationDataPoint(loss=loss, kind=KIND, count=n, status="ok", metrics=metrics)


_EXTRA_METRICS_REFUSAL = (
    "extra_metrics (y_true, y_pred callables) do not apply to the causal-LM task; its records carry "
    "nll, perplexity and token_accuracy — compute anything else in your own eval_step_fn"
)


class CausalLMObjective(Objective):
    """The task's training objective (see :meth:`CausalLMTask.objective`):
    a ``"token_ce"`` term per microbatch — the cross-entropy sum over valid
    positions (smoothed when the task smooths) over the valid count. Its
    record's ``loss`` is that microbatch's term value and ``metrics`` its
    unsmoothed ``nll`` and ``token_accuracy``. Checkpointed as component
    ``"lm.causal_task"``: the task configuration and the valid tokens the
    run's objective has scored (counted from 0 for each fresh run, restored
    on a stateful resume; a window the engine then skips — a non-finite
    loss, an AMP overflow — is still counted). Pass a fresh objective to a
    ``weights_only`` resume: it restores no component state, so a reused
    instance keeps its own count. With ``task.z_loss > 0`` a second term
    ``"z_loss"`` (the :meth:`CausalLMTask.z_sum` over the valid count, weighted
    by ``z_loss``) is added, the record's ``loss`` is the weighted total and
    ``metrics["z_loss"]`` the unweighted per-token z-loss."""

    def __init__(self, task: CausalLMTask, *, nonfinite: str = "fail") -> None:
        super().__init__(nonfinite=nonfinite)
        if not isinstance(task, CausalLMTask):
            raise LMTaskError(f"a CausalLMTask is needed, got {type(task).__name__}")
        self.task = task
        self.tokens = 0  # valid target tokens scored in this run (restored on resume)

    def check_run(
        self, model: Any, *, optimizers: Mapping[str, torch.optim.Optimizer], callbacks: Sequence[Any]
    ) -> None:
        """Refuse, before any run is reserved, a net that sees the token it
        predicts (``NNTransformerParams(causal=False)``)."""
        _refuse_bidirectional(model)

    def spec(self) -> dict[str, Any]:
        """The task's state (its vocabulary, alignment and smoothing): part of the run id (FIX-161)."""
        return {"task": self.task.state()}

    def __call__(self, ctx: ObjectiveContext) -> ObjectiveResult:
        _refuse_extra_metrics(ctx, error=LMTaskError, message=_EXTRA_METRICS_REFUSAL)
        if ctx.epoch_idx == 0 and ctx.batch_idx == 0:
            self.tokens = 0  # a fresh run (a resume starts at a later epoch, its count restored)
        model = ctx.model
        model.net.train()
        inputs, targets, loss_mask = self.task.split(ctx.batch)
        valid = self.task.valid(targets, loss_mask)
        logits = self.task.logits(model, inputs, targets)
        ce, nll, correct, n = self.task.token_sums(logits, targets, valid)
        term = LossTerm("token_ce", ce, n)
        self.tokens += n
        if not self.task.z_loss:
            record = _record(loss=term.value, nll=nll, correct=correct, n=n, with_perplexity=False)
            return ObjectiveResult((term,), record)
        z_term = LossTerm("z_loss", self.task.z_sum(logits, valid), n, weight=self.task.z_loss)
        result = ObjectiveResult((term, z_term))
        record = _record(loss=result.loss(), nll=nll, correct=correct, n=n, with_perplexity=False, z_loss=z_term.value)
        return ObjectiveResult((term, z_term), record)

    # ---------- component state (FEAT-005) ----------

    def component_spec(self) -> ComponentSpec:
        return ComponentSpec("lm.causal_task", version=1)

    def component_state(self) -> dict[str, Any]:
        return {"task": self.task.state(), "tokens": self.tokens}

    def check_component_state(self, state: Mapping[str, Any], *, version: int) -> list[str]:
        saved = state.get("task") if isinstance(state, Mapping) else None
        if saved != self.task.state():
            changed = sorted(
                key
                for key in set(saved or {}) | set(self.task.state())
                if (saved or {}).get(key) != self.task.state().get(key)
            )
            return [
                f"the causal-LM task changed since the checkpoint ({', '.join(changed)}): {saved} -> {self.task.state()}"
            ]
        tokens = state.get("tokens")
        if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
            return [f"the checkpoint's causal-LM token count is not a non-negative integer: {tokens!r}"]
        return []

    def load_component_state(self, state: Mapping[str, Any], *, version: int) -> None:
        self.tokens = int(state["tokens"])


class CausalLMEval:
    """The task's ``eval_step_fn`` (see :meth:`CausalLMTask.eval_step`):
    total valid-token NLL over the valid-token count for the whole
    validation loader, its perplexity and token accuracy. The model runs in
    eval mode and every submodule's training flag is restored."""

    def __init__(self, task: CausalLMTask) -> None:
        if not isinstance(task, CausalLMTask):
            raise LMTaskError(f"a CausalLMTask is needed, got {type(task).__name__}")
        self.task = task

    def __call__(self, ctx: Any) -> Any:
        from .utils import _capture_training_modes, _restore_training_modes

        _refuse_extra_metrics(ctx, error=LMTaskError, message=_EXTRA_METRICS_REFUSAL)
        model = ctx.model
        modes = _capture_training_modes(model.net)
        total_nll, total_correct, total, batches = 0.0, 0, 0, 0
        total_z = 0.0
        try:
            model.net.eval()
            with torch.no_grad():
                for batch in ctx.val_loader:
                    batches += 1
                    inputs, targets, loss_mask = self.task.split(batch)
                    valid = self.task.valid(targets, loss_mask)
                    logits = self.task.logits(model, inputs, targets)
                    _, nll, correct, n = self.task.token_sums(logits, targets, valid, with_ce=False)
                    if self.task.z_loss:
                        total_z += float(self.task.z_sum(logits, valid))
                    total_nll += nll
                    total_correct += correct
                    total += n
        finally:
            _restore_training_modes(modes)
        if batches == 0:
            raise LMTaskError("the validation loader yielded no batches")
        mean = total_nll / total if total else None
        z_loss = total_z / total if self.task.z_loss and total else None
        return _record(loss=mean, nll=total_nll, correct=total_correct, n=total, with_perplexity=True, z_loss=z_loss)
