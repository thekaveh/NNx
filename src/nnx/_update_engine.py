"""The shared optimizer-update engine behind objective training (FEAT-004).

An *objective* (``nnx.objectives``) returns loss **terms** — a numerator
plus, for a normalized term, the explicit number of samples it sums over —
for each microbatch. This engine owns everything after that:

1. per microbatch, every term's numerator is back-propagated into its own
   gradient buffer, in place (numerators are sums, so buffers add across
   microbatches). A window of one microbatch — the default — needs no
   buffers: its weighted, normalized loss is back-propagated once. Terms
   with weight ``0`` are never back-propagated, and only optimizer-owned
   parameters that require gradients *now* are differentiated, so freezing
   or unfreezing parameters the optimizers hold (gradual unfreezing) just
   works; an optimizer built with ``param_groups`` leaves out parameters
   frozen at build time, and unfreezing those later trains nothing;
2. at the end of an update window (``accumulate_grad_batches`` microbatches,
   or fewer at the epoch's end) each normalized term is divided by its
   window-total denominator, summed terms are left as totals, and the
   weighted combination becomes the parameters' gradients — exactly the
   gradient of the full-window loss, whatever the microbatch sizes or
   masks. The combination is built in place in the buffers, which are
   released before any optimizer steps: a window peaks at one buffer set per
   term (#576). Only a term with a nonzero weight and samples (a summed
   term, or a normalized one with a positive denominator) trains: a window
   without one — every term masked, or every term of weight ``0`` — takes no
   update. A normalized term with no samples (denominator ``0``) adds
   nothing, so it may share a window with the same term summed (a
   sum-reduction ``TaskSpec`` loss over a valid and an all-masked
   microbatch);
3. mixed precision: ``unscale`` → gradient clipping → ``step`` →
   ``update``, in that order (the objective's forward already ran under
   autocast);
4. a *committed-update* event fires for every named optimizer once per
   committed window — never for a microbatch, a window with no trainable
   term or a skipped step. An optimizer whose parameters got no gradient in
   the window (frozen during a warm-up, say) is not stepped or unscaled, but it
   still counts the committed window, so every optimizer's update clock
   advances together. Before
   the events are delivered, the objective's own ``after_update`` hook runs
   once per committed update, after the window's step — a JEPA
   objective advances its EMA target there (FEAT-040).

Non-finite losses or gradients follow a declared policy: ``"fail"`` raises
``FloatingPointError`` before anything is stepped; ``"skip"`` drops the
window's gradients and takes no update. An AMP ``GradScaler`` skipping a
step (inf / NaN gradients while it calibrates its scale) is always a quiet
skip. The committed-update counters are checkpointed component state
(``nnx.update_engine``, FEAT-005), so they continue across a stateful
resume. Internal; ``nnx.objectives`` is the public surface.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Any, Optional, cast

import torch

from ._warnings import _warn_at_user_frame

NONFINITE_POLICIES = ("fail", "skip")
REDUCTIONS = ("mean", "sum")


def warn_unowned_trainables(net: torch.nn.Module, optimizers: Iterable[torch.optim.Optimizer], warned: set) -> None:
    """Warn once per run about parameters that require gradients but that no
    optimizer owns (unfrozen after an optimizer built with ``param_groups``
    left them out): they would silently never train."""
    owned = {id(p) for optimizer in optimizers for group in optimizer.param_groups for p in group["params"]}
    unowned = [name for name, p in net.named_parameters() if p.requires_grad and id(p) not in owned]
    fresh = sorted(set(unowned) - warned)
    if fresh:
        warned.update(fresh)
        _warn_at_user_frame(  # attributed to the caller's train(), not NNx
            f"parameters {fresh[:5]} require gradients but no optimizer owns them, so they never train: "
            "param_groups left them out (frozen at build time, or unmatched by a strict Trainer's specs)",
            RuntimeWarning,
        )


def read_numerators(terms: Sequence[Any]) -> None:
    """Read every unread ``LossTerm`` numerator in ``terms`` from its device
    in one transfer per (device, dtype), and cache each value on its term
    as ``_numerator_value`` (FEAT-151). The values equal ``float()`` of each
    numerator bit for bit: the stack keeps the dtype, and ``tolist()``
    converts each element exactly as ``float()`` does."""
    groups: dict[tuple[torch.device, torch.dtype], list[Any]] = {}
    for term in terms:
        if "_numerator_value" not in term.__dict__:
            numerator = term.numerator
            groups.setdefault((numerator.device, numerator.dtype), []).append(term)
    for group in groups.values():
        values = torch.stack([term.numerator.detach().reshape(()) for term in group]).tolist()
        for term, value in zip(group, values, strict=True):
            term.__dict__["_numerator_value"] = float(value)


def check_nonfinite_policy(nonfinite: str) -> str:
    """Validate a non-finite policy (shared by the engine and objectives)."""
    if nonfinite not in NONFINITE_POLICIES:
        raise ValueError(f"nonfinite policy must be 'fail' or 'skip', got {nonfinite!r}")
    return nonfinite


@dataclass(frozen=True)
class UpdateEvent:
    """One committed optimizer update (detached values only).

    Attributes:
        optimizer: the optimizer that stepped (``"default"`` for
            ``NNModel.train``; the name for ``Trainer``).
        update_idx: this optimizer's committed updates so far (1-based).
            After a stateful resume an objective run counts on from the
            checkpoint; the default step and step functions start at 1
            again unless the resume is ``resume_epochs="planned"``.
        epoch_idx / batch_idx: where the window closed.
        microbatches: microbatches the update accumulated.
        losses: each term's window value (normalized terms divided by their
            window-total denominator); empty for an update that reports no
            loss terms (the default step and step functions).
        loss: the weighted total, or ``None`` for an update that reports no
            loss terms.
    """

    optimizer: str
    update_idx: int
    epoch_idx: int
    batch_idx: int
    microbatches: int
    losses: Mapping[str, float]
    loss: Optional[float]


@dataclass
class _TermWindow:
    reduction: str
    weight: float
    numerator: float = 0.0
    denominator: float = 0.0
    grads: list[Optional[torch.Tensor]] = field(default_factory=list)  # per parameter, allocated on first use

    @property
    def trains(self) -> bool:
        """Whether the window so far gives this term a trainable value."""
        return trains(self.reduction, self.weight, self.denominator)


class UpdateEngine:
    """Accumulates objective terms per microbatch and commits one update
    per window. See the module docstring for the contract."""

    def __init__(
        self,
        *,
        optimizers: Mapping[str, torch.optim.Optimizer],
        scaler: Any = None,
        clip_norms: Optional[Mapping[str, Optional[float]]] = None,
        nonfinite: str = "fail",
        autocast: Optional[Callable[[], AbstractContextManager[Any]]] = None,
        listeners: Iterable[Callable[[UpdateEvent], None]] = (),
        commit_hooks: Iterable[Callable[[tuple[UpdateEvent, ...]], None]] = (),
        precision: Any = None,
    ) -> None:
        check_nonfinite_policy(nonfinite)
        if not optimizers:
            raise ValueError("UpdateEngine needs at least one optimizer")
        self.optimizers = dict(optimizers)
        self.scaler = scaler
        self.clip_norms = dict(clip_norms or {})
        self.nonfinite = nonfinite
        self._autocast = autocast
        # The run's ResolvedPrecision (FEAT-028), handed to every objective.
        self.precision = precision
        self.listeners: list[Callable[[UpdateEvent], None]] = list(listeners)
        # Called once per committed update with its events (one per named
        # optimizer), after the window's step and before the listeners.
        self.commit_hooks: list[Callable[[tuple[UpdateEvent, ...]], None]] = list(commit_hooks)
        # Every optimizer's parameters, each once, in a stable order; which of
        # them require gradients is decided per microbatch (freezing).
        index: dict[int, int] = {}
        self._params: list[torch.nn.Parameter] = []
        self._owner: dict[str, list[int]] = {}
        for name, optimizer in self.optimizers.items():
            owned: list[int] = []
            for group in optimizer.param_groups:
                for param in group["params"]:
                    if id(param) not in index:
                        index[id(param)] = len(self._params)
                        self._params.append(param)
                    owned.append(index[id(param)])
            self._owner[name] = owned
        if scaler is not None:
            check_scaler_ownership(self.optimizers)
        # One update clock: every named optimizer counts every committed
        # window, so each one's update_idx is the commit count.
        self.commits = 0
        self.skipped = 0
        self._reset_window()

    # ---------- window state ----------

    def _reset_window(self) -> None:
        self._terms: dict[str, _TermWindow] = {}
        self._microbatches = 0
        self._nonfinite_window = False
        self._trains = False  # a term with a nonzero weight and samples was seen
        # A one-microbatch window's combined gradients (one backward pass).
        self._fused: Optional[list[Optional[torch.Tensor]]] = None
        # The window gathers its gradients out of place, as before #576 (see _backward).
        self._out_of_place = False

    #: Whether the last :meth:`commit` dropped its window under the
    #: non-finite policy (a non-finite term or non-finite gradients).
    dropped_nonfinite: bool = False

    def autocast(self) -> AbstractContextManager[Any]:
        """The context the objective's forward runs in (mixed precision
        when enabled, a no-op otherwise)."""
        return self._autocast() if self._autocast is not None else contextlib.nullcontext()

    # ---------- per microbatch ----------

    def accumulate(self, terms: Sequence[Any], *, closes_window: bool = False) -> None:
        """Back-propagate one microbatch's terms into the window.
        ``closes_window`` announces that :meth:`commit` follows this
        microbatch: a window of just this microbatch then takes one backward
        pass through its combined loss instead of one per term."""
        if self._fused is not None:
            raise RuntimeError("accumulate(closes_window=True) must be followed by commit() before more microbatches")
        _check_terms(terms, self._terms)
        single = closes_window and not self._microbatches
        self._microbatches += 1
        live: list[Any] = []
        detached: list[str] = []  # weighted, unmasked terms no gradient can flow through
        read_numerators(terms)  # one host sync per microbatch, cached on the terms (FEAT-151)
        for term in terms:
            value = term._numerator_value
            if not math.isfinite(value):
                if self.nonfinite == "fail":
                    raise FloatingPointError(
                        f"non-finite loss term {term.name!r} ({value!r}); nothing was stepped. Check the learning "
                        "rate, the objective's inputs, or pass nonfinite='skip' to drop such windows"
                    )
                self._nonfinite_window = True
            window = self._terms.setdefault(term.name, _TermWindow(term.reduction, term.weight))
            if term.reduction != window.reduction:
                # A summed term and a no-sample normalized one (_check_terms):
                # the normalized side adds nothing, its numerator included.
                if term.reduction == "mean":
                    continue
                window.reduction, window.numerator = "sum", 0.0
            window.numerator += value
            if term.reduction == "mean":
                window.denominator += float(term.denominator)
            if trains(term.reduction, term.weight, term.denominator):
                self._trains = True
                if term.numerator.requires_grad:
                    live.append(term)
                else:
                    detached.append(term.name)
        if self._nonfinite_window:
            return  # the window is dropped at commit; no gradient work
        active = [j for j, param in enumerate(self._params) if param.requires_grad]
        if not live and detached and active and torch.is_grad_enabled():
            # Nothing would train, yet the window would count as a committed
            # update (clocks, schedulers, listeners): refuse instead.
            raise ValueError(
                f"loss term(s) {detached} carry no gradient (numerator.requires_grad is False): a LossTerm's "
                "numerator must be a differentiable tensor (not detached, not computed under no_grad)"
            )
        if not live or not active:
            return
        if single:
            # The window's loss is known now: Σ weight · numerator / denominator.
            combined = sum(term.numerator * _term_scale(term.reduction, term.weight, term.denominator) for term in live)
            fused: list[Optional[torch.Tensor]] = [None] * len(self._params)
            self._backward(cast(torch.Tensor, combined), active, fused, retain_graph=False)
            self._fused = fused
            return
        for i, term in enumerate(live):
            window = self._terms[term.name]
            if not window.grads:
                window.grads = [None] * len(self._params)
            self._backward(term.numerator, active, window.grads, retain_graph=i < len(live) - 1)

    def _backward(
        self, loss: torch.Tensor, active: list[int], grads: list[Optional[torch.Tensor]], *, retain_graph: bool
    ) -> None:
        """Back-propagate ``loss`` (scaled for AMP) into ``grads``, one buffer
        per parameter (``None`` until a gradient arrives; a frozen or unused
        parameter's is left alone). Each active parameter's ``.grad`` holds
        its buffer during the pass, so autograd adds into it in place: no
        second gradient set beside the buffers (#576). ``.grad`` is empty
        again afterwards; the engine owns it until :meth:`commit`.

        The rest of the window gathers its gradients out of place instead,
        with ``torch.autograd.grad`` as before #576, once a parameter has a
        post-accumulate-grad hook (the in-place pass would run it on a term
        buffer, and it could change the update) or refuses its buffer (its
        dtype, device or shape changed mid-window)."""
        if self.scaler is not None:
            loss = self.scaler.scale(loss)
        params = [self._params[j] for j in active]
        if not self._out_of_place and any(param._post_accumulate_grad_hooks for param in params):
            self._out_of_place = True
        if not self._out_of_place:
            assigned = 0
            try:
                for j, param in zip(active, params, strict=True):
                    param.grad = grads[j]
                    assigned += 1
                torch.autograd.backward(loss, inputs=params, retain_graph=retain_graph)
                return
            except RuntimeError:
                if assigned == len(params):
                    raise  # the backward pass failed
                self._out_of_place = True  # a refused buffer
            finally:
                for j, param in zip(active[:assigned], params[:assigned], strict=True):
                    grads[j] = param.grad
                    param.grad = None
        fresh = torch.autograd.grad(loss, params, retain_graph=retain_graph, allow_unused=True)
        for j, grad in zip(active, fresh, strict=True):
            if grad is not None:
                previous = grads[j]
                grads[j] = grad.detach() if previous is None else previous + grad.detach()

    # ---------- per window ----------

    def window_values(self) -> tuple[dict[str, float], float]:
        """Each term's window value and the weighted total (for records); a
        weight-0 term is reported but adds nothing to the total."""
        values: dict[str, float] = {}
        total = 0.0
        for name, window in self._terms.items():
            if window.reduction == "sum":
                value = window.numerator
            elif window.denominator:
                value = window.numerator / window.denominator
            else:
                continue  # every sample of this term was masked
            values[name] = value
            total += window.weight * value
        return values, total

    def running_loss(self) -> Optional[float]:
        """The open window's weighted loss so far over its trainable terms
        (``None`` before any of them has a sample): what a microbatch with
        no loss of its own records, as the default step's running mean."""
        values, total = self.window_values()
        return total if any(self._terms[name].trains for name in values) else None

    def commit(self, *, epoch_idx: int, batch_idx: int) -> tuple[UpdateEvent, ...]:
        """Close the window: combine, (unscale), clip, step. Returns one
        event per named optimizer for a committed window (none when the
        window was empty, had no trainable term — every term masked or of
        weight 0 — was non-finite or skipped by the scaler);
        an optimizer without gradients is not stepped but still counts."""
        self.dropped_nonfinite = False
        try:
            if not self._microbatches:
                return ()
            if self._nonfinite_window:
                self.skipped += 1
                self.dropped_nonfinite = True
                return ()
            if not self._trains:
                return ()  # every term masked or of weight 0: nothing to learn from
            values, total = self.window_values()
            self._assign_gradients()
            scaled: list[torch.optim.Optimizer] = []
            if self.scaler is not None:
                # The scaler sees only optimizers holding a gradient this window
                # (a frozen or unused one has nothing to unscale, and GradScaler
                # refuses to step an optimizer it never checked).
                scaled = [opt for opt in self.optimizers.values() if _holds_gradient(opt)]
                for optimizer in scaled:
                    self.scaler.unscale_(optimizer)
                if not self._gradients_finite():
                    # One window, one decision: the scaler would skip only the
                    # optimizers that overflowed, so none steps (the update
                    # still backs the scale off, from what unscale_ found).
                    if scaled:
                        self.scaler.update()
                    self.skipped += 1
                    return ()
            elif not self._gradients_finite():
                if self.nonfinite == "fail":
                    raise FloatingPointError(
                        "non-finite gradients in the update window; nothing was stepped. Pass nonfinite='skip' "
                        "to drop such windows"
                    )
                self.skipped += 1
                self.dropped_nonfinite = True  # finite terms, non-finite gradients
                return ()
            for name in self.optimizers:
                norm = self.clip_norms.get(name)
                if norm is not None:
                    torch.nn.utils.clip_grad_norm_([self._params[i] for i in self._owner[name]], norm)
            if self.scaler is not None and scaled:
                # A backstop: a scaler that skips for its own reasons.
                if not scaler_step(self.scaler, scaled):
                    self.skipped += 1  # the scaler found inf/NaN gradients and skipped the step
                    return ()
            elif self.scaler is None:
                # As on the scaler path: an optimizer without gradients this
                # window is not stepped (its hooks and per-call state stay put).
                for optimizer in self.optimizers.values():
                    if _holds_gradient(optimizer):
                        optimizer.step()
            self.commits += 1
            events = []
            for name in self.optimizers:
                events.append(
                    UpdateEvent(
                        optimizer=name,
                        update_idx=self.commits,
                        epoch_idx=epoch_idx,
                        batch_idx=batch_idx,
                        microbatches=self._microbatches,
                        losses=dict(values),
                        loss=total,
                    )
                )
            committed = tuple(events)
            for hook in self.commit_hooks:
                hook(committed)
            # Listener by listener, each over the whole commit: a later
            # listener (a scheduler clock) acts only after an earlier one (the
            # callbacks) has seen every optimizer's event (FEAT-014).
            for listener in self.listeners:
                for event in committed:
                    listener(event)
            return committed
        finally:
            for param in self._params:
                param.grad = None
            self._reset_window()

    def _assign_gradients(self) -> None:
        """Each trained parameter's gradient: the weighted sum of its term
        buffers, built in place in the first one (the same operations, in
        the same order, as out of place). Every buffer is released here,
        before any optimizer steps, so the update holds one gradient set
        (#576). An out-of-place window sums out of place: its buffers may
        share memory, as ``torch.autograd.grad``'s gradients can. In place,
        each term's buffers are scaled first, with one multi-tensor multiply
        per device and dtype (FEAT-147)."""
        if self._fused is None and not self._out_of_place:
            for window in self._terms.values():
                if not window.grads:
                    continue
                buffers = [
                    grad
                    for grad, param in zip(window.grads, self._params, strict=True)
                    if grad is not None and param.requires_grad
                ]
                if buffers:
                    scale_in_place(buffers, _term_scale(window.reduction, window.weight, window.denominator))
        for j, param in enumerate(self._params):
            combined: Optional[torch.Tensor] = None
            if self._fused is not None:
                combined, self._fused[j] = self._fused[j], None
            else:
                for window in self._terms.values():
                    grad = window.grads[j] if window.grads else None
                    if grad is None:
                        continue
                    window.grads[j] = None
                    if not param.requires_grad:
                        continue
                    if self._out_of_place:
                        contribution = grad * _term_scale(window.reduction, window.weight, window.denominator)
                    else:
                        contribution = grad  # scaled in place above
                    if combined is None:
                        combined = contribution
                    elif not self._out_of_place and _alike(combined, contribution):
                        combined.add_(contribution)
                    else:
                        # Unlike buffers (the parameter's dtype, device or shape changed mid-window)
                        # promote as before.
                        combined = combined + contribution
            # A parameter frozen since it was differentiated is not updated.
            param.grad = combined if param.requires_grad else None

    def _gradients_finite(self) -> bool:
        return gradients_finite(self._params)

    # ---------- checkpointable component (FEAT-005) ----------

    def component_spec(self) -> Any:
        from .components import ComponentSpec

        return ComponentSpec("nnx.update_engine", version=1, required=False)

    def component_state(self) -> dict[str, Any]:
        # Per-name counts stay in the saved state (every one equals
        # ``commits``): released NNx requires the mapping to load it.
        counts = {name: self.commits for name in self.optimizers}
        return {"commits": self.commits, "skipped": self.skipped, "update_counts": counts}

    def check_component_state(self, state: Mapping[str, Any], *, version: int) -> list[str]:
        counts = state.get("update_counts")
        values = [state.get("commits"), state.get("skipped"), *(counts.values() if isinstance(counts, Mapping) else ())]
        if not isinstance(counts, Mapping) or not all(_is_count(value) for value in values):
            return [f"malformed update counters {dict(state)!r}"]
        if any(value != state["commits"] for value in counts.values()):
            return [f"per-optimizer update counts {dict(counts)!r} disagree with commits={state['commits']!r}"]
        return []

    def load_component_state(self, state: Mapping[str, Any], *, version: int) -> None:
        self.commits = int(state["commits"])
        self.skipped = int(state["skipped"])


def scaler_step(scaler: Any, optimizers: Iterable[torch.optim.Optimizer], *, judge: bool = True) -> bool:
    """``scaler.step`` every optimizer, then ``update``; whether the update
    was committed. A lowered scale means the scaler found inf/NaN gradients
    and skipped the step (a fused optimizer included) — shared by the
    engine and ``default_train_step``, so both agree on what a committed
    update is (FEAT-004 / FEAT-014). ``judge=False`` (nothing needs the
    answer) skips reading the scale and its host syncs, and returns
    ``True``."""
    scale_before = float(scaler.get_scale()) if judge else None
    for optimizer in optimizers:
        scaler.step(optimizer)
    scaler.update()
    return scale_before is None or float(scaler.get_scale()) >= scale_before


def _holds_gradient(optimizer: torch.optim.Optimizer) -> bool:
    return any(param.grad is not None for group in optimizer.param_groups for param in group["params"])


def check_scaler_ownership(
    optimizers: Mapping[str, torch.optim.Optimizer],
    *,
    consequence: str = "which an fp16 loss scaler would unscale twice",
) -> None:
    """Refuse optimizers sharing a parameter: a loss scaler unscales per
    optimizer (FEAT-028), and an objective's committed window steps every
    optimizer, so a shared parameter would be unscaled / stepped twice."""
    owners: dict[int, str] = {}
    for name, optimizer in optimizers.items():
        for group in optimizer.param_groups:
            for param in group["params"]:
                first = owners.setdefault(id(param), name)
                if first != name:
                    raise ValueError(
                        f"optimizers {first!r} and {name!r} share a parameter, {consequence}; "
                        "give each parameter to one optimizer (non-overlapping param_groups)"
                    )


# The dtypes whose ``torch._foreach_mul_`` products equal one ``mul_`` each,
# bit for bit: on CPU, half and bfloat16 foreach round the scalar to the
# tensor's dtype first, which ``mul_`` does not.
_FOREACH_SCALE_DTYPES = (torch.float32, torch.float64)


def scale_in_place(tensors: Iterable[torch.Tensor], factor: float) -> None:
    """Multiply each tensor by ``factor`` in place, with exactly the products
    one ``mul_`` each gives: one ``torch._foreach_mul_`` per device and dtype
    for dense float32 / float64 tensors, ``mul_`` for any other (FEAT-147).
    A factor of exactly 1 changes nothing, so nothing runs."""
    if factor == 1.0:
        return
    groups: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
    for tensor in tensors:
        if tensor.dtype in _FOREACH_SCALE_DTYPES and tensor.layout == torch.strided:
            groups.setdefault((tensor.device, tensor.dtype), []).append(tensor)
        else:
            tensor.mul_(factor)
    for group in groups.values():
        torch._foreach_mul_(group, factor)


def gradients_finite(params: Iterable[torch.Tensor]) -> bool:
    """Whether every gradient is finite — reduced on each device, one host
    sync per device (shared by the engine and the default step). A sparse
    gradient is judged by its stored values."""
    by_device: dict[torch.device, list[torch.Tensor]] = {}
    for param in params:
        grad = param.grad
        if grad is None:
            continue
        values = grad._values() if grad.is_sparse else grad
        if values.numel():  # an empty gradient holds nothing non-finite
            by_device.setdefault(values.device, []).append(values)
    for grads in by_device.values():
        # Max-abs norms: inf / nan exactly when an element is, and never an
        # overflow of finite values; a few multi-tensor kernels per device.
        norms = torch._foreach_norm(grads, float("inf"))
        if not bool(torch.isfinite(torch.stack(norms)).all()):
            return False
    return True


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def trains(reduction: str, weight: float, denominator: Optional[float]) -> bool:
    """Whether a term trains: a nonzero weight and samples (a summed term,
    or a normalized one with a positive denominator). Shared by the commit
    gate, the records and the whole-epoch loss."""
    return bool(weight) and (reduction == "sum" or bool(denominator))


def _alike(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether ``a.add_(b)`` computes ``a + b``: the same dtype, device and shape."""
    return a.dtype == b.dtype and a.device == b.device and a.shape == b.shape


def _term_scale(reduction: str, weight: float, denominator: Optional[float]) -> float:
    """A term's factor in the window loss: ``weight / denominator`` for a
    normalized term, ``weight`` for a summed one."""
    if reduction == "sum":
        return weight
    assert denominator, "a normalized term contributes only with a positive denominator"
    return weight / denominator


def _check_terms(terms: Sequence[Any], window: Mapping[str, _TermWindow]) -> None:
    """Names are unique per microbatch; a name keeps its reduction and
    weight for the whole window (summed and normalized terms never mix —
    except a normalized term with no samples so far, which adds nothing:
    a sum-reduction task loss's all-masked microbatch)."""
    names = [term.name for term in terms]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"objective returned duplicate loss terms: {', '.join(duplicates)}")
    if not terms:
        raise ValueError("objective returned no loss terms")
    for term in terms:
        existing = window.get(term.name)
        if existing is None:
            continue
        if existing.reduction != term.reduction and not _no_samples(existing, term):
            raise ValueError(
                f"loss term {term.name!r} mixes {existing.reduction!r} and {term.reduction!r} reductions within one "
                "update window; a term is either summed or normalized by an explicit denominator"
            )
        if existing.weight != term.weight:
            raise ValueError(f"loss term {term.name!r} changes its weight within one update window")


def _no_samples(window: _TermWindow, term: Any) -> bool:
    """Whether the normalized side of a summed / normalized pair has no
    samples (denominator 0 so far): it adds nothing to the summed total."""
    if term.reduction == "mean":
        return not term.denominator
    return not window.denominator
