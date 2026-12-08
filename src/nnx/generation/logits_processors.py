"""Logits processors for autoregressive sampling.

Each processor takes the current logits tensor (shape ``(batch, vocab)``)
plus the token history so far and returns an adjusted logits tensor of
the same shape. Every built-in processor works row by row, so one call adjusts a whole batch. The history is one ``list[int]`` shared by every row (what ``GenerativeNNModel.generate`` passes) or a ``(batch, T)`` integer tensor with one history per row, where entries below 0 are padding (:data:`TokenHistory`). Composing them into a chain — apply_chain — gives the
classic repetition-penalty / top-k / top-p / temperature decoding setup
without coupling sampling logic into the model (see LogitsChain for the
canonical composition order).
"""

from __future__ import annotations

from typing import Protocol, Union

import torch

from .._validation import require_count, require_finite_real, shown

TokenHistory = Union[list[int], torch.Tensor]
"""The token history a processor receives: one ``list[int]`` shared by every
row of the logits, or a ``(rows, T)`` integer tensor with one history per
row, padded with negative entries (which name no token)."""


class LogitsProcessor(Protocol):
    """Callable protocol: ``logits, token_history -> adjusted_logits``.

    ``token_history`` is a :data:`TokenHistory`: a flat list of int token ids shared by every row
    (``GenerativeNNModel.generate`` passes the prompt and the ids generated so far), or a ``(rows, T)``
    integer tensor with one history per logits row, padded with negative entries. Processors that don't
    care about history (temperature, top-k, top-p) simply ignore the arg. NNx's own decoding loops pass a
    list to custom processors.
    """

    def __call__(self, logits: torch.Tensor, token_history: TokenHistory) -> torch.Tensor: ...


class TemperatureScaling:
    """Divide logits by ``temperature`` before sampling.

    ``temperature == 0`` is a special case: the chain reduces to greedy
    decoding (argmax). We map argmax positions to +inf and others to
    -inf so the downstream sampler picks deterministically without
    branching on the temperature value.

    ``temperature == 1`` returns ``logits`` itself and ``temperature > 1``
    returns ``logits / temperature`` in their own dtype: dividing by
    ``T >= 1`` cannot overflow. Only ``0 < T < 1`` upcasts half-precision
    logits to float32 and guards against overflow.
    """

    def __init__(self, temperature: float):
        # A bool, NaN, ±inf or an integer too large for a float (10**400) is
        # refused by name; generate(temperature=) builds this processor.
        self.temperature = require_finite_real(
            temperature,
            "temperature",
            owner="TemperatureScaling",
            minimum=0,
            domain_message=f"temperature must be a finite number >= 0, got {shown(temperature, real=True)}",
        )

    def __call__(self, logits: torch.Tensor, token_history: TokenHistory) -> torch.Tensor:
        if self.temperature == 0.0:
            out = torch.full_like(logits, float("-inf"))
            argmax = logits.argmax(dim=-1, keepdim=True)
            out.scatter_(dim=-1, index=argmax, value=float("inf"))
            return out
        # |x / T| <= |x| for T >= 1, so the guard below can never fire: skip
        # it, its upcast and its two tensor-to-bool syncs (default generate()).
        if self.temperature == 1.0:
            return logits
        if self.temperature > 1.0:
            return logits / self.temperature
        if logits.dtype in (torch.float16, torch.bfloat16):
            # A small T overflows half-precision logits to +inf, which the
            # sampler reads as the greedy marker (the first +inf, not the argmax).
            logits = logits.float()
        scaled = logits / self.temperature
        finite = torch.isfinite(logits)
        # Per row: an overflow in one row of a batch leaves the others alone.
        overflowed = (torch.isposinf(scaled) & finite).any(dim=-1)
        emptied = finite.any(dim=-1) & ~torch.isfinite(scaled).any(dim=-1)
        greedy_rows = overflowed | emptied
        if not bool(greedy_rows.any()):
            return scaled
        # Even fp32 overflows for a tiny T: several +inf would read as
        # the greedy marker and resolve to the first, and a row left
        # all -inf samples token 0, not the argmax. (A very negative
        # logit that underflows to -inf had no probability anyway.)
        # Such a T is greedy in effect for that row, so mark its argmax
        # as T=0 does.
        out = torch.full_like(logits, float("-inf"))
        out.scatter_(dim=-1, index=logits.argmax(dim=-1, keepdim=True), value=float("inf"))
        return torch.where(greedy_rows.unsqueeze(-1), out, scaled)


class TopKFilter:
    """Keep only the top-k logits per row; set the rest to -inf.

    -inf survives the temperature divide (still -inf) and gets mapped
    to 0 probability mass by softmax, so the order top-k → temperature
    or temperature → top-k both work; we don't enforce an ordering.
    """

    def __init__(self, top_k: int):
        # As LogitsStage.top_k: a float, bool or NaN failed mid-decode in torch.topk.
        self.top_k = require_count(top_k, "top_k", owner="TopKFilter", minimum=1)

    def __call__(self, logits: torch.Tensor, token_history: TokenHistory) -> torch.Tensor:
        k = min(self.top_k, logits.size(-1))
        topk_vals, _ = torch.topk(logits, k=k, dim=-1)
        # threshold[i] = smallest of the top-k values in row i.
        threshold = topk_vals[..., -1:].expand_as(logits)
        return torch.where(logits >= threshold, logits, torch.full_like(logits, float("-inf")))


class TopPFilter:
    """Nucleus (top-p) sampling: keep the smallest set of tokens whose
    cumulative probability exceeds ``top_p``.

    Edge case: if a single token's probability exceeds ``top_p``, only
    that token is retained. ``top_p=1.0`` keeps every token (no
    floating-point cumulative sum can exceed it by rounding).

    ``top_p`` must be a finite real number in ``(0, 1]``; a bool, a string,
    NaN or ±inf raises ``ValueError``, as an out-of-range value does.
    """

    def __init__(self, top_p: float):
        # A bool, a string, NaN or ±inf is refused by name, as TemperatureScaling
        # does; generate(top_p=) builds this processor.
        self.top_p = require_finite_real(
            top_p,
            "top_p",
            owner="TopPFilter",
            minimum=0,
            maximum=1,
            exclusive_min=True,
            domain_message=f"top_p must be in (0, 1], got {shown(top_p, real=True)}",
        )

    def __call__(self, logits: torch.Tensor, token_history: TokenHistory) -> torch.Tensor:
        if self.top_p >= 1.0:  # the whole support; a float32 cumsum can round past 1.0
            return logits
        sorted_logits, sorted_idx = torch.sort(logits, dim=-1, descending=True)
        cum_probs = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        # Tokens to remove: cum_probs strictly greater than top_p,
        # shifted by 1 so the token that pushes cum_probs over the
        # threshold is itself kept.
        sorted_remove = cum_probs > self.top_p
        sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
        sorted_remove[..., 0] = False  # always keep the top token
        # Scatter back to the original position order.
        remove = torch.zeros_like(sorted_remove)
        remove.scatter_(dim=-1, index=sorted_idx, src=sorted_remove)
        return logits.masked_fill(remove, float("-inf"))


class RepetitionPenalty:
    """Penalize previously-seen tokens (HF-style).

    For each token id ``i`` in ``token_history``:
      * if ``logits[..., i] > 0``: divide by penalty (decreases mass).
      * if ``logits[..., i] < 0``: multiply by penalty (increases
        magnitude → further decreases relative mass after softmax).

    A list history applies to every row. A ``(rows, T)`` tensor history penalizes each row by its own
    ids (negative entries are padding).

    A penalty of 1.0 is a no-op (the back-compat default).
    """

    def __init__(self, penalty: float):
        # As TemperatureScaling; generate(repetition_penalty=) builds this processor.
        self.penalty = require_finite_real(
            penalty,
            "repetition_penalty",
            owner="RepetitionPenalty",
            minimum=1,
            domain_message=f"repetition_penalty must be a finite number >= 1.0, got {shown(penalty, real=True)}",
        )

    def __call__(self, logits: torch.Tensor, token_history: TokenHistory) -> torch.Tensor:
        if isinstance(token_history, torch.Tensor):
            return self._per_row(logits, _checked_history(logits, token_history, owner="RepetitionPenalty"))
        if not token_history or self.penalty == 1.0:
            return logits
        out = logits.clone()
        # A list history is shared by every row (GenerativeNNModel.generate decodes one sequence);
        # a tensor history goes through _per_row.
        idx = torch.tensor(sorted(set(token_history)), dtype=torch.long, device=logits.device)
        # Apply penalty per-token: divide positive, multiply negative.
        selected = out[..., idx]
        positive = selected > 0
        adjusted = torch.where(positive, selected / self.penalty, selected * self.penalty)
        out[..., idx] = adjusted
        return out

    def _per_row(self, logits: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        """Penalize row ``r`` of ``logits`` at the ids in ``history[r]``."""
        if self.penalty == 1.0 or history.size(-1) == 0:
            return logits
        vocab = logits.size(-1)
        # Padding (< 0) is routed to an extra column that is dropped, so a
        # row's padding never marks token 0 as seen.
        index = torch.where(history >= 0, history, torch.full_like(history, vocab))
        seen = torch.zeros(logits.size(0), vocab + 1, dtype=torch.bool, device=logits.device)
        seen.scatter_(-1, index, True)
        seen = seen[:, :vocab]
        adjusted = torch.where(logits > 0, logits / self.penalty, logits * self.penalty)
        return torch.where(seen, adjusted, logits)


def _checked_history(logits: torch.Tensor, history: torch.Tensor, *, owner: str) -> torch.Tensor:
    """``history`` once it is a ``(rows, T)`` integer tensor matching 2-D
    ``logits`` row for row, on their device, with no id >= the vocab width."""
    if logits.dim() != 2:
        raise ValueError(
            f"{owner}: a tensor token_history needs 2-D (rows, vocab) logits, got shape {tuple(logits.shape)}"
        )
    if history.dim() != 2 or history.dtype == torch.bool or history.is_floating_point() or history.is_complex():
        raise ValueError(
            f"{owner}: a tensor token_history must be a 2-D integer tensor (rows, T), "
            f"got a {history.dim()}-D {history.dtype} tensor"
        )
    if history.size(0) != logits.size(0):
        raise ValueError(f"{owner}: token_history has {history.size(0)} rows but the logits have {logits.size(0)}")
    if history.device != logits.device:
        raise ValueError(f"{owner}: token_history is on {history.device} but the logits are on {logits.device}")
    if history.numel() and bool((history >= logits.size(-1)).any()):
        raise ValueError(f"{owner}: token_history holds a token id >= the vocabulary width {logits.size(-1)}")
    return history.long()


def apply_chain(
    logits: torch.Tensor,
    *,
    token_history: TokenHistory,
    processors: list[LogitsProcessor],
) -> torch.Tensor:
    """Apply every processor in order. No-op when ``processors`` is empty.

    A tensor ``token_history`` is checked against ``logits`` once, before any processor runs (one history
    row per logits row)."""
    if isinstance(token_history, torch.Tensor):
        _checked_history(logits, token_history, owner="apply_chain")
    for proc in processors:
        logits = proc(logits, token_history)
    return logits
