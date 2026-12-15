"""Token sampling primitives.

Single-token sampling is split out from the LogitsProcessor chain
because seeding lives here (the chain is otherwise deterministic given
its inputs). ``sample_next_token`` (one row) and ``sample_next_tokens`` (one token per row of a batch)
accept an optional ``torch.Generator`` so the caller can reproduce a generation by constructing one with the
same seed. ``sample_next_token`` is ``sample_next_tokens`` on one row.
"""

from __future__ import annotations

from typing import Optional

import torch


def sample_next_token(
    logits: torch.Tensor,
    *,
    generator: Optional[torch.Generator] = None,
) -> int:
    """Draw one token id from ``softmax(logits)``.

    Args:
        logits: shape (1, vocab) — single-sequence sample (the LM
            path's batch-1 generate scope).
        generator: optional torch.Generator for reproducible seeded
            sampling. When None, sampling uses the default RNG (still
            affected by torch.manual_seed at the call site).

    Returns:
        An int token id.
    """
    if logits.dim() != 2 or logits.size(0) != 1:
        raise ValueError(f"sample_next_token expects shape (1, vocab); got {tuple(logits.shape)}")
    return int(sample_next_tokens(logits, generator=generator)[0].item())


def sample_next_tokens(
    logits: torch.Tensor,
    *,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Draw one token id per row from ``softmax(logits)``.

    Each row is decided on its own, with the rules of
    :func:`sample_next_token`:

    * a row holding ``+inf`` (``TemperatureScaling(0)``'s greedy marker)
      takes its first ``+inf`` position;
    * a row that is all ``±inf`` (top-k / top-p left nothing finite), or
      whose softmax is NaN or sums to 0, takes ``argmax`` of its logits;
    * every other row is drawn with ``torch.multinomial`` from its softmax.

    ``torch.multinomial`` runs once for the whole batch, and only when at
    least one row is drawn, so a one-row call consumes ``generator`` exactly
    as ``sample_next_token`` does.

    Args:
        logits: shape ``(rows, vocab)`` with ``rows >= 1`` and ``vocab >= 1``.
        generator: optional ``torch.Generator`` (on the logits' device) for
            reproducible sampling; ``None`` uses the default RNG.

    Returns:
        A ``torch.long`` tensor of shape ``(rows,)`` on the logits' device.
    """
    if logits.dim() != 2 or logits.size(0) < 1 or logits.size(1) < 1:
        raise ValueError(
            f"sample_next_tokens expects shape (rows, vocab) with rows >= 1 and vocab >= 1; got {tuple(logits.shape)}"
        )
    pos_inf = torch.isposinf(logits)
    marked = pos_inf.any(dim=-1)
    first_marker = pos_inf.float().argmax(dim=-1)  # argmax returns the first +inf of a marked row
    # softmax(+inf) is NaN, so a marked row is also "degenerate" below; the
    # marker wins in the final selection.
    probs = torch.softmax(logits, dim=-1)
    total = probs.sum(dim=-1)
    degenerate = torch.isinf(logits).all(dim=-1) | ~torch.isfinite(total) | (total <= 0.0)
    drawn_rows = ~(marked | degenerate)
    fallback = logits.argmax(dim=-1)
    if bool(drawn_rows.any()):
        # Rows that are not drawn get a uniform row so multinomial accepts
        # the batch; their draw is discarded.
        safe = torch.where(drawn_rows.unsqueeze(-1), probs, torch.ones_like(probs))
        drawn = torch.multinomial(safe, num_samples=1, generator=generator).squeeze(-1)
        fallback = torch.where(drawn_rows, drawn, fallback)
    return torch.where(marked, first_marker, fallback)
