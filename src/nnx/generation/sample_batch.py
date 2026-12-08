"""SampleBatch — the token ids, masks and log-probabilities that
``GenerativeNNModel.sample`` returns."""

from __future__ import annotations

from dataclasses import dataclass

import torch

__all__ = ["SampleBatch"]


@dataclass(frozen=True, eq=False)
class SampleBatch:
    """Completions sampled for a batch of prompts, as tensors on the model's device.

    The batch has ``N = len(prompts) * num_generations`` rows, grouped by
    prompt: rows ``i * G`` to ``i * G + G - 1`` hold prompt ``i``'s ``G``
    completions (``repeat_interleave`` order, as TRL's GRPO trainer groups
    them). ``P`` is the longest prompt's length and ``C`` the number of
    decoding steps run (at most ``max_new_tokens``; fewer when every row
    stopped early).

    Attributes:
        prompt_ids: ``(N, P)`` ``torch.long``; each prompt is left-padded
            with ``pad_token_id``.
        prompt_mask: ``(N, P)`` ``torch.bool``; True at real prompt tokens.
        completion_ids: ``(N, C)`` ``torch.long``; the generated ids, then
            ``pad_token_id`` after the row's stop token.
        completion_mask: ``(N, C)`` ``torch.bool``; True at generated tokens,
            up to and including the stop token.
        logprobs: ``(N, C)`` ``torch.float32``; the log-probability of each
            generated token under the model's temperature-scaled
            distribution, ``log_softmax(logits / temperature)`` (temperature
            1 for greedy), before top-k and top-p; ``0.0`` where
            ``completion_mask`` is False.
        group_index: ``(N,)`` ``torch.long``; the index of the prompt each
            row came from.
        finished: ``(N,)`` ``torch.bool``; True for rows that emitted a stop
            token, False for rows cut at ``max_new_tokens``.
    """

    prompt_ids: torch.Tensor
    prompt_mask: torch.Tensor
    completion_ids: torch.Tensor
    completion_mask: torch.Tensor
    logprobs: torch.Tensor
    group_index: torch.Tensor
    finished: torch.Tensor

    def completions(self) -> list[list[int]]:
        """Each row's generated ids as a Python list, padding dropped."""
        rows = self.completion_ids.tolist()
        masks = self.completion_mask.tolist()
        return [
            [token for token, real in zip(row, mask, strict=True) if real]
            for row, mask in zip(rows, masks, strict=True)
        ]
