"""Whether a net sees the tokens it predicts: the one check behind every
entry point that needs a causal language model.

``NNTransformerParams(causal=False)`` builds a bidirectional
``TransformerNN``: position ``t`` attends to token ``t + 1``. Next-token
training, left-to-right decoding and every objective that scores a token
from the tokens before it are meaningless on such a net, so each of those
entry points refuses it, with its own error type and wording:

- ``CausalLMTask`` (``nnx.lm_tasks``) and ``GenerativeNNModel`` ask
  :func:`sees_future_tokens`;
- ``dpo_objective``, ``dpo_train_step_factory``, ``kto_objective``,
  ``grpo_objective`` (its reference) and ``onpolicy_distill_objective``
  (its teacher) call :func:`require_causal_net`;
- ``response_logprobs``, which takes a bare net, asks
  :func:`net_sees_future_tokens`.

Internal; not part of the public API. Its one NNx import, ``nnx.peft.prompt``,
imports none of the modules that use this one, so it adds no import cycle.
"""

from __future__ import annotations

from typing import Any

from .peft.prompt import PromptTuner

__all__ = ["net_sees_future_tokens", "require_causal_net", "scoring_refusal", "sees_future_tokens"]


def net_sees_future_tokens(net: Any) -> bool:
    """Whether ``net`` is a bidirectional ``TransformerNN``: its ``params``
    say ``causal=False``. A ``torch.compile`` wrapper and NNx's own
    :class:`~nnx.peft.PromptTuner` are opened first. ``False`` for a net NNx
    cannot tell: no other wrapper is opened and no submodule is searched,
    because a causal net may contain a bidirectional encoder."""
    net = getattr(net, "_orig_mod", net)  # torch.compile's wrapper
    if isinstance(net, PromptTuner):
        net = net.model
    return getattr(getattr(net, "params", None), "causal", True) is False


def sees_future_tokens(model: Any) -> bool:
    """Whether ``model`` hosts a bidirectional net: the ``net_params`` of a
    built-in net say ``causal=False``, or its ``net`` (a registered
    ``ModelSpec`` net, a ``module=`` net, or one assigned later) does by
    :func:`net_sees_future_tokens`."""
    if getattr(getattr(model, "net_params", None), "causal", True) is False:
        return True
    return net_sees_future_tokens(getattr(model, "net", None))


def scoring_refusal(owner: str, role: str) -> str:
    """The message of an entry point (``owner``) that scores tokens with a
    bidirectional net (``role``: ``"the policy"``, ``"the teacher"``, ...)."""
    return (
        f"{owner} scores each token from the tokens before it, which needs a causal net: {role} is bidirectional "
        "(NNTransformerParams(causal=False)), so the position that scores a token also attends to it."
    )


def require_causal_net(model: Any, *, owner: str, role: str) -> None:
    """Raise ``ValueError`` (:func:`scoring_refusal`) when ``model`` hosts a
    bidirectional net (:func:`sees_future_tokens`)."""
    if sees_future_tokens(model):
        raise ValueError(scoring_refusal(owner, role))
