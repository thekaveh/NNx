"""KTO (Kahneman-Tversky Optimization) as an objective.

KTO trains on **unpaired** binary feedback: each row is one completion
labelled desirable or undesirable, with no paired alternative, as
:class:`nnx.NNUnpairedPreferenceDataset` yields it::

    reference = copy.deepcopy(policy)  # before training
    data = NNUnpairedPreferenceDataset(prompts=..., completions=..., labels=..., tokenizer=..., pad_token_id=pad)
    policy.train(params=NNTrainParams(train_loader=data.train_loader, ...), objective=kto_objective(reference, pad_token_id=pad))

Per row, with ``r = log π(y|x) − log π_ref(y|x)`` (summed completion
log-probabilities) and ``β = beta``, the loss is

::

    desirable:    desirable_weight   · (1 − σ(β · (r − z0)))
    undesirable:  undesirable_weight · (1 − σ(β · (z0 − r)))

averaged over the rows. ``z0`` is the batch's KL reference point, as in
TRL 1.19's ``KTOTrainer``: each prompt is paired with the completion of
the previous row (the batch's completions rolled by one), and
``z0 = max(0, mean(log π(y'|x) − log π_ref(y'|x)))`` over those
mismatched pairs, with no gradient. It is estimated per microbatch, as
TRL estimates it per device batch.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Optional

import torch

from .._causal import require_causal_net
from .._step_helpers import pinned_eval
from .._validation import require_count, require_finite_real, shown
from ..nn.nn_model import NNModel
from ..nn.params.nn_evaluation_data_point import NNEvaluationDataPoint
from ..objectives import LossTerm, Objective, ObjectiveContext, ObjectiveResult, _own_precision
from ..reference_models import FrozenModel, freeze_reference
from .dpo import _described, _require_prompt_tokens, _require_response_tokens, _response_logprobs, _scorer

__all__ = ["KTOObjective", "kto_objective"]

_TERM = "kto"


def _unpack_unpaired_batch(batch: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(prompt_ids, completion_ids, labels)``, refused unless the ids are
    2-D ``torch.long`` tensors, the labels a 1-D ``torch.bool`` tensor, all
    with the same number of rows, at least 2."""
    if not (isinstance(batch, (list, tuple)) and len(batch) == 3):
        raise ValueError(
            "KTO step expects (prompt_ids, completion_ids, labels) — got "
            f"{type(batch).__name__} of length {len(batch) if hasattr(batch, '__len__') else '?'}"
        )
    prompt_ids, completion_ids, labels = batch
    for name, ids in (("prompt_ids", prompt_ids), ("completion_ids", completion_ids)):
        if not torch.is_tensor(ids) or ids.ndim != 2 or ids.dtype != torch.long:
            raise ValueError(
                "KTO step expects (prompt_ids, completion_ids, labels): the ids 2-D torch.long tensors and the "
                f"labels a 1-D torch.bool tensor; {name} is {_described(ids)}"
            )
    if not torch.is_tensor(labels) or labels.ndim != 1 or labels.dtype != torch.bool:
        paired = (
            "; a 2-D third entry is a paired (prompt, chosen, rejected) batch: train it with dpo_objective"
            if torch.is_tensor(labels) and labels.ndim == 2
            else ""
        )
        raise ValueError(
            "KTO step expects (prompt_ids, completion_ids, labels): the ids 2-D torch.long tensors and the "
            f"labels a 1-D torch.bool tensor; labels is {_described(labels)}{paired}"
        )
    rows = (prompt_ids.shape[0], completion_ids.shape[0], labels.shape[0])
    if len(set(rows)) != 1:
        raise ValueError(
            "KTO step expects the same number of rows in prompt_ids, completion_ids and labels; got "
            f"{rows[0]}, {rows[1]} and {rows[2]}"
        )
    if rows[0] < 2:
        raise ValueError(
            f"kto_objective needs at least 2 rows per microbatch, got {rows[0]}: the KL reference point pairs "
            "each prompt with another row's completion"
        )
    return prompt_ids, completion_ids, labels


class KTOObjective(Objective):
    """KTO as an objective (see :func:`kto_objective`)."""

    def __init__(
        self,
        ref_model: NNModel,
        *,
        beta: float = 0.1,
        desirable_weight: float = 1.0,
        undesirable_weight: float = 1.0,
        pad_token_id: Optional[int] = None,
        prompt_packing: bool = True,
        nonfinite: str = "fail",
    ) -> None:
        super().__init__(nonfinite=nonfinite)
        owner = "kto_objective"
        if not isinstance(getattr(ref_model, "net", None), torch.nn.Module):
            raise TypeError(
                f"kto_objective needs an NNModel reference (a model with a net), got {type(ref_model).__name__}"
            )
        self.beta = require_finite_real(
            beta,
            "beta",
            owner=owner,
            minimum=0,
            exclusive_min=True,
            domain_message=f"beta must be a finite positive number, got {shown(beta, real=True)}",
        )
        weights = []
        for name, value in (("desirable_weight", desirable_weight), ("undesirable_weight", undesirable_weight)):
            weights.append(
                require_finite_real(
                    value,
                    name,
                    owner=owner,
                    minimum=0,
                    exclusive_min=True,
                    domain_message=f"{name} must be a finite positive number, got {shown(value, real=True)}",
                )
            )
        self.desirable_weight, self.undesirable_weight = weights
        if pad_token_id is not None:
            pad_token_id = require_count(pad_token_id, "pad_token_id", owner=owner, minimum=0)
        if not isinstance(prompt_packing, bool):
            raise ValueError(
                f"kto_objective requires prompt_packing to be a bool, got {shown(prompt_packing)} of type "
                f"{type(prompt_packing).__name__}"
            )
        self.pad_token_id = pad_token_id
        self.prompt_packing = prompt_packing
        self.ref_model = ref_model
        # The reference's weights are checkpointed once per run (FEAT-185 (#1233)).
        self.reference = FrozenModel(ref_model, name="kto.reference")
        self.__nnx_components__ = (self.reference,)

    def spec(self) -> dict[str, Any]:
        """The hyperparameters that define the loss (FIX-161 (#1180)'s run-id spec):
        ``beta`` always, the others only when not at their default."""
        spec: dict[str, Any] = {"beta": self.beta}
        if self.desirable_weight != 1.0:
            spec["desirable_weight"] = self.desirable_weight
        if self.undesirable_weight != 1.0:
            spec["undesirable_weight"] = self.undesirable_weight
        if self.pad_token_id is not None:
            spec["pad_token_id"] = self.pad_token_id
        if not self.prompt_packing:
            spec["prompt_packing"] = False
        return spec

    def check_run(
        self, model: NNModel, *, optimizers: Mapping[str, torch.optim.Optimizer], callbacks: Sequence[Any]
    ) -> None:
        """Refuse, before any run is reserved or anything is frozen, a
        policy or a reference whose net is bidirectional
        (``NNTransformerParams(causal=False)``) and a reference that is the
        policy's net, lies inside it or shares a parameter with it; then
        freeze the reference."""
        require_causal_net(model, owner="kto_objective", role="the policy")
        require_causal_net(self.ref_model, owner="kto_objective", role="the reference model")
        freeze_reference(self.ref_model, policy=model)

    def __call__(self, ctx: ObjectiveContext) -> ObjectiveResult:
        model, ref = ctx.model, self.ref_model
        pad, packing = self.pad_token_id, self.prompt_packing
        prompt_ids, completion_ids, labels = _unpack_unpaired_batch(ctx.batch)
        prompt_ids, completion_ids, labels = (t.to(model.device) for t in (prompt_ids, completion_ids, labels))
        _require_response_tokens(completion_ids, pad, "completion")
        if packing:
            _require_prompt_tokens(prompt_ids, pad)
        rows = prompt_ids.shape[0]
        # Mismatched pairs for the KL reference point: row i's prompt with row i-1's completion.
        kl_completion_ids = completion_ids.roll(1, dims=0)

        model.net.train()
        score = _scorer(model)
        policy = _response_logprobs(score, prompt_ids, completion_ids, pad_token_id=pad, prompt_packing=packing)
        with torch.no_grad():
            policy_kl = _response_logprobs(
                score, prompt_ids, kl_completion_ids, pad_token_id=pad, prompt_packing=packing
            )
            with pinned_eval(ref.net), _own_precision(ctx, ref):
                both = _response_logprobs(
                    _scorer(ref),
                    torch.cat([prompt_ids, prompt_ids]).to(ref.device),
                    torch.cat([completion_ids, kl_completion_ids]).to(ref.device),
                    pad_token_id=pad,
                    prompt_packing=packing,
                ).to(model.device)
        reference, reference_kl = both[:rows], both[rows:]
        z0 = (policy_kl - reference_kl).mean().clamp(min=0)
        log_ratio = policy - reference
        losses = torch.where(
            labels,
            self.desirable_weight * (1 - torch.sigmoid(self.beta * (log_ratio - z0))),
            self.undesirable_weight * (1 - torch.sigmoid(self.beta * (z0 - log_ratio))),
        )
        term = LossTerm(_TERM, losses.sum(), rows)

        rewards = self.beta * log_ratio.detach()
        extra = {"kl": float(z0)}
        if bool(labels.any()):
            extra["reward_desirable"] = float(rewards[labels].mean())
        if not bool(labels.all()):
            extra["reward_undesirable"] = float(rewards[~labels].mean())
        return ObjectiveResult((term,), NNEvaluationDataPoint(extra=extra))


def kto_objective(
    ref_model: NNModel,
    *,
    beta: float = 0.1,
    desirable_weight: float = 1.0,
    undesirable_weight: float = 1.0,
    pad_token_id: Optional[int] = None,
    prompt_packing: bool = True,
    nonfinite: str = "fail",
) -> KTOObjective:
    """KTO (Kahneman-Tversky Optimization) on unpaired desirable / undesirable completions, as an objective.

    Args:
        ref_model: the frozen reference policy, a model kept apart from the
            policy (``copy.deepcopy(policy)`` before training). Frozen by
            ``check_run`` and checkpointed once per run as the component
            ``"kto.reference"``.
        beta: the inverse temperature ``β`` (> 0).
        desirable_weight: ``λ_D`` (> 0), the weight of a desirable row.
        undesirable_weight: ``λ_U`` (> 0), the weight of an undesirable
            row. TRL recommends ``desirable_weight · n_desirable /
            (undesirable_weight · n_undesirable)`` in ``[1, 4/3]``
            (``NNUnpairedPreferenceDataset`` counts both).
        pad_token_id: the padding id of the batches; ``None`` when nothing
            is padded.
        prompt_packing: the response layout, as in
            :func:`~nnx.paradigms.dpo_train_step_factory`.
        nonfinite: the update engine's policy for a non-finite loss or
            gradient (``"fail"`` or ``"skip"``).

    Returns:
        A :class:`KTOObjective` returning the loss term ``"kto"``
        (normalised by the number of rows) and a record with ``kl`` (the
        batch's ``z0``), ``reward_desirable`` and ``reward_undesirable``
        (the mean ``β · r`` of each label present in the microbatch).
        ``NNTrainParams.extra_metrics`` do not score its training batches,
        whose labels are preferences; they score the validation split only.

    Raises:
        TypeError: if ``ref_model`` has no ``net`` module.
        ValueError: if ``beta``, ``desirable_weight``,
            ``undesirable_weight``, ``pad_token_id`` or ``prompt_packing``
            is outside its domain.
    """
    return KTOObjective(
        ref_model,
        beta=beta,
        desirable_weight=desirable_weight,
        undesirable_weight=undesirable_weight,
        pad_token_id=pad_token_id,
        prompt_packing=prompt_packing,
        nonfinite=nonfinite,
    )
