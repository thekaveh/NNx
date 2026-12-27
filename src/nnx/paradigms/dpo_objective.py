"""The DPO loss family as an objective.

:func:`~nnx.paradigms.dpo_train_step_factory` is an imperative step: the
sigmoid loss only, full precision only, no gradient accumulation.
:func:`dpo_objective` describes the same preference loss, and its
variants, as an objective (``nnx.objectives``), so the shared update
engine owns the update: gradient accumulation, mixed precision, gradient
clipping and the non-finite policy work as for any objective::

    reference = copy.deepcopy(policy)  # before training
    policy.train(params=NNTrainParams(...), objective=dpo_objective(reference, pad_token_id=pad))

Each microbatch is ``(prompt_ids, chosen_ids, rejected_ids)``, as
:class:`nnx.NNPreferenceDataset` yields it. The policy scores the chosen
and the rejected responses in **one** forward over the stacked
``[chosen; rejected]`` rows, and the reference in one more. With
``Δ = (log π(y_w|x) − log π_ref(y_w|x)) − (log π(y_l|x) − log π_ref(y_l|x))``
(summed response log-probabilities), ``n_w`` / ``n_l`` the chosen / rejected token counts,
``β = beta`` and ``ε = label_smoothing``, each row's loss is:

==================  ===========================================================
``loss_type``       per-row loss
==================  ===========================================================
``"sigmoid"``       ``−(1 − ε)·log σ(βΔ) − ε·log σ(−βΔ)`` (DPO; cDPO when ε > 0)
``"hinge"``         ``max(0, 1 − βΔ)`` (SLiC)
``"ipo"``           ``(Δ_w/n_w − Δ_l/n_l − 1/(2β))²`` (IPO)
``"robust"``        ``(−(1 − ε)·log σ(βΔ) + ε·log σ(−βΔ)) / (1 − 2ε)`` (rDPO)
``"sigmoid_norm"``  ``−log σ(β·(Δ_w/n_w − Δ_l/n_l))``
``"simpo"``         ``−log σ(β·(log π(y_w|x)/n_w − log π(y_l|x)/n_l) − γ)``
``"orpo"``          ``−log π(y_w|x)/n_w − β·log σ(log odds_w − log odds_l)``
==================  ===========================================================

with ``Δ_w`` / ``Δ_l`` the chosen / rejected log-ratio and, for ORPO,
``log odds = a − log(1 − exp(a))`` of the mean token log-probability
``a = log π(y|x)/n``. ``"simpo"`` and ``"orpo"`` use no reference.
``rpo_alpha > 0`` adds ``rpo_alpha · (−log π(y_w|x)/n_w)`` per row (RPO).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal, Optional

import torch
import torch.nn.functional as F

from .._causal import require_causal_net
from .._step_helpers import pinned_eval
from .._validation import require_count, require_finite_real, shown
from ..nn.nn_model import NNModel
from ..nn.params.nn_evaluation_data_point import NNEvaluationDataPoint
from ..objectives import LossTerm, Objective, ObjectiveContext, ObjectiveResult, _own_precision
from ..reference_models import FrozenModel, freeze_reference
from .dpo import (
    _require_prompt_tokens,
    _require_response_tokens,
    _response_logprobs,
    _scorer,
    _unpack_preference_batch,
)

__all__ = ["DPO_LOSS_TYPES", "DPOObjective", "dpo_objective"]

DPO_LOSS_TYPES = ("sigmoid", "hinge", "ipo", "robust", "sigmoid_norm", "simpo", "orpo")
DPOLossType = Literal["sigmoid", "hinge", "ipo", "robust", "sigmoid_norm", "simpo", "orpo"]
_REFERENCE_FREE = ("simpo", "orpo")
_SMOOTHED = ("sigmoid", "robust")
_TERM = "preference"
_RPO_TERM = "rpo_nll"


def _log1mexp(x: torch.Tensor) -> torch.Tensor:
    """``log(1 − exp(x))`` for ``x < 0``, with ``x`` clamped below ``−1e-7``
    so a mean log-probability of exactly 0 stays finite."""
    return torch.log(-torch.expm1(x.clamp(max=-1e-7)))


def _row_losses(
    policy_chosen: torch.Tensor,
    policy_rejected: torch.Tensor,
    ref_chosen: Optional[torch.Tensor],
    ref_rejected: Optional[torch.Tensor],
    chosen_len: torch.Tensor,
    rejected_len: torch.Tensor,
    *,
    loss_type: str,
    beta: float,
    label_smoothing: float,
    simpo_gamma: float,
) -> torch.Tensor:
    """The ``(B,)`` per-row losses of ``loss_type`` (see the module table)."""
    if loss_type == "simpo":
        margin = policy_chosen / chosen_len - policy_rejected / rejected_len
        return -F.logsigmoid(beta * margin - simpo_gamma)
    if loss_type == "orpo":
        chosen_mean, rejected_mean = policy_chosen / chosen_len, policy_rejected / rejected_len
        log_odds = (chosen_mean - rejected_mean) - (_log1mexp(chosen_mean) - _log1mexp(rejected_mean))
        return -chosen_mean - beta * F.logsigmoid(log_odds)
    assert ref_chosen is not None and ref_rejected is not None
    chosen_ratio, rejected_ratio = policy_chosen - ref_chosen, policy_rejected - ref_rejected
    if loss_type in ("ipo", "sigmoid_norm"):
        chosen_ratio, rejected_ratio = chosen_ratio / chosen_len, rejected_ratio / rejected_len
    if loss_type == "ipo":
        return (chosen_ratio - rejected_ratio - 1 / (2 * beta)) ** 2
    logits = beta * (chosen_ratio - rejected_ratio)
    if loss_type == "hinge":
        return torch.relu(1 - logits)
    if loss_type == "robust":
        eps = label_smoothing
        return (-(1 - eps) * F.logsigmoid(logits) + eps * F.logsigmoid(-logits)) / (1 - 2 * eps)
    # "sigmoid" and "sigmoid_norm"; label_smoothing is 0 for "sigmoid_norm".
    return -(1 - label_smoothing) * F.logsigmoid(logits) - label_smoothing * F.logsigmoid(-logits)


def _stacked_responses(
    chosen_ids: torch.Tensor, rejected_ids: torch.Tensor, pad_token_id: Optional[int]
) -> torch.Tensor:
    """``[chosen; rejected]`` as one ``(2B, T)`` batch, the narrower side
    right-padded with ``pad_token_id``."""
    width = max(chosen_ids.shape[1], rejected_ids.shape[1])
    if chosen_ids.shape[1] != rejected_ids.shape[1]:
        if pad_token_id is None:
            raise ValueError(
                "dpo_objective needs pad_token_id when chosen_ids and rejected_ids have different widths "
                f"({chosen_ids.shape[1]} and {rejected_ids.shape[1]}): the narrower one is right-padded so both "
                "are scored in one forward"
            )
        chosen_ids = F.pad(chosen_ids, (0, width - chosen_ids.shape[1]), value=pad_token_id)
        rejected_ids = F.pad(rejected_ids, (0, width - rejected_ids.shape[1]), value=pad_token_id)
    return torch.cat([chosen_ids, rejected_ids])


def _token_count(ids: torch.Tensor, pad_token_id: Optional[int]) -> torch.Tensor:
    """Each row's scored response tokens, as float32 (``n``)."""
    if pad_token_id is None:
        return torch.full((ids.shape[0],), float(ids.shape[1]), device=ids.device)
    return (ids != pad_token_id).sum(dim=1).float()


class DPOObjective(Objective):
    """The DPO loss family as an objective (see :func:`dpo_objective`)."""

    def __init__(
        self,
        ref_model: Optional[NNModel] = None,
        *,
        loss_type: DPOLossType = "sigmoid",
        beta: float = 0.1,
        label_smoothing: float = 0.0,
        rpo_alpha: float = 0.0,
        simpo_gamma: float = 0.5,
        pad_token_id: Optional[int] = None,
        prompt_packing: bool = True,
        nonfinite: str = "fail",
    ) -> None:
        super().__init__(nonfinite=nonfinite)
        owner = "dpo_objective"
        if loss_type not in DPO_LOSS_TYPES:
            raise ValueError(f"dpo_objective loss_type must be one of {', '.join(DPO_LOSS_TYPES)}, got {loss_type!r}")
        if loss_type in _REFERENCE_FREE:
            if ref_model is not None:
                raise ValueError(f"dpo_objective loss_type={loss_type!r} uses no reference model: pass ref_model=None")
        elif not isinstance(getattr(ref_model, "net", None), torch.nn.Module):
            raise TypeError(
                f"dpo_objective loss_type={loss_type!r} needs an NNModel reference (a model with a net), "
                f"got {type(ref_model).__name__}"
            )
        self.beta = require_finite_real(
            beta,
            "beta",
            owner=owner,
            minimum=0,
            exclusive_min=True,
            domain_message=f"beta must be a finite positive number, got {shown(beta, real=True)}",
        )
        self.label_smoothing = require_finite_real(
            label_smoothing,
            "label_smoothing",
            owner=owner,
            minimum=0,
            maximum=0.5,
            exclusive_max=True,
            domain_message=f"label_smoothing must be in [0, 0.5), got {shown(label_smoothing, real=True)}",
        )
        if self.label_smoothing and loss_type not in _SMOOTHED:
            raise ValueError(
                f"dpo_objective label_smoothing applies to loss_type 'sigmoid' or 'robust' only, got {loss_type!r}"
            )
        self.rpo_alpha = require_finite_real(
            rpo_alpha,
            "rpo_alpha",
            owner=owner,
            minimum=0,
            domain_message=f"rpo_alpha must be a finite non-negative number, got {shown(rpo_alpha, real=True)}",
        )
        if self.rpo_alpha and loss_type == "orpo":
            raise ValueError(
                "dpo_objective rpo_alpha does not apply to loss_type 'orpo', whose loss already holds the chosen NLL"
            )
        self.simpo_gamma = require_finite_real(
            simpo_gamma,
            "simpo_gamma",
            owner=owner,
            minimum=0,
            domain_message=f"simpo_gamma must be a finite non-negative number, got {shown(simpo_gamma, real=True)}",
        )
        if pad_token_id is not None:
            pad_token_id = require_count(pad_token_id, "pad_token_id", owner=owner, minimum=0)
        if not isinstance(prompt_packing, bool):
            raise ValueError(
                f"dpo_objective requires prompt_packing to be a bool, got {shown(prompt_packing)} of type "
                f"{type(prompt_packing).__name__}"
            )
        self.loss_type: str = loss_type
        self.pad_token_id = pad_token_id
        self.prompt_packing = prompt_packing
        self.ref_model = ref_model if loss_type not in _REFERENCE_FREE else None
        # The reference's weights are checkpointed once per run (FEAT-185 (#1233)).
        self.reference = FrozenModel(self.ref_model, name="dpo.reference") if self.ref_model is not None else None
        self.__nnx_components__: tuple[FrozenModel, ...] = (self.reference,) if self.reference is not None else ()

    def spec(self) -> dict[str, Any]:
        """The hyperparameters that define the loss (FIX-161 (#1180)'s run-id spec):
        ``loss_type`` and ``beta`` always, the others only when not at their default."""
        spec: dict[str, Any] = {"loss_type": self.loss_type, "beta": self.beta}
        if self.label_smoothing:
            spec["label_smoothing"] = self.label_smoothing
        if self.rpo_alpha:
            spec["rpo_alpha"] = self.rpo_alpha
        if self.loss_type == "simpo" and self.simpo_gamma != 0.5:
            spec["simpo_gamma"] = self.simpo_gamma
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
        require_causal_net(model, owner="dpo_objective", role="the policy")
        if self.ref_model is not None:
            require_causal_net(self.ref_model, owner="dpo_objective", role="the reference model")
            freeze_reference(self.ref_model, policy=model)

    def __call__(self, ctx: ObjectiveContext) -> ObjectiveResult:
        model = ctx.model
        pad, packing = self.pad_token_id, self.prompt_packing
        prompt_ids, chosen_ids, rejected_ids = _unpack_preference_batch(ctx.batch)
        prompt_ids, chosen_ids, rejected_ids = (t.to(model.device) for t in (prompt_ids, chosen_ids, rejected_ids))
        _require_response_tokens(chosen_ids, pad, "chosen")
        _require_response_tokens(rejected_ids, pad, "rejected")
        if packing:
            _require_prompt_tokens(prompt_ids, pad)
        rows = prompt_ids.shape[0]
        prompts = torch.cat([prompt_ids, prompt_ids])
        responses = _stacked_responses(chosen_ids, rejected_ids, pad)

        model.net.train()
        policy = _response_logprobs(_scorer(model), prompts, responses, pad_token_id=pad, prompt_packing=packing)
        policy_chosen, policy_rejected = policy[:rows], policy[rows:]
        ref_chosen = ref_rejected = None
        if self.ref_model is not None:
            ref = self.ref_model
            with pinned_eval(ref.net), torch.no_grad(), _own_precision(ctx, ref):
                both = _response_logprobs(
                    _scorer(ref),
                    prompts.to(ref.device),
                    responses.to(ref.device),
                    pad_token_id=pad,
                    prompt_packing=packing,
                ).to(model.device)
            ref_chosen, ref_rejected = both[:rows], both[rows:]
        chosen_len, rejected_len = _token_count(chosen_ids, pad), _token_count(rejected_ids, pad)

        losses = _row_losses(
            policy_chosen,
            policy_rejected,
            ref_chosen,
            ref_rejected,
            chosen_len,
            rejected_len,
            loss_type=self.loss_type,
            beta=self.beta,
            label_smoothing=self.label_smoothing,
            simpo_gamma=self.simpo_gamma,
        )
        terms = [LossTerm(_TERM, losses.sum(), rows)]
        if self.rpo_alpha:
            terms.append(LossTerm(_RPO_TERM, (-policy_chosen / chosen_len).sum(), rows, "mean", self.rpo_alpha))

        with torch.no_grad():
            if ref_chosen is not None and ref_rejected is not None:  # implicit DPO rewards
                reward_chosen = self.beta * (policy_chosen.detach() - ref_chosen)
                reward_rejected = self.beta * (policy_rejected.detach() - ref_rejected)
            else:  # SimPO / ORPO: length-normalised rewards
                reward_chosen = self.beta * policy_chosen.detach() / chosen_len
                reward_rejected = self.beta * policy_rejected.detach() / rejected_len
            gap = float((policy_chosen.detach() - policy_rejected.detach()).mean())
            record = NNEvaluationDataPoint(
                error=-gap,
                extra={
                    "reward_chosen": float(reward_chosen.mean()),
                    "reward_rejected": float(reward_rejected.mean()),
                    "reward_accuracy": float((reward_chosen > reward_rejected).float().mean()),
                    "reward_margin": float((reward_chosen - reward_rejected).mean()),
                },
            )
        return ObjectiveResult(terms, record)


def dpo_objective(
    ref_model: Optional[NNModel] = None,
    *,
    loss_type: DPOLossType = "sigmoid",
    beta: float = 0.1,
    label_smoothing: float = 0.0,
    rpo_alpha: float = 0.0,
    simpo_gamma: float = 0.5,
    pad_token_id: Optional[int] = None,
    prompt_packing: bool = True,
    nonfinite: str = "fail",
) -> DPOObjective:
    """The DPO loss family (DPO, cDPO, IPO, rDPO, SLiC hinge, SimPO, ORPO, RPO) as an objective.

    Args:
        ref_model: the frozen reference policy, a model kept apart from the
            policy (``copy.deepcopy(policy)`` before training). Required for
            every ``loss_type`` but ``"simpo"`` and ``"orpo"``, which take
            ``None``. Frozen by ``check_run`` and checkpointed once per run
            as the component ``"dpo.reference"``.
        loss_type: one of :data:`DPO_LOSS_TYPES` (see the module table).
        beta: the inverse temperature ``β`` (> 0).
        label_smoothing: ``ε`` in ``[0, 0.5)``, for ``"sigmoid"`` (cDPO) and
            ``"robust"`` only.
        rpo_alpha: weight (≥ 0) of the length-normalised chosen NLL term
            ``"rpo_nll"``; not with ``"orpo"``.
        simpo_gamma: SimPO's target margin ``γ`` (≥ 0), read by
            ``"simpo"`` only.
        pad_token_id: the padding id of the batches; ``None`` when nothing
            is padded.
        prompt_packing: the response layout, as in
            :func:`~nnx.paradigms.dpo_train_step_factory`.
        nonfinite: the update engine's policy for a non-finite loss or
            gradient (``"fail"`` or ``"skip"``).

    Returns:
        A :class:`DPOObjective` returning the loss term ``"preference"``
        (and ``"rpo_nll"`` when ``rpo_alpha > 0``), each normalised by the
        number of pairs, with the record's ``reward_chosen``,
        ``reward_rejected``, ``reward_accuracy`` and ``reward_margin``.
        ``NNTrainParams.extra_metrics`` do not score its training batches,
        which have no labels; they score the validation split only.

    Raises:
        ValueError: for an unknown ``loss_type``; a ``ref_model`` with
            ``"simpo"`` or ``"orpo"``; a ``beta``, ``label_smoothing``,
            ``rpo_alpha``, ``simpo_gamma``, ``pad_token_id`` or
            ``prompt_packing`` outside its domain; ``label_smoothing`` with a
            loss other than ``"sigmoid"`` or ``"robust"``; ``rpo_alpha``
            with ``"orpo"``.
        TypeError: if a reference-based ``loss_type`` gets a ``ref_model``
            without a ``net`` module.
    """
    return DPOObjective(
        ref_model,
        loss_type=loss_type,
        beta=beta,
        label_smoothing=label_smoothing,
        rpo_alpha=rpo_alpha,
        simpo_gamma=simpo_gamma,
        pad_token_id=pad_token_id,
        prompt_packing=prompt_packing,
        nonfinite=nonfinite,
    )
