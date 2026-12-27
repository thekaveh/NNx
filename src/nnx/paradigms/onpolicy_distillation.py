"""On-policy distillation for language models: the student samples, the teacher scores every token.

:func:`onpolicy_distill_objective` samples completions from the student
(the model being trained) with :meth:`GenerativeNNModel.sample`, runs a
frozen teacher over the same tokens, and pulls the student toward the
teacher on its own trajectories:

* ``mode="reverse_kl"`` — the sampled per-token reverse KL as a per-token
  advantage, discount 0 (Thinking Machines, "On-Policy Distillation", 2025);
* ``mode="gkd"`` — the generalized Jensen-Shannon divergence over the full
  vocabulary with ``beta`` (Agarwal et al., 2024), as TRL 1.19's
  ``DistillationTrainer`` computes it (``beta`` defaults to 1.0, reverse KL).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Optional, cast

import torch
import torch.nn.functional as F

from .._causal import require_causal_net
from .._step_helpers import freeze_apart, pinned_eval
from .._validation import require_count, require_finite_real, shown
from ..components import ComponentSpec
from ..nn.params.nn_evaluation_data_point import NNEvaluationDataPoint
from ..objectives import LossTerm, Objective, ObjectiveContext, ObjectiveResult, _own_precision
from ..reference_models import FrozenModel
from .rl import _completion_logits, _prompts_of

if TYPE_CHECKING:
    from ..nn.generative_nn_model import GenerativeNNModel
    from ..nn.nn_model import NNModel

__all__ = ["OnPolicyDistillObjective", "generalized_jsd", "onpolicy_distill_objective"]

_MODES = ("reverse_kl", "gkd")
_STATE_KEYS = {"spec", "rollouts"}


def _kl_terms(p_logp: torch.Tensor, q_logp: torch.Tensor) -> torch.Tensor:
    """The elementwise terms ``p · (log p − log q)`` of ``KL(p ‖ q)``, 0 where ``p`` is 0."""
    zero = torch.isneginf(p_logp)
    return F.kl_div(q_logp.masked_fill(zero, 0.0), p_logp.masked_fill(zero, 0.0), reduction="none", log_target=True)


def generalized_jsd(student_logp: torch.Tensor, teacher_logp: torch.Tensor, beta: float) -> torch.Tensor:
    """Per-token generalized JSD summed over the vocabulary, ``(N, C)``:
    ``beta=0`` is ``KL(teacher ‖ student)``, ``beta=1`` is
    ``KL(student ‖ teacher)``, otherwise ``beta · KL(teacher ‖ m) +
    (1 − beta) · KL(student ‖ m)`` with ``m = (1 − beta) · student + beta · teacher``.
    A token of probability 0 (``-inf``) under a KL's first distribution adds 0 to it."""
    banned = torch.isneginf(student_logp) & torch.isneginf(teacher_logp)  # by both: 0 in every term
    student_logp, teacher_logp = student_logp.masked_fill(banned, 0.0), teacher_logp.masked_fill(banned, 0.0)
    if beta == 0.0:
        jsd = _kl_terms(teacher_logp, student_logp)
    elif beta == 1.0:
        jsd = _kl_terms(student_logp, teacher_logp)
    else:
        b = torch.tensor(beta, dtype=student_logp.dtype, device=student_logp.device)
        mixture = torch.logsumexp(torch.stack([student_logp + torch.log1p(-b), teacher_logp + torch.log(b)]), dim=0)
        jsd = b * _kl_terms(teacher_logp, mixture) + (1 - b) * _kl_terms(student_logp, mixture)
    return jsd.sum(-1)


class OnPolicyDistillObjective(Objective):
    """On-policy distillation as an objective (see :func:`onpolicy_distill_objective`)."""

    def __init__(
        self,
        teacher: NNModel,
        *,
        mode: str = "reverse_kl",
        beta: Optional[float] = None,
        num_generations: int = 1,
        max_new_tokens: int = 256,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        stop_token_ids: Sequence[int] = (),
        seed: int = 0,
        nonfinite: str = "fail",
    ) -> None:
        super().__init__(nonfinite=nonfinite)
        owner = "onpolicy_distill_objective"
        if not isinstance(getattr(teacher, "net", None), torch.nn.Module):
            raise TypeError(f"{owner}: teacher must be a live NNModel, got {type(teacher).__name__}")
        if mode not in _MODES:
            raise ValueError(f"{owner}: mode must be 'reverse_kl' or 'gkd', got {shown(mode)}")
        if mode == "reverse_kl" and beta is not None:
            raise ValueError(f"{owner}: beta applies to mode='gkd' only, got beta={shown(beta)} with mode='reverse_kl'")
        self.beta = (
            None
            if mode == "reverse_kl"
            else require_finite_real(1.0 if beta is None else beta, "beta", owner=owner, minimum=0.0, maximum=1.0)
        )
        self.num_generations = require_count(num_generations, "num_generations", owner=owner, minimum=1)
        self.max_new_tokens = require_count(max_new_tokens, "max_new_tokens", owner=owner, minimum=1)
        self.temperature = require_finite_real(temperature, "temperature", owner=owner, minimum=0.0, exclusive_min=True)
        self.top_k = None if top_k is None else require_count(top_k, "top_k", owner=owner, minimum=1)
        self.top_p = (
            None
            if top_p is None
            else require_finite_real(top_p, "top_p", owner=owner, minimum=0.0, maximum=1.0, exclusive_min=True)
        )
        self.stop_token_ids = tuple(require_count(t, "stop_token_ids", owner=owner, minimum=0) for t in stop_token_ids)
        self.seed = require_count(seed, "seed", owner=owner, minimum=0)
        self.teacher = teacher
        self.mode = mode
        self.rollouts = 0
        # The teacher is a checkpointed component of its own, its weights stored once per run (FEAT-185 (#1233)).
        self.__nnx_components__: tuple[Any, ...] = (FrozenModel(teacher, name="onpolicy_distill.teacher", save="once"),)

    def check_run(
        self, model: NNModel, *, optimizers: Mapping[str, torch.optim.Optimizer], callbacks: Sequence[Any]
    ) -> None:
        """Refuse a model that cannot sample, a teacher whose net is
        bidirectional (``NNTransformerParams(causal=False)``), and a teacher
        that is the student's net, lies inside it or shares a parameter with
        it; then freeze the teacher. A new run counts its rollouts afresh; a
        stateful resume then restores the saved counter."""
        if not callable(getattr(model, "sample", None)):
            raise TypeError(
                "onpolicy_distill_objective trains a GenerativeNNModel, which samples completions with sample(), got "
                f"{type(model).__name__}"
            )
        require_causal_net(self.teacher, owner="onpolicy_distill_objective", role="the teacher")
        freeze_apart(
            model.net,
            self.teacher.net,
            role="on-policy distillation teacher",
            remedy="pass a separately trained teacher model",
        )
        self.rollouts = 0

    def __call__(self, ctx: ObjectiveContext) -> ObjectiveResult:
        if ctx.extra_metrics:  # no labels to score; refused before anything is sampled or updated (#875)
            raise ValueError(
                "onpolicy_distill_objective records its loss, not labels: extra_metrics would never be called; "
                "drop extra_metrics"
            )
        model = cast("GenerativeNNModel", ctx.model)  # check_run refused a model without sample()
        teacher = self.teacher
        prompts = _prompts_of(ctx.batch, owner="onpolicy_distill_objective")
        with torch.no_grad():
            samples = model.sample(
                prompts.to(model.device),
                num_generations=self.num_generations,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                top_k=self.top_k,
                top_p=self.top_p,
                stop_token_ids=list(self.stop_token_ids),
                seed=(self.seed * 1_000_003 + self.rollouts) % 2**63,
            )
        self.rollouts += 1
        if bool((samples.prompt_mask.sum(dim=1) < 1).any()):
            raise ValueError("onpolicy_distill_objective: a prompt has no valid token; every prompt needs at least one")
        model.net.train()
        mask = samples.completion_mask.to(torch.float32)
        # Until torch 2.11 autocast caches the weights the no_grad rollout cast, without their gradient:
        # drop them, or they would not train.
        torch.clear_autocast_cache()
        student = _completion_logits(lambda ids: model._net_forward((ids,), {}), samples, ctx.full_precision)
        with pinned_eval(teacher.net), torch.no_grad(), _own_precision(ctx, teacher) as own:
            scored = _completion_logits(
                lambda ids: teacher._net_forward((ids.to(teacher.device),), {}), samples, own.output
            )
        if scored.shape[-1] != student.shape[-1]:
            raise ValueError(
                f"onpolicy_distill_objective: the teacher scores {scored.shape[-1]} tokens and the student "
                f"{student.shape[-1]}: both must share one tokenizer and vocabulary"
            )
        mask = mask.to(student.device)
        student_logp = F.log_softmax(student / self.temperature, dim=-1)
        teacher_logp = F.log_softmax(scored.to(student.device, torch.float32) / self.temperature, dim=-1)
        targets = samples.completion_ids.to(student.device).unsqueeze(-1)
        padding = mask == 0  # replaced, not multiplied by 0: a net that bans its pad id gives -inf there
        s_token = student_logp.gather(-1, targets).squeeze(-1).masked_fill(padding, 0.0)
        t_token = teacher_logp.gather(-1, targets).squeeze(-1).masked_fill(padding, 0.0)
        tokens = float(mask.sum())
        if self.mode == "reverse_kl":
            advantage = (t_token - s_token).detach()  # -(log student - log teacher) per token, discount 0
            numerator = -(torch.exp(s_token - s_token.detach()) * advantage * mask).sum()
        else:
            assert self.beta is not None
            numerator = (generalized_jsd(student_logp, teacher_logp, self.beta) * mask).sum()
        record = {
            "sampled_reverse_kl": float(((s_token - t_token).detach() * mask).sum() / max(tokens, 1.0)),
            "completion_length": float(samples.completion_mask.to(torch.float32).sum(dim=1).mean()),
        }
        return ObjectiveResult((LossTerm("distill", numerator, tokens),), NNEvaluationDataPoint(extra=record))

    # ---------- checkpointable component ----------

    def _spec(self) -> dict[str, Any]:
        return {
            "objective": "onpolicy_distill",
            "mode": self.mode,
            "beta": self.beta,
            "num_generations": self.num_generations,
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "top_k": self.top_k,
            "top_p": self.top_p,
            "stop_token_ids": list(self.stop_token_ids),
            "seed": self.seed,
        }

    def spec(self) -> dict[str, Any]:
        """The rollout and loss settings: part of the run id (FIX-161 (#1180))."""
        return self._spec()

    def component_spec(self) -> ComponentSpec:
        return ComponentSpec("rl.onpolicy_distill", version=1)

    def component_state(self) -> dict[str, Any]:
        return {"spec": self._spec(), "rollouts": self.rollouts}

    def check_component_state(self, state: Mapping[str, Any], *, version: int) -> list[str]:
        if set(state) != _STATE_KEYS:
            return [f"the on-policy distillation state has keys {sorted(state)}, expected {sorted(_STATE_KEYS)}"]
        problems: list[str] = []
        if state["spec"] != self._spec():
            problems.append(
                f"the checkpoint's on-policy distillation objective {state['spec']!r} does not match this one {self._spec()!r}"
            )
        count = state["rollouts"]
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            problems.append(f"malformed on-policy distillation rollout counter {count!r}")
        return problems

    def load_component_state(self, state: Mapping[str, Any], *, version: int) -> None:
        self.rollouts = int(state["rollouts"])


def onpolicy_distill_objective(
    teacher: NNModel,
    *,
    mode: str = "reverse_kl",
    beta: Optional[float] = None,
    num_generations: int = 1,
    max_new_tokens: int = 256,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    stop_token_ids: Sequence[int] = (),
    seed: int = 0,
    nonfinite: str = "fail",
) -> OnPolicyDistillObjective:
    """Distill a frozen teacher into the student on the student's own samples."""
    return OnPolicyDistillObjective(
        teacher,
        mode=mode,
        beta=beta,
        num_generations=num_generations,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        stop_token_ids=stop_token_ids,
        seed=seed,
        nonfinite=nonfinite,
    )
