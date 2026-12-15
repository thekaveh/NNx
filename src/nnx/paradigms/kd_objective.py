"""Hinton knowledge distillation as an objective (:class:`KDObjective`),
beside the step factories whose checks it shares
(:mod:`nnx.paradigms.distillation`). ``nnx.objectives`` re-exports both
names."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from .._step_helpers import pinned_eval, predicted_labels, require_row_logits, softened_kl, supervised_input
from ..nn.nn_model import _KD_OBJECTIVE_SCORING, NNModel, _check_scorable_target, _classification_edp_for_loss
from ..nn.params.nn_evaluation_data_point import NNEvaluationDataPoint
from ..objectives import (
    LossTerm,
    Objective,
    ObjectiveContext,
    ObjectiveResult,
    _loss_term,
    _own_precision,
    _supervised_terms,
)
from ..tasks import _StepTasks
from .distillation import _check_kd_weights, _check_live_teacher, _freeze_teacher, _refuse_placeholder_metrics

__all__ = ["KDObjective", "kd_objective"]


class KDObjective(Objective):
    """Hinton knowledge distillation as an objective.

    Two terms: ``"distillation"`` — the temperature-softened
    ``KL(teacher ‖ student)`` summed over the rows and normalized by their
    count, scaled by ``T²`` (weight ``alpha``) — and ``"supervised"`` —
    the student's loss on the labels with its own denominator (weight
    ``1 − alpha``). Over a window this is exactly
    ``alpha · KL_batchmean + (1 − alpha) · loss`` of the full batch, however
    the rows are split into microbatches or targets are ignored. The teacher
    must be kept apart from the student's net (not the net, not inside it,
    sharing none of its parameters): building the objective leaves it
    alone, and each run checks that before any run is reserved
    (:meth:`check_run`), then freezes it. It is never updated, and is put
    in eval mode around every teacher forward, then each submodule's
    training flag is given back, as ``kd_train_step_factory`` does. At
    ``alpha=0`` only the ``"supervised"`` term is returned, and at
    ``alpha=1`` only the ``"distillation"`` term (the labels are not
    scored, so placeholder labels train as with
    ``kd_train_step_factory(alpha=1)``; without a declared task the record
    then carries the loss alone, and ``extra_metrics`` are refused). An all-masked microbatch at
    ``alpha=0`` records like :class:`SupervisedObjective`'s, never NaN.

    A model that declares a categorical or multilabel ``TaskSpec`` scores the
    ``"supervised"`` term through its task adapter, as
    :class:`SupervisedObjective` does: ignored and NaN targets are masked, and
    the record is the task's. The labels are validated against the task even
    at ``alpha=1``, so a placeholder label must then be the task's
    ``ignore_index`` (NaN for a multilabel task). A regression task is
    refused before any run is reserved.
    """

    # The task kinds the "supervised" term is scored for (#513): nnx.tasks.STEP_TASKS.
    __nnx_step_tasks__ = _StepTasks("kd_objective")

    def __init__(self, teacher: NNModel, *, alpha: float = 0.5, temperature: float = 4.0, nonfinite: str = "fail"):
        super().__init__(nonfinite=nonfinite)
        _check_kd_weights(alpha, temperature, owner="KDObjective")
        _check_live_teacher(teacher)  # frozen by check_run, once it is known to be apart from the student
        self.teacher = teacher
        self.alpha = float(alpha)
        self.temperature = float(temperature)

    def spec(self) -> dict[str, Any]:
        """``alpha`` and ``temperature``: part of the run id (FIX-161). The teacher's weights are not."""
        return {"alpha": self.alpha, "temperature": self.temperature}

    def check_run(
        self, model: NNModel, *, optimizers: Mapping[str, torch.optim.Optimizer], callbacks: Sequence[Any]
    ) -> None:
        """Refuse, before any run is reserved or anything is frozen, a
        teacher that is the student's net, lies inside it or shares a
        parameter with it (freezing it would freeze the student); then
        freeze the teacher."""
        _freeze_teacher(model.net, self.teacher)

    def __call__(self, ctx: ObjectiveContext) -> ObjectiveResult:
        model = ctx.model

        if self.alpha == 1 and getattr(model, "task_adapter", None) is None:  # before anything is run or updated
            _refuse_placeholder_metrics(ctx.extra_metrics, "kd_objective")
        model.net.train()
        X, Y = supervised_input(model, ctx.batch, who="kd_objective")
        student = ctx.full_precision(model._net_forward((X,), {}))
        require_row_logits(student, "kd_objective")
        # model.net.train() or a callback may have switched the teacher to train mode; its modes are given back after.
        with pinned_eval(self.teacher.net), torch.no_grad(), _own_precision(ctx, self.teacher) as teacher_precision:
            teacher_logits = ctx.full_precision(
                teacher_precision.output(self.teacher._net_forward((X.to(self.teacher.device),), {})).to(model.device)
            )
        rows = int(student.shape[0])
        terms: tuple[LossTerm, ...] = ()
        if self.alpha > 0:  # alpha=0 is plain supervised training: no soft term (a binary head has none)
            soft = LossTerm(
                "distillation",
                softened_kl(student, teacher_logits, self.temperature) * rows,  # batchmean × rows = row sum
                rows,
                "mean",
                self.alpha,
            )
            terms = (soft,)
        adapter = getattr(model, "task_adapter", None)
        if adapter is not None:
            # A declared task (#513): the labels over its valid targets, validated before any backward.
            output, target, valid = adapter.prepare(student, Y)
            if self.alpha < 1:
                _, numerator, weight = adapter.loss_terms(model.loss_fn, output, target, valid)
                terms = (*terms, _loss_term("supervised", numerator, weight, 1.0 - self.alpha))
            accumulator = adapter.accumulator(keep_arrays=bool(ctx.extra_metrics))
            with torch.no_grad():
                accumulator.update(output.detach(), target, valid)
            return ObjectiveResult(
                terms, accumulator.result(loss=ObjectiveResult(terms).loss(), extra_metrics=ctx.extra_metrics)
            )
        if self.alpha < 1:  # alpha=1 is pure distillation: the labels are not scored (placeholders train)
            terms = (*terms, _supervised_terms(model, student, Y, "supervised", 1.0 - self.alpha))
        else:
            # Placeholder labels the loss never reads: the record carries the loss alone (no classification fields).
            _check_scorable_target(model.loss_fn, Y, scoring=_KD_OBJECTIVE_SCORING)
            return ObjectiveResult(terms, NNEvaluationDataPoint(loss=ObjectiveResult(terms).loss()))
        record = _classification_edp_for_loss(
            loss_fn=model.loss_fn,
            target=Y,
            prediction=predicted_labels(model.loss_fn, student.detach()),
            loss=ObjectiveResult(terms).loss(),
            extra_metrics=ctx.extra_metrics,
            scoring=_KD_OBJECTIVE_SCORING,
        )
        return ObjectiveResult(terms, record)


def kd_objective(
    teacher: NNModel, *, alpha: float = 0.5, temperature: float = 4.0, nonfinite: str = "fail"
) -> KDObjective:
    """Knowledge distillation as an objective (see :class:`KDObjective`) —
    the objective counterpart of ``kd_train_step_factory``, which stays
    available (and unchanged) as the imperative step."""
    return KDObjective(teacher, alpha=alpha, temperature=temperature, nonfinite=nonfinite)
