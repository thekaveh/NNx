"""Born-Again Networks — iterated self-distillation.

A born-again network is a sequence of generations where each generation
is trained to mimic the previous generation's outputs (Furlanello et al.,
"Born Again Neural Networks", ICML 2018). Generation 0 is trained from
scratch with the standard supervised loss; generation k > 0 uses
generation k-1 as the (frozen) teacher in a Hinton-style KD step.

Despite the student and teacher having identical architecture and seeing
the same data, the student often matches or slightly outperforms the
teacher — the soft targets act as an implicit regularizer / label
smoother. The pedagogical value is high: born-again is the cheapest
demonstration that KD's gain isn't purely from compressing a bigger
teacher into a smaller student.

The wrapper is intentionally minimal — it composes
:func:`kd_train_step_factory` with :meth:`NNModel.train` across G
generations. It does not introduce a new params dataclass, does not
touch ``NNModel`` internals, and returns the per-generation
:class:`NNRun` list so callers can plot the convergence trajectory.
"""

from __future__ import annotations

import copy
from dataclasses import replace
from typing import Any

import torch

from .._step_helpers import freeze_module
from .._validation import require_count
from ..nn.enum.nets import Nets
from ..nn.nn_model import NNModel, _monitor_problem
from ..nn.params.nn_run import NNRun
from ..nn.params.nn_train_params import NNTrainParams
from ..precision import PrecisionUnsupportedError, resolve_precision
from .distillation import _KD_STEP_TASKS, _check_kd_weights, _refuse_placeholder_metrics, kd_train_step_factory


def born_again_train(
    model: NNModel,
    *,
    generations: int = 3,
    train_params: NNTrainParams,
    **kd_kwargs: Any,
) -> list[NNRun]:
    """Iterate G generations of self-distillation on a single model.

    Generation 0 trains plain (no teacher) — standard supervised loss.
    Each subsequent generation uses a deep-copied, frozen, eval-mode
    snapshot of the model *after* the prior generation completed as the
    teacher for a Hinton-style KD step (via :func:`kd_train_step_factory`).

    The same ``NNModel`` wrapper is reused, but its network weights are reset
    to the caller-provided initialization before every student generation.
    This follows the original Born-Again Networks procedure while keeping
    memory usage to the live student, one frozen teacher, and one initial
    state dictionary.

    Args:
        model: the :class:`NNModel` to train. Its initial weights seed every
            fresh student; its final state corresponds to the LAST generation.
        generations: how many generations to run. ``generations=1`` is
            a plain supervised run (no KD) — kept as a degenerate case
            so callers can sweep generations including the baseline.
            Must be ``≥ 1``.
        train_params: base configuration for every :meth:`NNModel.train`
            call. Generation zero uses it unchanged. Each later generation
            records the preceding run as its parent, producing a distinct
            content-addressed run with independent history and BEST tracking.
            Only generation zero resumes a ``resume_from_run_id``; the later
            generations train ``n_epochs`` epochs each from the initial weights.
        **kd_kwargs: forwarded to :func:`kd_train_step_factory` for
            generations ≥ 1 (``alpha``, ``temperature``). Ignored on
            generation 0 (no teacher).

    A model that declares a categorical or multilabel ``TaskSpec`` keeps its
    task in every generation: generation 0's default step and the later
    generations' KD step both leave ignored and NaN targets out of the
    hard-label loss, and a batch with nothing to learn from takes no update.

    Returns:
        A list of :class:`NNRun` objects, one per generation, in order.
        ``runs[0]`` is the plain run; ``runs[k]`` for ``k > 0`` is the
        KD run that used generation ``k-1``'s model as teacher.

    Raises:
        ValueError: if ``generations`` is not an integer ``>= 1`` (a
            ``bool`` included); if ``generations > 1`` and the optimizer
            accumulates gradients, ``alpha`` / ``temperature`` are out of
            range or not real numbers (a ``bool`` included), the head has a
            single output with ``alpha > 0`` (no class distribution to
            distill; the width is read from the net's ``params.output_dim``
            or from the last layer of an ``nn.Sequential``), the net is a
            ``TransformerNN`` (sequence output), ``monitor`` follows a
            training-split metric other than the loss or the error, an
            ``optimizer_update``-clock scheduler has no explicit budget, or
            ``extra_metrics`` are set with ``alpha=1`` and no declared task.
            Nothing is trained then.
            Another module's single-output head is refused by the KD step
            at generation 1, after generation 0 trained.
        TaskValidationError: (a ``ValueError``) if ``generations > 1`` and
            the model declares a task the KD step does not train (a
            ``TaskSpec.regression``): refused before generation 0 trains, so
            no run directory or ``runs/best`` is written.
        TypeError: if the training loader holds stored teacher records
            (for any ``generations``), or if ``generations > 1`` and a
            keyword is not a :func:`kd_train_step_factory` parameter.
        PrecisionUnsupportedError: if ``generations > 1`` and the model's
            precision is reduced: the KD generations run in full
            precision only, so nothing is trained.
    """
    generations = require_count(generations, "generations", owner="born_again_train", minimum=1)
    from .offline_distillation import _is_teacher_records

    if _is_teacher_records(train_params.train_loader):
        raise TypeError(
            "born_again_train distills live generations from (inputs, labels) batches; stored teacher "
            "probabilities train through TeacherDataset.objective() (nnx.paradigms.offline_distillation)"
        )
    # Generations 1+ distill with kd_train_step_factory, a full-precision step
    # (FEAT-028): refuse before generation 0 spends its compute. Resolved
    # afresh, as each generation's train() resolves it.
    precision = resolve_precision(model.params, model.device)
    if generations > 1 and precision.reduced:
        raise PrecisionUnsupportedError(
            f"born_again_train distills generations 1+ with kd_train_step_factory, which runs in full precision "
            f"only, but this model resolves to {precision.effective}; train it in fp32"
        )
    # The same step refuses gradient accumulation on its first batch: refuse
    # it here too, before generation 0 trains.
    if generations > 1 and train_params.optim.accumulate_grad_batches != 1:
        raise ValueError(
            "born_again_train distills generations 1+ with kd_train_step_factory, which does not accumulate "
            f"gradients, but optim.accumulate_grad_batches={train_params.optim.accumulate_grad_batches}; set it to 1"
        )

    if generations > 1:
        # The KD keywords reach the step factory only at generation 1:
        # check their names and values now, before generation 0 trains.
        import inspect

        from . import distillation

        bound = inspect.signature(distillation.kd_train_step_factory).bind(teacher=model, **kd_kwargs)
        bound.apply_defaults()
        _check_kd_weights(bound.arguments["alpha"], bound.arguments["temperature"], owner="born_again_train")
        # A single-logit head has no class distribution to distill: the KD
        # step would refuse it at generation 1, after generation 0 trained.
        width = getattr(getattr(model.net, "params", None), "output_dim", None)
        if width is None and isinstance(model.net, torch.nn.Sequential) and len(model.net):
            # A registered or runtime Sequential: its last layer is the head
            # (registration order is data flow only there).
            head = model.net[-1]
            width = head.out_features if isinstance(head, torch.nn.Linear) else None
        if getattr(model.params, "net", None) is Nets.TRANSFORMER:
            # The KD step scores (rows, classes) logits: it would refuse a
            # sequence model's output at generation 1, after generation 0 trained.
            raise ValueError(
                "born_again_train distills generations 1+ over (rows, classes) logits, but a TransformerNN "
                "outputs a sequence; use generations=1"
            )
        if width == 1 and bound.arguments["alpha"] > 0:
            raise ValueError(
                "born_again_train distills generations 1+ over class logits, but the head has a single output; "
                "use a 2-class head or generations=1"
            )
        # The KD step's own task rule (#513): a kind it does not train would be
        # refused at generation 1, after generation 0 trained.
        _KD_STEP_TASKS.check(
            getattr(model.task_adapter, "spec", None),
            hint="born_again_train distills generations 1+ with it; use generations=1",
        )
        _refuse_kd_run_settings(model, train_params, alpha=bound.arguments["alpha"])
    runs: list[NNRun] = []
    teacher: NNModel | None = None
    initial_state = copy.deepcopy(model.net.state_dict())
    generation_params = train_params
    for g in range(generations):
        if g > 0:
            model.net.load_state_dict(initial_state)
        if teacher is None:
            run = model.train(params=generation_params)
        else:
            step_fn = kd_train_step_factory(teacher=teacher, **kd_kwargs)
            run = model.train(params=generation_params, train_step_fn=step_fn)
        runs.append(run)

        if g == generations - 1:
            # The last generation has no successor — deep-copying a
            # never-used teacher would only double peak memory at exit.
            break

        # Snapshot the just-trained model as the next generation's
        # teacher. deepcopy duplicates the net's parameters, so the
        # teacher shares none with the student (the KD step refuses one
        # that does); freezing + eval-mode is then enforced here (and
        # again by every KD step as belt-and-braces).
        teacher = copy.deepcopy(model)
        freeze_module(teacher.net)
        generation_params = replace(
            train_params,
            resume_from_run_id=None,
            parent_run_id=run.id,
            resume_from_checkpoint="last",
            resume_mode="auto",
            resume_epochs="additional",
        )

    return runs


def _refuse_kd_run_settings(model: NNModel, train_params: NNTrainParams, *, alpha: float) -> None:
    """Refuse the run settings generation 0's default step accepts and a run
    with the KD step refuses, so none fails after generation 0 trained."""
    from ..plans import _update_budget_problem  # plans imports the whole training API

    problems = []
    if train_params.monitor is not None:
        monitor = train_params.monitor.resolve(train_params.metrics, owner="NNTrainParams.monitor")
        problems.append(
            _monitor_problem(monitor, has_val_loader=train_params.val_loader is not None, default_train_step=False)
        )
    problems.append(_update_budget_problem(train_params.scheduler, kd_train_step_factory, train_params.train_loader))
    for problem in problems:
        if problem is not None:
            raise ValueError(f"born_again_train distills generations 1+ with kd_train_step_factory: {problem}")
    if alpha == 1 and model.task_adapter is None:
        _refuse_placeholder_metrics(train_params.extra_metrics, "born_again_train")
