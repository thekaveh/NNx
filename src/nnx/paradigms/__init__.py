"""Alternative training paradigms.

Each factory returns a :class:`nnx.TrainStepFn` for the
``train_step_fn=`` hook on :meth:`NNModel.train`. The training loop,
checkpoint cadence, callbacks, and persistence are unchanged — only
the per-batch update is swapped.

Public surface — re-exported from the top-level ``nnx`` package:

  - :func:`kd_train_step_factory` — Hinton-style knowledge distillation.
  - :func:`feature_kd_train_step_factory` — FitNets-style feature
    distillation (logit-KD + named intermediate-layer MSE).
  - :func:`born_again_train` — iterated self-distillation across G
    generations, layered on top of :func:`kd_train_step_factory`.
  - :func:`simclr_train_step_factory` + :func:`nt_xent_loss` — SimCLR
    contrastive learning.
  - :func:`sigmoid_contrastive_loss` + :func:`siglip_objective` /
    :class:`SigLIPObjective` + :class:`LogitScaleBias` — SigLIP's
    pairwise sigmoid loss with a learnable scale and bias, as a loss and
    as a batch-coupled objective.
  - :func:`mixup_train_step_factory` — Mixup augmentation.
  - :func:`cutmix_train_step_factory` — CutMix augmentation (image data).
  - :func:`moe_train_step_factory` — Mixture-of-Experts supervised step
    with Switch-style load-balancing aux loss.
  - :func:`jepa_train_step_factory` (returning a :class:`JEPATrainStep`)
    + :func:`build_target_encoder` + :func:`update_ema` +
    :func:`random_block_mask` + :class:`JEPAPredictor` — I-JEPA
    self-supervised learning in latent space.
  - :func:`jepa_objective` / :class:`JEPAObjective` — I-JEPA as an
    objective: the shared update engine owns the update and the
    EMA target advances once per committed update.
  - :func:`lejepa_objective` / :class:`LeJEPAObjective` + :class:`SIGReg`
    — LeJEPA: multi-view invariance plus the SIGReg isotropic-Gaussian
    regulariser, as a batch-coupled objective.
  - :func:`dpo_train_step_factory` — Direct Preference Optimization
  - :func:`grpo_objective` / :class:`GRPOObjective` — GRPO, DAPO,
    Dr. GRPO, GSPO and CISPO as an objective: rollouts from
    :meth:`GenerativeNNModel.sample`, group-relative advantages and
    TRL 1.19's loss normalizations.
  - :func:`onpolicy_distill_objective` / :class:`OnPolicyDistillObjective`
    — on-policy distillation: the student samples with
    :meth:`GenerativeNNModel.sample` and a frozen teacher scores every
    token (sampled reverse KL, or the generalized JSD of TRL 1.19's
    ``DistillationTrainer``).
  - :func:`response_logprobs` — summed or per-token log-probabilities
    of responses given their prompts, as the DPO step scores them.
  - :func:`dpo_objective` / :class:`DPOObjective` — the DPO loss
    family (DPO, cDPO, IPO, robust DPO, SLiC hinge, SimPO, ORPO, RPO)
    as an objective: accumulation and mixed precision work, and the
    reference is checkpointed once per run.
  - :func:`kto_objective` / :class:`KTOObjective` — KTO on unpaired
    desirable / undesirable completions
    (:class:`nnx.NNUnpairedPreferenceDataset`), as an objective.
    (Rafailov et al., 2023): chosen-vs-rejected log-ratio objective
    against a frozen reference policy.

Offline teacher distributions — exported from ``nnx.paradigms``
(``nnx.paradigms.offline_distillation``), not the top-level package:
:class:`TeacherRecord` / :class:`TeacherDataset` distill a student from
stored, permissioned teacher probabilities, trained by
:class:`OfflineDistillationObjective` (``KL(teacher ‖ student)`` plus an
optional hard CE, at temperature 1) and scored by
:func:`evaluate_offline`; :func:`write_teacher_records` /
:func:`read_teacher_records` store and load the records.
"""

from __future__ import annotations

from .augmentation import cutmix_train_step_factory, mixup_train_step_factory
from .born_again import born_again_train
from .contrastive import nt_xent_loss, simclr_train_step_factory
from .distillation import feature_kd_train_step_factory, kd_train_step_factory
from .dpo import dpo_train_step_factory, response_logprobs
from .dpo_objective import DPO_LOSS_TYPES, DPOObjective, dpo_objective
from .jepa import (
    JEPAPredictor,
    JEPATrainStep,
    build_target_encoder,
    jepa_train_step_factory,
    random_block_mask,
    update_ema,
)
from .jepa_objective import JEPAObjective, jepa_objective
from .kto_objective import KTOObjective, kto_objective
from .lejepa import LeJEPAObjective, SIGReg, lejepa_objective
from .moe import moe_train_step_factory
from .offline_distillation import (
    OfflineDistillationObjective,
    TeacherDataset,
    TeacherRecord,
    evaluate_offline,
    read_teacher_records,
    write_teacher_records,
)
from .onpolicy_distillation import OnPolicyDistillObjective, onpolicy_distill_objective
from .rl import GRPOObjective, grpo_objective
from .siglip import LogitScaleBias, SigLIPObjective, siglip_objective, sigmoid_contrastive_loss

__all__ = [
    "kd_train_step_factory",
    "feature_kd_train_step_factory",
    "born_again_train",
    "simclr_train_step_factory",
    "nt_xent_loss",
    "sigmoid_contrastive_loss",
    "LogitScaleBias",
    "SigLIPObjective",
    "siglip_objective",
    "mixup_train_step_factory",
    "cutmix_train_step_factory",
    "moe_train_step_factory",
    "jepa_train_step_factory",
    "build_target_encoder",
    "update_ema",
    "random_block_mask",
    "JEPAPredictor",
    "JEPAObjective",
    "jepa_objective",
    "JEPATrainStep",
    "SIGReg",
    "LeJEPAObjective",
    "lejepa_objective",
    "dpo_train_step_factory",
    "grpo_objective",
    "GRPOObjective",
    "onpolicy_distill_objective",
    "OnPolicyDistillObjective",
    "response_logprobs",
    "DPOObjective",
    "dpo_objective",
    "DPO_LOSS_TYPES",
    "KTOObjective",
    "kto_objective",
    "TeacherRecord",
    "TeacherDataset",
    "OfflineDistillationObjective",
    "evaluate_offline",
    "read_teacher_records",
    "write_teacher_records",
]
