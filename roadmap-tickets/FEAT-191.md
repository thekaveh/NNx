---
id: FEAT-191
title: "[FEAT-191] Add the SigLIP sigmoid contrastive loss and objective"
labels: ["enhancement", "area: training", "priority: P3", "roadmap: 2026-12-03"]
sources: ["GA Q5 P-SSL-LOSSES S1", "code/gen_a/08_siglip.py"]
depends_on: ["FEAT-193"]
related_issues: [1003]
status: READY
---

**Category:** Training · **Priority:** P3 · **Size:** M · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-191: NNx's only contrastive loss is SimCLR's softmax NT-Xent, available as an imperative step that refuses mixed precision and accumulation. SigLIP's pairwise sigmoid loss, the loss of current image-text encoders, has no NNx form. This ticket adds `nnx.paradigms.siglip`: `sigmoid_contrastive_loss(z1, z2, *, logit_scale, logit_bias)`, a `LogitScaleBias` module holding SigLIP's learnable scale and bias, and `siglip_objective(scale_bias)`, a batch-coupled objective (FEAT-193) that refuses a scale and bias the run would not train. `train_contrastive` and the SimCLR step are unchanged (#1003).

## Context

**What happens today.** `nnx.paradigms.contrastive` has one loss, a softmax over each row (`src/nnx/paradigms/contrastive.py` L27–L33):

```python
def nt_xent_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    *,
    temperature: float | torch.Tensor = 0.5,
) -> torch.Tensor:
    """SimCLR's Normalized Temperature-scaled cross-entropy loss.
```

It is trained through `simclr_train_step_factory`, an imperative step whose helper refuses accumulation and reduced precision (`src/nnx/_step_helpers.py` L370–L384), and through `nnx.embeddings.train_contrastive`, a separate loop (`src/nnx/embeddings/contrastive_trainer.py` L324). No sigmoid loss and no contrastive objective exist.

**Why it matters.** The roadmap study wrote SigLIP as an NNx objective (`code/gen_a/08_siglip.py`): its loss matched open_clip's `SigLipLoss` on the same embeddings ("reference 9.900376  NNx 9.900376  |diff|=0.0e+00"), a two-tower model reached retrieval@1 0.996 on 512 pairs in 300 steps with the scale and bias learned (`t=12.2 b=-10.97`), and the objective form ran under bf16 autocast, which the SimCLR step refuses (`08_siglip.out`). The same run measured why accumulation must be refused: the accumulated gradient of two 64-pair halves differs from the 128-pair gradient by 6.279 times its norm.

**History.**
- #1003 (DEC-027) chose option A on 2026-12-05: `train_contrastive` keeps its own loop. This ticket does not touch `contrastive_trainer.py` or `contrastive.py`; the research proposal's `loss="sigmoid"` option for `text_contrastive_train_step_factory` and `train_contrastive` is a separate follow-up (Scope).
- `nt_xent_loss` accepts a learnable temperature tensor; this ticket follows that pattern for the scale and bias.

**Background for the worker.**
- *SigLIP* (Zhai et al. 2023, "Sigmoid Loss for Language Image Pre-Training", arXiv 2303.15343; SigLIP 2, arXiv 2502.14786; reference implementation open_clip `SigLipLoss`, MIT): for a batch of `B` true pairs with L2-normalized embeddings `x_i`, `y_i`, every pair `(i, j)` is an independent binary problem: `logit_ij = t · ⟨x_i, y_j⟩ + b`, label `z_ij = +1` if `i = j` else `−1`, and `L = −(1/B) Σ_i Σ_j log σ(z_ij · logit_ij)`. The temperature is learned through its log, `t = exp(t')`, with `t' = log 10` and `b = −10` at initialization (the bias offsets the `B² − B` negatives). The `1/B` normalization is open_clip's.
- *Why it is batch-coupled*: every row is a negative for every other row of the batch, so the loss of two half-batches drops the cross-half pairs. FEAT-193's `batch_coupled = True` makes the engine refuse `accumulate_grad_batches > 1` before any run is reserved.
- *Where the scale and bias live*: they are parameters, so the run's optimizer must own them and checkpoints must save them. `LogitScaleBias` is an `nn.Module` the user registers under `model.net` (`net.add_module("siglip", scale_bias)`) before the model and optimizer are built; `check_run` refuses it when it is not a submodule of `model.net` (`submodule_path`, `src/nnx/_step_helpers.py` L137–L140) or when its parameters are frozen or not in any optimizer's param groups.
- *Net contract*: `model.net(a, b)` returns `(z_a, z_b)`, two `(B, D)` tensors. The objective calls `model.net` directly, as `CausalLMObjective` and `RankingObjective` do, because the default batch adapter's `output()` refuses a tuple; objective runs refuse `distributed=` and `compile=` at `747ac31`, so no wrapper is bypassed.
- *Plan signature*: the roadmap plan wrote `sigmoid_contrastive_loss(img, txt, t, b)`. The loss takes `logit_scale` (= `t'`, the log of `t`) and `logit_bias` by keyword, as open_clip and the study do, so the learnable log-scale is passed as is and no `log` is applied to a value that could be non-positive.

**Proposal.**

1. **Create `src/nnx/paradigms/siglip.py`** with exactly this content:

```python
"""SigLIP: the pairwise sigmoid contrastive loss, as a loss and an objective.

SigLIP (Zhai et al., "Sigmoid Loss for Language Image Pre-Training",
2023) scores every pair ``(i, j)`` of a batch of ``B`` paired embeddings
on its own: the logit is ``exp(logit_scale) * <z1_i, z2_j> + logit_bias``
on L2-normalized embeddings, the label is ``+1`` on the diagonal (a true
pair) and ``-1`` elsewhere, and the loss is
``-sum log sigmoid(label * logit)`` over the ``B * B`` pairs, divided by
``B`` (open_clip's normalisation). Unlike a softmax loss (InfoNCE,
:func:`~nnx.paradigms.nt_xent_loss`) no row is normalised against the
others, but every row is still a negative for every other row, so the
loss is batch-coupled: :class:`SigLIPObjective` refuses gradient
accumulation.

The learnable ``logit_scale`` (initialised to ``log 10``) and
``logit_bias`` (initialised to ``-10``) live in a
:class:`LogitScaleBias` module registered under ``model.net``, so the
run's optimizer trains them and checkpoints save them with the net::

    net = TwoTower(...)                     # forward(a, b) -> (z_a, z_b)
    scale_bias = LogitScaleBias()
    net.add_module("siglip", scale_bias)
    model = NNModel(module=net, ...)
    model.train(NNTrainParams(...), objective=siglip_objective(scale_bias))
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .._step_helpers import full_precision, require_real_or_scalar_tensor, submodule_path
from ..nn.params.nn_evaluation_data_point import NNEvaluationDataPoint
from ..objectives import LossTerm, Objective, ObjectiveContext, ObjectiveResult

__all__ = ["LogitScaleBias", "SigLIPObjective", "sigmoid_contrastive_loss", "siglip_objective"]

_TERM = "sigmoid_pair"


def _pair_loss_sum(
    z1: torch.Tensor, z2: torch.Tensor, logit_scale: torch.Tensor | float, logit_bias: torch.Tensor | float
) -> torch.Tensor:
    """``-sum log sigmoid(label * logit)`` over the ``B * B`` pairs (not divided by ``B``)."""
    z1, z2 = F.normalize(z1, dim=-1), F.normalize(z2, dim=-1)
    scale = logit_scale.exp() if isinstance(logit_scale, torch.Tensor) else math.exp(logit_scale)
    logits = scale * z1 @ z2.T + logit_bias
    labels = 2 * torch.eye(z1.shape[0], device=logits.device, dtype=logits.dtype) - 1
    return -F.logsigmoid(labels * logits).sum()


def _check_pair(z1: Any, z2: Any, owner: str) -> None:
    if not isinstance(z1, torch.Tensor) or not isinstance(z2, torch.Tensor):
        raise TypeError(f"{owner} needs two embedding tensors, got {type(z1).__name__} and {type(z2).__name__}")
    if z1.dim() != 2 or z1.shape != z2.shape:
        raise ValueError(
            f"{owner} needs two (B, D) embeddings of the same shape, got {tuple(z1.shape)} and {tuple(z2.shape)}"
        )
    if z1.shape[0] < 2:
        raise ValueError(f"{owner} needs a batch of >= 2 pairs (got {z1.shape[0]}): there are no negatives to contrast")


def sigmoid_contrastive_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    *,
    logit_scale: torch.Tensor | float,
    logit_bias: torch.Tensor | float,
) -> torch.Tensor:
    """SigLIP's pairwise sigmoid loss over the ``B * B`` pairs of a batch, divided by ``B``.

    Args:
        z1: ``(B, D)`` embeddings of one side of each pair (the images).
        z2: ``(B, D)`` embeddings of the other side (the texts); row ``i``
            of ``z1`` and of ``z2`` are a true pair.
        logit_scale: the **log** of the logit multiplier ``t`` (SigLIP's
            ``t'``; ``t = exp(logit_scale)``): a finite real or a
            one-element tensor (a learnable one keeps its gradient).
        logit_bias: the logit bias ``b``: a finite real or a one-element
            tensor.

    Returns:
        Scalar loss tensor: ``-sum_{i,j} log sigmoid(label_ij * logit_ij) / B``.

    Raises:
        TypeError: ``z1`` or ``z2`` is not a tensor.
        ValueError: the embeddings are not two same-shaped ``(B, D)``
            tensors, ``B < 2``, or ``logit_scale`` / ``logit_bias`` is not
            a finite real or a one-element real tensor.
    """
    owner = "sigmoid_contrastive_loss"
    _check_pair(z1, z2, owner)
    require_real_or_scalar_tensor(logit_scale, "logit_scale", owner=owner)
    require_real_or_scalar_tensor(logit_bias, "logit_bias", owner=owner)
    return _pair_loss_sum(z1, z2, logit_scale, logit_bias) / z1.shape[0]


class LogitScaleBias(nn.Module):
    """SigLIP's learnable logit scale (the log of the multiplier ``t``) and bias ``b``.

    Args:
        init_scale: the initial ``logit_scale``; ``log(10)`` as in SigLIP.
        init_bias: the initial ``logit_bias``; ``-10`` as in SigLIP.
    """

    def __init__(self, init_scale: float = math.log(10.0), init_bias: float = -10.0) -> None:
        super().__init__()
        init_scale = require_real_or_scalar_tensor(init_scale, "init_scale", owner="LogitScaleBias")
        init_bias = require_real_or_scalar_tensor(init_bias, "init_bias", owner="LogitScaleBias")
        self.logit_scale = nn.Parameter(torch.tensor(init_scale))
        self.logit_bias = nn.Parameter(torch.tensor(init_bias))


def _views(batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """The two sides of a paired batch: ``(a, b)``, ``(a, b, labels)`` or ``((a, b), labels)``."""
    if isinstance(batch, (list, tuple)):
        if len(batch) == 2 and isinstance(batch[0], (list, tuple)) and len(batch[0]) == 2:
            batch = batch[0]
        if len(batch) >= 2 and torch.is_tensor(batch[0]) and torch.is_tensor(batch[1]):
            return batch[0], batch[1]
    raise ValueError(
        "siglip_objective needs batches of paired inputs: (a, b), (a, b, labels) or ((a, b), labels) tensors; got "
        f"{type(batch).__name__}"
    )


class SigLIPObjective(Objective):
    """SigLIP's pairwise sigmoid loss as an objective — see the module docstring.

    The net is called ``model.net(a, b)`` on the two sides of each pair
    and must return the two ``(B, D)`` embeddings ``(z_a, z_b)``. Each
    microbatch returns one ``"sigmoid_pair"`` term (the pair-loss sum over
    ``B``) and the metrics ``siglip_scale`` (``exp(logit_scale)``) and
    ``siglip_bias``.

    Batch-coupled (``batch_coupled = True``): every row is a negative for
    every other row of its microbatch, so the engine refuses
    ``accumulate_grad_batches`` other than 1.

    Before any run is reserved (:meth:`check_run`) the objective refuses a
    ``scale_bias`` that is not a submodule of ``model.net``, or whose
    parameters are frozen or not owned by the run's optimizers.

    Args:
        scale_bias: the :class:`LogitScaleBias` registered under
            ``model.net``.
        nonfinite: the engine's non-finite policy (``"fail"`` / ``"skip"``).
    """

    batch_coupled = True

    def __init__(self, scale_bias: LogitScaleBias, *, nonfinite: str = "fail") -> None:
        super().__init__(nonfinite=nonfinite)
        if not isinstance(scale_bias, LogitScaleBias):
            raise TypeError(f"siglip_objective needs a LogitScaleBias, got {type(scale_bias).__name__}")
        self.scale_bias = scale_bias

    def check_run(
        self, model: Any, *, optimizers: Mapping[str, torch.optim.Optimizer], callbacks: Sequence[Any]
    ) -> None:
        if not submodule_path(model.net, self.scale_bias):
            raise ValueError(
                "the SigLIP LogitScaleBias must be a submodule of model.net (e.g. "
                "model.net.add_module('siglip', scale_bias)) so the run's optimizer trains it and checkpoints save "
                "it with the net"
            )
        owned = {
            id(p) for optimizer in optimizers.values() for group in optimizer.param_groups for p in group["params"]
        }
        untrained = [n for n, p in self.scale_bias.named_parameters() if not p.requires_grad or id(p) not in owned]
        if untrained:
            raise ValueError(
                f"the run's optimizers do not train the SigLIP parameters {untrained}; leave them trainable "
                "(requires_grad=True) and build the optimizer over model.net after registering the LogitScaleBias"
            )

    def __call__(self, ctx: ObjectiveContext) -> ObjectiveResult:
        model = ctx.model
        model.net.train()
        a, b = (side.to(model.device) for side in _views(ctx.batch))
        out = model.net(a, b)
        if not isinstance(out, (tuple, list)) or len(out) != 2:
            raise ValueError(f"siglip_objective needs model.net(a, b) to return (z_a, z_b), got {type(out).__name__}")
        z_a, z_b = out
        _check_pair(z_a, z_b, "siglip_objective")
        total = _pair_loss_sum(
            full_precision(z_a), full_precision(z_b), self.scale_bias.logit_scale, self.scale_bias.logit_bias
        )
        term = LossTerm(_TERM, total, z_a.shape[0], "mean")
        value = term.value
        assert value is not None  # a batch of >= 2 pairs
        metrics = {
            _TERM: value,
            "siglip_scale": float(self.scale_bias.logit_scale.detach().exp()),
            "siglip_bias": float(self.scale_bias.logit_bias.detach()),
        }
        return ObjectiveResult((term,), NNEvaluationDataPoint(loss=value, metrics=metrics))

    def spec(self) -> dict[str, Any]:
        """The objective's identity: its loss term (it has no other settings)."""
        return {"objective": "siglip", "loss": _TERM}


def siglip_objective(scale_bias: LogitScaleBias, *, nonfinite: str = "fail") -> SigLIPObjective:
    """SigLIP's pairwise sigmoid loss as an objective (see :class:`SigLIPObjective`)."""
    return SigLIPObjective(scale_bias, nonfinite=nonfinite)
```

   Refusals:
   - `sigmoid_contrastive_loss`: non-tensor embeddings (`TypeError("sigmoid_contrastive_loss needs two embedding tensors, got Tensor and list")`); shapes that are not two equal `(B, D)` (`ValueError("sigmoid_contrastive_loss needs two (B, D) embeddings of the same shape, got (4, 3) and (4, 2)")`); `B < 2` (`ValueError("sigmoid_contrastive_loss needs a batch of >= 2 pairs (got 1): there are no negatives to contrast")`); a non-finite or multi-element `logit_scale` / `logit_bias` (`require_real_or_scalar_tensor`).
   - `siglip_objective`: a `scale_bias` that is not a `LogitScaleBias` (`TypeError`); in `check_run`, before any run is reserved, a `scale_bias` outside `model.net` (`ValueError("the SigLIP LogitScaleBias must be a submodule of model.net (e.g. model.net.add_module('siglip', scale_bias)) so the run's optimizer trains it and checkpoints save it with the net")`) or with frozen or unowned parameters (`ValueError("the run's optimizers do not train the SigLIP parameters ['logit_scale', 'logit_bias']; ...")`); per microbatch, a batch that is not `(a, b)`, `(a, b, labels)` or `((a, b), labels)`, and a net that does not return a pair.
   - `accumulate_grad_batches=2`: the engine's FEAT-193 refusal, `SigLIPObjective is batch-coupled (batch_coupled=True): ...`.

   `spec()` returns `{"objective": "siglip", "loss": "sigmoid_pair"}`, the identity FIX-161 reads into the run id.
2. **Exports.** `src/nnx/paradigms/__init__.py`:

```diff
--- a/src/nnx/paradigms/__init__.py
+++ b/src/nnx/paradigms/__init__.py
@@ -14,6 +14,10 @@ Public surface — re-exported from the top-level ``nnx`` package:
     generations, layered on top of :func:`kd_train_step_factory`.
   - :func:`simclr_train_step_factory` + :func:`nt_xent_loss` — SimCLR
     contrastive learning.
+  - :func:`sigmoid_contrastive_loss` + :func:`siglip_objective` /
+    :class:`SigLIPObjective` + :class:`LogitScaleBias` — SigLIP's
+    pairwise sigmoid loss with a learnable scale and bias, as a loss and
+    as a batch-coupled objective.
   - :func:`mixup_train_step_factory` — Mixup augmentation.
   - :func:`cutmix_train_step_factory` — CutMix augmentation (image data).
   - :func:`moe_train_step_factory` — Mixture-of-Experts supervised step
@@ -64,6 +68,7 @@ from .offline_distillation import (
     read_teacher_records,
     write_teacher_records,
 )
+from .siglip import LogitScaleBias, SigLIPObjective, siglip_objective, sigmoid_contrastive_loss
 
 __all__ = [
     "kd_train_step_factory",
@@ -71,6 +76,10 @@ __all__ = [
     "born_again_train",
     "simclr_train_step_factory",
     "nt_xent_loss",
+    "sigmoid_contrastive_loss",
+    "LogitScaleBias",
+    "SigLIPObjective",
+    "siglip_objective",
     "mixup_train_step_factory",
     "cutmix_train_step_factory",
     "moe_train_step_factory",
```

   `src/nnx/__init__.py`:

```diff
--- a/src/nnx/__init__.py
+++ b/src/nnx/__init__.py
@@ -208,6 +208,8 @@ from .paradigms import (
     JEPAObjective,
     JEPAPredictor,
     JEPATrainStep,
+    LogitScaleBias,
+    SigLIPObjective,
     born_again_train,
     build_target_encoder,
     cutmix_train_step_factory,
@@ -220,6 +222,8 @@ from .paradigms import (
     moe_train_step_factory,
     nt_xent_loss,
     random_block_mask,
+    siglip_objective,
+    sigmoid_contrastive_loss,
     simclr_train_step_factory,
     update_ema,
 )
@@ -536,6 +540,10 @@ __all__ = [
     "born_again_train",
     "simclr_train_step_factory",
     "nt_xent_loss",
+    "sigmoid_contrastive_loss",
+    "siglip_objective",
+    "SigLIPObjective",
+    "LogitScaleBias",
     "mixup_train_step_factory",
     "cutmix_train_step_factory",
     # I-JEPA (joint embedding predictive architecture)
```

3. **API reference.** `scripts/docs/api_reference_catalog.txt` §14.2, after `@api nnx.paradigms.contrastive.nt_xent_loss` (L995):

```diff
--- a/scripts/docs/api_reference_catalog.txt
+++ b/scripts/docs/api_reference_catalog.txt
@@ -994,6 +994,16 @@ Each factory returns a `TrainStepFn` for the `train_step_fn=` hook on `NNModel.t
 
 @api nnx.paradigms.contrastive.nt_xent_loss
 
+@api nnx.paradigms.siglip members=
+
+@api nnx.paradigms.siglip.sigmoid_contrastive_loss
+
+@api nnx.paradigms.siglip.siglip_objective
+
+@api nnx.paradigms.siglip.SigLIPObjective
+
+@api nnx.paradigms.siglip.LogitScaleBias
+
 ### 14.3. Augmentation
 
 @api nnx.paradigms.augmentation.mixup_train_step_factory
```

   Regenerate `docs/api.md`: `uv run python -m scripts.docs.build_api_reference`.
4. **Docs.** At the end of `docs/concepts.md` §10.2 (after the paragraph ending "a paired-view `Dataset` is the common pattern.", L1657), add:

   ```markdown
   **SigLIP.** `sigmoid_contrastive_loss(z1, z2, logit_scale=..., logit_bias=...)` is SigLIP's pairwise sigmoid loss: every pair `(i, j)` of the batch is scored on its own, `exp(logit_scale) · cos(z1_i, z2_j) + logit_bias`, against `+1` for a true pair and `−1` otherwise, summed and divided by `B`. `siglip_objective(scale_bias)` trains it as an objective, so the engine's accumulation, mixed precision and clipping apply. The net is called `net(a, b)` on `(a, b)` batches and returns `(z_a, z_b)`. The learnable scale and bias are a `LogitScaleBias` module that you register under `model.net` (`net.add_module("siglip", scale_bias)`) so the optimizer trains them and checkpoints save them; a run refuses one that is not there or not trained. Every row is a negative for every other row, so the objective is batch-coupled and refuses `accumulate_grad_batches` other than 1: raise the batch size instead.
   ```

   In `docs/capabilities.md` §4, replace the **Contrastive and augmentation.** bullet (L138–L139) with:

   ```markdown
   - **Contrastive and augmentation.** SimCLR (NT-Xent), Mixup and CutMix step
     factories, and SigLIP's sigmoid loss as `sigmoid_contrastive_loss` and a
     batch-coupled `siglip_objective` with a learnable scale and bias.
   ```

5. **Tests.** Create `tests/test_siglip.py`:

```python
"""FEAT-191: SigLIP's pairwise sigmoid loss, as a loss and a batch-coupled objective.

The loss equals the open_clip formula on fixed tensors; the objective's
term is the pair-loss sum over B with the learnable scale and bias; the
objective refuses accumulation (batch-coupled), a LogitScaleBias outside
model.net or not owned by the optimizer, and malformed batches and
outputs; a two-tower model learns to retrieve its pairs.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from nnx import (
    LogitScaleBias,
    Losses,
    NNModel,
    NNModelParams,
    NNOptimParams,
    NNTrainParams,
    ObjectiveContext,
    SigLIPObjective,
    siglip_objective,
    sigmoid_contrastive_loss,
)


@pytest.fixture(autouse=True)
def _quiet(monkeypatch, tmp_path):
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    monkeypatch.chdir(tmp_path)


def _reference(z1, z2, scale, bias):
    """open_clip's SigLipLoss value, written out."""
    logits = math.exp(scale) * F.normalize(z1, dim=-1) @ F.normalize(z2, dim=-1).T + bias
    labels = 2 * torch.eye(z1.shape[0]) - 1
    return -F.logsigmoid(labels * logits).sum() / z1.shape[0]


class _TwoTower(torch.nn.Module):
    def __init__(self, d_in: int = 8, d: int = 32, register: bool = True) -> None:
        super().__init__()
        self.image, self.text = torch.nn.Linear(d_in, d), torch.nn.Linear(d_in, d)
        if register:
            self.siglip = LogitScaleBias()

    def forward(self, a, b):
        return self.image(a), self.text(b)


def _model(net: torch.nn.Module) -> NNModel:
    return NNModel(module=net, params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))


def _params(loader, *, accumulate: int = 1, n_epochs: int = 1) -> NNTrainParams:
    optim = NNOptimParams.builder().adam(max_lr=1e-2)
    optim = optim.accumulate_grad(accumulate) if accumulate > 1 else optim
    return NNTrainParams(
        n_epochs=n_epochs,
        train_loader=loader,
        optim=optim.build(),
        seed=0,
        overwrite_existing=True,
        save_phase_checkpoints=False,
    )


def test_the_loss_equals_the_open_clip_formula():
    torch.manual_seed(2)
    a, b = torch.randn(64, 32), torch.randn(64, 32)
    loss = sigmoid_contrastive_loss(a, b, logit_scale=math.log(10.0), logit_bias=-10.0)
    torch.testing.assert_close(loss, _reference(a, b, math.log(10.0), -10.0))
    assert loss.item() == pytest.approx(9.900376, abs=1e-5)  # the roadmap study's numeric check, same seed


def test_a_learnable_scale_and_bias_get_gradients():
    scale_bias = LogitScaleBias()
    assert scale_bias.logit_scale.item() == pytest.approx(math.log(10.0)) and scale_bias.logit_bias.item() == -10.0
    z1, z2 = torch.randn(4, 3), torch.randn(4, 3)
    sigmoid_contrastive_loss(z1, z2, logit_scale=scale_bias.logit_scale, logit_bias=scale_bias.logit_bias).backward()
    assert scale_bias.logit_scale.grad is not None and scale_bias.logit_bias.grad is not None


@pytest.mark.parametrize(
    ("z1", "z2", "kwargs", "error", "message"),
    [
        (torch.randn(4, 3), torch.randn(4, 2), {}, ValueError, r"two \(B, D\) embeddings of the same shape"),
        (torch.randn(1, 3), torch.randn(1, 3), {}, ValueError, r"needs a batch of >= 2 pairs \(got 1\)"),
        (torch.randn(4, 3), [0.0], {}, TypeError, r"needs two embedding tensors, got Tensor and list"),
        (torch.randn(4, 3), torch.randn(4, 3), {"logit_scale": float("nan")}, ValueError, r"logit_scale to be finite"),
        (
            torch.randn(4, 3),
            torch.randn(4, 3),
            {"logit_bias": torch.zeros(2)},
            ValueError,
            r"logit_bias to be a finite",
        ),
    ],
)
def test_the_loss_validates_its_inputs(z1, z2, kwargs, error, message):
    kwargs = {"logit_scale": 0.0, "logit_bias": 0.0, **kwargs}
    with pytest.raises(error, match=message):
        sigmoid_contrastive_loss(z1, z2, **kwargs)


def test_the_objective_returns_the_pair_loss_sum_over_b():
    net = _TwoTower()
    model = _model(net)
    a, b = torch.randn(6, 8), torch.randn(6, 8)
    result = siglip_objective(net.siglip)(ObjectiveContext(model=model, batch=(a, b), epoch_idx=0, batch_idx=0))
    (term,) = result.terms
    with torch.no_grad():
        want = _reference(*net(a, b), net.siglip.logit_scale.item(), net.siglip.logit_bias.item())
    assert term.name == "sigmoid_pair" and term.denominator == 6
    torch.testing.assert_close(term.numerator.detach() / 6, want)
    assert result.record.metrics["siglip_scale"] == pytest.approx(10.0)
    assert result.record.metrics["siglip_bias"] == pytest.approx(-10.0)
    assert SigLIPObjective.batch_coupled is True
    assert siglip_objective(net.siglip).spec() == {"objective": "siglip", "loss": "sigmoid_pair"}


def test_accumulation_is_refused_because_the_loss_is_batch_coupled():
    net = _TwoTower()
    batches = [(torch.randn(8, 8), torch.randn(8, 8))] * 2
    with pytest.raises(ValueError, match=r"^SigLIPObjective is batch-coupled \(batch_coupled=True\)"):
        _model(net).train(_params(batches, accumulate=2), objective=siglip_objective(net.siglip))


def test_the_scale_and_bias_must_be_trained_with_the_net():
    outside = LogitScaleBias()
    with pytest.raises(ValueError, match=r"^the SigLIP LogitScaleBias must be a submodule of model.net"):
        _model(_TwoTower(register=False)).train(
            _params([(torch.randn(4, 8), torch.randn(4, 8))]), objective=siglip_objective(outside)
        )
    net = _TwoTower()
    net.siglip.requires_grad_(False)  # frozen: they would never learn
    with pytest.raises(
        ValueError, match=r"^the run's optimizers do not train the SigLIP parameters \['logit_scale', 'logit_bias'\]"
    ):
        _model(net).train(_params([(torch.randn(4, 8), torch.randn(4, 8))]), objective=siglip_objective(net.siglip))
    with pytest.raises(TypeError, match=r"^siglip_objective needs a LogitScaleBias, got Linear$"):
        siglip_objective(torch.nn.Linear(1, 1))


def test_batches_and_outputs_are_validated():
    net = _TwoTower()
    model = _model(net)

    def call(batch, target=model):
        return siglip_objective(net.siglip)(ObjectiveContext(model=target, batch=batch, epoch_idx=0, batch_idx=0))

    with pytest.raises(ValueError, match=r"^siglip_objective needs batches of paired inputs"):
        call(torch.randn(4, 8))
    call(((torch.randn(4, 8), torch.randn(4, 8)), torch.zeros(4)))  # ((a, b), labels) is accepted

    class OneTower(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.siglip = net.siglip

        def forward(self, a, b):
            return a

    with pytest.raises(
        ValueError, match=r"^siglip_objective needs model.net\(a, b\) to return \(z_a, z_b\), got Tensor$"
    ):
        call((torch.randn(4, 8), torch.randn(4, 8)), _model(OneTower()))


def test_a_two_tower_model_learns_to_retrieve_its_pairs():
    """The roadmap study's toy: 512 latent pairs re-noised per epoch, batch 128 (retrieval@1 0.996 after 300 steps)."""
    torch.manual_seed(0)
    latents = torch.randn(512, 8)

    class Pairs(torch.utils.data.Dataset):
        def __len__(self):
            return len(latents)

        def __getitem__(self, i):
            return latents[i] + 0.1 * torch.randn(8), latents[i] + 0.1 * torch.randn(8)

    loader = torch.utils.data.DataLoader(Pairs(), batch_size=128, shuffle=True)
    net = _TwoTower()
    _model(net).train(_params(loader, n_epochs=25), objective=siglip_objective(net.siglip))
    with torch.no_grad():
        z_a, z_b = net(latents, latents)
        hits = (F.normalize(z_a, dim=-1) @ F.normalize(z_b, dim=-1).T).argmax(1).eq(torch.arange(512))
    assert hits.float().mean() > 0.9
```

6. **CHANGELOG.** Under `## [Unreleased]` → `### Added`:

   ```markdown
   - **SigLIP's sigmoid contrastive loss.** `sigmoid_contrastive_loss` scores every pair of a batch with a sigmoid, as SigLIP does, and `siglip_objective` trains it through `NNModel.train` with a learnable scale and bias (`LogitScaleBias`, registered under `model.net`). The objective is batch-coupled, so gradient accumulation is refused.
   ```

**Worker setup.** Branch from `develop` after FEAT-193 has merged. `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] Written first: the new test file fails on `develop` with FEAT-193 merged (it imports `sigmoid_contrastive_loss`, which does not exist yet). Check: `uv run pytest tests/test_siglip.py -q` on that base with only the test file added reports a collection error
- [ ] The loss equals the open_clip formula on fixed tensors, and equals the study's 9.900376 for `torch.manual_seed(2)`, two `64 × 32` normal tensors, `logit_scale = log 10`, `logit_bias = −10`. Check: `uv run pytest tests/test_siglip.py::test_the_loss_equals_the_open_clip_formula -q`
- [ ] A learnable scale and bias get gradients, and the loss refuses each malformed input of step 1. Check: `uv run pytest tests/test_siglip.py -k "gradients or validates" -q`
- [ ] The objective returns one `"sigmoid_pair"` term with denominator `B`, the scale and bias metrics, and `batch_coupled is True`; accumulation is refused with the FEAT-193 message; a scale and bias outside `model.net` or frozen are refused before any run; malformed batches and outputs are refused. Check: `uv run pytest tests/test_siglip.py -k "objective or accumulation or trained_with or validated" -q`
- [ ] A two-tower model trained with the objective retrieves its pairs at retrieval@1 > 0.9. Check: `uv run pytest tests/test_siglip.py::test_a_two_tower_model_learns_to_retrieve_its_pairs -q`
- [ ] The contrastive step, `nt_xent_loss` and `train_contrastive` are unchanged. Check: `git diff develop --stat -- src/nnx/paradigms/contrastive.py src/nnx/embeddings/` prints nothing, and `uv run pytest tests/test_paradigms_contrastive.py -q` passes
- [ ] Run ids do not change. Check: `uv run pytest tests/test_optimizer_factories.py::test_builtin_run_ids_are_unchanged -q`
- [ ] The new names are exported at both levels and catalogued. Check: `uv run python -c "import nnx, nnx.paradigms; assert all(n in nnx.__all__ and n in nnx.paradigms.__all__ for n in ('sigmoid_contrastive_loss', 'siglip_objective', 'SigLIPObjective', 'LogitScaleBias'))"` and `grep -c "@api nnx.paradigms.siglip" scripts/docs/api_reference_catalog.txt` prints `5`
- [ ] The concepts paragraph is present. Check: `grep -c "^\*\*SigLIP.\*\*" docs/concepts.md` prints `1`
- [ ] `docs/api.md` is regenerated and the docs build is current. Check: `uv run python -m scripts.docs.build_docs --check`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] The CHANGELOG entry of step 6 is present. Check: `grep -c "SigLIP's sigmoid contrastive loss" CHANGELOG.md` prints `1`

## Evidence

| Location | What it shows |
|---|---|
| [contrastive.py L27-L99](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/paradigms/contrastive.py#L27-L99) | `nt_xent_loss` (softmax only) and the view unpacking. |
| [_step_helpers.py L370-L384](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/_step_helpers.py#L370-L384) | The imperative paradigm steps refuse reduced precision and accumulation. |
| [_step_helpers.py L137-L140](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/_step_helpers.py#L137-L140) | `submodule_path`, used by `check_run`. |
| [_step_helpers.py L387-L399](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/_step_helpers.py#L387-L399) | `require_real_or_scalar_tensor`, used for the scale and bias. |
| [jepa_objective.py L175-L237](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/paradigms/jepa_objective.py#L175-L237) | The JEPA objective's `check_run`, the pattern for refusing parameters the optimizer does not own. |
| [contrastive_trainer.py L257-L330](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/embeddings/contrastive_trainer.py#L257-L330) | `text_contrastive_train_step_factory` and `train_contrastive` (#1003), not touched. |
| [api_reference_catalog.txt L991-L995](https://github.com/thekaveh/NNx/blob/747ac31/scripts/docs/api_reference_catalog.txt#L991-L995) | Catalog §14.2. |
| [concepts.md L1648-L1657](https://github.com/thekaveh/NNx/blob/747ac31/docs/concepts.md#L1648-L1657) | §10.2. |
| [capabilities.md L138-L139](https://github.com/thekaveh/NNx/blob/747ac31/docs/capabilities.md#L138-L139) | The contrastive bullet. |
| [Generative A Q5, P-SSL-LOSSES S1](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_generative_a.md#L702) | The proposed loss, module and objective. |
| [08_siglip.py](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/gen_a/08_siglip.py) | The study's objective and two-tower toy. |
| [08_siglip.out](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/gen_a/08_siglip.out) | Exact match with open_clip, retrieval, bf16, the 6.279 accumulation error. |
| [Roadmap report](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md#L392) | Method 8, SigLIP. |
| #1003 | DEC-027, the decision on `train_contrastive` (option A: it keeps its own loop). |

## Scope

**In:** `nnx.paradigms.siglip` (`sigmoid_contrastive_loss`, `LogitScaleBias`, `SigLIPObjective`, `siglip_objective`), the exports, the tests, the concepts paragraph and capabilities bullet, the catalog lines, the regenerated `docs/api.md` and the CHANGELOG entry.

**Out:**
- A `loss="sigmoid"` option for `text_contrastive_train_step_factory` and `train_contrastive` (research S1): a follow-up ticket; DEC-027 (#1003) kept `train_contrastive`'s own loop.
- An objective form of SimCLR (`simclr_objective`, research A1): no ticket in this roadmap.
- Exact accumulation for the sigmoid loss (GradCache, research A3) and SigLIP's chunked multi-device loss.
- A `reduction=` argument (research S1): the loss returns open_clip's `sum / B`.

## Dependencies

**Blocked by:** FEAT-193 (`batch_coupled`).

**Blocks:** none.

**Related:** #1003 (DEC-027: `train_contrastive` stays untouched here). FIX-161 reads `spec()` for objective identity; `SigLIPObjective.spec()` provides it.
