---
id: FEAT-189
title: "[FEAT-189] Add a flow-matching objective"
labels: ["enhancement", "area: training", "priority: P2", "roadmap: 2026-12-03"]
sources: ["GA Q5 P-FLOW F1", "code/gen_a/01_flow_matching.py"]
depends_on: ["FEAT-188", "FEAT-193"]
related_issues: [960, 1136, 257]
status: READY
---

**Category:** Training · **Priority:** P2 · **Size:** L · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-189: `nnx.diffusion` trains only DDPM noise prediction on integer timesteps. Flow matching (rectified flow), the training method of current image and audio generators, needs a user-written objective of about 130 lines. This ticket adds `nnx.diffusion.flow`: `flow_matching_objective(...)` and `FlowMatchingObjective`, a `StochasticObjective` (FEAT-188) with velocity or clean-sample (`"x"`) prediction, uniform or logit-normal times (`TimeSampler`), an optional minibatch optimal-transport coupling, and label dropout for classifier-free guidance. OT coupling needs SciPy, which is not an NNx dependency, so it comes with a new `flow-ot` extra. The sampler is FEAT-190.

## Context

**What happens today.** The package docstring (`src/nnx/diffusion/__init__.py` L1) reads "Diffusion (DDPM-style) training and sampling.", and its one objective draws integer timesteps for noise prediction (`src/nnx/diffusion/objective.py` L145–L146):

```python
            t = torch.randint(0, self.schedule.T, (x_0.shape[0],), generator=self.generator)
            eps = torch.randn(x_0.shape, generator=self.generator, dtype=x_0.dtype)
```

There is no continuous-time objective. SciPy, which OT coupling needs for its assignment solver, was removed from the dependencies (`pyproject.toml` L97–L99):

```toml
# Removed from `dependencies`:
#   * `scipy` — not imported anywhere in src/tests/examples; still
#     installed transitively via scikit-learn.
```

Nothing in `src/`, `tests/` or `examples/` imports it at `747ac31`, and `nnx._optional.DOMAIN_EXTRAS` (`src/nnx/_optional.py` L25–L40) has no entry for it. It is nevertheless always installed: scikit-learn, a core dependency, requires it, and `import nnx` already loads it through scikit-learn.

**Why it matters.** The roadmap study wrote flow matching as an NNx objective (`code/gen_a/01_flow_matching.py`, grade B: it works through the Objective API, with boilerplate): it matched the reference implementation to `|diff| = 0.0` for velocity, x-prediction with logit-normal times, and OT coupling, and the objective form trained under bf16 autocast with `accumulate_grad(2)`, which the imperative `diffusion_train_step_factory` refuses (`01_flow_matching.out`). On a 2-D mixture, 1,500 steps gave MMD² 0.0043 (CFM) and 0.0010 (OT-CFM) against 0.0152 for the shipped DDPM objective with 50 sampling steps. Making it a library objective turns that script into one call.

**History.**
- #257 (FEAT-040) added `DiffusionObjective`, the objective form with its own checkpointed generator. FEAT-188 moves that generator into `StochasticObjective`, which this objective subclasses.
- #960 (FEAT-111, open) shares the DDPM forward noising `x_t = √ᾱ_t·x_0 + √(1−ᾱ_t)·ε`. The flow path `x_t = t·x_1 + (1−t)·x_0` is a different formula with no schedule, so this ticket does not use or touch `q_sample` / `_extract`.
- FIX-151 (#1136, open, P2) lands before this ticket. It registers six packages in `DOMAIN_EXTRAS` (the last is `"IPython"`), rewrites the `nnx._optional` module docstring, and replaces the hard-coded set in `tests/test_optional_extras.py` with a scan of `src/nnx` that also reads `require("<module>", ...)` calls. Step 4 is written against the code as FIX-151 leaves it: it adds ``flow-ot`` to the docstring's extras list and ``scipy`` to its `import nnx` sentence, and adds the `"scipy"` entry; the scan finds `require("scipy.optimize", ...)` in `flow.py`, so the test file needs no edit.
- FEAT-162 (#1210) and FEAT-207 (#1255) also add one registry entry, one docstring extra, one extra and one README line each. Each anchors on different lines (`"wandb"` / ``` ``wandb`` and ``notebook`` ``` and `"optuna"` / ``` ``hub``, ```), so the three apply in any order.

**Background for the worker.**
- *Flow matching* (Lipman et al. 2022, arXiv 2210.02747) and *rectified flow* (Liu et al. 2022, arXiv 2209.03003): learn a velocity field `v(x, t)` whose ODE `dx/dt = v` carries noise to data. On the straight path `x_t = t·x_1 + (1−t)·x_0` (`x_0 ~ N(0, I)` noise, `x_1` data, `t = 1` is data, as in `torchcfm` and JiT) the regression target is the constant velocity `x_1 − x_0`, and the loss is the mean squared error. It is a sum over samples, so accumulation is exact for the independent coupling.
- *x-prediction* (JiT, Li & He 2025, "Back to Basics: Let Denoising Generative Models Denoise", repository `LTH14/JiT`, MIT): the net predicts the clean sample `x̂_1`; the loss is taken on the implied velocity `(x̂_1 − x_t) / (1 − t)` against `(x_1 − x_t) / (1 − t)`, with `1 − t` clamped below at `t_eps` (0.05) because it vanishes at `t = 1`.
- *Logit-normal times* (Esser et al. 2024, Stable Diffusion 3, arXiv 2403.03206): `t = sigmoid(m + s·n)`, `n ~ N(0, 1)`, weights the middle of the path; `TimeSampler.logit_normal(mean, std)`.
- *Minibatch OT coupling* (OT-CFM, Tong et al. 2023, arXiv 2302.00482; reference `torchcfm`, MIT): inside each microbatch, re-pair noise rows and data rows by the exact assignment that minimizes the total squared Euclidean distance (`scipy.optimize.linear_sum_assignment` on the `B × B` cost). Straighter paths, lower variance. The pairing depends on the whole microbatch, so it is batch-coupled (FEAT-193) and refuses accumulation. Class labels follow their data rows.
- *Label dropout for classifier-free guidance* (Ho & Salimans 2022, arXiv 2207.12598): train one class-conditional net and, per sample with probability `p`, replace the label by a reserved "no label" id `null_label`, so the same net also learns the unconditional velocity. FEAT-190's sampler mixes the two.
- *Optional packages* (`src/nnx/_optional.py`): every package NNx imports on use is registered in `DOMAIN_EXTRAS` as `package -> (extra, pip requirement)`, and `require(module, feature)` imports it or raises `ImportError("<feature> needs <package>: pip install \"thekaveh-nnx[<extra>]\" (or pip install <requirement>)")`. Tests that need the package call `pytest.importorskip`. The roadmap's rule is that every new third-party import goes through `require` with an extra. For SciPy the extra installs nothing new (scikit-learn already pulls it in): it declares NNx's own direct requirement and its floor (`scipy>=1.10`), and the `require` refusal covers an environment where SciPy is missing. CI installs every extra (`uv sync --frozen --all-extras`), and `uv lock --check` fails when `pyproject.toml` and `uv.lock` disagree.
- *The study's design, kept here*: research F1 put `null_label` on the net and named the dropout `cond_dropout`; NNx nets have no `null_label` attribute, so the objective takes `null_label=` and `label_dropout=` (the plan's name). Research F1's `sigma` (Gaussian path width) and `data_at=0` (mirrored path) are out of scope (see Scope).

**Proposal.**

1. **Create `src/nnx/diffusion/flow.py`** with exactly this content:

```python
"""Flow matching (rectified flow) as an objective.

Flow matching trains a net ``v(x_t, t)`` to predict the velocity of a
straight path from a noise sample ``x_0 ~ N(0, I)`` to a data sample
``x_1``::

    x_t = t * x_1 + (1 - t) * x_0        (t = 0 is noise, t = 1 is data)
    target velocity = x_1 - x_0

Train with::

    model.train(NNTrainParams(...), objective=flow_matching_objective(seed=0))

Sampling integrates ``dx/dt = v(x, t)`` from ``t = 0`` (noise) to
``t = 1`` (data) with an ODE solver.

For each microbatch the objective returns one ``"velocity_mse"`` loss
term: the **sum** of squared errors between the predicted and the target
velocity over every element, normalized by the element count, so
microbatches ``[2, 1]`` take the update of the full batch of 3 for
the same draws. ``coupling="ot"`` pairs noise and data inside each
microbatch and is therefore batch-coupled: the engine refuses it with
gradient accumulation.

The noise, the times and the label-dropout coin flips come from the
objective's own checkpointed CPU generator (:class:`~nnx.StochasticObjective`):
a stateful warm resume continues the stream.

The net is called ``net(x_t, t)``, or ``net(x_t, t, labels)`` when
``null_label`` is set; ``t`` is a float tensor of shape ``(B,)`` in
``[0, 1]`` in the input's dtype. :class:`DiffusionMLP` embeds step-scale
timesteps (``0 .. T-1``), so a net built on it scales ``t`` itself (for
example by 1000).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, Optional

import torch

from .._optional import require
from .._step_helpers import first_input, full_precision
from .._validation import require_count, require_finite_real
from ..nn.params.nn_evaluation_data_point import NNEvaluationDataPoint
from ..objectives import LossTerm, ObjectiveContext, ObjectiveResult, StochasticObjective, _callable_name

__all__ = ["FlowMatchingObjective", "TimeSampler", "flow_matching_objective"]

FlowNoiseFn = Callable[[torch.Tensor, torch.Generator], "tuple[torch.Tensor, torch.Tensor]"]

_TERM = "velocity_mse"
_OWNER = "flow_matching_objective"
_PREDICTIONS = ("velocity", "x")
_COUPLINGS = ("independent", "ot")
_TIME_KINDS = ("uniform", "logit_normal")


@dataclass(frozen=True)
class TimeSampler:
    """The distribution of flow-matching times ``t`` in ``[0, 1]`` (``t = 1`` is data).

    Build one with :meth:`uniform` or :meth:`logit_normal`.
    """

    kind: str = "uniform"
    mean: float = 0.0
    std: float = 1.0

    def __post_init__(self) -> None:
        if self.kind not in _TIME_KINDS:
            raise ValueError(f"TimeSampler kind must be 'uniform' or 'logit_normal', got {self.kind!r}")
        object.__setattr__(self, "mean", require_finite_real(self.mean, "mean", owner="TimeSampler"))
        object.__setattr__(
            self, "std", require_finite_real(self.std, "std", owner="TimeSampler", minimum=0.0, exclusive_min=True)
        )

    @classmethod
    def uniform(cls) -> TimeSampler:
        """``t ~ Uniform(0, 1)``."""
        return cls("uniform")

    @classmethod
    def logit_normal(cls, mean: float = 0.0, std: float = 1.0) -> TimeSampler:
        """``t = sigmoid(mean + std * n)`` with ``n ~ N(0, 1)``."""
        return cls("logit_normal", mean, std)

    def draw(self, n: int, generator: torch.Generator) -> torch.Tensor:
        """``n`` float32 times from ``generator``, on its device."""
        if self.kind == "uniform":
            return torch.rand(n, generator=generator, device=generator.device)
        return torch.sigmoid(self.mean + self.std * torch.randn(n, generator=generator, device=generator.device))

    def spec(self) -> dict[str, Any]:
        """The sampler's settings, for the objective's spec."""
        if self.kind == "uniform":
            return {"kind": "uniform"}
        return {"kind": self.kind, "mean": self.mean, "std": self.std}


class FlowMatchingObjective(StochasticObjective):
    """Conditional flow matching as an objective — see the module docstring.

    Callable as an objective and a checkpointable component named
    ``"flow_matching.objective"``: its state is the objective spec and the
    generator's state, so a stateful resume draws what an uninterrupted
    run would have drawn. A resume with other settings is refused before
    anything is restored.

    Args:
        prediction: ``"velocity"`` (the net predicts ``x_1 - x_0``) or
            ``"x"`` (the net predicts the clean sample ``x_1``; the loss is
            taken on the velocity it implies, ``(out - x_t) / (1 - t)``,
            with ``1 - t`` clamped to at least ``t_eps``).
        time_sampler: the distribution of ``t``; ``None`` is
            :meth:`TimeSampler.uniform`.
        coupling: ``"independent"`` (each data sample keeps its own noise)
            or ``"ot"`` (exact minibatch optimal-transport pairing by
            squared Euclidean distance; needs SciPy, extra ``flow-ot``;
            batch-coupled, so accumulation is refused).
        label_dropout: the probability, per sample, of replacing its label
            with ``null_label`` (classifier-free guidance training). Needs
            ``null_label``.
        null_label: ``None`` trains an unconditional net ``net(x_t, t)``.
            An integer trains a class-conditional net ``net(x_t, t,
            labels)`` on ``(x, labels)`` batches; it is the label id the
            net reads as "no label".
        t_eps: the clamp of ``1 - t`` for ``prediction="x"``.
        seed: seeds the objective's generator; ``None`` draws one seed from
            the global RNG at first use.
        noise_fn: optional ``(x_1, generator) -> (t, x_0)``: ``t`` shaped
            ``(B,)`` in ``[0, 1]``, ``x_0`` shaped and typed like ``x_1``.
            Replaces the default draws (noise first, then times).
        nonfinite: the engine's non-finite policy (``"fail"`` / ``"skip"``).
    """

    component_id = "flow_matching.objective"
    spec_label = "flow-matching objective"
    resume_hint = "resume with the same flow-matching settings"

    def __init__(
        self,
        *,
        prediction: Literal["velocity", "x"] = "velocity",
        time_sampler: Optional[TimeSampler] = None,
        coupling: Literal["independent", "ot"] = "independent",
        label_dropout: float = 0.0,
        null_label: Optional[int] = None,
        t_eps: float = 0.05,
        seed: Optional[int] = None,
        noise_fn: Optional[FlowNoiseFn] = None,
        nonfinite: str = "fail",
    ) -> None:
        super().__init__(seed=seed, nonfinite=nonfinite)
        if prediction not in _PREDICTIONS:
            raise ValueError(f"{_OWNER} prediction must be 'velocity' or 'x', got {prediction!r}")
        if time_sampler is None:
            time_sampler = TimeSampler.uniform()
        if not isinstance(time_sampler, TimeSampler):
            raise TypeError(f"{_OWNER} time_sampler must be a TimeSampler, got {type(time_sampler).__name__}")
        if coupling not in _COUPLINGS:
            raise ValueError(f"{_OWNER} coupling must be 'independent' or 'ot', got {coupling!r}")
        label_dropout = require_finite_real(
            label_dropout, "label_dropout", owner=_OWNER, minimum=0.0, maximum=1.0, exclusive_max=True
        )
        if null_label is not None:
            null_label = require_count(null_label, "null_label", owner=_OWNER, minimum=0)
        if label_dropout > 0.0 and null_label is None:
            raise ValueError(
                f"{_OWNER} label_dropout={label_dropout} needs null_label, the label id the net reads as 'no label'"
            )
        t_eps = require_finite_real(
            t_eps, "t_eps", owner=_OWNER, minimum=0.0, maximum=1.0, exclusive_min=True, exclusive_max=True
        )
        if noise_fn is not None and not callable(noise_fn):
            raise TypeError(f"{_OWNER} noise_fn must be callable, got {type(noise_fn).__name__}")
        if coupling == "ot":
            require("scipy.optimize", f"{_OWNER}(coupling='ot')")  # refuse now, not at the first batch
        self.prediction = prediction
        self.time_sampler = time_sampler
        self.coupling = coupling
        self.label_dropout = label_dropout
        self.null_label = null_label
        self.t_eps = t_eps
        self.noise_fn = noise_fn
        # The OT pairing matches each sample against its whole microbatch.
        self.batch_coupled = coupling == "ot"

    # ---------- the objective ----------

    def draw(self, x_1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """This microbatch's noise ``x_0`` and times ``t``, on ``x_1``'s device and dtype."""
        if self.noise_fn is not None:
            t, x_0 = self.noise_fn(x_1, self.generator)
        else:
            # Noise first, then times, both on the CPU generator: the stream is
            # the same on every device.
            x_0 = torch.randn(x_1.shape, generator=self.generator, dtype=x_1.dtype)
            t = self.time_sampler.draw(x_1.shape[0], self.generator)
        if t.shape != (x_1.shape[0],) or x_0.shape != x_1.shape or x_0.dtype != x_1.dtype:
            raise ValueError(
                f"noise_fn must return t of shape ({x_1.shape[0]},) and x_0 shaped and typed like x_1 "
                f"({tuple(x_1.shape)}, {x_1.dtype}); got {tuple(t.shape)} and {tuple(x_0.shape)}, {x_0.dtype}"
            )
        t = t.to(device=x_1.device, dtype=x_1.dtype)
        if self.noise_fn is not None and bool(((t < 0) | (t > 1)).any()):  # one sync
            raise ValueError("noise_fn returned times outside [0, 1]")
        return x_0.to(x_1.device), t

    def _inputs(self, model: Any, batch: Any) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """The batch's data ``x_1`` and, when ``null_label`` is set, its labels, on the model's device."""
        if self.null_label is None:
            return first_input(model, batch, who=_OWNER), None
        args, kwargs, labels = model._split_batch(batch)
        inputs = [*args, *kwargs.values()]
        if len(inputs) != 1 or labels is None:
            raise ValueError(
                f"{_OWNER} with null_label={self.null_label} needs (x, labels) batches: one input and integer class "
                f"labels as the target; the model's batch split gave {len(inputs)} input(s) and "
                f"{'no' if labels is None else 'a'} target"
            )
        x_1 = inputs[0].to(model.device)
        if (
            not isinstance(labels, torch.Tensor)
            or labels.dtype not in (torch.int32, torch.int64)
            or labels.shape != (x_1.shape[0],)
        ):
            got = f"{tuple(labels.shape)} {labels.dtype}" if isinstance(labels, torch.Tensor) else type(labels).__name__
            raise ValueError(
                f"{_OWNER} needs int64 (or int32) class labels of shape ({x_1.shape[0]},) as the batch target, got {got}"
            )
        return x_1, labels.to(model.device).long()

    def _ot_pairs(self, x_0: torch.Tensor, x_1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Row and column indices of the exact minibatch OT pairing (squared Euclidean cost)."""
        optimize = require("scipy.optimize", f"{_OWNER}(coupling='ot')")
        cost = torch.cdist(full_precision(x_0.flatten(1)), full_precision(x_1.flatten(1))).pow(2)
        rows, cols = optimize.linear_sum_assignment(cost.detach().cpu().numpy())
        return torch.as_tensor(rows, device=x_1.device), torch.as_tensor(cols, device=x_1.device)

    def __call__(self, ctx: ObjectiveContext) -> ObjectiveResult:
        model = ctx.model
        model.net.train()
        x_1, labels = self._inputs(model, ctx.batch)
        if x_1.shape[0] == 0 or x_1.numel() == 0:
            raise ValueError(f"{_OWNER} got an empty batch: there is no flow to match")
        if not x_1.is_floating_point():
            raise TypeError(f"{_OWNER} needs floating-point inputs, got {x_1.dtype}")
        x_0, t = self.draw(x_1)
        if self.coupling == "ot":
            rows, cols = self._ot_pairs(x_0, x_1)
            x_0, x_1 = x_0[rows], x_1[cols]
            labels = None if labels is None else labels[cols]
        null_label = self.null_label
        if labels is not None and null_label is not None and self.label_dropout > 0.0:
            drop = torch.rand(labels.shape[0], generator=self.generator).to(labels.device) < self.label_dropout
            labels = torch.where(drop, torch.full_like(labels, null_label), labels)
        t_b = t.view(-1, *([1] * (x_1.dim() - 1)))
        x_t = t_b * x_1 + (1 - t_b) * x_0
        # Through the model's batch adapter, whose output() extracts a non-tensor return.
        out = model._net_forward((x_t, t) if labels is None else (x_t, t, labels), {})
        if out.shape != x_1.shape:  # a broadcast would train on a wrong loss silently
            raise ValueError(
                f"the flow-matching net must return a tensor of the input's shape {tuple(x_1.shape)}, "
                f"got {tuple(out.shape)}"
            )
        out = full_precision(out)
        if self.prediction == "velocity":
            target = x_1 - x_0
        else:  # the net predicts clean x; the loss is taken on the velocity it implies
            one_minus_t = (1 - t_b).clamp_min(self.t_eps)
            out = (out - x_t) / one_minus_t
            target = (x_1 - x_t) / one_minus_t
        error = out - full_precision(target)
        term = LossTerm(_TERM, error.pow(2).sum(), error.numel(), "mean")
        value = term.value
        assert value is not None  # a non-empty batch always has elements
        return ObjectiveResult((term,), NNEvaluationDataPoint(loss=value, metrics={_TERM: value}))

    # ---------- checkpointable component, through StochasticObjective ----------

    def spec(self) -> dict[str, Any]:
        """The loss term and every setting that changes the draws or the loss, ``seed`` and ``noise_fn``
        included: part of the run id (FIX-161) and what a resume must match."""
        noise = self.noise_fn
        return {
            "objective": "flow_matching",
            "loss": _TERM,
            "prediction": self.prediction,
            "time_sampler": self.time_sampler.spec(),
            "coupling": self.coupling,
            "label_dropout": self.label_dropout,
            "null_label": self.null_label,
            "t_eps": self.t_eps,
            "seed": self.seed,
            "noise_fn": None if noise is None else _callable_name(noise),
        }


def flow_matching_objective(
    *,
    prediction: Literal["velocity", "x"] = "velocity",
    time_sampler: Optional[TimeSampler] = None,
    coupling: Literal["independent", "ot"] = "independent",
    label_dropout: float = 0.0,
    null_label: Optional[int] = None,
    t_eps: float = 0.05,
    seed: Optional[int] = None,
    noise_fn: Optional[FlowNoiseFn] = None,
    nonfinite: str = "fail",
) -> FlowMatchingObjective:
    """Conditional flow matching as an objective (see :class:`FlowMatchingObjective`)."""
    return FlowMatchingObjective(
        prediction=prediction,
        time_sampler=time_sampler,
        coupling=coupling,
        label_dropout=label_dropout,
        null_label=null_label,
        t_eps=t_eps,
        seed=seed,
        noise_fn=noise_fn,
        nonfinite=nonfinite,
    )
```

   Behaviour and refusals, all at construction unless noted:
   - `prediction` other than `"velocity"` / `"x"`: `ValueError("flow_matching_objective prediction must be 'velocity' or 'x', got 'eps'")`.
   - `time_sampler` not a `TimeSampler`: `TypeError`. `TimeSampler("beta")`: `ValueError("TimeSampler kind must be 'uniform' or 'logit_normal', got 'beta'")`; `std <= 0`: `ValueError("TimeSampler requires std > 0, got 0.0")`.
   - `coupling` other than `"independent"` / `"ot"`: `ValueError`. `coupling="ot"` without SciPy: `ImportError("flow_matching_objective(coupling='ot') needs scipy: pip install \"thekaveh-nnx[flow-ot]\" (or pip install 'scipy>=1.10')")`, at construction, not at the first batch.
   - `label_dropout` outside `[0, 1)`, a negative `null_label`, `t_eps` outside `(0, 1)`: `ValueError` from `require_finite_real` / `require_count`. `label_dropout > 0` without `null_label`: `ValueError("flow_matching_objective label_dropout=0.1 needs null_label, the label id the net reads as 'no label'")`.
   - Per microbatch: an empty batch, non-floating inputs (`TypeError`), a conditional objective (`null_label` set) given batches that are not `(x, labels)` or labels that are not int64/int32 of shape `(B,)`, a net output of another shape, and `noise_fn` times outside `[0, 1]` are refused with the messages in the code.
   - The draw order on the CPU generator is fixed and documented: noise `randn(x_1.shape)`, then the `B` times, then (when `label_dropout > 0`) `B` uniform coin flips. `batch_coupled` is `True` exactly when `coupling="ot"`.
   - `spec()` records every setting, `seed` included, and the name of `noise_fn` as FIX-161's `_callable_name` (`src/nnx/objectives.py`) gives it, as for `DiffusionObjective`. It feeds the run id (FIX-161), so two runs that differ only in the objective's seed get different ids. `resume_spec()` is the inherited default, `spec()`: this objective has no older checkpoints to stay compatible with, so a resume must also use the same seed and `noise_fn`.
2. **`src/nnx/diffusion/__init__.py`**: add the docstring bullet, the import and the three names:

```diff
--- a/src/nnx/diffusion/__init__.py
+++ b/src/nnx/diffusion/__init__.py
@@ -17,6 +17,11 @@ Public surface (all reachable via ``nnx.diffusion.<name>``; all but
     the update (accumulation, mixed precision, clipping), and the
     timesteps and noise come from the objective's own checkpointed
     generator.
+  - :func:`flow_matching_objective` / :class:`FlowMatchingObjective` —
+    flow matching (rectified flow) as an objective, with
+    :class:`TimeSampler` choosing the times; velocity or clean-sample
+    prediction, an optional minibatch optimal-transport coupling, and
+    label dropout for classifier-free guidance.
   - :func:`sinusoidal_time_embed` — sinusoidal positional embedding for
     timestep conditioning; subpackage-only (``nnx.diffusion.sinusoidal_time_embed``)
     so callers building custom diffusion nets can reuse the same embedding
@@ -28,6 +33,7 @@ introduced earlier — no Trainer or NNModel changes needed.
 
 from __future__ import annotations
 
+from .flow import FlowMatchingObjective, TimeSampler, flow_matching_objective
 from .nets import DiffusionMLP, sinusoidal_time_embed
 from .objective import DiffusionObjective, diffusion_objective
 from .sampling import sample
@@ -37,10 +43,13 @@ from .training import diffusion_train_step_factory
 __all__ = [
     "DiffusionMLP",
     "DiffusionObjective",
+    "FlowMatchingObjective",
     "NoiseSchedule",
     "NoiseSchedulers",
+    "TimeSampler",
     "diffusion_objective",
     "diffusion_train_step_factory",
+    "flow_matching_objective",
     "sample",
     "sinusoidal_time_embed",
 ]
```

3. **`src/nnx/__init__.py`**: re-export the three names at top level:

```diff
--- a/src/nnx/__init__.py
+++ b/src/nnx/__init__.py
@@ -67,10 +67,13 @@ from .components import ComponentRegistry, ComponentRestoreError, ComponentSpec,
 from .diffusion import (
     DiffusionMLP,
     DiffusionObjective,
+    FlowMatchingObjective,
     NoiseSchedule,
     NoiseSchedulers,
+    TimeSampler,
     diffusion_objective,
     diffusion_train_step_factory,
+    flow_matching_objective,
     sample,
 )
 
@@ -530,6 +533,9 @@ __all__ = [
     "diffusion_train_step_factory",
     "diffusion_objective",
     "DiffusionObjective",
+    "flow_matching_objective",
+    "FlowMatchingObjective",
+    "TimeSampler",
     "sample",
     # Training paradigms
     "paradigms",
```

4. **The `flow-ot` extra.** In `pyproject.toml`, after the `optuna` extra:

```diff
--- a/pyproject.toml
+++ b/pyproject.toml
@@ -193,6 +193,9 @@ jev = ["typesafe-sdk>=0.7,<0.8"]
 # Budgeted experiment search (FEAT-033): nnx.search drives an Optuna study;
 # `import nnx` never imports it.
 optuna = ["optuna>=4.0,<6"]
+# Minibatch optimal-transport pairing for flow matching
+# (`flow_matching_objective(coupling="ot")`): SciPy's linear_sum_assignment.
+flow-ot = ["scipy>=1.10"]
 docs = [
     "cairosvg==2.9.1",
     "mkdocs>=1.5,<2",
```

   Register it in `src/nnx/_optional.py`, as FIX-151 (#1136) leaves it. Make these three exact replacements in that file (ruff ignores E501, so a longer docstring line needs no re-wrap):
   - In `DOMAIN_EXTRAS`, on a new line directly after its last entry, `"IPython": ("notebook", "ipython"),`, add `"scipy": ("flow-ot", "'scipy>=1.10'"),`.
   - In the module docstring's extras list (L7 after FIX-151), replace ``` ``optuna``, ``hub``, ``` with ``` ``optuna``, ``flow-ot``, ``hub``, ```.
   - In the module docstring's `import nnx` sentence (L12–L14 after FIX-151), replace

     ```text
     subclasses its mixin when it is installed) and ``tokenizers`` (the module
     behind ``nnx.NNTokenizerParams`` imports it when it is installed); the
     others are imported when a feature that uses them runs. :func:`require`
     ```

     with

     ```text
     subclasses its mixin when it is installed), ``tokenizers`` (the module
     behind ``nnx.NNTokenizerParams`` imports it when it is installed) and
     ``scipy`` (scikit-learn, a core dependency, imports it); the others are
     imported when a feature that uses them runs. :func:`require`
     ```

     The sentence then reads "``import nnx`` loads none of them except ``huggingface_hub`` (…), ``tokenizers`` (…) and ``scipy`` (scikit-learn, a core dependency, imports it)", which is true: `import nnx` already loads SciPy through scikit-learn.

   `tests/test_optional_extras.py` needs no edit. FIX-151's `test_the_registry_covers_every_optional_package_nnx_imports_on_use` scans `src/nnx` and finds `require("scipy.optimize", ...)` in `flow.py`; SciPy's distribution is not a `[project] dependencies` entry, so the test fails without the `"scipy"` entry and passes with it. `test_every_registered_package_names_an_extra_that_installs_it` checks that the `flow-ot` extra lists `scipy`.

   List the extra in `README.md` §2.3 (`tests/test_docs_projection.py::test_install_guidance_separates_the_release_from_the_current_source` requires every extra there), then regenerate `PYPI_README.md` with `uv run python -m scripts.docs.build_pypi_readme`, which adds the same line:

```diff
--- a/README.md
+++ b/README.md
@@ -109,6 +109,7 @@ pip install "thekaveh-nnx[viz]"                 # nnx.viz: summary + weight_hist
 pip install "thekaveh-nnx[viz-interactive]"     # adds Netron browser viewer for nnx.viz.netron_export(launch=True)
 pip install "thekaveh-nnx[jev]"                 # nnx.decisions.JevProvider (hosted Jev models)
 pip install "thekaveh-nnx[optuna]"              # nnx.search: budgeted experiment search
+pip install "thekaveh-nnx[flow-ot]"             # flow_matching_objective(coupling="ot"): SciPy's assignment solver
 pip install "thekaveh-nnx[notebook]"            # IPython clear_output for legacy function callbacks in notebooks
 pip install "thekaveh-nnx[docs]"                # local documentation build toolchain
 ```
```

   Run `uv lock` with the pinned uv (`uv==0.13.9`, `requirements-tools.txt` L2). The lock gains only the `flow-ot` extra's entries and `"flow-ot"` in `provides-extras`; SciPy is already locked (1.17.1 for Python < 3.12, 1.18.0 above) through scikit-learn, so no package is added.
5. **API reference.** In `scripts/docs/api_reference_catalog.txt` §13, after `@api nnx.diffusion.objective.DiffusionObjective` (L951):

```diff
--- a/scripts/docs/api_reference_catalog.txt
+++ b/scripts/docs/api_reference_catalog.txt
@@ -950,6 +950,14 @@ PTQ INT8 weight-only + QAT 8da4w via [`torchao`](https://github.com/pytorch/ao)
 
 @api nnx.diffusion.objective.DiffusionObjective
 
+@api nnx.diffusion.flow members=
+
+@api nnx.diffusion.flow.flow_matching_objective
+
+@api nnx.diffusion.flow.FlowMatchingObjective
+
+@api nnx.diffusion.flow.TimeSampler
+
 @api nnx.diffusion.sampling.sample
 
 ## 14. Training paradigms (`nnx.paradigms`)
```

   Regenerate `docs/api.md`: `uv run python -m scripts.docs.build_api_reference`.
6. **Docs.** In `docs/concepts.md`, insert before `## 10. Training paradigms` (L1565):

   ```markdown
   ### 9.5. Flow matching

   `flow_matching_objective(...)` trains a net to predict the velocity of a straight path from noise `x_0 ~ N(0, I)` to data `x_1`: `x_t = t · x_1 + (1 − t) · x_0`, with target `x_1 − x_0` (`t = 0` is noise, `t = 1` is data). The net is called `net(x_t, t)`, with float times `t` of shape `(B,)` in `[0, 1]`. Each microbatch returns one `"velocity_mse"` term, the squared-error sum over the element count, so uneven microbatches give the full-batch update.

   - `prediction="x"`: the net predicts the clean sample; the loss is taken on the velocity it implies, `(out − x_t) / (1 − t)`, with `1 − t` clamped to at least `t_eps` (0.05).
   - `time_sampler=TimeSampler.logit_normal(mean, std)` draws `t = sigmoid(mean + std · n)`, which weights the middle of the path. The default is `TimeSampler.uniform()`.
   - `coupling="ot"` re-pairs noise and data inside each microbatch by the assignment with the least total squared distance (the `flow-ot` extra installs SciPy for it). The pairing couples the batch, so `accumulate_grad_batches` other than 1 is refused.
   - `null_label=k` trains a class-conditional net `net(x_t, t, labels)` on `(x, labels)` batches, and `label_dropout=p` replaces each label by `k` with probability `p`, for classifier-free guidance.

   The noise, the times and the dropout draws come from the objective's own checkpointed generator (component `"flow_matching.objective"`), so a stateful resume continues the stream, and a resume with other settings is refused. `DiffusionMLP` embeds step-scale timesteps (`0 .. T-1`), so a flow net built on it scales `t` itself, for example by 1000.
   ```

   In `docs/capabilities.md` §4, after the **Diffusion (DDPM).** bullet (L127–L129), add:

   ```markdown
   - **Flow matching.** `flow_matching_objective` trains velocity or
     clean-sample prediction on straight noise-to-data paths, with uniform or
     logit-normal times, an optional minibatch optimal-transport coupling
     (`flow-ot` extra) and label dropout for classifier-free guidance.
   ```

7. **Tests.** Create `tests/test_diffusion_flow.py`:

```python
"""FEAT-189: flow matching (rectified flow) as an objective.

The loss is the closed-form velocity error on the objective's draws;
uneven microbatches take the full-batch update; the draws are the
documented stream of the objective's generator; OT coupling pairs by
minimum cost and is refused with accumulation; label dropout replaces
labels with the null label; the settings are validated.
"""

from __future__ import annotations

import sys

import pytest
import torch

from nnx import (
    Callback,
    DiffusionMLP,
    FlowMatchingObjective,
    Losses,
    NNModel,
    NNModelParams,
    NNOptimParams,
    NNTrainParams,
    ObjectiveContext,
    Optims,
    TimeSampler,
    flow_matching_objective,
    set_seed,
)


@pytest.fixture(autouse=True)
def _quiet(monkeypatch, tmp_path):
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    monkeypatch.chdir(tmp_path)


class _FlowNet(DiffusionMLP):
    """DiffusionMLP as a velocity net: its embedding expects step-scale t, so t in [0, 1] is scaled by 1000."""

    def forward(self, x, t):
        return super().forward(x, 1000.0 * t)


class _LabelNet(torch.nn.Module):
    """A class-conditional velocity net that records the labels it was called with."""

    def __init__(self, n_classes: int = 3) -> None:
        super().__init__()
        self.label = torch.nn.Embedding(n_classes + 1, 4)  # the last id is the null label
        self.linear = torch.nn.Linear(2 + 1 + 4, 2)
        self.seen: list[torch.Tensor] = []

    def forward(self, x, t, y):
        self.seen.append(y.clone())
        return self.linear(torch.cat([x, t[:, None], self.label(y)], 1))


def _model(net: torch.nn.Module | None = None, seed: int = 0) -> NNModel:
    set_seed(seed)
    net = net if net is not None else _FlowNet(input_dim=2, hidden_dims=[32, 32], time_embed_dim=16)
    return NNModel(module=net, params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))


def _points(n: int, seed: int = 1) -> torch.Tensor:
    return torch.randn(n, 2, generator=torch.Generator().manual_seed(seed))


def _params(loader, *, accumulate: int = 1, n_epochs: int = 1, **fields) -> NNTrainParams:
    fields.setdefault("overwrite_existing", True)
    return NNTrainParams(
        n_epochs=n_epochs,
        train_loader=loader,
        optim=NNOptimParams(
            name=Optims.SGD, max_lr=0.05, momentum=0.0, weight_decay=0.0, accumulate_grad_batches=accumulate
        ),
        save_phase_checkpoints=False,
        **fields,
    )


def _fixed_draws(n: int, seed: int = 7):
    """A noise_fn handing out fixed per-row times and noise in loader order, however the rows are split."""
    generator = torch.Generator().manual_seed(seed)
    t_all = torch.rand(n, generator=generator)
    x0_all = torch.randn(n, 2, generator=generator)
    state = {"offset": 0}

    def noise_fn(x_1, generator):
        start = state["offset"]
        state["offset"] += x_1.shape[0]
        return t_all[start : state["offset"]], x0_all[start : state["offset"]]

    return noise_fn, t_all, x0_all


class _EventRecorder(Callback):
    def __init__(self, events: list) -> None:
        self.events = events

    def on_optimizer_update(self, ctx, event) -> None:
        self.events.append(event)


@pytest.mark.parametrize("prediction", ["velocity", "x"])
def test_the_loss_is_the_closed_form_velocity_error(prediction):
    model = _model()
    x_1 = _points(5)
    noise_fn, t, x_0 = _fixed_draws(5)
    objective = flow_matching_objective(prediction=prediction, noise_fn=noise_fn, t_eps=0.05)
    result = objective(ObjectiveContext(model=model, batch=(x_1, torch.zeros(5)), epoch_idx=0, batch_idx=0))

    tb = t[:, None]
    x_t = tb * x_1 + (1 - tb) * x_0
    with torch.no_grad():
        out = model.net(x_t, t)
    if prediction == "velocity":
        error = out - (x_1 - x_0)
    else:
        error = (out - x_t) / (1 - tb).clamp_min(0.05) - (x_1 - x_t) / (1 - tb).clamp_min(0.05)
    (term,) = result.terms
    assert term.name == "velocity_mse" and term.denominator == 10
    torch.testing.assert_close(term.numerator.detach(), error.pow(2).sum())
    assert result.record.metrics == {"velocity_mse": term.value}


def test_the_default_draws_are_the_documented_stream():
    x_1 = _points(6)
    for sampler in (TimeSampler.uniform(), TimeSampler.logit_normal(-0.4, 1.2)):
        objective = flow_matching_objective(time_sampler=sampler, seed=5)
        drawn = [objective.draw(x_1) for _ in range(2)]
        generator = torch.Generator().manual_seed(5)
        for x_0, t in drawn:
            torch.testing.assert_close(x_0, torch.randn(6, 2, generator=generator), rtol=0, atol=0)
            want = (
                torch.rand(6, generator=generator)
                if sampler.kind == "uniform"
                else torch.sigmoid(-0.4 + 1.2 * torch.randn(6, generator=generator))
            )
            torch.testing.assert_close(t, want, rtol=0, atol=0)


def test_uneven_microbatches_match_the_full_batch_update():
    x = _points(3)
    full_model, split_model = _model(), _model()
    split_model.net.load_state_dict(full_model.net.state_dict())
    full_noise, _, _ = _fixed_draws(3)
    full_events: list = []
    full_model.train(
        _params([(x, torch.zeros(3))]),
        objective=flow_matching_objective(noise_fn=full_noise),
        callbacks=[_EventRecorder(full_events)],
    )
    split_noise, _, _ = _fixed_draws(3)
    split_events: list = []
    split_model.train(
        _params([(x[:2], torch.zeros(2)), (x[2:], torch.zeros(1))], accumulate=4),  # a short [2, 1] window
        objective=flow_matching_objective(noise_fn=split_noise),
        callbacks=[_EventRecorder(split_events)],
    )
    assert len(full_events) == len(split_events) == 1 and split_events[0].microbatches == 2
    assert split_events[0].losses["velocity_mse"] == pytest.approx(full_events[0].losses["velocity_mse"], rel=1e-6)
    for key, value in full_model.net.state_dict().items():
        torch.testing.assert_close(split_model.net.state_dict()[key], value, rtol=1e-6, atol=1e-7, msg=key)


def test_ot_coupling_pairs_by_minimum_cost_and_refuses_accumulation():
    pytest.importorskip("scipy")
    objective = flow_matching_objective(coupling="ot", seed=0)
    assert objective.batch_coupled is True and flow_matching_objective().batch_coupled is False
    x_0, x_1 = _points(8, seed=2), _points(8, seed=3)
    rows, cols = objective._ot_pairs(x_0, x_1)
    paired = (x_0[rows] - x_1[cols]).pow(2).sum()
    assert paired <= (x_0 - x_1).pow(2).sum()
    assert sorted(cols.tolist()) == list(range(8))
    with pytest.raises(ValueError, match=r"^FlowMatchingObjective is batch-coupled \(batch_coupled=True\)"):
        _model().train(_params([(_points(4), torch.zeros(4))] * 2, accumulate=2), objective=objective)
    run = _model().train(_params([(_points(4), torch.zeros(4))] * 2), objective=objective)
    assert run.idps[-1].update_count == 2  # accumulate 1: two updates


def test_ot_coupling_without_scipy_names_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "scipy", None)
    monkeypatch.setitem(sys.modules, "scipy.optimize", None)
    expected = r"^flow_matching_objective\(coupling='ot'\) needs scipy: pip install \"thekaveh-nnx\[flow-ot\]\""
    with pytest.raises(ImportError, match=expected):
        flow_matching_objective(coupling="ot")


def test_label_dropout_replaces_labels_with_the_null_label():
    net = _LabelNet()
    model = _model(net)
    labels = torch.arange(400) % 3
    objective = flow_matching_objective(null_label=3, label_dropout=0.25, seed=4)
    objective(ObjectiveContext(model=model, batch=(torch.randn(400, 2), labels), epoch_idx=0, batch_idx=0))
    (seen,) = net.seen
    generator = torch.Generator().manual_seed(4)
    torch.randn(400, 2, generator=generator)  # the noise
    torch.rand(400, generator=generator)  # the times
    drop = torch.rand(400, generator=generator) < 0.25
    assert torch.equal(seen, torch.where(drop, torch.full_like(labels, 3), labels))
    assert 0.15 < drop.float().mean() < 0.35
    objective = flow_matching_objective(null_label=3)  # no dropout: the labels pass through
    objective(ObjectiveContext(model=model, batch=(torch.randn(6, 2), labels[:6]), epoch_idx=0, batch_idx=0))
    assert torch.equal(net.seen[-1], labels[:6])


def test_the_state_round_trips_and_other_settings_are_refused():
    objective = flow_matching_objective(prediction="x", time_sampler=TimeSampler.logit_normal(), seed=3)
    objective.draw(_points(4))
    state = objective.component_state()
    assert state["spec"] == {
        "objective": "flow_matching",
        "loss": "velocity_mse",
        "prediction": "x",
        "time_sampler": {"kind": "logit_normal", "mean": 0.0, "std": 1.0},
        "coupling": "independent",
        "label_dropout": 0.0,
        "null_label": None,
        "t_eps": 0.05,
        "seed": 3,
        "noise_fn": None,
    }
    assert flow_matching_objective(seed=1).spec() != flow_matching_objective(seed=2).spec()
    noise_fn, _, _ = _fixed_draws(4)
    assert flow_matching_objective(noise_fn=noise_fn).spec()["noise_fn"].endswith("._fixed_draws.<locals>.noise_fn")
    resumed = flow_matching_objective(prediction="x", time_sampler=TimeSampler.logit_normal(), seed=3)
    assert resumed.check_component_state(state, version=1) == []
    resumed.load_component_state(state, version=1)
    for a, b in zip(objective.draw(_points(4)), resumed.draw(_points(4)), strict=True):
        assert torch.equal(a, b)
    other = flow_matching_objective(seed=3)
    (problem,) = other.check_component_state(state, version=1)
    assert problem.startswith("the checkpoint's flow-matching objective {'objective': 'flow_matching'")
    assert problem.endswith(": resume with the same flow-matching settings")


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        (
            {"prediction": "eps"},
            ValueError,
            r"^flow_matching_objective prediction must be 'velocity' or 'x', got 'eps'$",
        ),
        ({"coupling": "sinkhorn"}, ValueError, r"^flow_matching_objective coupling must be 'independent' or 'ot'"),
        (
            {"time_sampler": "uniform"},
            TypeError,
            r"^flow_matching_objective time_sampler must be a TimeSampler, got str$",
        ),
        ({"label_dropout": 1.0}, ValueError, r"^flow_matching_objective requires label_dropout >= 0 and < 1, got 1.0$"),
        ({"label_dropout": 0.1}, ValueError, r"^flow_matching_objective label_dropout=0.1 needs null_label"),
        ({"null_label": -1}, ValueError, r"^flow_matching_objective requires null_label >= 0, got -1$"),
        ({"t_eps": 0.0}, ValueError, r"^flow_matching_objective requires t_eps > 0 and < 1, got 0.0$"),
        ({"noise_fn": 3}, TypeError, r"^flow_matching_objective noise_fn must be callable, got int$"),
        ({"seed": -1}, ValueError, r"seed"),
    ],
)
def test_settings_are_validated(kwargs, error, message):
    with pytest.raises(error, match=message):
        flow_matching_objective(**kwargs)


def test_time_samplers_are_validated():
    with pytest.raises(ValueError, match=r"^TimeSampler requires std > 0, got 0.0$"):
        TimeSampler.logit_normal(0.0, 0.0)
    with pytest.raises(ValueError, match=r"^TimeSampler kind must be 'uniform' or 'logit_normal', got 'beta'$"):
        TimeSampler("beta")
    assert TimeSampler.uniform() == TimeSampler() and TimeSampler.uniform().spec() == {"kind": "uniform"}


def test_batches_and_outputs_are_validated():
    model = _model()

    def call(objective, batch, target=model):
        return objective(ObjectiveContext(model=target, batch=batch, epoch_idx=0, batch_idx=0))

    with pytest.raises(ValueError, match=r"^flow_matching_objective got an empty batch"):
        call(flow_matching_objective(), (torch.zeros(0, 2), torch.zeros(0)))
    with pytest.raises(TypeError, match=r"^flow_matching_objective needs floating-point inputs, got torch.int64$"):
        call(flow_matching_objective(), (torch.zeros(3, 2, dtype=torch.long), torch.zeros(3)))
    conditional = _model(_LabelNet())
    with pytest.raises(ValueError, match=r"needs \(x, labels\) batches"):
        call(flow_matching_objective(null_label=3), torch.zeros(3, 2), conditional)
    with pytest.raises(ValueError, match=r"needs int64 \(or int32\) class labels of shape \(3,\)"):
        call(flow_matching_objective(null_label=3), (torch.zeros(3, 2), torch.zeros(3)), conditional)

    class Squeezed(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(2, 1)

        def forward(self, x, t):
            return self.linear(x).squeeze(-1)

    with pytest.raises(ValueError, match=r"^the flow-matching net must return a tensor of the input's shape \(3, 2\)"):
        call(flow_matching_objective(), (torch.zeros(3, 2), torch.zeros(3)), _model(Squeezed()))
    with pytest.raises(ValueError, match=r"^noise_fn returned times outside \[0, 1\]$"):
        bad = flow_matching_objective(noise_fn=lambda x, g: (torch.full((3,), 2.0), torch.zeros_like(x)))
        call(bad, (torch.zeros(3, 2), torch.zeros(3)))


def test_a_mixture_trains_and_the_loss_falls():
    centers = torch.tensor([[2.0, 0.0], [-2.0, 0.0], [0.0, 2.0], [0.0, -2.0]])
    generator = torch.Generator().manual_seed(0)
    x = centers[torch.randint(0, 4, (256 * 40,), generator=generator)] + 0.1 * torch.randn(
        256 * 40, 2, generator=generator
    )
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, torch.zeros(len(x))), batch_size=256)
    model = _model(_FlowNet(input_dim=2, hidden_dims=[128, 128], time_embed_dim=32))
    run = model.train(
        NNTrainParams(
            n_epochs=3,
            train_loader=loader,
            optim=NNOptimParams.builder().adam(max_lr=2e-3).build(),
            seed=0,
            overwrite_existing=True,
            save_phase_checkpoints=False,
        ),
        objective=flow_matching_objective(seed=0),
    )
    losses = [idp.train_edp.loss for idp in run.idps]
    assert sum(losses[-20:]) / 20 < 0.8 * sum(losses[:20]) / 20


def test_the_flow_objective_is_exported():
    import nnx
    import nnx.diffusion

    for name in ("FlowMatchingObjective", "TimeSampler", "flow_matching_objective"):
        assert name in nnx.__all__ and name in nnx.diffusion.__all__
    assert issubclass(FlowMatchingObjective, nnx.StochasticObjective)
    assert FlowMatchingObjective.component_id == "flow_matching.objective"
```

8. **CHANGELOG.** Under `## [Unreleased]` → `### Added`:

   ```markdown
   - **Flow matching as an objective.** `flow_matching_objective` (`nnx.diffusion.flow`) trains velocity or clean-sample prediction on the straight path from noise to data, with uniform or logit-normal times (`TimeSampler`), an optional minibatch optimal-transport coupling, and label dropout for classifier-free guidance. Its draws come from its own checkpointed generator. The coupling needs SciPy: install the new `flow-ot` extra.
   ```

**Worker setup.** Branch from `develop` after FEAT-188, FEAT-193 and FIX-151 (#1136) have merged. `uv sync --frozen --all-extras` installs torch and every extra the tests need; after step 4, run `uv lock` and then `uv sync --frozen --all-extras` again (CI lane `lint-and-test` runs both `uv sync --frozen --all-extras` and `uv lock --check`).

## Acceptance criteria

- [ ] Written first: the new test file fails on `develop` with FEAT-188 and FEAT-193 merged (it imports `FlowMatchingObjective`, which does not exist yet). Check: `uv run pytest tests/test_diffusion_flow.py -q` on that base with only the test file added reports a collection error
- [ ] The loss is the closed-form velocity error for `prediction="velocity"` and `"x"` on fixed draws; the default draws are the documented stream (noise, then times) for both time samplers; microbatches `[2, 1]` give the full batch's loss and weights (to 1e-6); OT coupling pairs by minimum cost, sets `batch_coupled`, and is refused with `accumulate_grad_batches=2`; label dropout replaces exactly the documented rows; `spec()` records the seed and the `noise_fn` name, and two objectives that differ only in `seed` have different specs; the state round-trips and other settings are refused; every refusal in step 1 is tested; a 2-D mixture's loss falls. Check: `uv run pytest tests/test_diffusion_flow.py -q`
- [ ] OT coupling without SciPy names the extra. Check: `uv run pytest tests/test_diffusion_flow.py::test_ot_coupling_without_scipy_names_the_extra -q`
- [ ] The extra is declared, registered, locked and documented. Check: `uv run pytest tests/test_optional_extras.py tests/test_docs_projection.py::test_install_guidance_separates_the_release_from_the_current_source tests/test_pypi_publication.py::test_package_uses_fresh_absolute_link_pypi_readme -q && uv lock --check`
- [ ] The core-install and import tests still pass (`flow.py` imports SciPy only through `require`, when `coupling="ot"` is built). Check: `uv run pytest tests/test_imports.py tests/test_core_install.py -q`
- [ ] The docstring's `import nnx` sentence matches what `import nnx` loads. Check: `uv run python -c "import sys, nnx; from nnx._optional import DOMAIN_EXTRAS; print(sorted(p for p in DOMAIN_EXTRAS if p in sys.modules))"` prints `['huggingface_hub', 'scipy', 'tokenizers']`
- [ ] Every existing diffusion test passes. Check: `uv run pytest tests/test_diffusion_objective.py tests/test_diffusion_training.py tests/test_diffusion_sampling.py tests/test_objective_resume.py -q`
- [ ] Run ids do not change. Check: `uv run pytest tests/test_optimizer_factories.py::test_builtin_run_ids_are_unchanged -q`
- [ ] The concepts §9.5 and capabilities bullet are present. Check: `grep -c "### 9.5. Flow matching" docs/concepts.md` and `grep -c "trains velocity or" docs/capabilities.md` each print `1`
- [ ] `docs/api.md` is regenerated and the docs build is current. Check: `uv run python -m scripts.docs.build_docs --check`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] The CHANGELOG entry of step 8 is present. Check: `grep -c "Flow matching as an objective" CHANGELOG.md` prints `1`

## Evidence

| Location | What it shows |
|---|---|
| [diffusion/__init__.py L1-L36](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/diffusion/__init__.py#L1-L36) | The package is DDPM-only; where the new names are exported. |
| [objective.py L137-L161](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/diffusion/objective.py#L137-L161) | The only diffusion objective draws integer timesteps for noise prediction. |
| [pyproject.toml L79-L100](https://github.com/thekaveh/NNx/blob/747ac31/pyproject.toml#L79-L100) | SciPy is not a dependency ("still installed transitively via scikit-learn"). |
| [pyproject.toml L188-L195](https://github.com/thekaveh/NNx/blob/747ac31/pyproject.toml#L188-L195) | The `optuna` extra the new extra follows. |
| [_optional.py L1-L69](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/_optional.py#L1-L69) | `DOMAIN_EXTRAS` and `require`, which the OT path uses (FIX-151 rewrites the docstring and adds six entries). |
| [test_optional_extras.py L24-L40](https://github.com/thekaveh/NNx/blob/a237f15/tests/test_optional_extras.py#L24-L40) | The hard-coded registry set (FIX-151 replaces it with a scan). |
| [test_docs_projection.py L131-L144](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_docs_projection.py#L131-L144) | Every extra must be listed in README §2. |
| [README.md L111](https://github.com/thekaveh/NNx/blob/747ac31/README.md#L111) | The `optuna` line the new extra follows. |
| [api_reference_catalog.txt L933-L953](https://github.com/thekaveh/NNx/blob/747ac31/scripts/docs/api_reference_catalog.txt#L933-L953) | Catalog §13, diffusion. |
| [concepts.md L1559-L1565](https://github.com/thekaveh/NNx/blob/747ac31/docs/concepts.md#L1559-L1565) | §9.4, after which §9.5 goes. |
| [capabilities.md L127-L129](https://github.com/thekaveh/NNx/blob/747ac31/docs/capabilities.md#L127-L129) | The diffusion bullet. |
| [Generative A Q5, P-FLOW F1](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_generative_a.md#L671-L675) | The proposed API, refusals and tests. |
| [01_flow_matching.py](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/gen_a/01_flow_matching.py) | The study's NNx-side objective this ticket's code is checked against. |
| [01_flow_matching.out](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/gen_a/01_flow_matching.out) | Exact match with the reference, MMD² per variant, bf16 + accumulation running. |
| [Roadmap report](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md#L385) | Method 1, grade B, A with P-FLOW. |
| #257, #960, #1136 | The objective pattern; the DDPM noising refactor left alone; the optional-package registry rewrite. |

Before writing this ticket, the proposed `flow.py` was run against the study's own `FlowMatchingObjective` with the same net and seeds: the losses are bit-identical (`|diff| = 0.0`) for velocity with uniform times (3.060338), x-prediction with logit-normal times (28.642429), velocity with OT coupling (0.738853) and conditional training with label dropout (3.123863), and a 2-epoch training run gives the same losses (2.685672 → 1.662576).

## Scope

**In:** `nnx.diffusion.flow` (`FlowMatchingObjective`, `flow_matching_objective`, `TimeSampler`), the exports, the `flow-ot` extra with its registry entry, README line, regenerated `PYPI_README.md` and lock, the tests, the concepts §9.5 and capabilities bullet, the catalog lines, the regenerated `docs/api.md` and the CHANGELOG entry.

**Out:**
- The ODE sampler: FEAT-190.
- `data_at=0` (the mirrored path SiT, REPA and MeanFlow use) and `sigma > 0` (a Gaussian-widened path): research F1 lists both; the default straight path covers the studied methods.
- MeanFlow and Drifting objectives (research F3/F4): later tickets.
- `DiffusionMLP` options for continuous times and class labels (`time_scale`, `num_classes`, research P-DIFF-COND): no ticket in this roadmap; the docs show the scaling a user net does.
- Drawing on the model's device instead of the CPU generator: see FEAT-188's Scope.
- The shared DDPM noising: #960 (FEAT-111).

## Dependencies

**Blocked by:** FEAT-188 (the `StochasticObjective` base; through it FIX-161, whose `_callable_name` this objective's `spec()` uses), FEAT-193 (`batch_coupled`, which `coupling="ot"` sets; this dependency is not in the plan, which lists FEAT-188 only), FIX-151 (#1136) (the `_optional.py` docstring and the scanning registry test that step 4 builds on).

**Blocks:** FEAT-190.

**Related:** #257 (FEAT-040), #960 (FEAT-111: same package, no shared lines), FEAT-162 (#1210) and FEAT-207 (#1255) (same registry, docstring list and README block, on different lines; see History).
