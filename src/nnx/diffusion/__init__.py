"""Diffusion (DDPM-style) training and sampling.

Public surface (all reachable via ``nnx.diffusion.<name>``; all but
:func:`sinusoidal_time_embed` are also re-exported at top-level ``nnx``):

  - :class:`NoiseSchedulers` — enum-as-factory for LINEAR and COSINE
    variance schedules.
  - :class:`NoiseSchedule` — frozen dataclass holding the precomputed
    schedule tensors.
  - :class:`DiffusionMLP` — small conditional MLP suitable for
    tabular / low-dim diffusion (forward(x, t) → ε_pred).
  - :func:`diffusion_train_step_factory` — turns a schedule into a
    :class:`nnx.TrainStepFn` for use with :meth:`NNModel.train`.
  - :func:`sample` — reverse-diffusion sampler.
  - :func:`ode_sample` — Euler / Heun ODE sampler for a flow-matching
    model, with classifier-free guidance.
  - :func:`diffusion_objective` / :class:`DiffusionObjective` — DDPM noise
    prediction as an objective: the shared update engine owns
    the update (accumulation, mixed precision, clipping), and the
    timesteps and noise come from the objective's own checkpointed
    generator.
  - :func:`flow_matching_objective` / :class:`FlowMatchingObjective` —
    flow matching (rectified flow) as an objective, with
    :class:`TimeSampler` choosing the times; velocity or clean-sample
    prediction, an optional minibatch optimal-transport coupling, and
    label dropout for classifier-free guidance.
  - :func:`sinusoidal_time_embed` — sinusoidal positional embedding for
    timestep conditioning; subpackage-only (``nnx.diffusion.sinusoidal_time_embed``)
    so callers building custom diffusion nets can reuse the same embedding
    that :class:`DiffusionMLP` uses internally.

The diffusion paradigm hits NNx through the ``train_step_fn`` hook
introduced earlier — no Trainer or NNModel changes needed.
"""

from __future__ import annotations

from .flow import FlowMatchingObjective, TimeSampler, flow_matching_objective
from .nets import DiffusionMLP, sinusoidal_time_embed
from .objective import DiffusionObjective, diffusion_objective
from .sampling import ode_sample, sample
from .schedules import NoiseSchedule, NoiseSchedulers
from .training import diffusion_train_step_factory

__all__ = [
    "DiffusionMLP",
    "DiffusionObjective",
    "FlowMatchingObjective",
    "NoiseSchedule",
    "NoiseSchedulers",
    "TimeSampler",
    "diffusion_objective",
    "diffusion_train_step_factory",
    "flow_matching_objective",
    "ode_sample",
    "sample",
    "sinusoidal_time_embed",
]
