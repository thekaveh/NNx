"""Sampling — generate samples from a trained DDPM or flow-matching model.

:func:`sample` is standard ancestral sampling for a DDPM: start from
x_T ~ N(0, I), iterate t = T-1 down to 0, and at each step predict the
noise via ``model.net(x_t, t)`` and step ``x_{t-1}`` via the DDPM
posterior formula.

:func:`ode_sample` integrates a flow-matching model's velocity
``dx/dt = v(x, t)`` from noise at ``t = 0`` to data at ``t = 1`` with
Euler or Heun steps, with optional classifier-free guidance.

The samplers are free functions; no class state. They run entirely
under ``torch.no_grad`` and ``model.net.eval()`` mode, and restore the
net's training modes afterwards.
"""

from __future__ import annotations

from typing import Literal, Optional

import torch

from .._validation import require_count, require_finite_real
from ..nn.nn_model import NNModel
from ..utils import _capture_training_modes, _restore_training_modes
from .schedules import NoiseSchedule


@torch.no_grad()
def sample(
    model: NNModel,
    schedule: NoiseSchedule,
    shape: tuple[int, ...],
    *,
    device: Optional[torch.device] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Run T reverse-diffusion steps and return samples drawn from the
    distribution the model was trained on.

    Args:
        model: an :class:`NNModel` whose ``.net`` is the trained
            denoising network (e.g., :class:`DiffusionMLP` or any
            ``forward(x, t) -> ε`` module). Its return value is read
            through the model's batch adapter's ``output()``, so a module
            returning something else (a diffusers ``UNet2DOutput``) needs
            an adapter that extracts ``ε``.
        schedule: the same :class:`NoiseSchedule` used during training.
            Indexed tensors are moved to ``device`` lazily.
        shape: full tensor shape to generate, e.g., ``(256, 2)`` for
            256 2D samples.
        device: target device. Defaults to ``model.device``.
        generator: optional torch.Generator for reproducible sampling
            (pass one built with ``torch.Generator(device).manual_seed(...)``).

    Returns:
        A tensor of shape ``shape`` carrying the generated samples.
    """
    if device is None:
        device = model.device

    # Migrate the schedule's indexed tensors once so the per-step loop
    # doesn't re-transfer them.
    sched = schedule.to(device)
    # Snapshot training-mode for non-destructive restore (matches
    # NNModel.predict / evaluate, GenerativeNNModel.generate,
    # nnx.viz.activation_map, and nnx.lr_finder).
    training_modes = _capture_training_modes(model.net)
    model.net.eval()

    try:
        # Draw the noise in the net's floating dtype (float32 for a net
        # without floating parameters).
        dtype = next((p.dtype for p in model.net.parameters() if p.is_floating_point()), torch.float32)
        x = torch.randn(*shape, device=device, generator=generator, dtype=dtype)

        for t_int in reversed(range(sched.T)):
            # Batch-broadcast the timestep so the network's t-conditioning
            # works whether called with B==1 or B==shape[0].
            t = torch.full((shape[0],), t_int, dtype=torch.long, device=device)

            # Through the model's batch adapter, whose output() extracts a non-tensor return.
            eps_pred = model._net_forward((x, t), {})

            beta_t = sched.betas[t_int]
            alpha_t = sched.alphas[t_int]
            alpha_bar_t = sched.alphas_cumprod[t_int]

            # Posterior mean (DDPM eq. 11): predict x_0 implicitly through eps,
            # then the posterior of q(x_{t-1} | x_t, x_0).
            coef = beta_t / (1.0 - alpha_bar_t).sqrt()
            mean = (1.0 / alpha_t.sqrt()) * (x - coef * eps_pred)

            if t_int > 0:
                # Standard DDPM: re-inject noise scaled by the posterior std
                # at every step except the final t=0 (the boundary case is a
                # deterministic mean — adding noise would not match the training
                # objective).
                noise = (
                    torch.randn_like(x)
                    if generator is None
                    else torch.randn(
                        x.shape,
                        generator=generator,
                        device=device,
                        dtype=x.dtype,
                    )
                )
                x = mean + sched.posterior_variance[t_int].sqrt() * noise
            else:
                x = mean

        return x
    finally:
        _restore_training_modes(training_modes)


@torch.no_grad()
def ode_sample(
    model: NNModel,
    shape: tuple[int, ...],
    *,
    steps: int = 50,
    solver: Literal["euler", "heun"] = "euler",
    prediction: Literal["velocity", "x"] = "velocity",
    t_eps: float = 0.05,
    labels: Optional[torch.Tensor] = None,
    null_label: Optional[int] = None,
    guidance_scale: float = 1.0,
    device: Optional[torch.device] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Integrate a flow-matching model's velocity from noise (``t = 0``) to data (``t = 1``).

    Starts from ``x ~ N(0, I)`` of ``shape`` and takes ``steps`` equal steps
    over ``t`` in ``[0, 1]``. ``solver="euler"`` calls the net once per step;
    ``"heun"`` averages the slope at both ends of a step (two calls), except
    on the last step, which is an Euler step, so the net is never called at
    ``t = 1``: ``2 * steps - 1`` calls in all. Classifier-free guidance
    doubles the calls.

    Args:
        model: an :class:`NNModel` whose net was trained with
            :func:`~nnx.diffusion.flow_matching_objective`: called as
            ``net(x, t)``, or ``net(x, t, labels)`` when ``labels`` is
            given, with ``t`` of shape ``(B,)``. Its return value is read
            through the model's batch adapter's ``output()``.
        shape: the tensor shape to generate, e.g. ``(256, 2)``.
        steps: the number of steps (at least 1).
        solver: ``"euler"`` or ``"heun"``.
        prediction: what the net predicts, as in training: ``"velocity"``
            or ``"x"`` (the clean sample, turned into the velocity
            ``(out - x) / (1 - t)`` with ``1 - t`` clamped to at least
            ``t_eps``).
        t_eps: the clamp of ``1 - t`` for ``prediction="x"``.
        labels: optional class labels, an int64 (or int32) tensor of shape
            ``(shape[0],)``, for a class-conditional net.
        null_label: the label id the net was trained to read as "no label"
            (``flow_matching_objective(null_label=...)``); needed for
            guidance.
        guidance_scale: classifier-free guidance weight ``w``: the velocity
            is ``v_null + w * (v_label - v_null)``. ``1.0`` (the default)
            uses the conditional velocity alone, with one net call.
        device: target device. Defaults to ``model.device``.
        generator: optional ``torch.Generator`` for the starting noise, on
            ``device``.

    Returns:
        A tensor of shape ``shape`` in the net's floating dtype.
    """
    owner = "ode_sample"
    steps = require_count(steps, "steps", owner=owner, minimum=1)
    if solver not in ("euler", "heun"):
        raise ValueError(f"ode_sample solver must be 'euler' or 'heun', got {solver!r}")
    if prediction not in ("velocity", "x"):
        raise ValueError(f"ode_sample prediction must be 'velocity' or 'x', got {prediction!r}")
    t_eps = require_finite_real(
        t_eps, "t_eps", owner=owner, minimum=0.0, maximum=1.0, exclusive_min=True, exclusive_max=True
    )
    guidance_scale = require_finite_real(guidance_scale, "guidance_scale", owner=owner)
    if null_label is not None:
        null_label = require_count(null_label, "null_label", owner=owner, minimum=0)
    if labels is not None and (
        not isinstance(labels, torch.Tensor)
        or labels.dtype not in (torch.int32, torch.int64)
        or labels.shape != (shape[0],)
    ):
        got = f"{tuple(labels.shape)} {labels.dtype}" if isinstance(labels, torch.Tensor) else type(labels).__name__
        raise ValueError(f"ode_sample labels must be an int64 (or int32) tensor of shape ({shape[0]},), got {got}")
    guided = guidance_scale != 1.0
    if guided and (labels is None or null_label is None):
        raise ValueError(
            f"ode_sample guidance_scale={guidance_scale} needs labels and null_label: classifier-free guidance "
            "mixes the labelled and the null-label velocities"
        )
    if device is None:
        device = model.device
    training_modes = _capture_training_modes(model.net)
    model.net.eval()
    try:
        dtype = next((p.dtype for p in model.net.parameters() if p.is_floating_point()), torch.float32)
        x = torch.randn(*shape, device=device, generator=generator, dtype=dtype)
        times = torch.linspace(0.0, 1.0, steps + 1, device=device, dtype=dtype)
        y = None if labels is None else labels.to(device).long()
        y_null = None if y is None or null_label is None else torch.full_like(y, null_label)

        def velocity(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            tb = t.expand(x.shape[0])
            if y is None:
                out = model._net_forward((x, tb), {})
            elif not guided:
                out = model._net_forward((x, tb, y), {})
            else:
                unconditional = model._net_forward((x, tb, y_null), {})
                conditional = model._net_forward((x, tb, y), {})
                out = unconditional + guidance_scale * (conditional - unconditional)
            if prediction == "velocity":
                return out
            return (out - x) / (1 - t).clamp_min(t_eps)

        for i in range(steps):
            t, t_next = times[i], times[i + 1]
            slope = velocity(x, t)
            if solver == "heun" and i < steps - 1:
                slope = 0.5 * (slope + velocity(x + (t_next - t) * slope, t_next))
            x = x + (t_next - t) * slope
        return x
    finally:
        _restore_training_modes(training_modes)
