"""FEAT-190: the flow-matching ODE sampler.

Euler and Heun take the documented steps (exact errors on a field linear
in t), x-prediction is turned into a velocity, classifier-free guidance
mixes the labelled and null-label velocities, the net's training modes
are restored, the arguments are validated, and a flow-matching model
trained on a 2-D mixture samples it.
"""

from __future__ import annotations

import pytest
import torch

from nnx import (
    DiffusionMLP,
    Losses,
    NNModel,
    NNModelParams,
    NNOptimParams,
    NNTrainParams,
    flow_matching_objective,
    ode_sample,
    set_seed,
)


@pytest.fixture(autouse=True)
def _quiet(monkeypatch, tmp_path):
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    monkeypatch.chdir(tmp_path)


class _Field(torch.nn.Module):
    """A fixed velocity field ``fn(x, t)`` with one dummy parameter (it fixes the dtype); counts its calls."""

    def __init__(self, fn) -> None:
        super().__init__()
        self.fn = fn
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.calls = 0

    def forward(self, x, t, y=None):
        self.calls += 1
        return self.fn(x, t, y)


def _wrap(net: torch.nn.Module) -> NNModel:
    return NNModel(module=net, params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))


def _noise(shape, seed: int) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("steps", [1, 4, 10])
def test_euler_and_heun_take_the_documented_steps(steps):
    """dx/dt = t: the exact flow adds 1/2. Euler under-shoots by 1/(2N); Heun is exact except
    its last (Euler) step, which under-shoots by h^2/2 = 1/(2N^2)."""
    euler_net, heun_net = (
        _Field(lambda x, t, y: t[:, None].expand_as(x)),
        _Field(lambda x, t, y: t[:, None].expand_as(x)),
    )
    start = torch.randn(5, 2, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    euler = ode_sample(_wrap(euler_net.double()), (5, 2), steps=steps, generator=torch.Generator().manual_seed(3))
    heun = ode_sample(
        _wrap(heun_net.double()), (5, 2), steps=steps, solver="heun", generator=torch.Generator().manual_seed(3)
    )
    torch.testing.assert_close(euler, start + 0.5 - 1 / (2 * steps))
    torch.testing.assert_close(heun, start + 0.5 - 1 / (2 * steps**2))
    assert euler_net.calls == steps and heun_net.calls == 2 * steps - 1


def test_a_constant_field_is_integrated_exactly():
    net = _Field(lambda x, t, y: torch.full_like(x, 0.25))
    out = ode_sample(_wrap(net), (4, 3), steps=7, generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(out, _noise((4, 3), seed=1) + 0.25)


def test_x_prediction_is_turned_into_a_velocity():
    """A net that always predicts the clean sample x* reaches x* in one Euler step: v = (x* - x) / (1 - 0)."""
    target = torch.tensor([[1.0, -2.0]])
    net = _Field(lambda x, t, y: target.expand_as(x))
    out = ode_sample(_wrap(net), (3, 2), steps=1, prediction="x", generator=torch.Generator().manual_seed(0))
    torch.testing.assert_close(out, target.expand(3, 2))


def test_guidance_mixes_the_labelled_and_null_label_velocities():
    # The velocity is the label itself: the null label 9 and the label 2 give 9 and 2.
    net = _Field(lambda x, t, y: y[:, None].to(x.dtype).expand_as(x))
    labels = torch.full((4,), 2)
    start = _noise((4, 2), seed=5)

    def run(scale):
        return ode_sample(
            _wrap(net),
            (4, 2),
            steps=1,
            labels=labels,
            null_label=9,
            guidance_scale=scale,
            generator=torch.Generator().manual_seed(5),
        )

    torch.testing.assert_close(run(1.0), start + 2.0)  # conditional only
    torch.testing.assert_close(run(0.0), start + 9.0)  # null label only
    torch.testing.assert_close(run(3.0), start + 9.0 + 3.0 * (2.0 - 9.0))
    net.calls = 0
    run(3.0)
    assert net.calls == 2  # one step, two passes


def test_the_net_is_sampled_in_eval_mode_and_its_modes_are_restored():
    seen = []

    class Probe(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(2, 2)

        def forward(self, x, t):
            seen.append((self.training, torch.is_grad_enabled()))
            return self.linear(x)

    net = Probe()
    net.train()
    ode_sample(_wrap(net), (3, 2), steps=2)
    assert seen == [(False, False), (False, False)] and net.training is True


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"steps": 0}, r"^ode_sample requires steps >= 1, got 0$"),
        ({"solver": "rk4"}, r"^ode_sample solver must be 'euler' or 'heun', got 'rk4'$"),
        ({"prediction": "eps"}, r"^ode_sample prediction must be 'velocity' or 'x', got 'eps'$"),
        ({"t_eps": 1.0}, r"^ode_sample requires t_eps > 0 and < 1, got 1.0$"),
        ({"guidance_scale": 2.0}, r"^ode_sample guidance_scale=2.0 needs labels and null_label"),
        ({"guidance_scale": 2.0, "labels": torch.zeros(3, dtype=torch.long)}, r"needs labels and null_label"),
        ({"labels": torch.zeros(3)}, r"^ode_sample labels must be an int64 \(or int32\) tensor of shape \(3,\)"),
        ({"labels": torch.zeros(4, dtype=torch.long)}, r"tensor of shape \(3,\), got \(4,\) torch.int64$"),
        ({"null_label": -1}, r"^ode_sample requires null_label >= 0, got -1$"),
    ],
)
def test_arguments_are_validated(kwargs, message):
    net = _Field(lambda x, t, y: torch.zeros_like(x))
    with pytest.raises(ValueError, match=message):
        ode_sample(_wrap(net), (3, 2), **kwargs)
    assert net.calls == 0


class _FlowNet(DiffusionMLP):
    def forward(self, x, t):
        return super().forward(x, 1000.0 * t)


def _mmd2(a: torch.Tensor, b: torch.Tensor, scale: float = 0.5) -> float:
    def k(u, v):
        return torch.exp(-torch.cdist(u, v).pow(2) / (2 * scale * scale)).mean()

    return float(k(a, a) + k(b, b) - 2 * k(a, b))


def test_a_flow_matching_model_samples_a_2d_mixture():
    """The roadmap study's toy: four Gaussian modes, 1,500 steps of batch 256, 20 Heun steps (MMD^2 0.0043 there)."""
    centers = torch.tensor([[2.0, 0.0], [-2.0, 0.0], [0.0, 2.0], [0.0, -2.0]])

    def mixture(n, seed):
        generator = torch.Generator().manual_seed(seed)
        modes = torch.randint(0, 4, (n,), generator=generator)
        return centers[modes] + 0.1 * torch.randn(n, 2, generator=generator)

    set_seed(0)
    x = mixture(256 * 150, seed=0)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x, torch.zeros(len(x))), batch_size=256, shuffle=True
    )
    model = _wrap(_FlowNet(input_dim=2, hidden_dims=[128, 128], time_embed_dim=32))
    model.train(
        NNTrainParams(
            n_epochs=10,
            train_loader=loader,
            optim=NNOptimParams.builder().adam(max_lr=2e-3).build(),
            seed=0,
            overwrite_existing=True,
            save_phase_checkpoints=False,
        ),
        objective=flow_matching_objective(seed=0),
    )
    samples = ode_sample(model, (2000, 2), steps=20, solver="heun", generator=torch.Generator().manual_seed(3))
    assert _mmd2(samples, mixture(2000, seed=1)) < 0.01
