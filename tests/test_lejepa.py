"""FEAT-192: SIGReg and the LeJEPA objective.

SIGReg is the Epps–Pulley statistic (closed form on the whole line,
Gaussian window) of random unit projections, evaluated by the trapezoid
rule; it is about 1 for Gaussian embeddings and large for collapsed ones.
The LeJEPA objective returns the invariance and SIGReg terms with weights
1 - lam and lam, draws its directions from its own generator (the stream
continues across a resume), refuses accumulation and malformed batches,
and validates its settings. Both settings are required; the tests use the
paper's Section 6.1 values (17 points on [-5, 5], 1024 slices, lam 0.05).
"""

from __future__ import annotations

import math

import pytest
import torch

from nnx import (
    LeJEPAObjective,
    Losses,
    NNModel,
    NNModelParams,
    NNOptimParams,
    NNTrainParams,
    ObjectiveContext,
    SIGReg,
    StochasticObjective,
    lejepa_objective,
    set_seed,
)
from tests._mps import off_cpu


@pytest.fixture(autouse=True)
def _quiet(monkeypatch, tmp_path):
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    monkeypatch.chdir(tmp_path)


def _epps_pulley(x: torch.Tensor) -> torch.Tensor:
    """N * integral over the real line of |phi_N(t) - exp(-t^2/2)|^2 exp(-t^2/2) dt, in closed form."""
    n = x.shape[0]
    gaps = x[:, None] - x[None, :]
    return n * (
        math.sqrt(2 * math.pi) / n**2 * torch.exp(-gaps.pow(2) / 2).sum()
        - 2 * math.sqrt(math.pi) / n * torch.exp(-x.pow(2) / 4).sum()
        + math.sqrt(2 * math.pi / 3)
    )


def _directions(k: int, s: int, seed: int) -> torch.Tensor:
    directions = torch.randn(k, s, generator=torch.Generator().manual_seed(seed)).double()
    return directions / directions.norm(dim=0, keepdim=True)


def _sigreg(n_directions: int) -> SIGReg:
    """The paper's Section 6.1 grid: 17 knots on [-5, 5], with ``n_directions`` slices."""
    return SIGReg(n_points=17, t_max=5.0, n_directions=n_directions)


def _paper_objective(seed: int, lam: float = 0.05) -> LeJEPAObjective:
    return lejepa_objective(lam=lam, sigreg=_sigreg(1024), seed=seed)


def test_sigreg_is_the_epps_pulley_statistic_of_random_unit_projections():
    torch.manual_seed(1)
    z = torch.randn(64, 3, dtype=torch.float64)
    directions = _directions(3, 8, seed=2)
    exact = torch.stack([_epps_pulley(z @ directions[:, s]) for s in range(8)]).mean()
    fine = SIGReg(n_points=4001, t_max=12.0, n_directions=8).double()(z, generator=torch.Generator().manual_seed(2))
    torch.testing.assert_close(fine, exact, rtol=1e-7, atol=0)
    paper = _sigreg(8).double()(z, generator=torch.Generator().manual_seed(2))
    torch.testing.assert_close(paper, exact, rtol=1e-3, atol=0)  # the paper's 17 knots: about 1e-4 here


def _paper_listing(z: torch.Tensor, directions: torch.Tensor) -> torch.Tensor:
    """The paper's Algorithm 1 in float64: trapezoid over linspace(-5, 5, 17) of
    |ECF - exp(-t^2/2)|^2 * exp(-t^2/2), times N, averaged over the directions."""
    t = torch.linspace(-5.0, 5.0, 17, dtype=torch.float64)
    window = torch.exp(-0.5 * t * t)
    ecf = torch.exp(1j * (z @ directions).unsqueeze(-1) * t).mean(0)  # (S, 17)
    return (z.shape[0] * torch.trapezoid((ecf - window).abs().square() * window, t, dim=-1)).mean()


def test_sigreg_matches_the_papers_listing_on_its_grid():
    torch.manual_seed(1)
    z = torch.randn(64, 3, dtype=torch.float64)
    ours = _sigreg(8).double()(z, generator=torch.Generator().manual_seed(2))
    torch.testing.assert_close(ours, _paper_listing(z, _directions(3, 8, seed=2)), rtol=1e-12, atol=0)


def test_sigreg_holds_no_float64_buffer():
    # FIX-221: Module.to(device) keeps a buffer's dtype and MPS has no float64, so one float64 buffer makes
    # SIGReg(...).to("mps") raise. The grid stays float64 all the same, so the statistic does not change.
    sigreg = _sigreg(8)
    assert [name for name, buffer in sigreg.named_buffers() if buffer.dtype == torch.float64] == []
    assert {constant.dtype for constant in (sigreg.knots, sigreg.target_cf, sigreg.quadrature)} == {torch.float64}
    torch.manual_seed(1)
    z = torch.randn(64, 3, dtype=torch.float64)
    listing = _paper_listing(z, _directions(3, 8, seed=2))
    double = sigreg(z, generator=torch.Generator().manual_seed(2))  # the module as built: no .double()
    assert double.dtype == torch.float64
    torch.testing.assert_close(double, listing, rtol=1e-12, atol=0)
    single = sigreg(z.float(), generator=torch.Generator().manual_seed(2))
    assert single.dtype == torch.float32
    torch.testing.assert_close(single.double(), listing, rtol=1e-5, atol=0)  # float32 rounding: about 1e-7 here
    # A stand-in that refuses float64 as an MPS tensor does (tests/_mps.py): the forward never widens to it.
    stand_in = sigreg(off_cpu(z.float()), generator=torch.Generator().manual_seed(2))
    assert stand_in.as_subclass(torch.Tensor) == single


@pytest.mark.mps
def test_sigreg_moves_to_mps():
    # FIX-221, on a device: the move and a forward on MPS embeddings, against the CPU value.
    z = torch.randn(64, 3, generator=torch.Generator().manual_seed(1))
    on_cpu = _sigreg(8)(z, generator=torch.Generator().manual_seed(2))
    sigreg = _sigreg(8).to("mps")
    on_mps = sigreg(z.to("mps"), generator=torch.Generator().manual_seed(2))
    assert on_mps.device.type == "mps" and on_mps.dtype == torch.float32
    torch.testing.assert_close(on_mps.cpu(), on_cpu, rtol=1e-4, atol=0)


def test_sigreg_is_small_for_gaussian_and_large_for_collapsed_embeddings():
    set_seed(0)
    gaussian = torch.randn(4, 512, 16)
    collapsed = torch.randn(4, 512, 1).expand(4, 512, 16)
    sigreg = _sigreg(1024)
    low = sigreg(gaussian, torch.Generator().manual_seed(0))
    high = sigreg(collapsed, torch.Generator().manual_seed(0))
    assert low < 2.0 and high > 50.0  # about 1.12 and 85.7 for this draw


def test_sigreg_validates_its_settings_and_input():
    with pytest.raises(ValueError, match=r"^SIGReg requires n_points >= 2, got 1$"):
        SIGReg(n_points=1, t_max=5.0, n_directions=1024)
    with pytest.raises(ValueError, match=r"^SIGReg requires t_max > 0, got 0.0$"):
        SIGReg(n_points=17, t_max=0.0, n_directions=1024)
    with pytest.raises(ValueError, match=r"^SIGReg requires n_directions >= 1, got 0$"):
        SIGReg(n_points=17, t_max=5.0, n_directions=0)
    with pytest.raises(
        ValueError, match=r"^SIGReg needs floating-point embeddings shaped \(\.\.\., N, K\) with N >= 2"
    ):
        _sigreg(1024)(torch.randn(1, 4))
    assert _sigreg(1024).spec() == {"n_points": 17, "t_max": 5.0, "n_directions": 1024}
    assert dict(_sigreg(1024).state_dict()) == {}  # the knots are not checkpointed


def test_the_settings_have_no_defaults():
    with pytest.raises(TypeError):
        SIGReg()
    with pytest.raises(TypeError):
        lejepa_objective(sigreg=_sigreg(1024))
    with pytest.raises(TypeError):
        lejepa_objective(lam=0.05)


class _Encoder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(6, 4)

    def forward(self, x):
        return self.linear(x)


def _model() -> NNModel:
    set_seed(0)
    return NNModel(module=_Encoder(), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))


def _views(b: int = 8, v: int = 3, seed: int = 0) -> torch.Tensor:
    return torch.randn(b, v, 6, generator=torch.Generator().manual_seed(seed))


def test_the_objective_returns_the_invariance_and_sigreg_terms():
    model = _model()
    views = _views()
    objective = lejepa_objective(lam=0.1, sigreg=_sigreg(16), seed=4)
    result = objective(ObjectiveContext(model=model, batch=(views, torch.zeros(8)), epoch_idx=0, batch_idx=0))
    invariance, sigreg = result.terms
    with torch.no_grad():
        z = model.net(views.transpose(0, 1).reshape(24, 6)).reshape(3, 8, 4)
    deviation = z - z.mean(0, keepdim=True)
    assert (invariance.name, invariance.denominator, invariance.weight) == ("invariance", 96, 0.9)
    torch.testing.assert_close(invariance.numerator.detach(), deviation.pow(2).sum())
    want = _sigreg(16)(z, generator=torch.Generator().manual_seed(4))
    assert (sigreg.name, sigreg.denominator, sigreg.weight) == ("sigreg", 1, 0.1)
    torch.testing.assert_close(sigreg.numerator.detach(), want)
    assert result.record.loss == pytest.approx(0.9 * invariance.value + 0.1 * sigreg.value)
    assert result.record.metrics == {"invariance": invariance.value, "sigreg": sigreg.value}


def test_the_directions_continue_across_a_state_round_trip():
    objective = _paper_objective(seed=3)
    assert isinstance(objective, StochasticObjective) and LeJEPAObjective.component_id == "lejepa.objective"
    model = _model()
    ctx = ObjectiveContext(model=model, batch=_views(), epoch_idx=0, batch_idx=0)
    objective(ctx)
    state = objective.component_state()
    assert state["spec"] == {
        "objective": "lejepa",
        "loss": ["invariance", "sigreg"],
        "lam": 0.05,
        "sigreg": {"n_points": 17, "t_max": 5.0, "n_directions": 1024},
        "seed": 3,
    }
    assert _paper_objective(seed=1).spec() != _paper_objective(seed=2).spec()
    resumed = _paper_objective(seed=3)
    resumed.load_component_state(state, version=1)
    assert objective(ctx).terms[1].value == resumed(ctx).terms[1].value
    (problem,) = _paper_objective(seed=3, lam=0.02).check_component_state(state, version=1)
    assert problem.endswith(": resume with the same lam and SIGReg settings")


def test_accumulation_is_refused_because_sigreg_is_a_batch_statistic():
    assert LeJEPAObjective.batch_coupled is True
    params = NNTrainParams(
        n_epochs=1,
        train_loader=[(_views(), torch.zeros(8))] * 2,
        optim=NNOptimParams.builder().adamw(max_lr=1e-3).accumulate_grad(2).build(),
        overwrite_existing=True,
        save_phase_checkpoints=False,
    )
    with pytest.raises(ValueError, match=r"^LeJEPAObjective is batch-coupled \(batch_coupled=True\)"):
        _model().train(params, objective=_paper_objective(seed=0))


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"lam": 0.0}, ValueError, r"^lejepa_objective requires lam > 0 and < 1, got 0.0$"),
        ({"lam": 1.0}, ValueError, r"^lejepa_objective requires lam > 0 and < 1, got 1.0$"),
        ({"sigreg": torch.nn.Identity()}, TypeError, r"^lejepa_objective sigreg must be a SIGReg, got Identity$"),
    ],
)
def test_settings_are_validated(kwargs, error, message):
    settings = {"lam": 0.05, "sigreg": _sigreg(1024)} | kwargs
    with pytest.raises(error, match=message):
        lejepa_objective(**settings)


@pytest.mark.parametrize("shape", [(8, 1, 6), (1, 3, 6), (8, 6)])
def test_batches_need_two_views_of_two_samples(shape):
    objective = _paper_objective(seed=0)
    with pytest.raises(ValueError, match=r"^lejepa_objective needs views shaped \(B, V, \.\.\.\) with B >= 2"):
        objective(ObjectiveContext(model=_model(), batch=torch.randn(*shape), epoch_idx=0, batch_idx=0))


def test_training_spreads_the_embeddings_towards_a_gaussian():
    generator = torch.Generator().manual_seed(0)
    base = torch.randn(256, 6, generator=generator)
    views = base[:, None, :] + 0.1 * torch.randn(256, 4, 6, generator=generator)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(views, torch.zeros(256)), batch_size=64)
    model = _model()
    run = model.train(
        NNTrainParams(
            n_epochs=10,
            train_loader=loader,
            optim=NNOptimParams.builder().adamw(max_lr=1e-2).build(),
            seed=0,
            overwrite_existing=True,
            save_phase_checkpoints=False,
        ),
        objective=_paper_objective(seed=0),
    )
    sigreg = [idp.train_edp.metrics["sigreg"] for idp in run.idps]
    assert sum(sigreg[-4:]) < 0.5 * sum(sigreg[:4])


def test_the_directions_are_drawn_on_the_generators_device():
    """A default device other than the generator's does not move the draw (as an accelerator generator would not)."""
    z, sigreg = torch.randn(8, 3), _sigreg(4)
    want = sigreg(z, generator=torch.Generator().manual_seed(2))
    with torch.device("meta"):
        got = sigreg(z, generator=torch.Generator(device="cpu").manual_seed(2))
    assert torch.equal(got, want)
