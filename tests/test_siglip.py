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


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_the_pair_loss_is_computed_in_full_precision_under_autocast(dtype):
    net = _TwoTower()
    a, b = torch.randn(64, 8), torch.randn(64, 8)
    context = ObjectiveContext(model=_model(net), batch=(a, b), epoch_idx=0, batch_idx=0)
    with torch.autocast("cpu", dtype=dtype):
        (term,) = siglip_objective(net.siglip)(context).terms
        z_a, z_b = net(a, b)
        loss = sigmoid_contrastive_loss(z_a, z_b, logit_scale=net.siglip.logit_scale, logit_bias=net.siglip.logit_bias)
    want = _reference(z_a.float(), z_b.float(), net.siglip.logit_scale.item(), net.siglip.logit_bias.item())
    assert term.numerator.dtype == loss.dtype == torch.float32
    torch.testing.assert_close(term.numerator.detach() / 64, want.detach())
    torch.testing.assert_close(loss.detach(), want.detach())


def test_the_loss_keeps_float64_embeddings_and_runs_on_the_meta_device():
    a, b = torch.randn(4, 8, dtype=torch.float64), torch.randn(4, 8, dtype=torch.float64)
    assert sigmoid_contrastive_loss(a, b, logit_scale=1.0, logit_bias=0.0).dtype == torch.float64
    meta = torch.empty(4, 8, device="meta")
    assert sigmoid_contrastive_loss(meta, meta, logit_scale=1.0, logit_bias=0.0).shape == ()
