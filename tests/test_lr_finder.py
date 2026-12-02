"""Tests for ``nnx.lr_finder`` — fastai-style exponential LR sweep."""

from __future__ import annotations

import math
import random

import numpy as np
import plotly.graph_objects as go
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from nnx import lr_finder
from nnx.lr_finder import LRFinderResult


def _tiny_model_and_loader():
    """Tiny 3-class FFN with synthetic data, suitable for a 50-iter sweep."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3))
    X = torch.randn(64, 4)
    y = torch.randint(0, 3, (64,))
    loader = DataLoader(TensorDataset(X, y), batch_size=8, shuffle=True)
    return model, loader


def test_lr_finder_returns_LRFinderResult():
    """Return type contract."""
    model, loader = _tiny_model_and_loader()
    result = lr_finder(
        model,
        loader,
        loss_fn=nn.functional.cross_entropy,
        start_lr=1e-6,
        end_lr=1.0,
        num_iter=30,
    )
    assert isinstance(result, LRFinderResult)


def test_lr_finder_result_has_required_fields():
    """LRFinderResult exposes lrs, losses, suggested_lr, figure."""
    model, loader = _tiny_model_and_loader()
    result = lr_finder(
        model,
        loader,
        loss_fn=nn.functional.cross_entropy,
        start_lr=1e-6,
        end_lr=1.0,
        num_iter=30,
    )
    assert isinstance(result.lrs, list)
    assert isinstance(result.losses, list)
    assert isinstance(result.suggested_lr, float)
    assert isinstance(result.figure, go.Figure)


def test_lr_finder_lrs_and_losses_same_length():
    """One loss recorded per LR; lengths must match."""
    model, loader = _tiny_model_and_loader()
    result = lr_finder(
        model,
        loader,
        loss_fn=nn.functional.cross_entropy,
        start_lr=1e-6,
        end_lr=1.0,
        num_iter=30,
    )
    assert len(result.lrs) == len(result.losses)
    assert len(result.lrs) >= 1  # may early-exit on divergence


def test_lr_finder_suggested_lr_in_range():
    """suggested_lr falls within the swept range."""
    model, loader = _tiny_model_and_loader()
    result = lr_finder(
        model,
        loader,
        loss_fn=nn.functional.cross_entropy,
        start_lr=1e-6,
        end_lr=1.0,
        num_iter=30,
    )
    assert 1e-6 <= result.suggested_lr <= 1.0


def test_lr_finder_restores_model_weights():
    """Model state is non-destructively restored after the sweep."""
    model, loader = _tiny_model_and_loader()
    initial = {k: v.detach().clone() for k, v in model.state_dict().items()}

    lr_finder(
        model,
        loader,
        loss_fn=nn.functional.cross_entropy,
        start_lr=1e-6,
        end_lr=1.0,
        num_iter=30,
    )

    for k, v in model.state_dict().items():
        assert torch.equal(v, initial[k]), f"weight {k} was not restored after lr_finder"


def test_lr_finder_restores_non_tensor_extra_state():
    class ExtraStateLinear(nn.Linear):
        def get_extra_state(self):
            return {"labels": ["before"]}

        def set_extra_state(self, state):
            self.extra_state = state

    model = ExtraStateLinear(4, 3)
    _, loader = _tiny_model_and_loader()
    lr_finder(model, loader, loss_fn=nn.functional.cross_entropy, num_iter=2)
    assert model.extra_state == {"labels": ["before"]}


def test_lr_finder_restores_python_and_numpy_rng():
    model, loader = _tiny_model_and_loader()
    random.seed(17)
    np.random.seed(23)
    expected_python = random.random()
    expected_numpy = np.random.random()

    draws: list[int] = []

    def rng_consuming_loss(logits, targets):
        # Advance BOTH host streams inside the sweep, so the test fails
        # unless lr_finder really restores them afterwards.
        random.random()
        np.random.random()
        draws.append(1)
        return nn.functional.cross_entropy(logits, targets)

    random.seed(17)
    np.random.seed(23)
    lr_finder(model, loader, loss_fn=rng_consuming_loss, num_iter=2)

    assert draws, "the sweep never called loss_fn, so no RNG stream advanced"
    assert random.random() == expected_python
    assert np.random.random() == expected_numpy


def test_lr_finder_restores_the_mps_generator(monkeypatch):
    """FEAT-050: a CPU pin of the MPS branch. The sweep targets device mps
    over a fake MPS generator; the batches stay on the CPU (a CPU-only host
    cannot move them) and the model draws from the generator as MPS dropout
    would."""
    from tests._mps import fake_mps_generator

    mps = fake_mps_generator(monkeypatch)

    class Draws(nn.Linear):
        def forward(self, x):
            mps.draw()
            return super().forward(x)

    class Stays:
        def __init__(self, tensor):
            self.tensor = tensor

        def to(self, device):
            assert device == torch.device("mps")
            return self.tensor

    torch.manual_seed(0)
    data = TensorDataset(torch.randn(16, 4), torch.randint(0, 3, (16,)))
    loader = DataLoader(
        data, batch_size=8, collate_fn=lambda rows: tuple(Stays(torch.stack(c)) for c in zip(*rows, strict=True))
    )
    before = mps.state.clone()
    result = lr_finder(Draws(4, 3), loader, loss_fn=nn.functional.cross_entropy, num_iter=2, device=torch.device("mps"))
    assert len(result.losses) == 2 and torch.equal(mps.state, before)


def test_lr_finder_restores_every_cuda_device_stream(monkeypatch):
    """FEAT-122: a CUDA sweep restores every CUDA device's stream through
    nnx.seeding, not only the swept device's. A CPU pin: the batches stay on
    the CPU and the CUDA stream calls are recorded."""
    restored = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: ["streams before the sweep"])
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", restored.append)
    # Newer torch's optimizer asks the accelerator for its stream once CUDA looks
    # available; a CPU pin has no CUDA context to offer, so it reports none. (torch
    # 2.4, the floor, has no torch.accelerator and no such query.)
    if hasattr(torch, "accelerator"):
        monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda check_available=False: None)

    class Stays:
        def __init__(self, tensor):
            self.tensor = tensor

        def to(self, device):
            assert device == torch.device("cuda")
            return self.tensor

    torch.manual_seed(0)
    data = TensorDataset(torch.randn(16, 4), torch.randint(0, 3, (16,)))
    loader = DataLoader(
        data, batch_size=8, collate_fn=lambda rows: tuple(Stays(torch.stack(c)) for c in zip(*rows, strict=True))
    )
    result = lr_finder(
        nn.Linear(4, 3), loader, loss_fn=nn.functional.cross_entropy, num_iter=2, device=torch.device("cuda")
    )
    assert len(result.losses) == 2 and restored == [["streams before the sweep"]]


def test_lr_finder_restores_existing_parameter_gradients():
    model, loader = _tiny_model_and_loader()
    parameters = list(model.parameters())
    parameters[0].grad = torch.full_like(parameters[0], 7.0)
    parameters[1].grad = None
    expected = parameters[0].grad.clone()

    lr_finder(model, loader, loss_fn=nn.functional.cross_entropy, num_iter=2)

    assert parameters[0].grad is not None
    assert torch.equal(parameters[0].grad, expected)
    assert parameters[1].grad is None


def test_lr_finder_rejects_empty_loader_clearly():
    model, _ = _tiny_model_and_loader()
    empty = DataLoader(TensorDataset(torch.empty(0, 4), torch.empty(0, dtype=torch.long)), batch_size=8)

    with pytest.raises(ValueError, match="train_loader produced zero batches"):
        lr_finder(model, empty, loss_fn=nn.functional.cross_entropy, num_iter=2)


def test_lr_finder_rejects_invalid_num_iter():
    """num_iter < 2 raises ValueError."""
    model, loader = _tiny_model_and_loader()
    with pytest.raises(ValueError, match="num_iter"):
        lr_finder(
            model,
            loader,
            loss_fn=nn.functional.cross_entropy,
            start_lr=1e-6,
            end_lr=1.0,
            num_iter=1,
        )


def test_lr_finder_rejects_inverted_lr_range():
    """end_lr <= start_lr raises ValueError."""
    model, loader = _tiny_model_and_loader()
    with pytest.raises(ValueError, match="start_lr"):
        lr_finder(
            model,
            loader,
            loss_fn=nn.functional.cross_entropy,
            start_lr=1.0,
            end_lr=1e-6,
            num_iter=30,
        )


def test_lr_finder_rejects_nonpositive_start_lr():
    """start_lr <= 0 raises ValueError."""
    model, loader = _tiny_model_and_loader()
    with pytest.raises(ValueError, match="start_lr"):
        lr_finder(
            model,
            loader,
            loss_fn=nn.functional.cross_entropy,
            start_lr=0.0,
            end_lr=1.0,
            num_iter=30,
        )


def test_lr_finder_figure_has_log_x_axis():
    """The plotted x-axis is log-scaled (the standard fastai LR-finder view)."""
    model, loader = _tiny_model_and_loader()
    result = lr_finder(
        model,
        loader,
        loss_fn=nn.functional.cross_entropy,
        start_lr=1e-6,
        end_lr=1.0,
        num_iter=30,
    )
    assert result.figure.layout.xaxis.type == "log"


def test_lr_finder_restores_training_mode():
    """Caller's `model.training` is snapshotted and restored on exit.

    The docstring guarantees both weights AND the training-mode flag
    come back exactly as the caller passed them. A previous review
    caught the gap where the function unconditionally `model.train()`'d
    without restoring an `eval()` caller's state.
    """
    model, loader = _tiny_model_and_loader()

    # Caller starts in eval() mode.
    model.eval()
    assert model.training is False

    lr_finder(
        model,
        loader,
        loss_fn=nn.functional.cross_entropy,
        start_lr=1e-6,
        end_lr=1.0,
        num_iter=30,
    )

    assert model.training is False, "lr_finder left model in train() after eval() caller"

    # And the symmetric case: caller in train() should stay in train().
    model.train()
    assert model.training is True

    lr_finder(
        model,
        loader,
        loss_fn=nn.functional.cross_entropy,
        start_lr=1e-6,
        end_lr=1.0,
        num_iter=30,
    )

    assert model.training is True


def test_lr_finder_restores_mixed_submodule_training_modes():
    model, loader = _tiny_model_and_loader()
    model.train()
    model[1].eval()
    before = [module.training for module in model.modules()]

    lr_finder(model, loader, loss_fn=nn.functional.cross_entropy, num_iter=2)

    assert [module.training for module in model.modules()] == before


def _run_lr_finder_exception_path_restore_check(initial_mode: str) -> None:
    """Drive the lr_finder exception-path test for either initial mode.

    Shared body of the two `test_lr_finder_restores_state_after_exception_*`
    cases; parameterised by the caller's starting training-mode so we
    cover both `train() → exception → restore-to-train()` and
    `eval()  → exception → restore-to-eval()` round-trips with the same
    flaky-loss-fn scaffolding.
    """
    model, loader = _tiny_model_and_loader()
    initial = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if initial_mode == "eval":
        model.eval()
        assert model.training is False
    elif initial_mode == "train":
        model.train()
        assert model.training is True
    else:  # pragma: no cover — caller-side typo guard.
        raise AssertionError(f"bad initial_mode {initial_mode!r}")

    call_count = {"n": 0}

    def flaky_loss_fn(y_hat, y):
        call_count["n"] += 1
        if call_count["n"] == 4:
            raise RuntimeError("simulated loss_fn failure on iteration 4")
        return nn.functional.cross_entropy(y_hat, y)

    with pytest.raises(RuntimeError, match="simulated loss_fn failure"):
        lr_finder(
            model,
            loader,
            loss_fn=flaky_loss_fn,
            start_lr=1e-6,
            end_lr=1.0,
            num_iter=30,
        )

    # Weights must be restored despite the mid-sweep crash.
    for k, v in model.state_dict().items():
        assert torch.equal(v, initial[k]), (
            f"weight {k} was not restored after lr_finder raised mid-sweep — "
            "the non-destructive contract was broken on the exception path"
        )

    # Training-mode flag must round-trip to the caller's value.
    expected = initial_mode == "train"
    assert model.training is expected, (
        f"lr_finder left model.training={model.training} after exception with "
        f"initial_mode={initial_mode!r} — training-mode restore was skipped on the raise path"
    )


def test_lr_finder_restores_state_after_exception_in_loss_fn_from_eval():
    """Non-destructive restore on the exception path, eval()-mode caller.

    The original implementation only restored after the loop completed,
    so a `loss_fn` that crashed on iteration 3 of 30 would leave the
    caller's model weights silently mutated (the optimizer steps from
    iters 0-2 stayed live) and `model.training` left True even if the
    caller passed in an `eval()` model.

    The fix is a `try/finally` around the loop with restore in the
    `finally` clause. This test pins the eval()-mode round-trip; the
    sibling `_from_train` test covers the symmetric path.
    """
    _run_lr_finder_exception_path_restore_check(initial_mode="eval")


def test_lr_finder_restores_state_after_exception_in_loss_fn_from_train():
    """Non-destructive restore on the exception path, train()-mode caller.

    Symmetric to the `_from_eval` case: a caller in `model.train()` must
    end the call still in `model.train()` after a mid-sweep exception —
    the `try/finally` restore preserves whatever the caller's pre-call
    mode was, not just `eval`.
    """
    _run_lr_finder_exception_path_restore_check(initial_mode="train")


def test_suggest_lr_short_sweep_returns_lr_at_min_loss():
    """When the sweep is too short for a slope estimate (<5 points),
    `_suggest_lr` falls back to the LR at the minimum observed loss
    rather than `lrs[0]` (the lowest swept LR, which is the worst
    possible suggestion). Direct unit test of the fallback path.
    """
    from nnx.lr_finder import _suggest_lr

    # Four-point sweep — below the 5-point threshold.
    lrs = [1e-5, 1e-4, 1e-3, 1e-2]
    losses = [2.0, 1.5, 0.8, 1.2]  # minimum at index 2 (lr=1e-3)
    assert _suggest_lr(lrs, losses, ema_alpha=0.5) == 1e-3


def test_suggest_lr_monotonically_increasing_loss():
    """When the loss only ever rises across the sweep (no descent
    region at all), the slope-based heuristic would return the
    "least bad" point. The fallback instead returns the LR at the
    minimum observed loss — the first iteration when nothing improves.
    """
    from nnx.lr_finder import _suggest_lr

    lrs = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
    # Monotonically increasing — no descent anywhere.
    losses = [0.5, 0.6, 0.7, 0.9, 1.3, 2.0]
    assert _suggest_lr(lrs, losses, ema_alpha=0.5) == 1e-7


def test_lr_finder_early_exits_on_divergence():
    """When `loss_fn` diverges (returns escalating values), the sweep
    stops before exhausting `num_iter`. Verifies the EMA-smoothed
    divergence guard (`smoothed_loss - smoothed_min > (diverge_threshold - 1) * |smoothed_min|`)
    at the top of the loop actually fires.
    """
    model, loader = _tiny_model_and_loader()

    # A divergent loss: scales with iteration count by storing state on
    # a closure-local counter that grows each call.
    counter = {"n": 0}

    def diverging_loss(y_hat: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        counter["n"] += 1
        # First call returns a small loss (sets the min); subsequent calls
        # explode geometrically, blowing past `diverge_threshold * min`
        # within a couple of iterations.
        scale = 1.0 if counter["n"] == 1 else 100.0 ** counter["n"]
        return (y_hat * 0 + scale).sum()

    result = lr_finder(
        model,
        loader,
        loss_fn=diverging_loss,
        start_lr=1e-6,
        end_lr=1.0,
        num_iter=100,
        diverge_threshold=4.0,
    )

    # Sweep should have early-exited well before num_iter=100.
    assert len(result.lrs) < 100
    assert len(result.lrs) >= 1


def test_lr_finder_stops_at_a_non_finite_loss():
    """A NaN loss compares False to any threshold: the sweep still stops,
    and no NaN reaches the recorded losses."""
    model, loader = _tiny_model_and_loader()
    counter = {"n": 0}

    def nan_after_three(y_hat: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        counter["n"] += 1
        return (y_hat * 0).sum() + (1.0 if counter["n"] <= 3 else float("nan"))

    result = lr_finder(model, loader, loss_fn=nan_after_three, start_lr=1e-6, end_lr=1.0, num_iter=50)
    assert len(result.lrs) == 3 and counter["n"] == 4
    assert all(math.isfinite(loss) for loss in result.losses)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"diverge_threshold": 1.0}, "diverge_threshold"),
        ({"diverge_threshold": 0.0}, "diverge_threshold"),
        ({"ema_alpha": 0.0}, "ema_alpha"),
        ({"ema_alpha": 1.0}, "ema_alpha"),
    ],
)
def test_lr_finder_rejects_invalid_algorithm_controls(kwargs, message):
    model, loader = _tiny_model_and_loader()
    with pytest.raises(ValueError, match=message):
        lr_finder(model, loader, loss_fn=torch.nn.CrossEntropyLoss(), **kwargs)


def test_lr_finder_sweep_reaches_end_lr():
    """The docstring promises a sweep "from start_lr to end_lr"; the old
    1/num_iter exponent stopped one multiplicative step short of
    end_lr."""
    model, loader = _tiny_model_and_loader()
    result = lr_finder(
        model,
        loader,
        loss_fn=nn.functional.cross_entropy,
        start_lr=1e-5,
        end_lr=1.0,
        num_iter=10,
    )
    # Divergence can end the sweep early; when it runs to completion the
    # last LR must hit end_lr (within float noise).
    if len(result.lrs) == 10:
        assert abs(result.lrs[-1] - 1.0) / 1.0 < 1e-6


def test_lr_finder_restores_global_rng_state():
    """The non-destructive contract covers reproducibility: a seeded
    pipeline must produce identical draws whether or not an lr_finder
    pre-flight ran. Pre-fix, the sweep leaked its dropout draws (the
    helper itself calls .train()) and the DataLoader base-seed draw
    into the caller's RNG stream, so seed → lr_finder → train diverged
    from seed → train."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Dropout(0.5), nn.Linear(8, 3))
    X = torch.randn(64, 4)
    y = torch.randint(0, 3, (64,))
    loader = DataLoader(TensorDataset(X, y), batch_size=8, shuffle=True)

    torch.manual_seed(7)
    expected = torch.randn(4)
    torch.manual_seed(7)
    lr_finder(model, loader, loss_fn=nn.functional.cross_entropy, num_iter=5)
    assert torch.equal(torch.randn(4), expected)


def test_lr_finder_restores_loader_attached_generator_state():
    """The PyTorch reproducibility recipe attaches a seeded generator to
    the DataLoader (or an explicit sampler); the sweep's iteration draws
    its shuffle permutations from THAT stream, not global RNG. Pre-fix,
    the global-RNG restore left loader-attached generators advanced, so
    pipelines using generator= still diverged after a pre-flight."""
    from torch.utils.data import RandomSampler

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3))
    ds = TensorDataset(torch.randn(64, 4), torch.randint(0, 3, (64,)))

    gen = torch.Generator().manual_seed(42)
    loader = DataLoader(ds, batch_size=8, shuffle=True, generator=gen)
    state = gen.get_state()
    lr_finder(model, loader, loss_fn=nn.functional.cross_entropy, num_iter=5)
    assert torch.equal(gen.get_state(), state)

    # Same contract when the generator rides on an explicit sampler
    # (loader.generator stays None on this construction).
    gen2 = torch.Generator().manual_seed(43)
    loader2 = DataLoader(ds, batch_size=8, sampler=RandomSampler(ds, generator=gen2))
    state2 = gen2.get_state()
    lr_finder(model, loader2, loss_fn=nn.functional.cross_entropy, num_iter=5)
    assert torch.equal(gen2.get_state(), state2)

    # And when it hides inside an explicit batch_sampler= — torch fills
    # loader.sampler with a dummy SequentialSampler on this form, so the
    # live stream sits at loader.batch_sampler.sampler.generator.
    from torch.utils.data import BatchSampler

    gen3 = torch.Generator().manual_seed(44)
    loader3 = DataLoader(ds, batch_sampler=BatchSampler(RandomSampler(ds, generator=gen3), 8, False))
    state3 = gen3.get_state()
    lr_finder(model, loader3, loss_fn=nn.functional.cross_entropy, num_iter=5)
    assert torch.equal(gen3.get_state(), state3)

    # Fourth attachment shape: a custom batch sampler owning its
    # generator directly (no .sampler indirection).
    class _GenBatchSampler:
        def __init__(self, n: int, batch_size: int, generator: torch.Generator):
            self.n, self.batch_size, self.generator = n, batch_size, generator

        def __iter__(self):
            perm = torch.randperm(self.n, generator=self.generator)
            for i in range(0, self.n, self.batch_size):
                yield perm[i : i + self.batch_size].tolist()

        def __len__(self):
            return (self.n + self.batch_size - 1) // self.batch_size

    gen4 = torch.Generator().manual_seed(45)
    loader4 = DataLoader(ds, batch_sampler=_GenBatchSampler(64, 8, gen4))
    state4 = gen4.get_state()
    lr_finder(model, loader4, loss_fn=nn.functional.cross_entropy, num_iter=5)
    assert torch.equal(gen4.get_state(), state4)

    # A NON-torch generator riding the same attribute name must not
    # crash the snapshot — it has no get_state() and is skipped as a
    # caller-owned stream (pre-fix: AttributeError before the sweep).
    import numpy as np

    class _NumpyBatchSampler:
        def __init__(self, n: int, batch_size: int, rng):
            self.n, self.batch_size, self.generator = n, batch_size, rng

        def __iter__(self):
            perm = self.generator.permutation(self.n)
            for i in range(0, self.n, self.batch_size):
                yield perm[i : i + self.batch_size].tolist()

        def __len__(self):
            return (self.n + self.batch_size - 1) // self.batch_size

    loader5 = DataLoader(ds, batch_sampler=_NumpyBatchSampler(64, 8, np.random.default_rng(0)))
    result = lr_finder(model, loader5, loss_fn=nn.functional.cross_entropy, num_iter=5)
    assert len(result.lrs) >= 1


def test_lr_finder_discards_persistent_workers_iterator_it_created():
    """persistent_workers=True caches the first iterator ON the loader;
    when the sweep creates that cache, the caller's first epoch
    _reset()s it instead of drawing a fresh worker base seed — shifting
    their batch stream even though every RNG snapshot is restored. The
    sweep must discard an iterator it created so the caller's first
    epoch is identical with or without the pre-flight."""

    def make_loader():
        ds = TensorDataset(
            torch.arange(64, dtype=torch.float32).reshape(64, 1).expand(64, 4).contiguous(),
            torch.zeros(64, dtype=torch.long),
        )
        g = torch.Generator().manual_seed(42)
        return DataLoader(ds, batch_size=8, shuffle=True, generator=g, num_workers=1, persistent_workers=True)

    reference_first_batch = next(iter(make_loader()))[0]

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3))
    loader = make_loader()
    lr_finder(model, loader, loss_fn=nn.functional.cross_entropy, num_iter=2)
    assert torch.equal(next(iter(loader))[0], reference_first_batch)


def test_lr_finder_rejects_live_persistent_worker_iterator_before_mutation():
    ds = TensorDataset(torch.randn(16, 4), torch.zeros(16, dtype=torch.long))
    loader = DataLoader(ds, batch_size=4, num_workers=1, persistent_workers=True)
    iterator = iter(loader)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3))
    model.eval()
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}

    try:
        with pytest.raises(ValueError, match="live persistent-worker iterator"):
            lr_finder(model, loader, loss_fn=nn.functional.cross_entropy, num_iter=2)
    finally:
        iterator._shutdown_workers()

    assert model.training is False
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name])


def test_a_negative_loss_sweeps_like_a_positive_one():
    """Divergence is measured from the minimum: a constant shift of the
    loss (a negative NLL, say) records the same number of points."""
    counts = []
    for shift in (0.0, -10.0):
        model, loader = _tiny_model_and_loader()
        result = lr_finder(
            model,
            loader,
            loss_fn=lambda out, y, s=shift: nn.functional.cross_entropy(out, y) + s,
            start_lr=1e-6,
            end_lr=1e-2,
            num_iter=12,
        )
        counts.append(len(result.lrs))
    assert counts[1] == counts[0] > 1


@pytest.mark.parametrize(
    "bad", [{"end_lr": math.inf}, {"start_lr": math.nan}, {"diverge_threshold": math.nan}], ids=str
)
def test_non_finite_sweep_arguments_are_refused(bad):
    model, loader = _tiny_model_and_loader()
    with pytest.raises(ValueError, match="finite"):
        lr_finder(model, loader, loss_fn=nn.functional.cross_entropy, num_iter=5, **bad)


@pytest.mark.parametrize("num_iter", [3.0, 2.9, True])
def test_a_non_integer_num_iter_is_a_value_error_before_the_sweep(num_iter):
    model, loader = _tiny_model_and_loader()
    with pytest.raises(ValueError, match="num_iter"):
        lr_finder(model, loader, loss_fn=nn.functional.cross_entropy, num_iter=num_iter)
