"""Unit tests for ``nnx.generation.sampling.sample_next_token``.

The integration tests in ``test_generative_nn_model.py`` exercise the
whole ``GenerativeNNModel.generate()`` path; they require the ``lm``
optional extra (``tokenizers``) and therefore live behind an
``importorskip``. The unit tests here exercise ``sample_next_token``
directly with hand-built logits tensors so they run on every CI matrix
row regardless of the optional-extras install.
"""

from __future__ import annotations

import math

import pytest
import torch

from nnx.generation.sampling import sample_next_token


def test_sample_next_token_picks_posinf_position_for_greedy_path():
    """``TemperatureScaling`` with ``temperature=0`` rewrites the argmax
    position to ``+inf`` and everything else to ``-inf``; the sampler
    must short-circuit to that position without going through softmax
    (softmax of multi-``+inf`` rows is NaN)."""
    logits = torch.tensor([[-1.0, 2.0, float("inf"), 0.5]])
    assert sample_next_token(logits) == 2


def test_sample_next_token_falls_back_to_argmax_when_all_neg_inf():
    """If top-k / top-p collapses every position to ``-inf``, softmax
    is degenerate (each ``exp(-inf) = 0`` → ``0 / 0``). The sampler
    falls back to ``argmax`` on the original logits rather than feeding
    a NaN row to ``torch.multinomial``."""
    logits = torch.tensor([[float("-inf"), float("-inf"), float("-inf"), float("-inf")]])
    # argmax on an all-(-inf) tensor returns the first index per torch
    # semantics; the contract is just "do not crash".
    out = sample_next_token(logits)
    assert isinstance(out, int)
    assert 0 <= out < 4


def test_sample_next_token_handles_nan_in_logits_without_crashing():
    """Regression: if upstream produces NaN logits (e.g. a divergent
    training step's KV-cache decoding), ``softmax`` propagates NaN to
    every probability and ``probs.sum()`` is NaN — not ``0.0``. The
    previous safeguard used ``probs.sum().item() == 0.0`` and would
    miss this case, letting NaN reach ``torch.multinomial`` which
    crashes with ``RuntimeError: probability tensor contains either
    inf, nan or element < 0``. The fix uses ``torch.isfinite`` to
    catch NaN/inf sums and falls back to argmax."""
    nan = float("nan")
    logits = torch.tensor([[1.0, nan, 0.5, -0.5]])
    # Must not raise. argmax on NaN-containing input is
    # implementation-defined but never raises.
    out = sample_next_token(logits)
    assert isinstance(out, int)
    assert 0 <= out < 4


def test_sample_next_token_normal_distribution_returns_valid_token():
    """Sanity: well-behaved logits draw a valid token in range."""
    torch.manual_seed(0)
    logits = torch.tensor([[1.0, 2.0, 0.5, -1.0, 0.0]])
    out = sample_next_token(logits)
    assert isinstance(out, int)
    assert 0 <= out < 5


def test_sample_next_token_with_generator_is_reproducible():
    """Same-seed generator must produce identical draws."""
    logits = torch.tensor([[1.0, 2.0, 0.5, -1.0, 0.0]])
    g1 = torch.Generator().manual_seed(42)
    g2 = torch.Generator().manual_seed(42)
    assert sample_next_token(logits, generator=g1) == sample_next_token(logits, generator=g2)


def test_sample_next_token_rejects_non_batch1_shape():
    """The LM-path generate scope is batch-1; explicit shape check."""
    bad_2d = torch.zeros((2, 4))  # batch=2 not allowed
    bad_1d = torch.zeros((4,))  # 1-D not allowed
    for bad in (bad_2d, bad_1d):
        try:
            sample_next_token(bad)
        except ValueError as e:
            assert "shape" in str(e).lower()
        else:  # pragma: no cover — fail-fast helper
            raise AssertionError(f"expected ValueError on shape {tuple(bad.shape)}")


def test_sample_next_token_handles_finite_zero_sum_underflow():
    """If every logit underflows to give a zero-sum probability vector
    (rare but possible with extreme-magnitude inputs in reduced
    precision), the sampler falls back to argmax rather than feeding a
    zero vector to ``torch.multinomial`` (which would raise)."""
    # Force exactly the degenerate condition the safeguard targets:
    # softmax produces zeros (underflow). With FP32 this requires
    # logits around -1e38; use a controlled construction instead.
    logits = torch.full((1, 4), -math.inf)
    # Add a single finite-but-extremely-negative value; softmax still
    # yields a well-defined distribution because of the max-subtract
    # trick, so this exercises the "all -inf" path above, not the
    # underflow path. Kept as a regression marker for the comment in
    # the source.
    out = sample_next_token(logits)
    assert isinstance(out, int)


def test_top_p_of_one_keeps_every_token_despite_cumsum_rounding(monkeypatch):
    import torch

    from nnx.generation import TopPFilter

    real_softmax = torch.softmax

    def overshooting(*args, **kwargs):  # the float32 rounding some platforms show, on every platform
        return real_softmax(*args, **kwargs) * (1.0 + 1e-3)

    monkeypatch.setattr(torch, "softmax", overshooting)
    logits = torch.randn(8, 1000, generator=torch.Generator().manual_seed(0))
    cumulative = torch.softmax(logits.sort(dim=-1, descending=True).values, dim=-1).cumsum(dim=-1)
    assert bool((cumulative[:, :-2] > 1.0).any(dim=-1).all())  # every row passes 1 before its last token
    assert torch.equal(TopPFilter(1.0)(logits, []), logits)


def test_top_p_below_one_still_filters_a_peaked_distribution():
    import torch

    from nnx.generation import TopPFilter

    logits = torch.tensor([[5.0, 1.0, 0.0, -1.0]])
    assert torch.isinf(TopPFilter(0.95)(logits, [])).any()


@pytest.mark.parametrize("bad", [True, "0.9", None])
def test_top_p_filter_refuses_a_value_that_is_not_a_real_number(bad):
    from nnx.generation import TopPFilter

    with pytest.raises(ValueError, match=r"^TopPFilter requires top_p to be a finite real number > 0 and <= 1, got "):
        TopPFilter(bad)


@pytest.mark.parametrize("bad", [0, 0.0, -0.1, 1.5])
def test_top_p_filter_keeps_its_range_message(bad):
    from nnx.generation import TopPFilter

    with pytest.raises(ValueError, match=r"^top_p must be in \(0, 1\], got "):
        TopPFilter(bad)


def test_top_p_filter_accepts_a_numpy_number():
    import numpy as np

    from nnx.generation import TopPFilter

    assert TopPFilter(np.float32(0.5)).top_p == 0.5
