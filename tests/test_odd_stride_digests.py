"""A one-element view whose last stride is not 1 has the digest of its value in every digest of a tensor."""

import torch
from torch import nn


def _odd_view() -> torch.Tensor:
    return torch.arange(4.0).reshape(1, 4).T[1]  # one element, stride 4


def _buffered(value: torch.Tensor) -> nn.Module:
    module = nn.Module()
    module.register_buffer("b", value)
    return module


def test_model_fingerprint_hashes_an_odd_stride_view_as_its_value():
    from nnx.calibration import model_fingerprint

    assert model_fingerprint(_buffered(_odd_view())) == model_fingerprint(_buffered(torch.tensor([1.0])))


def test_bundles_write_an_odd_stride_view_as_its_value():
    from nnx.bundles import _tensor_bytes

    assert _tensor_bytes(_odd_view(), "x") == _tensor_bytes(torch.tensor([1.0]), "x")


def test_the_weights_digest_hashes_an_odd_stride_view_as_its_value():
    from nnx.benchmarking import _weights_digest

    assert _weights_digest(_buffered(_odd_view())) == _weights_digest(_buffered(torch.tensor([1.0])))


def test_a_conjugate_view_has_the_weight_digest_of_its_value():
    from nnx.benchmarking import _weights_digest

    values = torch.tensor([1 + 2j, 3 - 4j])
    assert _weights_digest(_buffered(values.conj())) == _weights_digest(_buffered(values.conj().resolve_conj()))
