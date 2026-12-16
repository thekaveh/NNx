"""Shared pytest configuration for the nnx test suite.

Today this file sets the OpenMP environment (``KMP_DUPLICATE_LIB_OK``,
``OMP_NUM_THREADS``) and the telemetry opt-outs (``MLFLOW_DISABLE_TELEMETRY``,
``DO_NOT_TRACK``), registers session-wide hygiene (suppressing tqdm
output so pytest's runs stay clean) and per-test env_snapshot cache resets
so tests that chdir don't pollute each other's metadata.yaml, and provides
the ``skip_on_dynamo_dispatch_error`` and ``rmsnorm_fp64_oracle`` fixtures
shared by the compile and RMSNorm tests, and gates ``mps``-marked tests on an
MPS device (``tests/_mps.py``). When other
real shared fixtures emerge from repeated boilerplate across multiple
tests, add them here. Don't add fixtures pre-emptively — unused fixtures
are dead code that mislead future contributors about what's shared in
practice.
"""

from __future__ import annotations

import contextlib
import os

# macOS + torch + faiss-cpu both bundle libomp.dylib statically. When both
# end up in the same process, faiss aborts on its first kernel call with
# "OMP Error #15: Initializing libomp.dylib, but found libomp.dylib
# already initialized." or segfaults outright. Setting this env var
# BEFORE either library imports tells libomp to tolerate the collision.
# Set early — conftest is imported before any test module — so the FAISS
# export tests don't have to scramble. Harmless on Linux CI where the
# duplicate doesn't occur. ``setdefault`` preserves any caller override.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
# Even with KMP_DUPLICATE_LIB_OK, faiss-cpu on macOS segfaults inside
# its parallel search kernel when torch's libomp got loaded first.
# Pinning OMP to a single thread sidesteps the buggy parallel path
# entirely. The suite's parallelism comes from pytest-xdist workers, not
# from threaded BLAS / FAISS inside a test. Linux CI doesn't hit either
# problem and is unaffected by the pin.
os.environ.setdefault("OMP_NUM_THREADS", "1")

# MLflow sends usage telemetry to its own host unless MLFLOW_DISABLE_TELEMETRY
# or DO_NOT_TRACK is "true" (huggingface_hub honours DO_NOT_TRACK too).
# MLflow's own test detection reads PYTEST_CURRENT_TEST when MLflow is first
# imported, and tests/test_mlflow_logger.py imports it at collection time,
# before pytest sets that variable, so a local run would contact the
# telemetry host. ``setdefault`` keeps a caller's own value.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")

import pytest


def pytest_collection_modifyitems(config, items):
    """Without an MPS device an ``mps``-marked test carries a skip mark, so
    ``-rs`` reports it at its own location; ``NNX_REQUIRE_MPS=1`` leaves it
    to fail in setup instead."""
    from tests._mps import REQUIRE_MPS, mps_skip_reason

    reason = mps_skip_reason()
    if reason is None or os.environ.get(REQUIRE_MPS) == "1":
        return
    for item in items:
        if item.get_closest_marker("mps") is not None:
            item.add_marker(pytest.mark.skip(reason=reason))


def pytest_runtest_setup(item):
    """An ``mps``-marked test skips without an MPS device, and fails under
    ``NNX_REQUIRE_MPS=1`` (the opt-in ``mps-evidence`` job, FEAT-050)."""
    if item.get_closest_marker("mps") is not None:
        from tests._mps import mps_or_skip

        mps_or_skip()


@pytest.fixture(autouse=True, scope="session")
def _disable_tqdm_in_tests():
    """Set NNX_TQDM_DISABLE=1 for the entire test session so progress
    bars don't pollute pytest output. Autouse so individual tests don't
    have to remember."""
    os.environ["NNX_TQDM_DISABLE"] = "1"
    yield
    os.environ.pop("NNX_TQDM_DISABLE", None)


@pytest.fixture(autouse=True)
def _reset_env_snapshot_cache():
    """Clear the env_snapshot memo before/after every test.

    The cache is correct for production (env doesn't change during a
    single training run, and we want to avoid re-running `git rev-parse`
    once per epoch in NNRun.save). But tests that `monkeypatch.chdir` to
    a fresh tmp_path between runs would otherwise see the previous
    test's git_commit/git_dirty values cached.

    Autouse so individual tests don't have to remember. The
    test_v3_env_snapshot_is_cached_across_calls test still works because
    it exercises caching within a single test body (where this fixture
    is set up and torn down once).
    """
    from nnx import seeding

    seeding._ENV_SNAPSHOT_CACHE = None
    yield
    seeding._ENV_SNAPSHOT_CACHE = None


def _skip_if_dynamo_dispatch_error(exc: BaseException) -> None:
    """If ``exc`` is a torch dynamo-ONNX dispatch error (no ONNX function
    registered for one of the prims/aten ops the current torch emits),
    convert it into ``pytest.skip`` with an explanatory reason. Otherwise
    re-raise.

    The dynamo ONNX exporter (``torch.onnx.export(..., dynamo=True)``) is
    the default of ``NNModel.to_onnx`` (torch's own default exporter) and its op
    coverage depends on which ONNX functions the installed ``onnxscript``
    registers for the ATen / prims ops the current torch version's
    decomposition table emits. Newer torch releases occasionally emit
    prims/aten ops (e.g. ``prims.view_of``, ``aten.sym_size.int``) that
    the installed onnxscript hasn't dispatched yet — and vice versa. The
    failure surfaces as
    ``torch.onnx._internal.exporter._errors.ConversionError`` wrapping a
    ``DispatchError``.

    Tests that exercise the dynamo path use this helper so a torch /
    onnxscript drift mismatch in CI or a contributor's environment doesn't
    fail the suite over a known upstream incompatibility. The legacy path
    (the NNx default) is unaffected and has its own tests.
    """
    msg = str(exc)
    if "DispatchError" in msg or "No ONNX function found" in msg:
        pytest.skip(f"installed torch/onnxscript can't dispatch dynamo ONNX path (upstream skew): {msg[:200]}")
    raise exc


@pytest.fixture(scope="session")
def skip_on_dynamo_dispatch_error():
    """Yield ``_skip_if_dynamo_dispatch_error`` so tests can call it from
    an ``except`` block around their ``torch.onnx.export(..., dynamo=True)``
    invocation. See the helper's docstring for the upstream-skew rationale."""
    return _skip_if_dynamo_dispatch_error


@contextlib.contextmanager
def _rmsnorm_fp64_oracle(net):
    """Check every ``RMSNorm`` inside ``net`` against an FP64 oracle.

    While the ``with`` block runs, a forward hook on each norm asserts
    that its input and output are float64 and that the output matches
    ``x * rsqrt(mean(x**2) + eps) * weight`` computed in FP64 to 1e-12.
    An FP32 round trip inside the norm is off by ~1e-8, so a silent
    downcast fails loudly (FIX-026). On exit, every norm must have run
    at least once, so a model path that skips a norm is caught too.
    """
    import torch

    from nnx.nn.net.transformer_layers import RMSNorm

    norms = [module for module in net.modules() if isinstance(module, RMSNorm)]
    assert norms, "no RMSNorm modules to check"
    fired: set[int] = set()

    def hook(module, args, kwargs, output):
        x = args[0] if args else kwargs["x"]
        assert x.dtype == output.dtype == torch.float64, (x.dtype, output.dtype)
        with torch.no_grad():
            expected = x * (x.square().mean(-1, keepdim=True) + module.eps).rsqrt() * module.weight
        torch.testing.assert_close(output.detach(), expected, rtol=1e-12, atol=1e-12)
        fired.add(id(module))

    handles = [module.register_forward_hook(hook, with_kwargs=True) for module in norms]
    try:
        yield norms
    finally:
        for handle in handles:
            handle.remove()
    assert fired == {id(module) for module in norms}, f"{len(norms) - len(fired)} RMSNorm(s) never ran"


@pytest.fixture(scope="session")
def rmsnorm_fp64_oracle():
    """Yield ``_rmsnorm_fp64_oracle``: a context manager that checks every
    RMSNorm in a float64 model against an FP64 reference while the block
    runs. Used by the Transformer, ViT/JEPA and generation FP64 tests."""
    return _rmsnorm_fp64_oracle
