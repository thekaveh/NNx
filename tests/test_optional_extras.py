"""FIX-127: every optional package NNx imports on use is registered in
nnx._optional with an extra that pyproject.toml declares and that installs it."""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

import pytest

from nnx import _optional
from nnx.decisions.jev import SDK_RANGE

ROOT = Path(__file__).resolve().parents[1]
EXTRAS = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]


def _name(requirement: str) -> str:
    return re.split(r"[<>=!~\[; ]", requirement.strip("'"), maxsplit=1)[0]


def test_the_registry_covers_every_optional_package_nnx_imports_on_use():
    assert set(_optional.DOMAIN_EXTRAS) == {
        "torch_geometric",
        "torchvision",
        "plotly",
        "torchao",
        "gguf",
        "typesafe_sdk",
        "faiss",
        "captum",
        "torchinfo",
        "netron",
        "optuna",
        "safetensors",
        "huggingface_hub",
        "onnxscript",
    }


@pytest.mark.parametrize("package", sorted(_optional.DOMAIN_EXTRAS))
def test_every_registered_package_names_an_extra_that_installs_it(package):
    extra, requirement = _optional.DOMAIN_EXTRAS[package]
    assert extra in EXTRAS, extra
    assert _name(requirement) in {_name(req) for req in EXTRAS[extra]}, (package, requirement)


def test_the_jev_hint_carries_the_tested_sdk_range():
    assert _optional.DOMAIN_EXTRAS["typesafe_sdk"] == ("jev", f"'typesafe-sdk{SDK_RANGE}'")


@pytest.mark.parametrize(
    ("package", "hint"),
    [
        ("torchao", "pip install \"thekaveh-nnx[quantize]\" (or pip install 'torchao>=0.17')"),
        ("captum", "pip install \"thekaveh-nnx[viz]\" (or pip install 'captum>=0.7.0')"),
        ("faiss", 'pip install "thekaveh-nnx[embeddings]" (or pip install faiss-cpu)'),
        ("plotly", 'pip install "thekaveh-nnx[plots]" (or pip install plotly)'),
    ],
)
def test_install_hint_leads_with_the_extra(package, hint):
    assert _optional.install_hint(package) == hint


def test_require_names_the_extra_of_a_missing_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "torchao", None)
    monkeypatch.setitem(sys.modules, "torchao.quantization", None)
    with pytest.raises(ImportError, match=r'^quantize_int8 needs torchao: pip install "thekaveh-nnx\[quantize\]"'):
        _optional.require("torchao.quantization", "quantize_int8")


def test_require_onnxscript_names_the_onnx_dynamo_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxscript", None)
    expected = (
        r"^to_onnx\(dynamo=True\) needs onnxscript: "
        r'pip install "thekaveh-nnx\[onnx-dynamo\]" \(or pip install onnxscript\)$'
    )
    with pytest.raises(ImportError, match=expected):
        _optional.require_onnxscript("to_onnx(dynamo=True)")


def test_write_gguf_without_gguf_names_the_gguf_write_extra(monkeypatch):
    from nnx.interop.gguf.writer import _require_gguf

    monkeypatch.setitem(sys.modules, "gguf", None)
    expected = r"""^nnx\.interop\.gguf\.write_gguf needs gguf: pip install "thekaveh-nnx\[gguf-write\]" \(or pip install 'gguf>=0\.19\.0'\)$"""
    with pytest.raises(ImportError, match=expected):
        _require_gguf()


def test_jev_without_the_sdk_names_the_jev_extra_and_its_range(monkeypatch):
    from nnx.decisions.jev import _sdk

    monkeypatch.setitem(sys.modules, "typesafe_sdk", None)
    expected = r"""^JevProvider needs typesafe_sdk: pip install "thekaveh-nnx\[jev\]" \(or pip install 'typesafe-sdk>=0\.7,<0\.8'\)$"""
    with pytest.raises(ImportError, match=expected):
        _sdk()
