"""FIX-127 (#884), FIX-151 (#1136): every optional package NNx imports is registered in
nnx._optional with an extra that pyproject.toml declares and that installs it.
The set of packages is read from the source, not listed here."""

from __future__ import annotations

import ast
import importlib.metadata
import re
import sys
import tomllib
from pathlib import Path

import pytest

from nnx import _optional
from nnx.decisions.jev import SDK_RANGE

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "nnx"
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
EXTRAS = PROJECT["optional-dependencies"]


def _name(requirement: str) -> str:
    return re.split(r"[<>=!~\[; ]", requirement.strip("'"), maxsplit=1)[0]


def _canonical(distribution: str) -> str:
    return re.sub(r"[-_.]+", "-", distribution).lower()


class _ImportedPackages(ast.NodeVisitor):
    """The top-level packages a module imports outside ``if TYPE_CHECKING:``
    blocks, and the package of every ``require("<module>", ...)`` call."""

    def __init__(self) -> None:
        self.packages: set[str] = set()

    def visit_If(self, node: ast.If) -> None:
        if isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING":
            for statement in node.orelse:
                self.visit(statement)
        else:
            self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        self.packages.update(alias.name.split(".")[0] for alias in node.names)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level == 0 and node.module:
            self.packages.add(node.module.split(".")[0])

    def visit_Call(self, node: ast.Call) -> None:
        first = node.args[0] if node.args else None
        if isinstance(node.func, ast.Name) and node.func.id == "require" and isinstance(first, ast.Constant):
            self.packages.add(str(first.value).split(".")[0])
        self.generic_visit(node)


def _optional_packages_in_src() -> set[str]:
    """The packages ``src/nnx`` imports that are not the standard library,
    nnx itself or a ``[project] dependencies`` entry."""
    visitor = _ImportedPackages()
    for path in sorted(SRC.rglob("*.py")):
        visitor.visit(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))
    core = {_canonical(_name(requirement)) for requirement in PROJECT["dependencies"]}
    distributions = importlib.metadata.packages_distributions()  # import name -> distributions, e.g. yaml -> PyYAML
    return {
        package
        for package in visitor.packages
        if package not in sys.stdlib_module_names
        and package != "nnx"
        and not core.intersection(_canonical(name) for name in distributions.get(package, []))
    }


def test_the_registry_covers_every_optional_package_nnx_imports_on_use():
    """A package imported anywhere in ``src/nnx`` (by an import statement or
    through ``require``) outside the core dependencies has an entry, and
    every entry is still imported somewhere."""
    assert set(_optional.DOMAIN_EXTRAS) == _optional_packages_in_src()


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
        ("datasets", "pip install \"thekaveh-nnx[datasets]\" (or pip install 'datasets>=2.20')"),
    ],
)
def test_install_hint_leads_with_the_extra(package, hint):
    assert _optional.install_hint(package) == hint


def test_require_names_the_extra_of_a_missing_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "torchao", None)
    monkeypatch.setitem(sys.modules, "torchao.quantization", None)
    with pytest.raises(ImportError, match=r'^quantize_int8 needs torchao: pip install "thekaveh-nnx\[quantize\]"'):
        _optional.require("torchao.quantization", "quantize_int8")


def test_require_onnxscript_names_the_onnx_extra(monkeypatch):
    """FIX-174: the `onnx` extra installs `onnxscript` (`onnx-dynamo` is an alias), so the hint names `onnx`."""
    monkeypatch.setitem(sys.modules, "onnxscript", None)
    expected = (
        r"^to_onnx\(dynamo=True\) needs onnxscript: "
        r'pip install "thekaveh-nnx\[onnx\]" \(or pip install onnxscript\)$'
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
