"""Optional dependencies (FEAT-031).

Every optional package NNx imports on use is registered in
:data:`DOMAIN_EXTRAS` with the extra that installs it: the graph
(``torch_geometric``), vision (``torchvision``) and plotting (``plotly``)
stacks, and the packages behind the ``quantize``, ``gguf-write``, ``jev``,
``embeddings``, ``viz``, ``viz-interactive``, ``optuna``, ``hub`` and
``onnx-dynamo`` extras. Apart from ``huggingface_hub`` (``NNModel``
subclasses its mixin when it is installed), ``import nnx`` loads none of
them. A feature that needs one imports it on use through :func:`require`,
which names the extra to install when the package itself is missing. An
``ImportError`` raised from *inside* an installed package (one of its own
dependencies missing or broken) propagates unchanged, with its cause.
:func:`require_onnx` does the same for the ``onnx`` extra before a legacy
ONNX export, and :func:`require_onnxscript` for the ``onnx-dynamo`` extra
before a dynamo export.
"""

from __future__ import annotations

import importlib
import importlib.util
from types import ModuleType

# top-level import name -> (extra, the requirement `pip install` takes directly)
DOMAIN_EXTRAS: dict[str, tuple[str, str]] = {
    "torch_geometric": ("graph", "torch_geometric"),
    "torchvision": ("vision", "torchvision"),
    "plotly": ("plots", "plotly"),
    "torchao": ("quantize", "'torchao>=0.17'"),
    "gguf": ("gguf-write", "'gguf>=0.19.0'"),
    "typesafe_sdk": ("jev", "'typesafe-sdk>=0.7,<0.8'"),  # nnx.decisions.jev.SDK_RANGE
    "faiss": ("embeddings", "faiss-cpu"),
    "captum": ("viz", "'captum>=0.7.0'"),
    "torchinfo": ("viz", "'torchinfo>=1.8.0'"),
    "netron": ("viz-interactive", "netron"),
    "optuna": ("optuna", "optuna"),
    "safetensors": ("hub", "safetensors"),
    "huggingface_hub": ("hub", "huggingface_hub"),
    "onnxscript": ("onnx-dynamo", "onnxscript"),
}


def install_hint(package: str) -> str:
    """The install command for an optional package, leading with the NNx extra."""
    extra, requirement = DOMAIN_EXTRAS[package]
    return f'pip install "thekaveh-nnx[{extra}]" (or pip install {requirement})'


def require(module: str, feature: str) -> ModuleType:
    """Import ``module`` for ``feature``.

    Raises:
        ImportError: the package ``module`` belongs to is registered in
            :data:`DOMAIN_EXTRAS` and is not installed; the message names
            the extra (``pip install "thekaveh-nnx[<extra>]"``) and the
            original error is the cause. Any other import failure, including
            one raised inside an installed package, propagates unchanged.
    """
    package = module.split(".")[0]
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as error:
        missing = (error.name or "").split(".")[0]
        if package not in DOMAIN_EXTRAS or missing != package or available(package):
            # a dependency (or a submodule) of an installed package is
            # broken: keep its own error rather than claim it is absent
            raise
        raise ImportError(f"{feature} needs {package}: {install_hint(package)}") from error


def require_onnx(feature: str) -> None:
    """Refuse a legacy (TorchScript) ONNX export without the ``onnx`` package.

    Without it torch's exporter raises a ``RuntimeError``
    (``OnnxExporterError``: "Module onnx is not installed!") that names no
    install command.

    Raises:
        ImportError: ``onnx`` is not installed; the message names
            ``thekaveh-nnx[onnx]``.
    """
    if not available("onnx"):
        raise ImportError(
            f"{feature} requires the `onnx` package. Install via `pip install thekaveh-nnx[onnx]` (or `pip install onnx`)."
        )


def require_onnxscript(feature: str) -> None:
    """Import ``onnxscript`` before a dynamo (``torch.export``) ONNX export.

    Without it torch's dynamo exporter fails with an error that names no
    install command.

    Raises:
        ImportError: ``onnxscript`` is not installed; the message names
            ``thekaveh-nnx[onnx-dynamo]``. An installed ``onnxscript`` that
            fails to import raises its own error.
    """
    require("onnxscript", feature)


def available(package: str) -> bool:
    """Whether a domain package is installed, without importing it."""
    try:
        return importlib.util.find_spec(package) is not None
    except (ImportError, ValueError):
        return False
