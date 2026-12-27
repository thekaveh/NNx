"""nnx.interop — exporters and bridges to external runtime stacks.

Currently houses:

* ``nnx.interop.gguf`` — experimental GGUF writer for ``TransformerNN``,
  NNx-tagged or labelled ``llama``. Optional dep: ``pip install 'thekaveh-nnx[gguf-write]'``.
* ``nnx.interop.ollama`` — Modelfile + GGUF bundle emitter for inspection
  or a runtime explicitly patched for ``nnx_transformer``.
* ``nnx.interop.hf_datasets`` — ``from_hf_dataset``: an ``NNTabularDataset``
  from one split of a Hugging Face dataset, with its recorded identity.
  Optional dep: ``pip install 'thekaveh-nnx[datasets]'``.
* ``nnx.interop.hf_llama`` — ``write_hf_llama``: a ``TransformerNN`` as a
  Hugging Face ``LlamaForCausalLM`` checkpoint. Optional dep:
  ``pip install 'thekaveh-nnx[hub]'``.

The submodules import lazily so that ``import nnx.interop`` works even
when the optional ``gguf`` or ``datasets`` package isn't installed. The actual import
of ``gguf`` happens inside ``write_gguf`` / ``export_ollama_modelfile``
and raises a clear ImportError with install instructions.
"""

from __future__ import annotations

# Re-export the high-level writer at the subpackage root so callers
# can do ``from nnx.interop import write_gguf``. The function itself
# does the lazy ``import gguf`` and raises ImportError with install
# instructions when the dep is missing.
from .gguf import write_gguf
from .hf_datasets import HFDataset, HFDatasetIdentity, from_hf_dataset
from .hf_llama import write_hf_llama
from .ollama import export_ollama_modelfile

__all__ = [
    "write_gguf",
    "export_ollama_modelfile",
    "write_hf_llama",
    "from_hf_dataset",
    "HFDataset",
    "HFDatasetIdentity",
]
