"""Network pruning — magnitude-unstructured and 2:4 semi-structured.

Two complementary pruning strategies layered on top of plain :class:`nn.Linear`
submodules without touching the surrounding training loop:

  - **Magnitude unstructured** — :func:`magnitude_prune`. Zeros the
    s-fraction smallest-magnitude entries of each matched layer's
    ``weight`` matrix. Pure compression; no hardware speedup on dense
    matmul, but the resulting weight matrices store more zeros and
    quantize / compress on disk dramatically better.
  - **2:4 semi-structured** — :func:`semi_structured_24`. Swaps each
    matched :class:`nn.Linear`'s ``weight`` with a 2:4 structured-sparse
    tensor via ``torchao.sparsity``, for inference: the matched weights
    are frozen. **Real wall-clock speedup** on Ampere+ GPUs (~1.1×
    inference per torchao's ViT/SAM benchmarks); CPU and pre-Ampere
    hardware raise ``RuntimeError``.

The two functions take layer patterns as :func:`nnx.peft.apply_lora_to`
does: fnmatch globs matched against every dotted path an
:class:`nn.Linear` is registered under, not only the first name
``module.named_modules()`` reports. A Linear shared by two paths therefore
matches by either name and is pruned once.

Structured pruning that REMOVES channels / heads (and so changes the
weight matrix shape) is deferred — it breaks ``state_dict``
shape-compat invariants the same way changing :class:`nn.Linear`
in_features would, and needs a per-architecture surgery API that
the existing checkpoint format doesn't yet support.

A baked prune leaves zeros that later training regrows. To keep them,
``magnitude_prune(model, ..., keep_mask=True)`` or :func:`keep_masks`
swaps each pruned layer for a :class:`MaskedLinear` recorded on the
model; :func:`bake_masks` folds the masks back into plain Linears.

:func:`prune` compares scores within each output row instead of across a
layer: ``method="wanda"`` scores each weight by its magnitude times the norm
of its input channel over calibration data (:mod:`nnx.capture`), and
``n_m=(2, 4)`` makes the result 2:4 semi-structured.

"""

from __future__ import annotations

from .magnitude import magnitude_prune
from .masked import MaskedLinear, bake_masks, keep_masks
from .methods import prune
from .semi_structured import semi_structured_24

__all__ = [
    "MaskedLinear",
    "bake_masks",
    "keep_masks",
    "magnitude_prune",
    "prune",
    "semi_structured_24",
]
