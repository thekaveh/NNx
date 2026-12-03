---
id: FEAT-197
title: "[FEAT-197] Add GPTQ weight quantization"
labels: ["enhancement", "area: model-transforms", "priority: P3", "roadmap: 2026-12-03"]
sources: ["PB Q14 QR-4", "PB Q4", "code/post_b/09_gptq.py", "code/post_b/09_gptq.out"]
depends_on: ["FEAT-194", "FEAT-195"]
related_issues: [227, 906, 885, 968]
status: READY
---

**Category:** Model transforms · **Priority:** P3 · **Size:** L · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-197: Add `nnx.quantize.quantize(model, targets, *, method="gptq", data=None, bits=4, group_size=128, percdamp=0.01, sequential=True, max_batches=None)`. It returns a copy of the model whose matched Linears are FEAT-195's `QuantizedLinear`, holding 2-, 3-, 4- or 8-bit codes with one scale and zero point per group of inputs. `method="gptq"` chooses the codes with GPTQ, calibrated on the Hessian FEAT-194's `nnx.capture` records; `method="rtn"` rounds to nearest. On the study's reference layer, GPTQ's output error is 69.92 against 132.46 for round-to-nearest, and the new test reproduces both numbers.

## Context

**What happens today.** `nnx.quantize` has one post-training method, torchao's int8 weight-only, which reads no data ([`src/nnx/quantize/__init__.py` L24-L28](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/quantize/__init__.py#L24-L28)):

```python
from .ptq import quantize_int8
from .qat import QATLifecycleCallback, qat_train_step_factory

__all__ = ["quantize_int8", "qat_train_step_factory", "QATLifecycleCallback"]
```

Its docstring says "INT4 weight-only PTQ and per-tensor activation quantization land here as future PRs" ([L15-L16](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/quantize/__init__.py#L15-L16)). Nothing in NNx quantizes below 8 bits after training, and nothing uses calibration data to choose the codes.

The roadmap study ran GPTQ on an NNx-trained 2-block LM and on its own reference layer ([`code/post_b/09_gptq.out` L1-L12](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_b/09_gptq.out#L1-L12)):

```
[reference test 256x128, 3-bit g128] GPTQ out-MSE 69.92 vs RTN 132.46; GPTQ CPU 0.013s (min of 5)
[LM] 94528 params, fp32 val ppl 2.3956
[LM asym 4-bit g32, blocks.* quantized, lm_head fp32] ppl RTN 2.3983 GPTQ 2.3959 | KL(fp||q) RTN 1.25e-04 GPTQ 3.09e-05
[LM asym 3-bit g32, blocks.* quantized, lm_head fp32] ppl RTN 2.3952 GPTQ 2.3963 | KL(fp||q) RTN 8.18e-04 GPTQ 1.21e-04
[LM asym 3-bit g64, blocks.* quantized, lm_head fp32] ppl RTN 2.3975 GPTQ 2.3948 | KL(fp||q) RTN 1.29e-03 GPTQ 1.39e-04
[LM asym 2-bit g32, blocks.* quantized, lm_head fp32] ppl RTN 2.4328 GPTQ 2.4026 | KL(fp||q) RTN 1.21e-02 GPTQ 1.50e-03
[LM asym 2-bit g64, blocks.* quantized, lm_head fp32] ppl RTN 2.4343 GPTQ 2.3999 | KL(fp||q) RTN 1.33e-02 GPTQ 1.59e-03
  blocks.0.attn.w_qkv    GPTQ/RTN output-error ratio 0.194
  blocks.0.attn.w_o      GPTQ/RTN output-error ratio 0.167
  blocks.0.ffn.w1        GPTQ/RTN output-error ratio 0.130
  blocks.0.ffn.w2        GPTQ/RTN output-error ratio 0.068
  blocks.0.ffn.w3        GPTQ/RTN output-error ratio 0.118
```

**Why it matters.** GPTQ is the standard one-shot low-bit weight quantizer for LLMs. In the study it cut the KL to the float LM 4 to 8 times against round-to-nearest at every bit width, and every layer's output error by 5 to 15 times. torchao 0.18's own GPTQ is a prototype that asserts a CUDA device (PB Q4); this one is plain torch and runs on any device. The study had to write its own hook capture and keep the codes as fp32 weights, which lose the compression on save (PB Q4: "codes not kept"). FEAT-194 removes the capture glue and FEAT-195 keeps the codes.

**History.**
- #227 (FIX-017) made `quantize_int8` return a shallow copy of the model's own class with only `net` replaced, so a `GenerativeNNModel` keeps its tokenizer. `quantize` returns its copy the same way ([`quantize/ptq.py` L98-L121](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/quantize/ptq.py#L98-L121)).
- #906 (FIX-149) made the pruning selection match a Linear on every registration path. `quantize` selects with the same `_matched_linears`, directly and through `nnx.capture`, and refuses a Linear registered under two paths, since one swap cannot cover both.
- #885 (FIX-128, open) routes the torchao imports of `nnx.quantize` through `nnx._optional.require`. `quantize` imports no third-party package, so there is nothing to route.
- #968 (FEAT-119, open) moves `_registrations` from `nnx.peft._targets` to `nnx._module_paths` as `registrations`. It comes earlier in the worker's order, so this ticket imports it from its new home (step 1).
- FEAT-194 (lands first) adds `nnx.capture.capture`; FEAT-195 (lands first) adds `QuantizedLinear` and its recorded transform operation.

**Background for the worker.**
- *Weight-only quantization*: store each weight as a small integer code and dequantize it for the matmul; activations stay in float. Here the grid is *asymmetric min-max per group*: for each output row and each group of `group_size` consecutive inputs, `scale = (max(w, 0) − min(w, 0)) / (2^bits − 1)` and `zero = round(−min(w, 0) / scale)`, and `w ≈ (code − zero) · scale` with `code = clamp(round(w / scale) + zero, 0, 2^bits − 1)`.
- *Round-to-nearest (RTN)*: compute every code independently. Cheap and data-free; at 3 bits and below the error is large.
- *GPTQ*: Frantar, Ashkboos, Hoefler and Alistarh, "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers" (2022, arXiv:2210.17323). It minimises the *output* error `‖X Wᵀ − X Qᵀ‖²` over calibration inputs `X`. It quantizes one input column at a time; after rounding column `j` it adds `−err · H⁻¹[j, j:] / H⁻¹[j, j]` to the columns not yet quantized, so they absorb the rounding error, where `H = 2XᵀX / n` is the layer's Hessian. It uses the upper Cholesky factor of `H⁻¹` and applies the updates in blocks of 128 columns ("lazy batch") for speed. A group's scale and zero point are computed when the group's first column is reached, from the weight as updated so far.
- *Damping (`percdamp`)*: `H` can be singular (correlated or constant inputs). GPTQ adds `percdamp · mean(diag(H))` to the diagonal before inverting. An input that is always zero (`H[j, j] = 0`) gets `H[j, j] = 1` and its weights are set to 0, since they never affect the output.
- *Hessian from FEAT-194*: `capture(model, data, targets, stats=("hessian",))` returns `InputStats.hessian = 2XᵀX / n_rows` in float32 on the Linear's device, reduced batch by batch.
- *Sequential calibration*: the GPTQ reference quantizes block by block, calibrating each block on the outputs of the already-quantized blocks. Here `sequential=True` quantizes one Linear at a time in registration order; each Linear's Hessian comes from a fresh `capture` over the copy, whose earlier targets already hold their dequantized weights. That costs one pass over `data` per Linear. `sequential=False` captures every target once on the float net.
- *`QuantizedLinear` and `quant_linear` (FEAT-195)*: a module holding `codes`, `scales` and `zeros` as plain tensors plus `bias`, whose forward is `F.linear(x, dequantized weight, bias)`. Its transform operation records the swap on an `NNModel`, so `save_pretrained`, `from_pretrained` and checkpoints rebuild the layers before the saved tensors load.
- *Transform recipe*: `nnx.transforms.TransformRecipe(operations)`; `validate(model)` checks it without changing anything (raising one `RecipeError` that names every problem), and `materialize(model)` applies it in place and records the operations on the model ([`transforms.py` L312-L404](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L312-L404)).
- *Computed weight*: a weight recomputed from other tensors on each forward: a `torch.nn.utils.parametrize` parametrization, a legacy `weight_norm` / `spectral_norm` hook, or an unbaked `torch.nn.utils.prune` mask. `weight_reparameterization` and `legacy_reparameterizations` detect them ([`_reparameterization.py` L34-L84](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/_reparameterization.py#L34-L84)). Quantizing the stored tensor would be wrong, so such targets are refused.
- *Tied weights*: a `TransformerNN` built with `tie_embeddings=True` shares one Parameter between `tok_embed` and `lm_head`. Swapping `lm_head` for a quantized layer would untie them, so it is refused.
- *Reference implementation*: the study's core ([`code/post_b/09_gptq.py` L113-L160](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_b/09_gptq.py#L113-L160)) follows IST-DASLab/gptq. Step 1's `_gptq` is that core with two changes: it returns the codes, scales and zero points instead of the dequantized weight, and it takes `H` from `capture`. `test_gptq_equals_the_studys_core_bit_for_bit` holds a verbatim copy of the core and checks that the dequantized results are identical.

**Proposal.**

1. **New file `src/nnx/quantize/gptq.py`**, with exactly this content:

   ```python
   """Calibrated weight-only quantization: :func:`quantize` (GPTQ and round-to-nearest).

   Both methods store each weight of a Linear as an integer code in
   ``[0, 2**bits - 1]``, with one scale and one zero point per group of
   ``group_size`` consecutive inputs of an output row (an asymmetric min-max
   grid): ``weight ≈ (code - zero) * scale``. The quantized Linear becomes a
   :class:`~nnx.quantize.QuantizedLinear`.

   ``method="rtn"`` rounds every weight to its nearest code. ``method="gptq"``
   (Frantar, Ashkboos, Hoefler and Alistarh, 2022) quantizes the input columns
   one at a time and, after rounding a column, spreads its rounding error over
   the columns not yet quantized, weighted by the inverse of the Hessian
   ``H = 2 XᵀX / n`` of the layer's calibration inputs ``X``. It keeps the
   layer's *output* ``X Wᵀ`` close to the float one, where round-to-nearest only
   keeps each weight close.
   """

   from __future__ import annotations

   from collections.abc import Iterator, Sequence
   from copy import copy, deepcopy
   from typing import TYPE_CHECKING, Any, Optional, TypeVar, Union, cast

   import torch
   from torch import nn

   from .._reparameterization import legacy_reparameterizations, weight_reparameterization
   from .._validation import require_count, require_finite_real, shown
   from .._module_paths import registrations as _registrations
   from ..prune._select import _matched_linears

   if TYPE_CHECKING:
       from ..nn.nn_model import NNModel

   __all__ = ["METHODS", "quantize"]

   METHODS = ("gptq", "rtn")
   """The methods :func:`quantize` accepts."""

   _OWNER = "nnx.quantize.quantize"
   # GPTQ's lazy-batch width: errors are pushed to later columns 128 at a time.
   # A group's scale and zero point are read from the weight as it stands at the
   # start of the block holding the group's first column (as in the reference).
   _BLOCKSIZE = 128

   _Quantized = tuple[torch.Tensor, torch.Tensor, torch.Tensor]  # codes, scales, zeros
   _M = TypeVar("_M", bound=Union["NNModel", nn.Module])


   def _group_params(w: torch.Tensor, maxq: int) -> tuple[torch.Tensor, torch.Tensor]:
       """Scale and zero point of each row of ``w`` (an asymmetric min-max grid
       that always holds 0)."""
       lo, hi = w.amin(1).clamp(max=0), w.amax(1).clamp(min=0)
       scale = ((hi - lo) / maxq).clamp(min=1e-8)
       return scale, torch.round(-lo / scale)


   def _codes(w: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor, maxq: int) -> torch.Tensor:
       return torch.clamp(torch.round(w / scale) + zero, 0, maxq)


   def _dequantized(codes: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor, group_size: int) -> torch.Tensor:
       """``(code - zero) * scale`` with each group's scale and zero point."""
       return (codes - zeros.repeat_interleave(group_size, 1)) * scales.repeat_interleave(group_size, 1)


   @torch.no_grad()
   def _rtn(weight: torch.Tensor, *, bits: int, group_size: int) -> _Quantized:
       maxq = 2**bits - 1
       w = weight.detach().float()
       scales, zeros, codes = [], [], torch.empty_like(w)
       for start in range(0, w.shape[1], group_size):
           scale, zero = _group_params(w[:, start : start + group_size], maxq)
           codes[:, start : start + group_size] = _codes(
               w[:, start : start + group_size], scale.unsqueeze(1), zero.unsqueeze(1), maxq
           )
           scales.append(scale)
           zeros.append(zero)
       return codes, torch.stack(scales, 1), torch.stack(zeros, 1)


   @torch.no_grad()
   def _gptq(weight: torch.Tensor, hessian: torch.Tensor, *, bits: int, group_size: int, percdamp: float) -> _Quantized:
       """GPTQ codes, scales and zero points of ``weight`` ``(out, in)`` for
       ``hessian`` ``(in, in)`` (``2 XᵀX / n``).

       Raises:
           torch.linalg.LinAlgError: the damped Hessian is not positive definite.
       """
       w = weight.detach().clone().float()
       n = w.shape[1]
       maxq = 2**bits - 1
       h = hessian.clone().float()
       dead = torch.diag(h) == 0  # an input that is always zero: its weights do not matter
       h[dead, dead] = 1
       w[:, dead] = 0
       h += percdamp * torch.diag(h).mean() * torch.eye(n, device=h.device)
       h_inv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True)
       codes = torch.zeros_like(w)
       scales, zeros = [], []
       scale = zero = torch.empty(0)
       for i1 in range(0, n, _BLOCKSIZE):
           i2 = min(i1 + _BLOCKSIZE, n)
           w1, h_inv1 = w[:, i1:i2].clone(), h_inv[i1:i2, i1:i2]
           err1 = torch.zeros_like(w1)
           for i in range(i2 - i1):
               col = i1 + i
               if col % group_size == 0:
                   scale, zero = _group_params(w[:, col : col + group_size], maxq)
                   scales.append(scale)
                   zeros.append(zero)
               code = _codes(w1[:, i], scale, zero, maxq)
               codes[:, col] = code
               err = (w1[:, i] - (code - zero) * scale) / h_inv1[i, i]
               w1[:, i:] -= err.unsqueeze(1) @ h_inv1[i, i:].unsqueeze(0)
               err1[:, i] = err
           w[:, i2:] -= err1 @ h_inv[i1:i2, i2:]
       return codes, torch.stack(scales, 1), torch.stack(zeros, 1)


   def _refusal(matched: list[tuple[str, nn.Linear]], net: nn.Module, group_size: int) -> Optional[str]:
       """Why a matched Linear cannot be quantized, or ``None``."""
       registered: dict[int, list[str]] = {}
       for path, _, _, child in _registrations(net):
           registered.setdefault(id(child), []).append(path)
       shared: dict[int, list[str]] = {}
       for name, parameter in net.named_parameters(remove_duplicate=False):
           shared.setdefault(id(parameter), []).append(name)
       for path, linear in matched:
           shown_path = path or "<root>"
           if len(registered.get(id(linear), [])) > 1:
               return f"{shown_path} is registered under {registered[id(linear)]}; quantize a net that registers it once"
           kind = weight_reparameterization(linear)
           if kind is None and "weight" in legacy_reparameterizations(linear)[0]:
               kind = "an unbaked prune mask"
           if kind is not None:
               return f"{shown_path} ({kind}) has a computed weight; bake or remove it first"
           if type(linear.weight.data) is not torch.Tensor:
               return (
                   f"{shown_path} holds a {type(linear.weight.data).__name__} weight (already quantized); "
                   "quantize the float model"
               )
           holders = [name for name in shared.get(id(linear.weight), []) if name != f"{path}.weight".lstrip(".")]
           if holders:
               return f"{shown_path} shares its weight with {holders[0]} (tied weights); quantizing it would untie them"
           if linear.in_features % group_size:
               return f"{shown_path} has in_features={linear.in_features}, which group_size={group_size} does not divide"
       return None


   def quantize(
       model: _M,
       targets: Union[str, Sequence[str]],
       *,
       method: str = "gptq",
       data: Any = None,
       bits: int = 4,
       group_size: int = 128,
       percdamp: float = 0.01,
       sequential: bool = True,
       max_batches: Optional[int] = None,
   ) -> _M:
       """Return a copy of ``model`` whose matched Linears are :class:`~nnx.quantize.QuantizedLinear`.

       Args:
           model: an :class:`~nnx.NNModel` or an ``nn.Module``; not modified.
           targets: fnmatch globs against the dotted paths of the net, as
               :func:`nnx.capture.capture` and :func:`nnx.prune.magnitude_prune`
               take them; one string is one glob.
           method: ``"gptq"`` (needs ``data``) or ``"rtn"`` (round-to-nearest,
               reads no data).
           data: calibration batches for ``"gptq"``: a tensor, a list of batches
               or a ``DataLoader``, read as :func:`nnx.capture.capture` reads
               them. Not a one-shot iterator, since ``sequential`` reads it once
               per Linear.
           bits: code width: 2, 3, 4 or 8, the widths
               :class:`~nnx.quantize.QuantizedLinear` stores.
           group_size: inputs per scale and zero point; it must divide the
               ``in_features`` of every target.
           percdamp: GPTQ adds ``percdamp`` times the mean of the Hessian's
               diagonal to that diagonal before inverting it, in ``(0, 1]``.
           sequential: when ``True`` (default), GPTQ quantizes one Linear at a
               time in registration order, each calibrated on what the already
               quantized Linears before it feed it (one pass over ``data`` per
               Linear). When ``False``, one pass calibrates every target on the
               float net.
           max_batches: read at most this many batches per pass.

       Returns:
           For an ``NNModel``, a new instance of ``type(model)`` (a shallow
           copy, as :func:`~nnx.quantize_int8` returns) whose ``net`` is a
           quantized deep copy; the swap is recorded as a ``quant_linear``
           transform operation, so ``save_pretrained`` / ``from_pretrained``
           and checkpoints rebuild it. For an ``nn.Module``, its quantized deep
           copy.

       Raises:
           TypeError: ``model`` is neither; ``targets`` is not a glob string or
               a sequence of them; ``sequential`` is not a bool; ``data`` is a
               one-shot iterator; anything :func:`nnx.capture.capture` raises
               as ``TypeError``.
           ValueError: an unknown ``method``; ``"gptq"`` without ``data``;
               ``"rtn"`` with ``data`` or ``max_batches``; ``bits``,
               ``group_size``, ``percdamp`` or ``max_batches`` out of range; no
               Linear matches; a target with a computed weight (a
               parametrization, a legacy ``weight_norm`` / ``spectral_norm`` or an
               unbaked prune mask), an already quantized weight, a weight shared
               with another module (tied embeddings) or ``in_features`` that
               ``group_size`` does not divide; a damped Hessian that is not
               positive definite; anything :func:`nnx.capture.capture` raises as
               ``ValueError``.
           nnx.transforms.RecipeError: for an ``NNModel``, everything the
               ``quant_linear`` operation refuses (a hooked target, a model that
               already records a train-end transform, ...).

           Every check except the Hessian's runs before any quantization, and
           ``model`` is never modified.
       """
       from ..capture import capture
       from ..nn.nn_model import NNModel
       from ..surgery._utils import set_module
       from ..transforms import TransformRecipe, quant_linear
       from .qlinear import _BITS, QuantizedLinear

       if method not in METHODS:
           raise ValueError(f"{_OWNER}: method must be one of {list(METHODS)}, got {method!r}")
       bits = require_count(bits, "bits", owner=_OWNER, minimum=2, maximum=8)
       if bits not in _BITS:
           raise ValueError(f"{_OWNER}: bits must be one of {list(_BITS)}, got {bits}")
       group_size = require_count(group_size, "group_size", owner=_OWNER, minimum=1)
       percdamp = require_finite_real(
           percdamp,
           "percdamp",
           owner=_OWNER,
           minimum=0,
           maximum=1,
           exclusive_min=True,
           domain_message=f"{_OWNER} percdamp must be in (0, 1], got {shown(percdamp, real=True)}",
       )
       if sequential is not True and sequential is not False:
           raise TypeError(f"{_OWNER} sequential must be a bool, got {sequential!r}")
       if method == "gptq" and data is None:
           raise ValueError(f"{_OWNER}(method='gptq') needs calibration data")
       if method == "rtn" and (data is not None or max_batches is not None):
           raise ValueError(f"{_OWNER}(method='rtn') reads no calibration data; drop data and max_batches")
       if isinstance(data, Iterator):  # a generator: a second pass would find it empty
           raise TypeError(
               f"{_OWNER}: data is a one-shot iterator ({type(data).__name__}); pass a tensor, a list of batches "
               "or a DataLoader"
           )
       if isinstance(model, NNModel):
           _ = model.params  # a materialized lazy module's descriptor, shared by both (as quantize_int8 reads it)
           out: Any = copy(model)
           out.net = deepcopy(model.net)
           net = out.net
       elif isinstance(model, nn.Module):
           out = net = deepcopy(model)
       else:
           raise TypeError(f"{_OWNER} takes an NNModel or an nn.Module, got {type(model).__name__}")
       patterns = (targets,) if isinstance(targets, str) else tuple(targets)
       if not patterns or not all(isinstance(pattern, str) for pattern in patterns):
           raise TypeError(f"{_OWNER}: targets must be a glob string or a non-empty sequence of them, got {targets!r}")
       matched = _matched_linears(net, patterns)
       if not matched:
           raise ValueError(f"{_OWNER}: no nn.Linear of the net matches {list(patterns)}")
       refused = _refusal(matched, net, group_size)
       if refused is not None:
           raise ValueError(f"{_OWNER}: {refused}. Nothing was quantized.")
       recipe = None
       if isinstance(out, NNModel):
           recipe = TransformRecipe((quant_linear(*(path for path, _ in matched), bits=bits, group_size=group_size),))
           recipe.validate(out)

       def passes() -> Iterator[list[tuple[str, nn.Linear]]]:
           if sequential and method == "gptq":
               yield from ([target] for target in matched)
           else:
               yield matched

       quantized: dict[str, _Quantized] = {}
       for group in passes():
           stats = (
               capture(out, data, targets=[path for path, _ in group], stats=("hessian",), max_batches=max_batches)
               if method == "gptq"
               else {}
           )
           for path, linear in group:
               if method == "rtn":
                   quantized[path] = _rtn(linear.weight, bits=bits, group_size=group_size)
                   continue
               hessian = stats[path].hessian
               assert hessian is not None
               try:
                   quantized[path] = _gptq(linear.weight, hessian, bits=bits, group_size=group_size, percdamp=percdamp)
               except torch.linalg.LinAlgError as error:
                   raise ValueError(
                       f"{_OWNER}: the damped Hessian of {path or '<root>'} is not positive definite; raise percdamp "
                       f"(got {percdamp})"
                   ) from error
               with torch.no_grad():  # later Linears are calibrated on this one's quantized output
                   linear.weight.copy_(_dequantized(*quantized[path], group_size).to(linear.weight.dtype))
       if recipe is not None:
           recipe.materialize(out)  # records the quant_linear operation (round-to-nearest layers, replaced below)
       for path, linear in matched:
           codes, scales, zeros = quantized[path]
           replacement = QuantizedLinear.from_codes(
               codes, scales, zeros, bits=bits, group_size=group_size, bias=linear.bias
           )
           if path:
               set_module(net, path, replacement)
           else:
               out = replacement
       return cast(_M, out)
   ```

   The error messages, verbatim (each prefixed `nnx.quantize.quantize`):
   - `: method must be one of ['gptq', 'rtn'], got {method!r}` (`ValueError`);
   - ` requires bits >= 2 and <= 8, got {bits}` and ` requires group_size >= 1, got {group_size}` (`ValueError`, from `require_count`; a non-integer is refused by `require_count` too);
   - `: bits must be one of [2, 3, 4, 8], got {bits}` (`ValueError`, for 5, 6 or 7: FEAT-195's `QuantizedLinear` stores only these widths);
   - ` percdamp must be in (0, 1], got {percdamp}` (`ValueError`);
   - ` sequential must be a bool, got {sequential!r}` (`TypeError`);
   - `(method='gptq') needs calibration data` and `(method='rtn') reads no calibration data; drop data and max_batches` (`ValueError`);
   - `: data is a one-shot iterator ({type}); pass a tensor, a list of batches or a DataLoader` (`TypeError`);
   - ` takes an NNModel or an nn.Module, got {type}` and `: targets must be a glob string or a non-empty sequence of them, got {targets!r}` (`TypeError`);
   - `: no nn.Linear of the net matches {patterns}` (`ValueError`);
   - `: {reason}. Nothing was quantized.` (`ValueError`), where `{reason}` is one of: `{path} is registered under {paths}; quantize a net that registers it once`, `{path} ({kind}) has a computed weight; bake or remove it first`, `{path} holds a {type} weight (already quantized); quantize the float model`, `{path} shares its weight with {name} (tied weights); quantizing it would untie them`, `{path} has in_features={n}, which group_size={g} does not divide`;
   - `: the damped Hessian of {path} is not positive definite; raise percdamp (got {percdamp})` (`ValueError`, raised during the GPTQ pass; the caller's model is still unchanged, because only the copy was touched).

2. **`src/nnx/quantize/__init__.py`.**
   - Add `from .gptq import quantize` above `from .ptq import quantize_int8` (L24), and `"quantize"` as the first entry of `__all__` (L28). Keep FEAT-195's `QuantizedLinear` export as FEAT-195 adds it.
   - In the docstring, replace `Two complementary entry points, both backed by ``torchao``:` (L3) with `Three entry points; the first two are backed by ``torchao``:`.
   - After the QAT bullet (it ends L13 with `at the cost of one training run.`), add:

     ```
     - :func:`quantize` — calibrated weight-only PTQ: GPTQ (or
       round-to-nearest) to 2-, 3-, 4- or 8-bit codes held by
       :class:`QuantizedLinear` layers, on a copy of the model. Plain
       torch; it needs no ``torchao``.
     ```

   - Replace the two lines `INT4 weight-only PTQ and per-tensor activation quantization land here` and `as future PRs.` (L15-L16) with the one line `Per-tensor activation quantization lands here as a future PR.`
   - Do **not** add `quantize` to `nnx.__all__` or `nnx/__init__.py`: `nnx.quantize` is the subpackage, and a top-level function of the same name would hide it.

3. **`src/nnx/quantize/ptq.py`**, module docstring. Replace the paragraph at [L28-L31](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/quantize/ptq.py#L28-L31), which starts `This module is PTQ INT8 weight-only only.` and ends `are not yet shipped.`, with:

   ```
   This module is PTQ INT8 weight-only only. QAT (the standard 8da4w
   recipe — int8 dynamic per-token activations, int4 grouped per-channel
   weights) lives in the sibling :mod:`nnx.quantize.qat`, and calibrated
   2-, 3-, 4- or 8-bit weight-only PTQ (GPTQ) in :mod:`nnx.quantize.gptq`.
   Per-tensor activation quantization is not yet shipped.
   ```

4. **New file `tests/test_quantize_gptq.py`**, with exactly this content (24 test items):

   ```python
   """FEAT-197: nnx.quantize.quantize (GPTQ and round-to-nearest)."""

   from __future__ import annotations

   import pytest
   import torch
   import torch.nn.functional as F
   from torch import nn
   from torch.utils.data import DataLoader, TensorDataset

   from nnx import (
       Activations,
       Devices,
       Losses,
       Nets,
       NNModel,
       NNModelParams,
       NNParams,
       NNTransformerParams,
   )
   from nnx.capture import capture
   from nnx.quantize import QuantizedLinear, quantize
   from nnx.quantize.gptq import _dequantized, _gptq


   def _reference_gptq(W, X, bits=4, group_size=128, blocksize=128, percdamp=0.01):
       """The roadmap study's GPTQ core (code/post_b/09_gptq.py L113-L152), verbatim but for names."""

       def qparams(w, maxq):
           lo, hi = w.amin(1).clamp(max=0), w.amax(1).clamp(min=0)
           scale = ((hi - lo) / maxq).clamp(min=1e-8)
           return scale, torch.round(-lo / scale)

       def q(w, scale, zero, maxq):
           return (torch.clamp(torch.round(w / scale) + zero, 0, maxq) - zero) * scale

       W = W.clone().float()
       n = W.shape[1]
       maxq = 2**bits - 1
       H = 2 * X.T.float() @ X.float() / X.shape[0]
       dead = torch.diag(H) == 0
       H[dead, dead] = 1
       W[:, dead] = 0
       H += percdamp * torch.diag(H).mean() * torch.eye(n)
       Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
       Q = torch.zeros_like(W)
       for i1 in range(0, n, blocksize):
           i2 = min(i1 + blocksize, n)
           W1, Hinv1 = W[:, i1:i2].clone(), Hinv[i1:i2, i1:i2]
           Err1 = torch.zeros_like(W1)
           for i in range(i2 - i1):
               col = i1 + i
               if col % group_size == 0:
                   scale, zero = qparams(W[:, col : col + group_size], maxq)
               w = W1[:, i]
               qw = q(w, scale, zero, maxq)
               Q[:, col] = qw
               err = (w - qw) / Hinv1[i, i]
               W1[:, i:] -= err.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
               Err1[:, i] = err
           W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
       return Q


   def _study_layer() -> tuple[nn.Linear, torch.Tensor]:
       """The study's reference test (09_gptq.py L171-L176): same seed and shapes."""
       torch.manual_seed(0)
       X = torch.randn(2048, 256) @ (torch.randn(256, 256) * 0.2 + torch.eye(256))
       W = torch.randn(128, 256)
       layer = nn.Linear(256, 128, bias=False)
       with torch.no_grad():
           layer.weight.copy_(W)
       return layer, X


   def _mlp(seed: int = 0) -> NNModel:
       torch.manual_seed(seed)
       return NNModel(
           net_params=NNParams(
               input_dim=64, output_dim=4, hidden_dims=[128, 128], dropout_prob=0.0, activation=Activations.RELU
           ),
           params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
       )


   def _inputs(seed: int = 0, n: int = 1024) -> torch.Tensor:
       """Correlated inputs with a few large channels, where GPTQ's error feedback matters."""
       g = torch.Generator().manual_seed(seed)
       mix = torch.randn(64, 64, generator=g) * 0.3 + torch.eye(64)
       mix[:, :4] *= 6
       return torch.randn(n, 64, generator=g) @ mix


   def _kl_to(reference: nn.Module, quantized: nn.Module, X: torch.Tensor) -> float:
       with torch.no_grad():
           p, q = F.log_softmax(reference(X), -1), F.log_softmax(quantized(X), -1)
       return float(F.kl_div(q, p, log_target=True, reduction="batchmean"))


   def test_the_reference_layer_reproduces_the_study():
       """Output MSE 69.92 for GPTQ and 132.46 for round-to-nearest (3 bits, groups of 128)."""
       layer, X = _study_layer()
       gptq, rtn = quantize(layer, "*", data=X, bits=3), quantize(layer, "*", method="rtn", bits=3)
       W = layer.weight.detach()
       error = {name: float((X @ (q.dequantize() - W).T).pow(2).mean()) for name, q in (("g", gptq), ("r", rtn))}
       assert error["g"] == pytest.approx(69.92, abs=0.01)
       assert error["r"] == pytest.approx(132.46, abs=0.01)
       assert isinstance(gptq, QuantizedLinear) and isinstance(rtn, QuantizedLinear)


   def test_gptq_equals_the_studys_core_bit_for_bit():
       layer, X = _study_layer()
       for bits, group_size in ((3, 128), (4, 32)):
           H = 2 * X.T @ X / X.shape[0]
           codes, scales, zeros = _gptq(layer.weight, H, bits=bits, group_size=group_size, percdamp=0.01)
           expected = _reference_gptq(layer.weight, X, bits=bits, group_size=group_size)
           assert torch.equal(_dequantized(codes, scales, zeros, group_size), expected)
           assert codes.min() >= 0 and codes.max() <= 2**bits - 1 and torch.equal(codes, codes.round())


   @pytest.mark.parametrize("seed", [0, 1, 2])
   def test_gptq_stays_closer_to_the_float_model_than_round_to_nearest(seed):
       model, X = _mlp(seed), _inputs(seed)
       gptq = quantize(model, "layers.*", data=X[:512], bits=3, group_size=32)
       rtn = quantize(model, "layers.*", method="rtn", bits=3, group_size=32)
       assert _kl_to(model.net, gptq.net, X[512:]) < _kl_to(model.net, rtn.net, X[512:])
       hessians = capture(model, X[:512], targets="layers.*", stats=("hessian",))
       one_pass = quantize(model, "layers.*", data=X[:512], bits=3, group_size=32, sequential=False)
       for path, stats in hessians.items():
           W, H = model.net.get_submodule(path).weight.detach(), stats.hessian

           def error(q, path=path, W=W, H=H):
               delta = q.net.get_submodule(path).dequantize() - W
               return float(torch.einsum("oi,ij,oj->", delta, H, delta))

           assert error(one_pass) < error(rtn), path


   def test_sequential_calibrates_each_layer_on_the_quantized_ones_before_it():
       model, X = _mlp(), _inputs()
       expected = _mlp()
       for path in ("layers.0", "layers.1", "layers.2"):
           layer = expected.net.get_submodule(path)
           H = capture(expected, X[:256], targets=path, stats=("hessian",))[path].hessian
           codes, scales, zeros = _gptq(layer.weight, H, bits=4, group_size=32, percdamp=0.01)
           with torch.no_grad():
               layer.weight.copy_(_dequantized(codes, scales, zeros, 32))
       quantized = quantize(model, "layers.*", data=X[:256], group_size=32)
       for path in ("layers.0", "layers.1", "layers.2"):
           got = quantized.net.get_submodule(path).dequantize()
           assert torch.equal(got, expected.net.get_submodule(path).weight)


   def test_the_original_is_untouched_and_the_copy_keeps_its_class():
       model, X = _mlp(), _inputs()
       before = {key: value.clone() for key, value in model.net.state_dict().items()}
       loader = DataLoader(TensorDataset(X[:256], torch.zeros(256, dtype=torch.long)), batch_size=64)
       quantized = quantize(model, ["layers.0", "layers.1"], data=loader, max_batches=2, group_size=64)
       assert type(quantized) is type(model) and quantized.params is model.params and quantized.net is not model.net
       assert all(torch.equal(value, before[key]) for key, value in model.net.state_dict().items())
       assert not model._topology_transforms
       assert [type(quantized.net.get_submodule(p)).__name__ for p in ("layers.0", "layers.1", "layers.2")] == [
           "QuantizedLinear",
           "QuantizedLinear",
           "Linear",
       ]
       assert [t.name for t in quantized._topology_transforms] == ["quant_linear"]


   def test_a_quantized_model_saves_and_reloads(tmp_path):
       model, X = _mlp(), _inputs()
       quantized = quantize(model, "layers.*", data=X[:256], group_size=32)
       quantized.save_pretrained(str(tmp_path / "hub"))
       rebuilt = NNModel.from_pretrained(str(tmp_path / "hub"))
       assert rebuilt._topology_transforms == quantized._topology_transforms
       quantized.net.eval(), rebuilt.net.eval()
       with torch.no_grad():
           assert torch.equal(rebuilt.net(X[:8]), quantized.net(X[:8]))


   def test_a_transformer_quantizes_its_blocks_and_keeps_its_head():
       torch.manual_seed(0)
       model = NNModel(
           net_params=NNTransformerParams(
               input_dim=32,
               output_dim=32,
               vocab_size=32,
               n_layers=2,
               d_model=32,
               n_heads=2,
               ffn_mult=3,  # SwiGLU hidden int(2 * 3 * 32 / 3) = 64, which group_size=32 divides
               max_seq_len=8,
               hidden_dims=None,
               dropout_prob=0.0,
           ),
           params=NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
       )
       ids = torch.randint(0, 32, (16, 8), generator=torch.Generator().manual_seed(1))
       quantized = quantize(model, "blocks.*", data=ids, group_size=32)
       kinds = {path: type(module).__name__ for path, module in quantized.net.named_modules()}
       assert kinds["lm_head"] == "Linear" and kinds["blocks.0.attn.w_qkv"] == "QuantizedLinear"
       assert not [path for path, kind in kinds.items() if path.startswith("blocks.") and kind == "Linear"]
       model.net.eval(), quantized.net.eval()
       assert _kl_to(model.net, quantized.net, ids) < 0.05


   def _weight_normed() -> NNModel:
       model = _mlp()
       torch.nn.utils.parametrizations.weight_norm(model.net.get_submodule("layers.1"))
       return model


   def _tied() -> NNModel:
       torch.manual_seed(0)
       return NNModel(
           net_params=NNTransformerParams(
               input_dim=32,
               output_dim=32,
               vocab_size=32,
               n_layers=1,
               d_model=32,
               n_heads=2,
               max_seq_len=8,
               hidden_dims=None,
               dropout_prob=0.0,
               tie_embeddings=True,
           ),
           params=NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
       )


   @pytest.mark.parametrize(
       ("make", "kwargs", "error", "match"),
       [
           (_mlp, {"method": "awq"}, ValueError, r"method must be one of \['gptq', 'rtn'\]"),
           (_mlp, {"data": None}, ValueError, r"\(method='gptq'\) needs calibration data"),
           (_mlp, {"method": "rtn"}, ValueError, "reads no calibration data"),
           (_mlp, {"data": (x for x in [torch.zeros(2, 64)])}, TypeError, "one-shot iterator"),
           (_mlp, {"bits": 1}, ValueError, r"requires bits >= 2 and <= 8, got 1"),
           (_mlp, {"bits": 9}, ValueError, r"requires bits >= 2 and <= 8, got 9"),
           (_mlp, {"bits": 5}, ValueError, r"bits must be one of \[2, 3, 4, 8\], got 5"),
           (_mlp, {"group_size": 0}, ValueError, r"requires group_size >= 1, got 0"),
           (_mlp, {"group_size": 48}, ValueError, "in_features=64, which group_size=48 does not divide"),
           (_mlp, {"percdamp": 0.0}, ValueError, r"percdamp must be in \(0, 1\]"),
           (_mlp, {"sequential": 1}, TypeError, "sequential must be a bool"),
           (_mlp, {"targets": "blocks.*"}, ValueError, "no nn.Linear of the net matches"),
           (_weight_normed, {}, ValueError, r"layers\.1 \(parametrized by _WeightNorm\) has a computed weight"),
           (_tied, {"targets": "lm_head", "data": torch.zeros(2, 8, dtype=torch.long)}, ValueError, "tied weights"),
       ],
   )
   def test_refusals_change_nothing(make, kwargs, error, match):
       model = make()
       before = {key: value.clone() for key, value in model.net.state_dict().items()}
       call = {"targets": "layers.*", "data": _inputs()[:64], "group_size": 32} | kwargs
       with pytest.raises(error, match=match):
           quantize(model, **call)
       assert all(torch.equal(value, before[key]) for key, value in model.net.state_dict().items())


   def test_an_aliased_or_already_quantized_linear_is_refused():
       shared = nn.Linear(64, 64)
       net = nn.Sequential(shared, nn.ReLU(), shared)
       with pytest.raises(ValueError, match=r"is registered under \['0', '2'\]"):
           quantize(net, "*", method="rtn", group_size=32)
       pytest.importorskip("torchao")
       from nnx import quantize_int8

       with pytest.raises(ValueError, match="already quantized"):
           quantize(quantize_int8(_mlp()), "layers.*", method="rtn", group_size=32)
   ```

5. **Docs.**
   1. `docs/concepts.md`, the `nnx.quantize` paragraph: after the PTQ bullet ([L2429](https://github.com/thekaveh/NNx/blob/747ac31/docs/concepts.md#L2429), "- The PTQ path is one call, …"), add:

      ```markdown
      - The calibrated path, `nnx.quantize.quantize(model, targets, method="gptq", data=..., bits=4, group_size=128)`, returns a copy whose matched Linears are `QuantizedLinear` layers with 2-, 3-, 4- or 8-bit codes and one scale and zero point per group of `group_size` inputs. GPTQ chooses the codes to keep each layer's output close on the calibration data, using the Hessian `nnx.capture` records, one Linear at a time on the already-quantized layers before it (`sequential=True`); `method="rtn"` rounds to nearest and reads no data. The swap is recorded, so the copy saves and reloads. It needs no `torchao`.
      ```

   2. `scripts/docs/api_reference_catalog.txt`, §12.1: after `@api nnx.quantize.qat.QATLifecycleCallback` (L931), add a blank line and `@api nnx.quantize.gptq.quantize`. (FEAT-194 adds §12.2 after it; this line stays in §12.1.)
   3. Regenerate `docs/api.md`: `uv run python -m scripts.docs.build_api_reference`.

6. **`CHANGELOG.md`**, under `## [Unreleased]` → `### Added`:

   ```markdown
   - **GPTQ weight quantization.** `nnx.quantize.quantize(model, targets, method="gptq", data=..., bits=4, group_size=128)` returns a copy of a model whose matched Linears hold 2-, 3-, 4- or 8-bit codes (`QuantizedLinear`), chosen by GPTQ on calibration data from `nnx.capture` (`method="rtn"` rounds to nearest without data). The swap is recorded, so `save_pretrained`, `from_pretrained` and checkpoints rebuild it. On the roadmap study's reference layer the output error is 69.92 against 132.46 for round-to-nearest.
   ```

**Worker setup.** Branch from `develop` after FEAT-194, FEAT-195 and FEAT-119 (#968) have merged. `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] `tests/test_quantize_gptq.py` exists with the content of step 4 (24 test items). It fails on `develop` with FEAT-194 and FEAT-195 merged and this change absent (`ImportError: cannot import name 'quantize' from 'nnx.quantize'`). Check: `uv run pytest tests/test_quantize_gptq.py -q`
- [ ] `test_the_reference_layer_reproduces_the_study`: output MSE 69.92 for GPTQ and 132.46 for round-to-nearest (±0.01) on the study's seed and shapes, and both results are `QuantizedLinear`. Check: `uv run pytest tests/test_quantize_gptq.py::test_the_reference_layer_reproduces_the_study -q`
- [ ] `test_gptq_equals_the_studys_core_bit_for_bit`: at 3 bits / groups of 128 and 4 bits / groups of 32, the dequantized codes equal the study's core exactly, and every code is an integer in `[0, 2**bits - 1]`. Check: `uv run pytest tests/test_quantize_gptq.py::test_gptq_equals_the_studys_core_bit_for_bit -q`
- [ ] `test_gptq_stays_closer_to_the_float_model_than_round_to_nearest` (3 seeds): GPTQ's KL to the float MLP is below round-to-nearest's (the prototype measured 1.1e-3 to 1.2e-3 against 3.3e-3), and every layer's Hessian-weighted error is lower. Check: `uv run pytest tests/test_quantize_gptq.py::test_gptq_stays_closer_to_the_float_model_than_round_to_nearest -q`
- [ ] `test_sequential_calibrates_each_layer_on_the_quantized_ones_before_it`: the result equals a hand-built loop of `capture` plus `_gptq` per layer. Check: `uv run pytest tests/test_quantize_gptq.py::test_sequential_calibrates_each_layer_on_the_quantized_ones_before_it -q`
- [ ] `test_the_original_is_untouched_and_the_copy_keeps_its_class` and `test_a_quantized_model_saves_and_reloads`: the input model's state and transforms are unchanged; the copy is the same class with the same `params`, records one `quant_linear` operation, and reloads through `save_pretrained` / `from_pretrained` with identical outputs. Check: `uv run pytest tests/test_quantize_gptq.py -q -k "untouched or saves"`
- [ ] `test_a_transformer_quantizes_its_blocks_and_keeps_its_head`: every Linear under `blocks.` is a `QuantizedLinear`, `lm_head` stays `nn.Linear`, and the KL to the float LM is below 0.05. Check: `uv run pytest tests/test_quantize_gptq.py::test_a_transformer_quantizes_its_blocks_and_keeps_its_head -q`
- [ ] `test_refusals_change_nothing` (14 cases) and `test_an_aliased_or_already_quantized_linear_is_refused` raise the exact types and messages of step 1, and leave the model's state dict unchanged. Check: `uv run pytest tests/test_quantize_gptq.py -q -k "refus"`
- [ ] The neighbouring suites still pass. Check: `uv run pytest tests/test_quantize_ptq.py tests/test_quantize_qat.py tests/test_capture.py tests/test_public_api_exports.py tests/test_model_recipes.py -q`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] `docs/api.md` is regenerated and the docs build is clean. Check: `uv run python -m scripts.docs.build_docs --check`
- [ ] `CHANGELOG.md` has the `### Added` bullet of step 6. Check: `grep -c "GPTQ weight quantization" CHANGELOG.md` prints `1`

## Evidence

| Location | What it shows |
|---|---|
| [quantize/__init__.py L1-L28](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/quantize/__init__.py#L1-L28) | The package today: int8 PTQ and QAT only |
| [quantize/ptq.py L44-L121](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/quantize/ptq.py#L44-L121) | `quantize_int8`: the copy pattern `quantize` follows |
| [prune/_select.py L24-L36](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/prune/_select.py#L24-L36) | `_matched_linears`, the shared selection |
| [peft/_targets.py L48-L70](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/peft/_targets.py#L48-L70) | `_registrations`, every registration path |
| [_reparameterization.py L34-L84](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/_reparameterization.py#L34-L84) | Computed-weight detection |
| [_validation.py L50-L92](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/_validation.py#L50-L92) and [L140-L176](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/_validation.py#L140-L176) | `require_finite_real` and `require_count`, the shared checks and messages |
| [transforms.py L291](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L291) and [L312-L404](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L312-L404) | `TransformRecipe`: in-place default, `validate`, `materialize` |
| [surgery/_utils.py L38-L50](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/surgery/_utils.py#L38-L50) | `set_module` |
| [code/post_b/09_gptq.py L113-L160](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_b/09_gptq.py#L113-L160) | The study's GPTQ and RTN cores |
| [code/post_b/09_gptq.py L171-L176](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_b/09_gptq.py#L171-L176) | The reference test the new test reproduces |
| [code/post_b/09_gptq.py L191-L222](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_b/09_gptq.py#L191-L222) | The study's hook capture and block-sequential loop |
| [code/post_b/09_gptq.out L1-L22](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_b/09_gptq.out#L1-L22) | All measured numbers quoted above |
| [nnx_mapping_posttraining_b.md L211-L295](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_b.md#L211-L295) | PB Q4: GPTQ on NNx |
| [nnx_mapping_posttraining_b.md L916-L929](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_b.md#L916-L929) | PB QR-4 change list |
| [roadmap report](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md) | The roadmap study |

## Scope

**In:** `nnx.quantize.quantize` with `"gptq"` and `"rtn"`, `bits`, `group_size`, `percdamp`, `sequential`, `max_batches`; the `nnx.quantize` export; tests; docs; CHANGELOG.

**Out:**
- AWQ, `act_order`, static groups and a symmetric grid (PB QR-4 lists AWQ; no plan ticket covers it yet).
- A Q4_0-grid option and lossless GGUF Q4_0 packing (PB Q4 shows GPTQ on the Q4_0 grid packs exactly). It needs FEAT-195's `scheme` values beyond the affine grid.
- Recording `method`, `bits`, `group_size` and the calibration size in the run's provenance (PB QR-4). The recorded `quant_linear` operation already holds `bits` and `group_size`.
- Caching block inputs so that sequential calibration does not re-run the whole forward per Linear (FEAT-194 Scope Out).
- SparseGPT, which shares the Hessian machinery (FEAT-198 Scope Out).

## Dependencies

**Blocked by:** FEAT-194, FEAT-195, FEAT-119 (#968) (it adds `nnx._module_paths`, which step 1 imports).
**Blocks:** none.
**Related:** #227, #906, #885 (FIX-128, open; no torchao import here), #968 (FEAT-119, open; `_registrations` alias).

Assumes FEAT-194 provides `nnx.capture.capture(model, data, targets, stats=("hessian",), max_batches)` returning `{path: InputStats}` whose `hessian` is `2XᵀX / n_rows` in float32 on the Linear's device, accepting an `NNModel` or an `nn.Module`, and matching targets with `_matched_linears` (root included under `""`).

Assumes FEAT-195 provides:
- `nnx.quantize.QuantizedLinear` (exported from `nnx.quantize` and defined in `src/nnx/quantize/qlinear.py`) with `QuantizedLinear.from_codes(codes, scales, zeros, *, bits, group_size, bias=None)`, where `codes` is a float or integer tensor `(out, in)` of integers in `[0, 2**bits - 1]`, `scales` and `zeros` are float tensors `(out, in // group_size)`, `bias` is copied when given (this ticket passes `linear.bias`), and `dequantize()` returns `(codes - zeros) * scales` per group in float32, computed in that order (so it equals `_dequantized` bit for bit);
- the transform-operation factory `nnx.transforms.quant_linear(*targets, bits, group_size)`, whose in-place `materialize` replaces each target `nn.Linear` with a `QuantizedLinear` of that layout (round-to-nearest) and records the operation, and whose replay rebuilds empty `QuantizedLinear` layers that the saved `codes`, `scales`, `zeros` and `bias` load into.

If FEAT-195 names these differently, keep its names and change only the two import lines and the two calls in `quantize`.
