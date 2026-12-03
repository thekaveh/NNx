---
id: FEAT-195
title: "[FEAT-195] Add a QuantizedLinear container that saves and reloads"
labels: ["enhancement", "area: model-transforms", "area: persistence", "priority: P3", "roadmap: 2026-12-03"]
sources: ["PB Q14 QR-1", "PB Q2", "PB Q4", "code/post_b/09_gptq.py"]
depends_on: ["FIX-159"]
related_issues: [238, 924, 957]
status: READY
---

**Category:** Model transforms · **Priority:** P3 · **Size:** M · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-195: add `nnx.quantize.QuantizedLinear`, a linear layer whose weight is stored as 2-, 3-, 4- or 8-bit integer codes with a float32 scale and zero point per group of input columns. Every tensor is a plain buffer (4-bit codes are packed two per byte), so run checkpoints, `save_pretrained`, safetensors and ONNX export all handle it. Add the recipe operation `nnx.transforms.quant_linear(*targets, bits=4, group_size=128)`, which quantizes `nn.Linear` targets by round-to-nearest and is recorded, so `NNModel.from_checkpoint` and `from_pretrained` rebuild the quantized layers bit-exactly. GPTQ (FEAT-197) stores its results in this container through `QuantizedLinear.from_codes`.

## Context

**What happens today.** NNx has no layer that stores low-bit codes as plain tensors. `quantize_int8` stores torchao tensor subclasses, which `save_pretrained` refuses ([`src/nnx/nn/nn_model.py` L4813-L4824](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L4813-L4824)):

```python
        # A quantized tensor subclass (torchao int8 weights) has no plain
        # storage for safetensors: refuse before the directory exists.
        quantized = sorted(
            name
            for name, tensor in self.net.state_dict().items()
            if isinstance(tensor, torch.Tensor) and type(tensor) not in (torch.Tensor, torch.nn.Parameter)
        )
        if quantized:
            raise ValueError(
                f"{refused}: {quantized[:5]}{' ...' if len(quantized) > 5 else ''} hold quantized tensor subclasses "
                "(torchao), which safetensors cannot store; save_pretrained supports plain float weights only"
            )
```

A recipe can record only two operations ([`src/nnx/transforms.py` L73-L75](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L73-L75)): `_VERSIONS = {LORA: (1,), LOW_RANK: (1,)}`.

**Why it matters.** The roadmap study ([reports/NNx research and ecosystem roadmap.md, "Model-efficiency methods"](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md#L321-L350)) ran GPTQ on an NNx transformer LM ([PB Q4](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_b.md#L211-L222)). The method works, but "results persist only as fp32 fake-quant: there is no packed container". The study's save line ([`code/post_b/09_gptq.out` L17](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_b/09_gptq.out#L17)) reads "[NNx save_pretrained -> from_pretrained] ppl 2.3958 (fp32 container: 386510 B on disk; no recipe needed, codes not kept)", and the same run's torchao int8 model is refused by `save_pretrained`. The study's QR-1 ([PB Q14](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_b.md#L874-L885)) proposes a plain-tensor `QuantizedLinear` in `src/nnx/quantize/qlinear.py`; GPTQ (FEAT-197), AWQ and GGUF Q4_0 export all need one.

**History.**
- #238 (FEAT-016) added recorded recipes (`nnx.transforms`) with `lora` and `low_rank`. This ticket adds a third built-in operation the same way.
- FIX-159 (lands first) compares every module's class with a fresh build of the descriptor plus its recipe, through `_replacement_types`. This ticket adds the `quant_linear` branch there, so a recipe-built `QuantizedLinear` passes and an unrecorded one is refused.
- FIX-163 adds `prune_mask` to the same functions (see Dependencies for the merge).
- FEAT-196 later lets users register recipe operations of their own beside the built-in `lora`, `low_rank` and `quant_linear`.

**Background for the worker.**
- *Affine (asymmetric) quantization*: a real weight `w` is stored as an integer code `q` in `[0, 2**bits - 1]` with a scale `s` and zero point `z`, and read back as `(q - z) * s` (Jacob et al., "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference", 2017, arXiv:1712.05877). The zero point lets the grid cover a range that is not centred on 0.
- *Group-wise quantization*: one `(s, z)` pair per output row and per group of `group_size` consecutive input columns, instead of one per row. Smaller groups lose less accuracy and store more scales. GPTQ and AWQ results use groups of 32–128.
- *Round-to-nearest (RTN)*: per group, `lo = min(w, 0)`, `hi = max(w, 0)`, `scale = max((hi - lo) / (2**bits - 1), 1e-8)`, `zero = round(-lo / scale)`, `code = clamp(round(w / scale) + zero, 0, 2**bits - 1)`. This is the study's baseline (`_qparams`, `_q`, `rtn_quantize` in [`code/post_b/09_gptq.py` L113-L160](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_b/09_gptq.py#L113-L160)), and `from_float` reproduces it bit for bit.
- *GPTQ* (Frantar et al., "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers", 2022, arXiv:2210.17323): quantizes one input column at a time and corrects the remaining columns for the error, using calibration inputs. It ends with the same `(codes, scale, zero)` per group as RTN, only better chosen (study toy, 3-bit, group 128: output MSE 69.92 vs RTN 132.46). `from_codes` stores such a result.
- *Packing*: 4-bit codes take half a byte. Codes are packed `8 // bits` per uint8 byte when `bits` divides 8 (2-bit: 4 per byte; 4-bit: 2; 8-bit: 1), with column `k * per_byte + j` in bits `j * bits` and up. For 4-bit codes, the low nibble holds the even column, as in llama.cpp. 3-bit codes take one byte each.
- *Buffers vs parameters*: a buffer (`register_buffer`) is saved in `state_dict` and moved by `.to()`, but an optimizer never sees it. `QuantizedLinear` has buffers only, so training a model that contains one trains the other layers and leaves the codes unchanged.
- *Recipe replay*: `_build(op, linear, allocate_only=True)` builds the operation's module with placeholder values on a fresh base, and the saved tensors are loaded into it next. `_expected_state` predicts the state-dict keys and shapes, and `_topology_problems` checks a live model against base plus recipe.
- *ONNX*: the legacy exporter refuses integer bitwise AND, so unpacking uses floor division and remainder.

**Proposal.** Apply on top of FIX-159. Line numbers are at `747ac31`; FIX-159 adds lines only from L731 down, so the earlier ones still hold.

1. **New file `src/nnx/quantize/qlinear.py`**, with exactly this content:

   ```python
   """A quantized linear layer stored as plain tensors (FEAT-195).

   :class:`QuantizedLinear` holds an ``nn.Linear``'s weight as ``bits``-bit
   integer codes with one float32 scale and zero point per group of
   ``group_size`` input columns (asymmetric "affine" quantization), and
   dequantizes the weight in each forward. Every tensor is an ordinary buffer,
   with no tensor subclass and no torchao, so run checkpoints, ``save_pretrained``
   and safetensors store it, and the recipe operation
   :func:`nnx.transforms.quant_linear` rebuilds it when a model is loaded.
   """

   from __future__ import annotations

   from typing import Optional

   import torch
   import torch.nn.functional as F
   from torch import nn

   __all__ = ["QuantizedLinear"]

   # The code widths QuantizedLinear stores. 2-, 4- and 8-bit codes pack 8 // bits per byte; 3-bit codes take a byte each.
   _BITS = (2, 3, 4, 8)


   def _per_byte(bits: int) -> int:
       """How many ``bits``-bit codes one stored byte holds."""
       return 8 // bits if 8 % bits == 0 else 1


   def _check_layout(in_features: int, bits: int, group_size: int) -> None:
       """Refuse a code width or group size a layer of ``in_features`` inputs cannot store."""
       if isinstance(bits, bool) or not isinstance(bits, int) or bits not in _BITS:
           raise ValueError(f"bits must be one of {list(_BITS)}, got {bits!r}")
       if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
           raise ValueError(f"group_size must be a positive integer, got {group_size!r}")
       if in_features % group_size:
           raise ValueError(f"in_features {in_features} is not a multiple of group_size {group_size}")
       if in_features % _per_byte(bits):
           raise ValueError(
               f"in_features {in_features} is not a multiple of {_per_byte(bits)}, the number of {bits}-bit codes "
               "one byte holds"
           )


   def _pack(codes: torch.Tensor, bits: int) -> torch.Tensor:
       """(out, in) integer codes as (out, in // per_byte) uint8; column ``k * per_byte + j`` sits at bit ``j * bits``."""
       per = _per_byte(bits)
       if per == 1:
           return codes.to(torch.uint8)
       shifts = torch.arange(per, device=codes.device, dtype=torch.int32) * bits
       grouped = codes.to(torch.int32).reshape(codes.shape[0], -1, per)
       return (grouped << shifts).sum(-1).to(torch.uint8)


   def _unpack(packed: torch.Tensor, bits: int) -> torch.Tensor:
       """The inverse of :func:`_pack`: (out, in) codes as int32."""
       per = _per_byte(bits)
       if per == 1:
           return packed.to(torch.int32)
       # Floor division and remainder rather than shifts and masks, which the ONNX exporter refuses on integers.
       places = 2 ** (torch.arange(per, device=packed.device, dtype=torch.int32) * bits)
       return torch.remainder(
           torch.div(packed.to(torch.int32).unsqueeze(-1), places, rounding_mode="floor"), 2**bits
       ).reshape(packed.shape[0], -1)


   class QuantizedLinear(nn.Module):
       """An ``nn.Linear`` whose weight is stored as ``bits``-bit integer codes
       with a float32 scale and zero point per group of ``group_size`` input
       columns; ``forward`` applies the dequantized weight
       ``(codes - zeros) * scales``.

       The buffers are ``codes`` (uint8, ``(out_features, in_features // per_byte)``,
       where ``per_byte`` is 4 for 2-bit, 2 for 4-bit and 1 for 3- and 8-bit
       codes), ``scales`` and ``zeros`` (float32, ``(out_features, in_features //
       group_size)``) and ``bias`` (float32, ``(out_features,)``, or ``None``).
       The layer has no parameters, so training a model that contains it
       leaves the codes unchanged.

       The constructor builds an all-zero layer of the given layout, for a
       checkpoint to load into. Build a working layer with :meth:`from_float`
       (round-to-nearest) or :meth:`from_codes` (codes another method computed).
       """

       codes: torch.Tensor
       scales: torch.Tensor
       zeros: torch.Tensor
       bias: Optional[torch.Tensor]

       def __init__(
           self,
           in_features: int,
           out_features: int,
           *,
           bits: int = 4,
           group_size: int = 128,
           bias: bool = True,
           device: Optional[torch.device] = None,
       ) -> None:
           super().__init__()
           _check_layout(in_features, bits, group_size)
           self.in_features, self.out_features = in_features, out_features
           self.bits, self.group_size = bits, group_size
           groups = in_features // group_size
           self.register_buffer(
               "codes", torch.zeros(out_features, in_features // _per_byte(bits), dtype=torch.uint8, device=device)
           )
           self.register_buffer("scales", torch.zeros(out_features, groups, dtype=torch.float32, device=device))
           self.register_buffer("zeros", torch.zeros(out_features, groups, dtype=torch.float32, device=device))
           self.register_buffer("bias", torch.zeros(out_features, dtype=torch.float32, device=device) if bias else None)

       @classmethod
       def from_float(cls, linear: nn.Linear, *, bits: int = 4, group_size: int = 128) -> QuantizedLinear:
           """Quantize ``linear``'s weight by round-to-nearest. Per group of
           ``group_size`` input columns of each output row, with ``lo = min(w, 0)``,
           ``hi = max(w, 0)`` and ``maxq = 2**bits - 1``: ``scale = max((hi - lo) /
           maxq, 1e-8)``, ``zero = round(-lo / scale)`` and ``code = clamp(round(w /
           scale) + zero, 0, maxq)``. The bias is copied."""
           if type(linear) is not nn.Linear:
               raise TypeError(f"QuantizedLinear.from_float takes an nn.Linear, got a {type(linear).__name__}")
           _check_layout(linear.in_features, bits, group_size)
           with torch.no_grad():
               weight = linear.weight.detach().to(torch.float32)
               if not bool(torch.isfinite(weight).all()):
                   raise ValueError("the weight has non-finite values; quantization needs finite weights")
               maxq = 2**bits - 1
               grouped = weight.reshape(linear.out_features, -1, group_size)
               lo = grouped.amin(-1).clamp(max=0)
               hi = grouped.amax(-1).clamp(min=0)
               scales = ((hi - lo) / maxq).clamp(min=1e-8)
               zeros = torch.round(-lo / scales)
               codes = torch.clamp(torch.round(grouped / scales.unsqueeze(-1)) + zeros.unsqueeze(-1), 0, maxq)
           return cls.from_codes(
               codes.reshape(linear.out_features, linear.in_features),
               scales,
               zeros,
               bits=bits,
               group_size=group_size,
               bias=linear.bias,
           )

       @classmethod
       def from_codes(
           cls,
           codes: torch.Tensor,
           scales: torch.Tensor,
           zeros: torch.Tensor,
           *,
           bits: int,
           group_size: int,
           bias: Optional[torch.Tensor] = None,
       ) -> QuantizedLinear:
           """A layer from integer ``codes`` of shape ``(out_features,
           in_features)``, whole numbers in ``[0, 2**bits - 1]`` of any real
           dtype, and float ``scales`` / ``zeros`` of shape ``(out_features,
           in_features // group_size)``: its weight is ``(codes - zeros) *
           scales`` per group, the form GPTQ and round-to-nearest produce.
           ``bias`` of shape ``(out_features,)`` is copied."""
           if codes.dim() != 2:
               raise ValueError(f"codes must be a 2-D tensor (out_features, in_features), got shape {tuple(codes.shape)}")
           out_features, in_features = codes.shape
           _check_layout(in_features, bits, group_size)
           maxq = 2**bits - 1
           if codes.is_complex() or codes.dtype == torch.bool:
               raise ValueError(f"codes must be a real tensor, got {codes.dtype}")
           if not bool(((codes == codes.round()) & (codes >= 0) & (codes <= maxq)).all()):
               raise ValueError(f"codes must be whole numbers in [0, {maxq}] for bits={bits}")
           groups = (out_features, in_features // group_size)
           for name, value in (("scales", scales), ("zeros", zeros)):
               if tuple(value.shape) != groups:
                   raise ValueError(f"{name} must have shape {groups}, got {tuple(value.shape)}")
           if not bool((torch.isfinite(scales) & (scales > 0)).all()):
               raise ValueError("scales must be finite and positive")
           if not bool(torch.isfinite(zeros).all()):
               raise ValueError("zeros must be finite")
           if bias is not None and tuple(bias.shape) != (out_features,):
               raise ValueError(f"bias must have shape ({out_features},), got {tuple(bias.shape)}")
           layer = cls(
               in_features, out_features, bits=bits, group_size=group_size, bias=bias is not None, device=codes.device
           )
           with torch.no_grad():
               layer.codes.copy_(_pack(codes, bits))
               layer.scales.copy_(scales)
               layer.zeros.copy_(zeros)
               if bias is not None and layer.bias is not None:
                   layer.bias.copy_(bias.detach())
           return layer

       def dequantize(self) -> torch.Tensor:
           """The float32 weight ``(codes - zeros) * scales``, shape ``(out_features, in_features)``."""
           codes = _unpack(self.codes, self.bits).to(torch.float32).reshape(self.out_features, -1, self.group_size)
           weight = (codes - self.zeros.unsqueeze(-1)) * self.scales.unsqueeze(-1)
           return weight.reshape(self.out_features, self.in_features)

       def forward(self, x: torch.Tensor) -> torch.Tensor:
           bias = None if self.bias is None else self.bias.to(x.dtype)
           return F.linear(x, self.dequantize().to(x.dtype), bias)

       def extra_repr(self) -> str:
           return (
               f"in_features={self.in_features}, out_features={self.out_features}, bits={self.bits}, "
               f"group_size={self.group_size}, bias={self.bias is not None}"
           )
   ```

2. **`src/nnx/quantize/__init__.py`**:
   - In the module docstring, replace the paragraph `INT4 weight-only PTQ and per-tensor activation quantization land here` / `as future PRs.` ([L15-L16](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/quantize/__init__.py#L15-L16)) with:

     ```
     - :class:`QuantizedLinear` — a linear layer whose weight is stored as
       2/3/4/8-bit integer codes with a scale and zero point per group of input
       columns, all plain tensors, so it saves and reloads. Build it with
       :func:`nnx.transforms.quant_linear` on an ``NNModel`` (recorded, so
       checkpoints and Hub saves rebuild it), or directly with
       :meth:`QuantizedLinear.from_float` / :meth:`QuantizedLinear.from_codes`.
       It needs no ``torchao``.

     Per-tensor activation quantization lands here as a future PR.
     ```

   - After `from .qat import QATLifecycleCallback, qat_train_step_factory` (L26), add `from .qlinear import QuantizedLinear`, and make `__all__` `["quantize_int8", "qat_train_step_factory", "QATLifecycleCallback", "QuantizedLinear"]`.

3. **`src/nnx/transforms.py`**:
   1. Module docstring ([L7-L9](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L7-L9)): end the `low_rank` bullet with `;` instead of `.`, and add the bullet:

      ```
      - :func:`quant_linear` — replace each target by a
        :class:`~nnx.quantize.QuantizedLinear` holding its weight as integer codes
        with a scale and zero point per group of input columns.
      ```

      At [L16-L17](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L16-L17), change ``no hook of its own on a`` / ``` ``low_rank`` target (the factors would drop it; a LoRA wrapper calls its``` to ``no hook of its own on a`` / ``` ``low_rank`` or ``quant_linear`` target (the replacement would drop it; a LoRA wrapper calls its```.
   2. `__all__` ([L63-L71](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L63-L71)): add `"quant_linear",` after `"low_rank",`.
   3. Replace L73-L75 with:

      ```python
      LORA = "lora"
      LOW_RANK = "low_rank"
      QUANT_LINEAR = "quant_linear"
      _VERSIONS = {LORA: (1,), LOW_RANK: (1,), QUANT_LINEAR: (1,)}
      # The config keys each operation records.
      _CONFIG_KEYS = {LORA: {"r", "alpha", "dropout"}, LOW_RANK: {"rank", "method"}, QUANT_LINEAR: {"bits", "group_size"}}
      ```

   4. `TransformOp` docstring ([L152-L155](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L152-L155)) becomes:

      ```python
          """One recorded operation: ``id`` (``"lora"``, ``"low_rank"`` or
          ``"quant_linear"``), ``version``, the explicit ``targets`` (dotted paths
          under ``model.net``) and an immutable ``config``. Build one with
          :func:`lora`, :func:`low_rank` or :func:`quant_linear`."""
      ```

   5. `TransformOp.__post_init__` [L168](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L168): `for key in ("r", "rank"):` becomes `for key in ("r", "rank", "bits", "group_size"):`, so a NumPy integer is recorded as the plain `int` (one run id for `bits=4` and `bits=np.int64(4)`).
   6. After `low_rank` (ends [L219](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L215-L219)), add:

      ```python
      def quant_linear(*targets: str, bits: int = 4, group_size: int = 128) -> TransformOp:
          """Replace each ``nn.Linear`` at ``targets`` by a
          :class:`~nnx.quantize.QuantizedLinear` holding its weight as
          ``bits``-bit round-to-nearest codes (``bits`` in 2, 3, 4, 8) with a scale
          and zero point per ``group_size`` input columns. Targets are explicit
          module paths, not globs. A target whose ``in_features`` is not a
          multiple of ``group_size``, or with a hook of its own, is refused."""
          return TransformOp(id=QUANT_LINEAR, targets=tuple(targets), config={"bits": bits, "group_size": group_size})
      ```

   7. `_config_problems`: replace [L253](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L253) with `expected = _CONFIG_KEYS[op.id]`. Change the `else:` at [L265](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L265-L270) (the `low_rank` branch) to `elif op.id == LOW_RANK:`, and after that branch, before `return problems`, add (an `elif`, not an `else`, so that FIX-163's `prune_mask`, which has no config, never reaches it):

      ```python
          elif op.id == QUANT_LINEAR:
              from .quantize.qlinear import _BITS  # cycle: nnx.quantize

              bits, group_size = op.config["bits"], op.config["group_size"]
              if isinstance(bits, bool) or not isinstance(bits, int) or bits not in _BITS:
                  problem(f"bits must be one of {list(_BITS)}, got {bits!r}")
              if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
                  problem(f"group_size must be a positive integer, got {group_size!r}")
      ```

   8. `TransformRecipe.__post_init__` [L299](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L299) becomes:

      ```python
                      problems.append(
                          (index, type(op).__name__, None, "is not a TransformOp (build one with lora/low_rank/quant_linear)")
                      )
      ```

   9. `_validate`: replace [L550-L557](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L550-L557) with:

      ```python
                  if op.id in (LOW_RANK, QUANT_LINEAR) and not replay:  # a LoRA wrapper calls its base: its hooks still run
                      replacement = "the materialized factors" if op.id == LOW_RANK else "the QuantizedLinear"
                      try:
                          refuse_parametrized(module, "the nn.Linear")
                          refuse_hooked(module, "the nn.Linear", replacement)
                      except ValueError as refused:
                          problems.append((index, op.id, path, str(refused)))
                  if op.id == QUANT_LINEAR and not _config_problems(index, op):
                      from .quantize.qlinear import _check_layout  # cycle: nnx.quantize

                      try:
                          _check_layout(module.in_features, op.config["bits"], op.config["group_size"])
                      except ValueError as refused:
                          problems.append((index, op.id, path, str(refused)))
                      weight = module.weight
                      if not replay and weight.device.type != "meta" and not bool(weight.detach().isfinite().all()):
                          problems.append((index, op.id, path, "has non-finite weights, which cannot be quantized"))
      ```

   10. `_build`: after `assert isinstance(linear, nn.Linear)` ([L585](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L585)), insert:

       ```python
           if op.id == QUANT_LINEAR:
               from .quantize.qlinear import QuantizedLinear  # cycle: nnx.quantize

               bits, group_size = op.config["bits"], op.config["group_size"]
               if not allocate_only:
                   return QuantizedLinear.from_float(linear, bits=bits, group_size=group_size)
               # All-zero buffers of the recorded layout; the saved codes, scales and zeros are loaded next.
               return QuantizedLinear(
                   linear.in_features,
                   linear.out_features,
                   bits=bits,
                   group_size=group_size,
                   bias=linear.bias is not None,
                   device=linear.weight.device,
               )
       ```

   11. `_expected_state`: at [L700](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L700), replace `if op.id == LORA:` with:

       ```python
                   if op.id == QUANT_LINEAR:
                       from .quantize.qlinear import _per_byte  # cycle: nnx.quantize

                       bits, group_size = op.config["bits"], op.config["group_size"]
                       groups = None if in_features is None else in_features // group_size
                       state[f"{path}.codes"] = (out_features, None if in_features is None else in_features // _per_byte(bits))
                       state[f"{path}.scales"] = (out_features, groups)
                       state[f"{path}.zeros"] = (out_features, groups)
                       if has_bias:
                           state[f"{path}.bias"] = bias
                   elif op.id == LORA:
       ```

   12. `_replacement_types` (added by FIX-159): before its final `raise`, add:

       ```python
           if op.id == QUANT_LINEAR:
               from .quantize.qlinear import QuantizedLinear  # cycle: nnx.quantize

               return {"": QuantizedLinear}
       ```

   13. `_topology_problems`: before the final `elif not (isinstance(module, nn.Sequential) and len(module) == 2):` ([L772](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L764-L774)), add:

       ```python
                   elif op.id == QUANT_LINEAR:
                       from .quantize.qlinear import QuantizedLinear  # cycle: nnx.quantize

                       if type(module) is not QuantizedLinear or (module.bits, module.group_size) != (
                           op.config["bits"],
                           op.config["group_size"],
                       ):
                           problems.append(f"{path} is not the QuantizedLinear its recipe records ({dict(op.config)})")
       ```

   FEAT-139 (#988) lands before this ticket: it moves `transforms.py`'s needless function-local imports to module top (`refuse_hooked`, `refuse_parametrized` and `LoRALinear` among them, which step 9 therefore uses without a local import) and marks each import it keeps inside a function with `# cycle: <module>`. Keep the `nnx.quantize.qlinear` imports above function-local, each with the marker `# cycle: nnx.quantize` as written: `nnx/quantize/__init__.py` imports `nnx.quantize.qat`, which imports `nnx.nn.nn_model`, which imports `nnx.transforms` at module top, so a module-level import would be circular.

4. **`tests/test_public_api_exports.py` [L179](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_public_api_exports.py#L179)**: the expected set becomes `{"RecipeError", "TransformOp", "TransformRecipe", "check_optimizer", "lora", "low_rank", "quant_linear"}`.

5. **New test file `tests/test_quantize_qlinear.py`**, with exactly this content (write it first: on the FIX-159 branch it fails at import):

   ```python
   """FEAT-195: QuantizedLinear, a plain-tensor quantized layer, and the quant_linear recipe operation."""

   from __future__ import annotations

   import pytest
   import torch
   from torch import nn
   from torch.nn import functional as F
   from torch.utils.data import DataLoader, TensorDataset

   from nnx import Activations, Devices, Losses, Nets, NNModel, NNModelParams, NNParams
   from nnx.nn.enum.checkpoints import Checkpoints
   from nnx.nn.enum.optims import Optims
   from nnx.nn.params.nn_checkpoint import NNCheckpoint
   from nnx.nn.params.nn_optim_params import NNOptimParams
   from nnx.nn.params.nn_train_params import NNTrainParams
   from nnx.quantize import QuantizedLinear
   from nnx.quantize.qlinear import _pack, _unpack
   from nnx.transforms import RecipeError, TransformRecipe, quant_linear


   @pytest.fixture(autouse=True)
   def _quiet(monkeypatch, tmp_path):
       monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
       monkeypatch.chdir(tmp_path)


   # ---- the roadmap study's round-to-nearest reference (code/post_b/09_gptq.py), verbatim
   def _qparams(w, maxq):  # asymmetric min-max per output row
       lo, hi = w.amin(1).clamp(max=0), w.amax(1).clamp(min=0)
       scale = ((hi - lo) / maxq).clamp(min=1e-8)
       return scale, torch.round(-lo / scale)


   def _q(w, scale, zero, maxq):
       return (torch.clamp(torch.round(w / scale) + zero, 0, maxq) - zero) * scale


   def rtn_quantize(W, bits=4, group_size=128, qparams=_qparams):  # round-to-nearest baseline
       maxq, out = 2**bits - 1, torch.empty_like(W)
       for c in range(0, W.shape[1], group_size):
           s, z = qparams(W[:, c : c + group_size], maxq)
           out[:, c : c + group_size] = _q(W[:, c : c + group_size], s.unsqueeze(1), z.unsqueeze(1), maxq)
       return out


   # ---- end reference


   def _linear(in_features: int = 64, out_features: int = 24, bias: bool = True) -> nn.Linear:
       torch.manual_seed(0)
       return nn.Linear(in_features, out_features, bias=bias)


   @pytest.mark.parametrize("bits", [2, 3, 4, 8])
   @pytest.mark.parametrize("group_size", [16, 64])
   def test_from_float_matches_the_reference_round_to_nearest(bits, group_size):
       linear = _linear()
       layer = QuantizedLinear.from_float(linear, bits=bits, group_size=group_size)
       assert torch.equal(layer.dequantize(), rtn_quantize(linear.weight.detach(), bits, group_size))
       assert torch.equal(layer.bias, linear.bias.detach())


   @pytest.mark.parametrize(("bits", "columns"), [(2, 16), (3, 64), (4, 32), (8, 64)])
   def test_codes_pack_into_bytes(bits, columns):
       torch.manual_seed(1)
       codes = torch.randint(0, 2**bits, (5, 64))
       packed = _pack(codes, bits)
       assert packed.dtype == torch.uint8 and tuple(packed.shape) == (5, columns)
       assert torch.equal(_unpack(packed, bits), codes.to(torch.int32))
       if bits == 4:  # the low nibble holds the even column
           assert torch.equal(packed[:, 0], (codes[:, 0] | (codes[:, 1] << 4)).to(torch.uint8))


   def test_forward_applies_the_dequantized_weight():
       linear = _linear()
       layer = QuantizedLinear.from_float(linear, bits=4, group_size=32)
       x = torch.randn(7, 64)
       assert torch.equal(layer(x), F.linear(x, layer.dequantize(), layer.bias))
       assert torch.allclose(QuantizedLinear.from_float(linear, bits=8, group_size=32)(x), linear(x), atol=1e-2)
       assert layer(x.double()).dtype == torch.float64


   def test_from_codes_stores_a_computed_result_exactly():
       torch.manual_seed(2)
       codes = torch.randint(0, 8, (4, 32)).float()  # 3-bit codes as a float tensor, as GPTQ produces them
       scales, zeros = torch.rand(4, 2) + 0.1, torch.randint(0, 8, (4, 2)).float()
       layer = QuantizedLinear.from_codes(codes, scales, zeros, bits=3, group_size=16)
       expected = ((codes.reshape(4, 2, 16) - zeros.unsqueeze(-1)) * scales.unsqueeze(-1)).reshape(4, 32)
       assert torch.equal(layer.dequantize(), expected)
       assert layer.bias is None and "bias" not in layer.state_dict()


   def test_the_state_is_plain_tensors_and_reloads_into_an_empty_layer(tmp_path):
       layer = QuantizedLinear.from_float(_linear(), bits=4, group_size=32)
       assert list(layer.parameters()) == []
       state = layer.state_dict()
       assert list(state) == ["codes", "scales", "zeros", "bias"]
       assert all(type(t) is torch.Tensor for t in state.values())
       assert [state[k].dtype for k in state] == [torch.uint8, torch.float32, torch.float32, torch.float32]
       torch.save(state, tmp_path / "q.pt")
       empty = QuantizedLinear(64, 24, bits=4, group_size=32)
       empty.load_state_dict(torch.load(tmp_path / "q.pt", weights_only=True))
       assert torch.equal(empty.dequantize(), layer.dequantize())


   @pytest.mark.parametrize(
       ("build", "error", "message"),
       [
           (
               lambda: QuantizedLinear.from_float(_linear(), bits=5),
               ValueError,
               r"bits must be one of \[2, 3, 4, 8\], got 5",
           ),
           (lambda: QuantizedLinear.from_float(_linear(), group_size=0), ValueError, "group_size must be a positive"),
           (lambda: QuantizedLinear.from_float(_linear(), group_size=48), ValueError, "in_features 64 is not a multiple"),
           (
               lambda: QuantizedLinear(3, 2, bits=4, group_size=3),
               ValueError,
               "in_features 3 is not a multiple of 2, the number of 4-bit codes one byte holds",
           ),
           (lambda: QuantizedLinear.from_float(nn.Conv1d(4, 4, 1)), TypeError, "takes an nn.Linear, got a Conv1d"),
           (
               lambda: QuantizedLinear.from_codes(
                   torch.full((2, 16), 16.0), torch.ones(2, 1), torch.zeros(2, 1), bits=4, group_size=16
               ),
               ValueError,
               r"codes must be whole numbers in \[0, 15\] for bits=4",
           ),
           (
               lambda: QuantizedLinear.from_codes(
                   torch.zeros(2, 16), torch.ones(2, 2), torch.zeros(2, 1), bits=4, group_size=16
               ),
               ValueError,
               r"scales must have shape \(2, 1\), got \(2, 2\)",
           ),
           (
               lambda: QuantizedLinear.from_codes(
                   torch.zeros(2, 16), torch.full((2, 1), float("nan")), torch.zeros(2, 1), bits=4, group_size=16
               ),
               ValueError,
               "scales must be finite and positive",
           ),
       ],
   )
   def test_layouts_and_values_it_cannot_store_are_refused(build, error, message):
       with pytest.raises(error, match=message):
           build()


   def test_a_non_finite_weight_is_refused():
       linear = _linear()
       with torch.no_grad():
           linear.weight[0, 0] = float("inf")
       with pytest.raises(ValueError, match="the weight has non-finite values"):
           QuantizedLinear.from_float(linear, group_size=32)


   # ---- the recipe operation


   def _model() -> NNModel:
       torch.manual_seed(0)
       return NNModel(
           net_params=NNParams(
               input_dim=32, output_dim=3, hidden_dims=[16], dropout_prob=0.0, activation=Activations.RELU
           ),
           params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
       )


   def _train(model: NNModel):
       generator = torch.Generator().manual_seed(0)
       data = TensorDataset(torch.randn(24, 32, generator=generator), torch.randint(0, 3, (24,), generator=generator))
       optim = NNOptimParams(name=Optims.ADAM, max_lr=1e-2, momentum=(0.9, 0.999), weight_decay=0.0)
       params = NNTrainParams(n_epochs=2, seed=0, train_loader=DataLoader(data, batch_size=8), optim=optim)
       return model.train(params)


   def test_a_quantized_model_reloads_bit_exactly_from_its_checkpoints_and_the_hub_format(tmp_path):
       model = TransformRecipe([quant_linear("layers.0", bits=4, group_size=16)]).materialize(_model())
       assert type(model.net.layers[0]) is QuantizedLinear
       codes = model.net.layers[0].codes.clone()
       run = _train(model)  # the QuantizedLinear has no parameters: training changes only layers.1
       assert torch.equal(model.net.layers[0].codes, codes)
       x = torch.randn(5, 32)
       model.net.eval()
       expected = model.net(x)
       rebuilt = NNModel.from_checkpoint(NNCheckpoint.load(run=run.id, type=Checkpoints.LAST))
       model.save_pretrained(str(tmp_path / "hub"))
       reloaded = NNModel.from_pretrained(str(tmp_path / "hub"))
       for other in (rebuilt, reloaded):
           assert type(other.net.layers[0]) is QuantizedLinear and other.net.layers[0].bits == 4
           assert other._topology_transforms == model._topology_transforms
           other.net.eval()
           assert torch.equal(other.net(x), expected)


   def test_the_recipe_refuses_what_it_cannot_quantize():
       with pytest.raises(RecipeError, match=r"recipe operation 0 \(quant_linear\): bits must be one of"):
           TransformRecipe([quant_linear("layers.0", bits=6)])
       model = _model()
       model.net.layers[1].register_forward_pre_hook(lambda module, args: None)
       recipe = TransformRecipe([quant_linear("layers.0", group_size=12), quant_linear("layers.1", group_size=16)])
       with pytest.raises(RecipeError) as refused:
           recipe.validate(model)
       reasons = str(refused.value)
       assert "target 'layers.0': in_features 32 is not a multiple of group_size 12" in reasons
       assert "target 'layers.1'" in reasons and "the QuantizedLinear" in reasons


   def test_an_unrecorded_quantized_layer_is_refused_at_save_pretrained(tmp_path):
       model = _model()
       model.net.layers[0] = QuantizedLinear.from_float(model.net.layers[0], group_size=16)
       with pytest.raises(ValueError, match="save_pretrained refused before writing anything"):
           model.save_pretrained(str(tmp_path / "hub"))


   def test_a_quantized_model_exports_to_onnx(tmp_path):
       pytest.importorskip("onnx")
       ort = pytest.importorskip("onnxruntime")
       model = TransformRecipe([quant_linear("layers.0", bits=4, group_size=16)]).materialize(_model())
       model.net.eval()
       x = torch.randn(2, 32)
       path = model.to_onnx(str(tmp_path / "q.onnx"), example_input=x)
       session = ort.InferenceSession(path)
       (exported,) = session.run(None, {session.get_inputs()[0].name: x.numpy()})
       assert torch.allclose(torch.from_numpy(exported), model.net(x), atol=1e-5)
   ```

6. **Docs.**
   1. `docs/surgery.md` [L245](https://github.com/thekaveh/NNx/blob/747ac31/docs/surgery.md#L245): replace "NNx can replay two topology changes: LoRA on explicit `nn.Linear` targets and SVD low-rank replacement." with "NNx can replay three topology changes: LoRA on explicit `nn.Linear` targets, SVD low-rank replacement, and round-to-nearest weight quantization into `nnx.quantize.QuantizedLinear` (`quant_linear`)." Leave the code block below it unchanged.
   2. `docs/surgery.md` [L261](https://github.com/thekaveh/NNx/blob/747ac31/docs/surgery.md#L261): replace `` (`"lora"` / `"low_rank"`) `` with `` (`"lora"` / `"low_rank"` / `"quant_linear"`) ``.
   3. `docs/surgery.md` [L272](https://github.com/thekaveh/NNx/blob/747ac31/docs/surgery.md#L272): replace "a `low_rank` target with a hook of its own" with "a `low_rank` or `quant_linear` target with a hook of its own", and "which the factors would drop" with "which the replacement would drop". After the bullet "a rank above `min(in, out)`;" add the bullet "a `quant_linear` target whose `in_features` is not a multiple of `group_size`, or whose weight is not finite;".
   4. `docs/concepts.md` [L2427](https://github.com/thekaveh/NNx/blob/747ac31/docs/concepts.md#L2427): after the paragraph's last sentence ("Opt-in via `pip install \"thekaveh-nnx[quantize]\"`."), add: "`QuantizedLinear` needs no extra: it stores a linear layer's weight as 2-, 3-, 4- or 8-bit codes with a float32 scale and zero point per group of input columns, all as plain buffers. The recipe operation `nnx.transforms.quant_linear(*targets, bits=4, group_size=128)` quantizes `nn.Linear` targets by round-to-nearest and is recorded, so run checkpoints, `save_pretrained` and ONNX export keep the quantized model and `from_checkpoint` / `from_pretrained` rebuild it bit-exactly. `QuantizedLinear.from_codes` stores codes another method computed. The layer has no parameters: training such a model trains the other layers only."
   5. `scripts/docs/api_reference_catalog.txt`: after `@api nnx.transforms.low_rank` ([L565](https://github.com/thekaveh/NNx/blob/747ac31/scripts/docs/api_reference_catalog.txt#L563-L567)) add a blank line and `@api nnx.transforms.quant_linear`. After `@api nnx.quantize.qat.QATLifecycleCallback` ([L931](https://github.com/thekaveh/NNx/blob/747ac31/scripts/docs/api_reference_catalog.txt#L921-L931)) add a blank line and `@api nnx.quantize.qlinear.QuantizedLinear`. In that section's intro (L925), replace "PTQ INT8 weight-only + QAT 8da4w via" with "A plain-tensor `QuantizedLinear` (no extra needed), plus PTQ INT8 weight-only and QAT 8da4w via".
   6. Regenerate `docs/api.md`: `uv run python -m scripts.docs.build_api_reference`.

7. **`CHANGELOG.md`**, under `## [Unreleased]` → `### Added` (L65), add:

   ```
   - **`QuantizedLinear` stores low-bit weights that save and reload.** `nnx.quantize.QuantizedLinear` keeps a linear layer's weight as 2-, 3-, 4- or 8-bit integer codes (4-bit packed two per byte) with a float32 scale and zero point per group of input columns, as plain tensors that checkpoints, `save_pretrained`, safetensors and ONNX export handle. The recipe operation `nnx.transforms.quant_linear(*targets, bits=4, group_size=128)` quantizes `nn.Linear` targets by round-to-nearest and is recorded, so `from_checkpoint` and `from_pretrained` rebuild the quantized layers bit-exactly. `QuantizedLinear.from_codes` stores codes another method (GPTQ) computed. No `torchao` needed.
   ```

**Worker setup.** Branch from `develop` after FIX-159 and FEAT-139 (#988) have merged. `uv sync --frozen --all-extras` installs torch, `onnx` and `onnxruntime` (the ONNX test skips without them).

## Acceptance criteria

- [ ] Written first, `tests/test_quantize_qlinear.py` fails to import on the FIX-159 branch (`ImportError: cannot import name 'QuantizedLinear'`). Check: `uv run pytest tests/test_quantize_qlinear.py`
- [ ] All 28 tests pass after the change, including the bit-exact reloads from a run checkpoint and from `save_pretrained`. Check: `uv run pytest tests/test_quantize_qlinear.py`
- [ ] `from_float` equals the study's `rtn_quantize` bit for bit for 2-, 3-, 4- and 8-bit codes. Check: `uv run pytest tests/test_quantize_qlinear.py -k reference` (8 passed).
- [ ] The recipe, module-type, export, quantization, Hub, safetensors and ONNX suites pass. Check: `uv run pytest tests/test_model_recipes.py tests/test_module_type_drift.py tests/test_public_api_exports.py tests/test_quantize_ptq.py tests/test_quantize_qat.py tests/test_hub_mixin.py tests/test_hub_load_preflight.py tests/test_hub_export_atomic.py tests/test_hub_manifest.py tests/test_checkpoint_safetensors.py tests/test_to_onnx_dropped_state.py tests/test_peft_lora.py tests/test_surgery_low_rank.py tests/test_prune_magnitude.py -n auto`
- [ ] No run id changes for existing configurations (no recipe, `lora`, `low_rank`). Check: `uv run pytest tests/test_optimizer_factories.py::test_builtin_run_ids_are_unchanged tests/test_params_boundary_validation.py::test_plain_value_run_ids_are_unchanged`
- [ ] `docs/api.md` is regenerated and lists both names. Check: `uv run python -m scripts.docs.build_api_reference` leaves `git diff --exit-code docs/api.md` clean, and `grep -c "QuantizedLinear\b" docs/api.md` returns at least 2.
- [ ] `uv run python -m scripts.docs.build_docs --check` passes.
- [ ] `CHANGELOG.md` has the bullet under `[Unreleased]` → `### Added`. Check: ``grep -c "QuantizedLinear\` stores low-bit weights that save and reload" CHANGELOG.md`` returns 1.
- [ ] `uv run ruff check src/ tests/ examples/ scripts/`, `uv run ruff format --check src/ tests/ examples/ scripts/` and `uv run pyright --warnings` pass.

## Evidence

| Location | What it shows |
|---|---|
| [nn_model.py L4813-L4824](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L4813-L4824) | `save_pretrained` refuses torchao tensor subclasses |
| [transforms.py L73-L75](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L73-L75) | The recipe replays `lora` and `low_rank` only |
| [transforms.py L496-L612](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L496-L612) | `_validate` and `_build`, where the new operation plugs in |
| [transforms.py L680-L775](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L680-L775) | `_expected_state` and `_topology_problems` |
| [quantize/\_\_init\_\_.py L15-L28](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/quantize/__init__.py#L15-L28) | "INT4 weight-only PTQ ... land here as future PRs"; the exports |
| [code/post_b/09_gptq.py L113-L160](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_b/09_gptq.py#L113-L160) | The study's GPTQ and RTN reference, copied into the tests |
| [code/post_b/09_gptq.out L1, L17-L20](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_b/09_gptq.out#L1-L20) | GPTQ vs RTN (69.92 vs 132.46); codes not kept by `save_pretrained`; torchao int8 refused |
| [PB Q14 QR-1](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_b.md#L874-L885) | The study's proposal |
| #238 | Recorded recipes (`lora`, `low_rank`) |

## Scope

**In:** `QuantizedLinear` (affine codes, 2/3/4/8 bits, group-wise float32 scales and zeros), the `quant_linear` recipe operation and its replay, the export changes, tests, docs, API reference and CHANGELOG entry.

**Out:**
- The study's other schemes (`q4_0`, `q8_0`, ternary, FP8, MXFP4, NVFP4) and activation quantization (`act_scheme`).
- GPTQ and AWQ (FEAT-197 builds GPTQ results with `from_codes`).
- A fused low-bit kernel: `forward` dequantizes to float and calls `F.linear`, so the saving is in storage, not compute.
- Writing `QuantizedLinear` layers into GGUF (FEAT-176 lists it as later work).
- Converting `QATLifecycleCallback` output into `QuantizedLinear` (the study's QR-7).
- Quantizing a LoRA-wrapped or low-rank layer: `quant_linear` targets plain `nn.Linear` only, as the other operations do.

## Dependencies

**Blocked by:** FIX-159 (adds `_replacement_types`, which step 3.12 extends; without it an unrecorded `QuantizedLinear` swap is caught only by its tensor names), FEAT-139 (#988) (it hoists `transforms.py`'s function-local imports and sets the `# cycle:` marker rule that step 3 follows).

**Blocks:** FEAT-196 (registers operations beside `quant_linear` and edits the same branches), FEAT-197 (stores GPTQ results with `QuantizedLinear.from_codes(codes, scales, zeros, *, bits, group_size, bias=None)`).

**Related:**
- FIX-163 adds `prune_mask` to the same functions with the same pattern, including a `_CONFIG_KEYS` dict and `elif op.id == LOW_RANK:`. FIX-163 lands first (it blocks FEAT-139 (#988), which blocks this ticket), so this ticket adds `quant_linear` beside `prune_mask` and the result holds:
  - one `_VERSIONS` and one `_CONFIG_KEYS` holding all four operations (`PRUNE_MASK: set()`, `QUANT_LINEAR: {"bits", "group_size"}`);
  - the hook refusal for `op.id in (LOW_RANK, PRUNE_MASK, QUANT_LINEAR)`, with `replacement = {LOW_RANK: "the materialized factors", PRUNE_MASK: "the MaskedLinear", QUANT_LINEAR: "the QuantizedLinear"}[op.id]`;
  - one branch each in `_config_problems` (`prune_mask` has none), `_build`, `_expected_state`, `_replacement_types` and `_topology_problems`;
  - `__all__` and the expected set in `tests/test_public_api_exports.py` with both `"prune_mask"` and `"quant_linear"`; the `TransformRecipe` message `build one with lora/low_rank/prune_mask/quant_linear`;
  - `docs/surgery.md` L245 becomes "NNx can replay four topology changes: LoRA on explicit `nn.Linear` targets, SVD low-rank replacement, a kept prune mask (`prune_mask`, which `nnx.prune.keep_masks` and `magnitude_prune(model, ..., keep_mask=True)` build), and round-to-nearest weight quantization into `nnx.quantize.QuantizedLinear` (`quant_linear`). For these, use a **recipe** (`nnx.transforms`):"; L261 lists `` (`"lora"` / `"low_rank"` / `"prune_mask"` / `"quant_linear"`) ``; L272 and the `transforms.py` module docstring (L16-L17) say "a `low_rank`, `prune_mask` or `quant_linear` target".
- #924 (FEAT-075, open) and #957 (FEAT-108, open) move replay helpers into `nnx.transforms` and add `_replay_on`. Both land before this ticket (each blocks FEAT-139 (#988), which blocks this one), so find each function this ticket edits by its name: the replay helpers are in `transforms.py` by then.
