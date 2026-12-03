---
id: FEAT-199
title: "[FEAT-199] Move QAT onto torchao's QATConfig"
labels: ["enhancement", "area: model-transforms", "priority: P3", "roadmap: 2026-12-03"]
sources: ["PB Q14 QR-7", "LS torchao QAT (source-verified)", "LS opportunity 5"]
depends_on: []
related_issues: [885, 957, 924, 944, 968, 1136, 113, 87, 509, 940, 526]
status: READY
---

**Category:** Model transforms · **Priority:** P3 · **Size:** M · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`

## Summary

FEAT-199: `QATLifecycleCallback` prepares and converts with torchao's legacy `Int8DynActInt4WeightQATQuantizer`. Move it onto torchao's recommended API, `quantize_(net, QATConfig(Int8DynamicActivationIntxWeightConfig(weight_dtype=torch.int4, weight_granularity=PerGroup(groupsize)), step=...))`, and store each converted layer as the plain-tensor `Int8DynActInt4WeightLinear` the legacy path produced. The checkpoint transform stays `("torchao_qat", 1)`. Old checkpoints keep loading because the replay no longer runs a quantizer at all: it puts empty `Int8DynActInt4WeightLinear` layers at the same Linears and loads the saved tensors into them. QAT also refuses a torchao older than 0.17 by name.

## Context

**What happens today.** One helper builds the legacy quantizer for the factory, the callback and the checkpoint replay ([`src/nnx/quantize/qat.py` L94-L108](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/quantize/qat.py#L94-L108)):

```python
    try:
        from torchao.quantization.qat import Int8DynActInt4WeightQATQuantizer
    except ImportError as e:  # pragma: no cover — opt-in extra
        raise ImportError(
            "QAT requires torchao. Install with `pip install thekaveh-nnx[quantize]` "
            "(or `pip install 'torchao>=0.17'` directly)."
        ) from e

    if qat_config == "8da4w":
        # int8 dynamic per-token activations + int4 grouped per-channel
        # weights — the standard torchao recipe. groupsize=32 is small
        # enough to fit toy nets in the test suite (width 64 is divisible
        # by 32) while still being a real-world setting for production
        # models.
        return Int8DynActInt4WeightQATQuantizer(groupsize=groupsize)
```

The callback calls `self.quantizer.prepare(net)` on train begin ([L329](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/quantize/qat.py#L329)) and `self.quantizer.convert(ctx.model.net)` on train end ([L372](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/quantize/qat.py#L372)). A reload replays the conversion by running the same quantizer on a freshly built net ([`src/nnx/nn/nn_model.py` L1107-L1117](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L1107-L1117)):

```python
    if _is_qat_conversion(transform):
        from ..quantize.qat import _build_quantizer

        try:
            qat_config = transform.options["qat_config"]
            groupsize = transform.options["groupsize"]
        except KeyError as error:
            raise ValueError(f"invalid torchao_qat checkpoint transform: missing option {error.args[0]!r}") from error
        quantizer = _build_quantizer(qat_config, groupsize=groupsize)
        quantizer.prepare(model.net)
        quantizer.convert(model.net)
        return
```

**Why it matters.**
- torchao 0.18's recommended QAT entry point is `QATConfig`. The legacy quantizer subclasses `_LegacyQATQuantizer`, and its enable/disable helpers are marked "(deprecated)" (LS, torchao QAT). Every legacy `prepare` also emits `UserWarning: Deprecation: TorchAODType is deprecated` on torchao 0.18.0; the `QATConfig` path emits none.
- When torchao removes the legacy quantizer, NNx's QAT stops working, and so does every QAT checkpoint and Hub artifact NNx ever wrote, because today's replay needs the quantizer to rebuild the layers. Today's replay also quantizes the fresh net's random weights, only to overwrite them with the saved ones.
- A plain switch to `QATConfig` would break saving. Its convert step leaves each weight as an `IntxUnpackedToInt8Tensor`, a tensor subclass. `safetensors` cannot write one (`RuntimeError: Attempted to access the data pointer on an invalid python storage`), and `save_pretrained` refuses one ([`nn_model.py` L4813-L4824](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L4813-L4824): "hold quantized tensor subclasses, which a safetensors artifact cannot store"). Converted QAT models save and round-trip through the Hub today ([`tests/test_hub_mixin.py` L681-L708](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_hub_mixin.py#L681-L708)), so that would be a regression. This ticket therefore copies the converted codes, scales and zero points into the legacy plain-tensor layer.

**History.**
- #113 made `from_checkpoint` rebuild a converted `LAST` checkpoint from a recorded transform, after #87 moved the `LAST` save after `on_train_end`. #940 (FEAT-091) named that transform once: `QAT_TRANSFORM = ("torchao_qat", 1)` ([`transforms.py` L78](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L78)).
- #509 (FIX-042) refuses Hub saves of transforms NNx cannot replay from data, and allows the QAT conversion because it "replays from data". This ticket keeps that true.
- #526 (FIX-059) refuses, before `prepare`, a Linear whose parent reads its weight. Its selection (an `nn.Linear` whose `in_features` `groupsize` divides) is the one this ticket keeps.
- #885 (FIX-128, open) replaces `_build_quantizer`'s `try`/`except ImportError` with `nnx._optional.require("torchao.quantization.qat", "QAT")` and adds `test_qat_without_torchao_names_the_extra`, which expects `QAT needs torchao: pip install "thekaveh-nnx[quantize]"`. This ticket deletes `_build_quantizer` and imports torchao through `require(..., "QAT")` everywhere, so that test passes unchanged. If #885 lands first, its `qat.py` hunk is replaced by this ticket's; if this ticket lands first, #885 skips its `qat.py` step.
- #957 (FEAT-108, open) turns the QAT branch above into `_replay_on(net, transform)` acting on `net`; #924 (FEAT-075, open) moves that code into `nnx.transforms`; #944 (FEAT-095, open) keeps the `qat` import there function-local (import cycle). Whichever of them land first, make step 2's change where the QAT branch then lives: the three lines `_build_quantizer(...)`, `.prepare(...)`, `.convert(...)` become one `_replay_conversion(<the module>, qat_config, groupsize)` call, still imported inside the function. #957's check `grep -n "model.net" src/nnx/nn/nn_model.py | grep -n "quantizer\."` keeps returning 0 lines.
- #968 (FEAT-119, open) comes earlier in the worker's order and rewrites `qat.py`'s path helpers: it replaces the import `from ..peft._targets import _MAX_LISTED_PATHS, _listed, _registrations` with `from .._module_paths import joined_paths, listed_paths, registrations`, renames `_registrations(` to `registrations(` and `_listed(` to `listed_paths(`, and replaces the two `extra = …` / `listed = …` lines with `listed = joined_paths(read)`. Where this ticket's patches show the old names as context or in new lines, use the new names (`registrations(net)`, and ``nnx._module_paths.MAX_LISTED_PATHS`` in the docstring).
- #1136 (FIX-151, open) lists `quantize/qat.py` L95 as a torchao import site; after this ticket the sites are `_torchao_quantization` and `_quantize`.

**Background for the worker.**
- *QAT (quantization-aware training)*: train with *fake quantization*, where the forward rounds weights and activations to the low-bit grid and the backward passes gradients straight through, so the weights adapt to the rounding. Then *convert* to a really quantized model. Jacob et al., "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference" (2018, arXiv:1712.05877).
- *8da4w*: int8 dynamic per-token asymmetric activations and int4 symmetric weights, with one scale per group of `groupsize` consecutive inputs of each output row.
- *`QATConfig`*: `torchao.quantization.qat.QATConfig(base_config, step="prepare" | "convert")`, applied with `torchao.quantization.quantize_(net, config, filter_fn=...)`. Prepare derives the fake-quantize settings from the post-training config `base_config` and swaps each selected Linear for a `FakeQuantizedLinear` (an `nn.Linear` subclass sharing the original weight and bias Parameters). Convert swaps back to `nn.Linear` and applies `base_config`. The class docstring lists only `Int4WeightOnlyConfig` as a base config, but `_infer_fake_quantize_configs` also handles `Int8DynamicActivationIntxWeightConfig` (torchao 0.18.0, `qat/fake_quantize_config.py` L439-L460).
- *`Int8DynamicActivationIntxWeightConfig(weight_dtype=torch.int4, weight_granularity=PerGroup(groupsize))`*: torchao's post-training 8da4w config. After convert, each weight is an `IntxUnpackedToInt8Tensor`: a tensor subclass holding `qdata` (int8 codes, `(out, in)`), `scale` and `zero_point` (`(out, in // groupsize)`).
- *Tensor subclass*: a `torch.Tensor` subclass that wraps inner tensors. It has no plain storage, which is why `safetensors` cannot write it.
- *`Int8DynActInt4WeightLinear`*: a torchao `nn.Module` (exported by `torchao.quantization`) with plain buffers `weight` (int8, `(out, in)`), `scales` and `zeros` (float32, `(out, in // groupsize)`) and `bias`. Its forward quantizes activations per token and dequantizes weights per group, the same arithmetic as the converted `nn.Linear`. The legacy quantizer's convert produced it, so every QAT checkpoint stores these four tensors per layer.
- *Legacy selection*: `Int8DynActInt4WeightQATQuantizer` swaps every `nn.Linear` child (subclasses included, recursively, never the root module) whose `in_features` `groupsize` divides (`padding_allowed=False`). `_swappable` below is that selection as a `filter_fn`.
- *Checkpoint transform*: an `NNCheckpointTransform(name, version, options)` a checkpoint records. `NNModel.from_checkpoint` and `from_pretrained` build a fresh net, call `_apply_checkpoint_transform` for each recorded transform to rebuild the trained topology, then load the saved tensors.
- *`nnx._optional.require(module, feature)`*: imports `module`; when its package is a registered extra and is not installed, raises `ImportError(f"{feature} needs {package}: {install_hint(package)}")`, e.g. `QAT needs torchao: pip install "thekaveh-nnx[quantize]" (or pip install 'torchao>=0.17')`.
- *`TorchVersion`*: `torch.torch_version.TorchVersion`, a `str` subclass that compares as a version: `TorchVersion("0.16.0") < "0.17"` is `True`, `TorchVersion("0.17.0+cu126") < "0.17"` is `False`.
- *`_registrations(net)`*: yields `(path, parent, attr, child)` for every path a module is registered under, aliases included ([`peft/_targets.py`](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/peft/_targets.py#L48-L70)).
- *Floor*: the `quantize` extra requires `torchao>=0.17` ([`pyproject.toml` L157](https://github.com/thekaveh/NNx/blob/747ac31/pyproject.toml#L157)). torchao 0.17.0 already ships `QATConfig`, `FakeQuantizedLinear`, `Int8DynamicActivationIntxWeightConfig`, `IntxUnpackedToInt8Tensor`, `PerGroup` and `Int8DynActInt4WeightLinear`; the QAT suites pass on 0.17.0 and 0.18.0.

**Proposal.**

**How old checkpoints keep replaying.** Nothing about the stored format changes, and the replay stops depending on the legacy quantizer:
- A checkpoint converted by `Int8DynActInt4WeightQATQuantizer` records `NNCheckpointTransform(name="torchao_qat", version=1, options={"qat_config": "8da4w", "groupsize": G})` and, for each swapped Linear at path `p`, the tensors `p.weight` (int8), `p.scales`, `p.zeros` (float32) and `p.bias`.
- The new callback converts with `QATConfig`, then `_to_plain_buffers` copies `qdata`, `scale` and `zero_point` into an `Int8DynActInt4WeightLinear`. The result has the same keys, dtypes, shapes and values, bit for bit, as the legacy conversion of the same trained weights (prepare, three SGD steps and convert were compared: every difference is 0.0). So the transform keeps version 1, and an older NNx can load a new checkpoint too.
- On load, `_apply_checkpoint_transform` calls `_replay_conversion(model.net, qat_config, G)`. It validates the options, then replaces each Linear `_swappable(G)` selects with an *empty* `Int8DynActInt4WeightLinear(in_features, out_features, bias=..., groupsize=G, precision=<the Linear's weight dtype>, scales_precision=torch.float32)`, keeping the fresh Linear's bias Parameter so the reloaded model stays trainable. `load_state_dict(strict=True)` then fills `weight`, `scales`, `zeros` and `bias` from the file. No quantization runs, so the replay needs only `Int8DynActInt4WeightLinear`, works on the meta device, and does not care which quantizer wrote the file.
- `test_a_checkpoint_converted_by_the_legacy_quantizer_still_loads` (step 3) proves it: it trains with the legacy quantizer exactly as `747ac31` does, then reloads that `LAST` checkpoint and its Hub save with the new code and gets the same outputs.

1. **`src/nnx/quantize/qat.py`.** Apply the patch below. It:
   - adds the imports `Callable`, `ModuleType`, `Any`, `torch`, `TorchVersion` and `require`;
   - deletes `_build_quantizer` and adds, in its place:
     - `_TORCHAO_FLOOR = "0.17"` and `_torchao_quantization()`, which imports torchao through `require` and raises `ImportError(f"QAT needs torchao>={_TORCHAO_FLOOR} (QATConfig), found {found}: pip install -U 'torchao>={_TORCHAO_FLOOR}'")` for an older release;
     - `_base_config(qat_config, *, groupsize=32)`, which validates `groupsize` with `_check_groupsize` as before, returns the `Int8DynamicActivationIntxWeightConfig` for `"8da4w"` and raises the unchanged `ValueError(f"unknown qat_config {qat_config!r}; supported: {_SUPPORTED_CONFIGS}")` otherwise;
     - `_quantize(net, base_config, step, filter_fn=None)`, one `quantize_(net, QATConfig(base_config, step=step), filter_fn=filter_fn)` call;
     - `_swappable(groupsize)`, the legacy selection as a `filter_fn`;
     - `_int8da_int4w_linear(...)`, `_to_plain_buffers(net, groupsize)` and `_replay_conversion(net, qat_config, groupsize)`, described above;
   - `qat_train_step_factory` validates with `_base_config(qat_config)`;
   - `QATLifecycleCallback.__init__` stores `self.base_config = _base_config(qat_config, groupsize=groupsize)` in place of `self.quantizer`;
   - `on_train_begin` calls `_quantize(net, self.base_config, "prepare", filter_fn=_swappable(self.groupsize))` in place of `self.quantizer.prepare(net)`. The DoRA and weight-reading refusal, the "prepared nothing" check and the failed-fit rollback are unchanged: `FakeQuantizedLinear` shares the original weight and bias, as the legacy layer did;
   - `on_train_end` calls `_quantize(ctx.model.net, self.base_config, "convert")` and then `_to_plain_buffers(ctx.model.net, self.groupsize)` in place of `self.quantizer.convert(ctx.model.net)`;
   - updates the module, `_check_groupsize`, `_refuse_bypassed_linears`, factory and class docstrings to name `QATConfig`, `FakeQuantizedLinear` and `base_config`.

   The missing-torchao message changes from "QAT requires torchao. Install with `pip install thekaveh-nnx[quantize]` (or `pip install 'torchao>=0.17'` directly)." to `require`'s `QAT needs torchao: pip install "thekaveh-nnx[quantize]" (or pip install 'torchao>=0.17')`. No test asserts the old text (`grep -rn "QAT requires torchao" tests/` returns 0 lines).

   The patch applies to `747ac31` with `git apply`:

   ```diff
   --- a/src/nnx/quantize/qat.py
   +++ b/src/nnx/quantize/qat.py
   @@ -16,19 +16,24 @@
    - :class:`QATLifecycleCallback` does the heavy lifting on the training
      boundaries:
    
   -  * ``on_train_begin``: ``quantizer.prepare(model.net)`` — swap every
   -    eligible ``nn.Linear`` for its fake-quantized counterpart, in place.
   -  * ``on_train_end``: ``quantizer.convert(model.net)`` — replace the
   -    fake-quantized linears with truly-quantized ones (int4 weights
   -    packed, int8 activations) for inference.
   +  * ``on_train_begin``: ``quantize_(model.net, QATConfig(base_config,
   +    step="prepare"))`` — swap every eligible ``nn.Linear`` for its
   +    fake-quantized counterpart, in place.
   +  * ``on_train_end``: ``quantize_(model.net, QATConfig(base_config,
   +    step="convert"))`` — replace the fake-quantized linears with
   +    truly-quantized ones (int4 weight codes, int8 dynamic activations),
   +    then store each as a torchao ``Int8DynActInt4WeightLinear`` with plain
   +    tensors, so the converted net saves and reloads.
    
    The two pieces are companions: dropping the callback while keeping the
    factory yields a normal FP32 training run; the factory is only useful
    *with* the callback in :meth:`NNModel.train`'s callbacks list.
    
    Currently the only supported config is the standard "8da4w" recipe
   -(int8 dynamic per-token activations, int4 grouped per-channel weights)
   -backed by ``torchao.quantization.qat.Int8DynActInt4WeightQATQuantizer``.
   +(int8 dynamic per-token activations, int4 grouped per-channel weights):
   +``torchao.quantization.qat.QATConfig`` around
   +``Int8DynamicActivationIntxWeightConfig(weight_dtype=torch.int4,
   +weight_granularity=PerGroup(groupsize))``. It needs torchao 0.17 or later.
    Other configs will land here as future PRs.
    
    Install the ``torchao`` runtime dependency with::
   @@ -38,10 +43,15 @@
    
    from __future__ import annotations
    
   -from typing import TYPE_CHECKING, Optional
   +from collections.abc import Callable
   +from types import ModuleType
   +from typing import TYPE_CHECKING, Any, Optional
    
   +import torch
    from torch import nn
   +from torch.torch_version import TorchVersion
    
   +from .._optional import require
    from .._validation import require_count, shown
    from ..nn.callbacks import Callback
    from ..nn.nn_model import TrainStepFn, default_train_step
   @@ -64,11 +74,11 @@
        """``groupsize`` as a plain ``int`` > 0 (NumPy integers included).
    
        Fail fast: groupsize is the int4 weight grouping width. A negative value
   -    builds a silently mis-quantized model (the quantizer accepts it), and 0
   +    builds a silently mis-quantized model (torchao accepts it), and 0
        surfaces only as a cryptic ZeroDivisionError deep inside
   -    prepare()/model.train(). Validated in ``_build_quantizer`` — the single
   -    chokepoint both QATLifecycleCallback and qat_train_step_factory route
   -    through. The plain ``int`` is what the checkpoint transform's options
   +    prepare()/model.train(). Validated in ``_base_config`` — the single
   +    chokepoint QATLifecycleCallback, qat_train_step_factory and a
   +    checkpoint's replay route through. The plain ``int`` is what the checkpoint transform's options
        (JSON in safetensors metadata) store."""
        return require_count(
            groupsize,
   @@ -82,34 +92,155 @@
        )
    
    
   -def _build_quantizer(qat_config: str, *, groupsize: int = 32):
   -    """Resolve a config shortcut to a torchao quantizer instance.
   +# The torchao release whose QATConfig, Int8DynamicActivationIntxWeightConfig,
   +# IntxUnpackedToInt8Tensor and Int8DynActInt4WeightLinear this module uses
   +# (the ``quantize`` extra's floor in pyproject.toml).
   +_TORCHAO_FLOOR = "0.17"
    
   -    Centralized so the factory and the callback share one source of
   -    truth for *which* recipe ``qat_config`` maps to. Raises ImportError
   -    with a pointer to the pip extra when torchao isn't installed and
   -    ValueError when the recipe name isn't recognized.
   +
   +def _torchao_quantization() -> ModuleType:
   +    """``torchao.quantization`` once torchao is installed at :data:`_TORCHAO_FLOOR` or later.
   +
   +    Raises:
   +        ImportError: torchao is missing (the message names the
   +            ``quantize`` extra), or older than the floor.
        """
   -    groupsize = _check_groupsize(groupsize)
   -    try:
   -        from torchao.quantization.qat import Int8DynActInt4WeightQATQuantizer
   -    except ImportError as e:  # pragma: no cover — opt-in extra
   +    torchao = require("torchao", "QAT")
   +    found = getattr(torchao, "__version__", "0")
   +    if TorchVersion(found) < _TORCHAO_FLOOR:
            raise ImportError(
   -            "QAT requires torchao. Install with `pip install thekaveh-nnx[quantize]` "
   -            "(or `pip install 'torchao>=0.17'` directly)."
   -        ) from e
   +            f"QAT needs torchao>={_TORCHAO_FLOOR} (QATConfig), found {found}: pip install -U 'torchao>={_TORCHAO_FLOOR}'"
   +        )
   +    return require("torchao.quantization", "QAT")
    
   +
   +def _base_config(qat_config: str, *, groupsize: int = 32) -> Any:
   +    """The torchao post-training config a QAT recipe shortcut fake-quantizes
   +    toward and converts with.
   +
   +    Centralized so the factory, the callback and a checkpoint's replay share
   +    one source of truth for *which* recipe ``qat_config`` maps to. Raises
   +    ImportError with a pointer to the pip extra when torchao is missing or
   +    older than :data:`_TORCHAO_FLOOR`, and ValueError when the recipe name
   +    isn't recognized.
   +    """
   +    groupsize = _check_groupsize(groupsize)
   +    ao = _torchao_quantization()
        if qat_config == "8da4w":
            # int8 dynamic per-token activations + int4 grouped per-channel
            # weights — the standard torchao recipe. groupsize=32 is small
            # enough to fit toy nets in the test suite (width 64 is divisible
            # by 32) while still being a real-world setting for production
            # models.
   -        return Int8DynActInt4WeightQATQuantizer(groupsize=groupsize)
   -
   +        return ao.Int8DynamicActivationIntxWeightConfig(
   +            # torch.int4 exists on every torch torchao 0.17 runs on (>= 2.11);
   +            # torch's type stubs omit it.
   +            weight_dtype=torch.int4,  # pyright: ignore[reportAttributeAccessIssue]
   +            weight_granularity=ao.PerGroup(groupsize),
   +        )
        raise ValueError(f"unknown qat_config {qat_config!r}; supported: {_SUPPORTED_CONFIGS}")
    
    
   +def _quantize(
   +    net: nn.Module, base_config: Any, step: str, filter_fn: Optional[Callable[[nn.Module, str], bool]] = None
   +) -> None:
   +    """Run one QATConfig step (``"prepare"`` or ``"convert"``) on ``net`` in place."""
   +    ao = _torchao_quantization()
   +    qat_config = require("torchao.quantization.qat", "QAT").QATConfig(base_config, step=step)
   +    ao.quantize_(net, qat_config, filter_fn=filter_fn)
   +
   +
   +def _swappable(groupsize: int) -> Callable[[nn.Module, str], bool]:
   +    """The Linears QAT swaps: every ``nn.Linear`` (subclasses included) whose
   +    ``in_features`` ``groupsize`` divides — the selection of the torchao
   +    quantizer NNx used before QATConfig, so old checkpoints rebuild the
   +    same layers. torchao never replaces the root module it is given."""
   +    return lambda module, fqn: isinstance(module, nn.Linear) and module.in_features % groupsize == 0
   +
   +
   +def _int8da_int4w_linear(
   +    in_features: int, out_features: int, *, bias: bool, groupsize: int, precision: torch.dtype
   +) -> nn.Module:
   +    """An empty torchao ``Int8DynActInt4WeightLinear``: plain buffers
   +    ``weight`` (int8, ``(out, in)``), ``scales`` and ``zeros`` (float32,
   +    ``(out, in // groupsize)``) and ``bias``, the layout every QAT checkpoint
   +    stores."""
   +    ao = _torchao_quantization()
   +    return ao.Int8DynActInt4WeightLinear(
   +        in_features,
   +        out_features,
   +        bias=bias,
   +        groupsize=groupsize,
   +        precision=precision,
   +        scales_precision=torch.float32,
   +    )
   +
   +
   +def _to_plain_buffers(net: nn.Module, groupsize: int) -> None:
   +    """Replace each Linear that QATConfig's convert step left with an
   +    ``IntxUnpackedToInt8Tensor`` weight by an ``Int8DynActInt4WeightLinear``
   +    holding the same codes, scales and zero points as plain tensors, so the
   +    converted net saves to safetensors and the Hub and reloads through
   +    :func:`_replay_conversion`. The forward is unchanged: both dequantize
   +    ``(code - zero) * scale`` per group and quantize activations per token."""
   +    ao = _torchao_quantization()
   +    built: dict[int, nn.Module] = {}
   +    for _, parent, attr, child in list(_registrations(net)):
   +        if not isinstance(child, nn.Linear):
   +            continue
   +        weight: Any = child.weight
   +        if not isinstance(weight, ao.IntxUnpackedToInt8Tensor):
   +            continue
   +        if id(child) not in built:
   +            plain = _int8da_int4w_linear(
   +                child.in_features,
   +                child.out_features,
   +                bias=child.bias is not None,
   +                groupsize=groupsize,
   +                precision=weight.dtype,
   +            )
   +            plain.weight = weight.qdata.detach().clone()
   +            plain.scales = weight.scale.detach().to(torch.float32).clone()
   +            plain.zeros = weight.zero_point.detach().to(torch.float32).clone()
   +            if child.bias is not None:
   +                plain.bias = child.bias
   +            built[id(child)] = plain
   +        setattr(parent, attr, built[id(child)])
   +
   +
   +def _replay_conversion(net: nn.Module, qat_config: str, groupsize: int) -> None:
   +    """Rebuild a converted QAT topology on a freshly built ``net`` before its
   +    saved tensors load: every Linear :func:`_swappable` selects becomes an
   +    empty ``Int8DynActInt4WeightLinear``. No quantization runs, so the
   +    replay is the same for a checkpoint converted by torchao's former
   +    ``Int8DynActInt4WeightQATQuantizer`` and for one converted through
   +    ``QATConfig``: both store ``weight`` (int8), ``scales``, ``zeros`` and
   +    ``bias`` under the same keys."""
   +    _base_config(qat_config, groupsize=groupsize)  # validates both options and torchao
   +    swappable = _swappable(groupsize)
   +
   +    def visit(module: nn.Module) -> None:
   +        for name, child in list(module.named_children()):
   +            if swappable(child, name):
   +                assert isinstance(child, nn.Linear)
   +                replacement = _int8da_int4w_linear(
   +                    child.in_features,
   +                    child.out_features,
   +                    bias=child.bias is not None,
   +                    groupsize=groupsize,
   +                    precision=child.weight.dtype,
   +                )
   +                if child.bias is not None:
   +                    # The fresh layer's bias Parameter, as the converted layer
   +                    # holds the trained one: still trainable after a reload.
   +                    replacement.bias = child.bias
   +                setattr(module, name, replacement)
   +            else:
   +                visit(child)
   +
   +    visit(net)
   +
   +
    def _takes_eval_fast_path(layer: nn.TransformerEncoderLayer) -> bool:
        """Whether torch's eval fast path can ever run ``layer``: the
        preconditions of ``TransformerEncoderLayer.forward`` (torch 2.4 to 2.13)
   @@ -144,7 +275,7 @@
        can never take it call ``linear1`` / ``linear2``, so QAT fake-quantizes
        and converts them as any other Linear.
    
   -    A Linear QAT swaps is one the 8da4w quantizer selects: an ``nn.Linear``
   +    A Linear QAT swaps is one :func:`_swappable` selects: an ``nn.Linear``
        whose ``in_features`` ``groupsize`` divides. A Linear it leaves alone is
        not refused. Every registration path is checked, so an aliased layer is
        named wherever it is read, the first ``_MAX_LISTED_PATHS`` of them listed."""
   @@ -237,12 +368,13 @@
        Raises:
            ValueError: if ``qat_config`` is not in
                :data:`_SUPPORTED_CONFIGS`.
   -        ImportError: if ``torchao`` is not installed.
   +        ImportError: if ``torchao`` is not installed, or is older than
   +            0.17.
        """
        # Validate eagerly — fail at factory construction time so the
        # caller's `model.train(...)` invocation doesn't blow up two minutes
        # into a long-running data load.
   -    _build_quantizer(qat_config)
   +    _base_config(qat_config)
    
        return base_step if base_step is not None else default_train_step
    
   @@ -259,10 +391,13 @@
    
        The mutation is **in place** on ``model.net``: after training,
        ``model.net`` IS the converted model. The callback exposes the
   -    quantizer instance as ``self.quantizer`` for callers who want to
   -    pickle quantizer-specific state alongside their checkpoint, and
   +    torchao post-training config it fake-quantizes toward as
   +    ``self.base_config`` (an ``Int8DynamicActivationIntxWeightConfig``), and
        tracks the prepare/convert phase via ``self.is_prepared`` and
   -    ``self.is_converted`` for downstream inspection.
   +    ``self.is_converted`` for downstream inspection. Between the two phases
   +    the swapped layers are torchao ``FakeQuantizedLinear`` modules; after
   +    convert they are ``Int8DynActInt4WeightLinear`` modules holding int8
   +    ``weight`` codes and float32 ``scales`` and ``zeros``.
    
        QAT refuses, before ``prepare`` changes anything, a net where it would
        swap a Linear whose parent reads its weight instead of calling it: the
   @@ -283,7 +418,7 @@
        Args:
            qat_config: torchao recipe shortcut. See
                :func:`qat_train_step_factory`.
   -        groupsize: group size for the int4 weight quantizer. 32 is the
   +        groupsize: group size of the int4 weight quantization. 32 is the
                default — small enough to apply to toy nets in tests
                (where hidden_dim=64) while being a real-world setting.
                Larger groupsizes (128, 256) give better compression at
   @@ -292,12 +427,12 @@
    
        def __init__(self, qat_config: str = "8da4w", *, groupsize: int = 32):
            self.qat_config = qat_config
   -        # Resolve the quantizer eagerly so a torchao ImportError or a
   +        # Resolve the config eagerly so a torchao ImportError or a
            # bad config name surfaces at callback construction, not on
            # ``on_train_begin`` (which would otherwise crash mid-train).
   -        # ``_build_quantizer`` validates groupsize; the plain ``int`` is
   +        # ``_base_config`` validates groupsize; the plain ``int`` is
            # stored for the checkpoint transform's options.
   -        self.quantizer = _build_quantizer(qat_config, groupsize=groupsize)
   +        self.base_config = _base_config(qat_config, groupsize=groupsize)
            self.groupsize = int(groupsize)
            self.is_prepared: bool = False
            self.is_converted: bool = False
   @@ -326,7 +461,7 @@
            _refuse_bypassed_linears(net, self.groupsize)
            slots = {(id(parent), attr): (parent, attr, child) for _, parent, attr, child in _registrations(net)}
            before = [type(module) for module in net.modules()]
   -        self.quantizer.prepare(net)
   +        _quantize(net, self.base_config, "prepare", filter_fn=_swappable(self.groupsize))
            if [type(module) for module in net.modules()] == before:
                # No Linear was swapped: a "QAT" run would silently train plain FP32.
                raise ValueError(
   @@ -369,7 +504,8 @@
                    setattr(parent, attr, child)
                self.is_prepared = False
                return
   -        self.quantizer.convert(ctx.model.net)
   +        _quantize(ctx.model.net, self.base_config, "convert")
   +        _to_plain_buffers(ctx.model.net, self.groupsize)
            self.is_converted = True
    
        def checkpoint_transforms(self) -> tuple[NNCheckpointTransform, ...]:
   ```

2. **`src/nnx/nn/nn_model.py`, `_apply_checkpoint_transform`.** Replace the quantizer replay with `_replay_conversion`. The `KeyError` refusal is unchanged:

   ```diff
   --- a/src/nnx/nn/nn_model.py
   +++ b/src/nnx/nn/nn_model.py
   @@ -1105,16 +1105,14 @@
            _replay(model, transform)
            return
        if _is_qat_conversion(transform):
   -        from ..quantize.qat import _build_quantizer
   +        from ..quantize.qat import _replay_conversion
    
            try:
                qat_config = transform.options["qat_config"]
                groupsize = transform.options["groupsize"]
            except KeyError as error:
                raise ValueError(f"invalid torchao_qat checkpoint transform: missing option {error.args[0]!r}") from error
   -        quantizer = _build_quantizer(qat_config, groupsize=groupsize)
   -        quantizer.prepare(model.net)
   -        quantizer.convert(model.net)
   +        _replay_conversion(model.net, qat_config, groupsize)
            return
    
        raise ValueError(
   ```

3. **`tests/test_quantize_qat.py`.** Apply this patch. It rewrites the one assertion that names the legacy prepared layer (`Int8DynActInt4WeightQATLinear` becomes `FakeQuantizedLinear`), renames `_build_quantizer` in a docstring, and appends three tests:
   - `test_a_checkpoint_converted_by_the_legacy_quantizer_still_loads`: `_LegacyQuantizerQAT` is the callback as `747ac31` ships it (legacy `prepare` and `convert`, the same transform). Its `LAST` checkpoint records `("torchao_qat", 1)`, has the same state-dict layout as a new-path run, and reloads through `from_checkpoint` and `save_pretrained`/`from_pretrained` with equal outputs. It skips when torchao no longer ships the legacy quantizer.
   - `test_the_converted_net_equals_the_legacy_quantizers`: the new conversion equals the legacy one bit for bit and holds only plain tensors.
   - `test_qat_refuses_a_torchao_older_than_the_floor`: with `torchao.__version__` patched to `"0.16.0"`, the callback and the factory raise the floor `ImportError`.

   The other tests that name `Int8DynActInt4WeightLinear` (L637, L676, L722, L763) stay as they are: the converted layer keeps that type.

   ```diff
   --- a/tests/test_quantize_qat.py
   +++ b/tests/test_quantize_qat.py
   @@ -91,7 +91,7 @@
        """``groupsize`` is the int4 weight grouping width. A negative value
        silently builds a mis-quantized model and 0 surfaces only as a cryptic
        ZeroDivisionError deep inside prepare(); both fail fast at construction
   -    via the shared ``_build_quantizer`` chokepoint — the
   +    via the shared ``_base_config`` chokepoint — the
        [[params-boundary-validation]] class."""
        with pytest.raises(ValueError, match="groupsize must be a positive int"):
            QATLifecycleCallback(qat_config="8da4w", groupsize=bad_groupsize)
   @@ -196,11 +196,11 @@
    
        cb.on_train_begin(ctx)
        assert cb.is_prepared and not cb.is_converted
   -    # Post-prepare: torchao swaps in Int8DynActInt4WeightQATLinear (a
   +    # Post-prepare: torchao's QATConfig swaps in FakeQuantizedLinear (a
        # subclass of nn.Linear) — identify by class name to stay decoupled
        # from torchao's internal symbol path.
        prepared_types = _module_class_names(tiny_model.net)
   -    assert any("QAT" in t and "Linear" in t for t in prepared_types), f"no QAT-wrapped Linear found: {prepared_types}"
   +    assert "FakeQuantizedLinear" in prepared_types, f"no fake-quantized Linear found: {prepared_types}"
    
        # Forward pass still works on the prepared model — fake-quant is
        # transparent to the standard forward.
   @@ -761,3 +761,115 @@
    
        assert callback.is_prepared and callback.is_converted
        assert _types(model.net)["layers.0"] == "Int8DynActInt4WeightLinear"
   +
   +
   +# -------------------------------------------------------------------------
   +# QATConfig migration (FEAT-199): old checkpoints, plain tensors, floor
   +# -------------------------------------------------------------------------
   +
   +
   +class _LegacyQuantizerQAT(QATLifecycleCallback):
   +    """The callback as NNx shipped it before QATConfig: torchao's
   +    Int8DynActInt4WeightQATQuantizer prepares and converts. It records the
   +    same ("torchao_qat", 1) transform, so its LAST checkpoint is the
   +    checkpoint an earlier NNx release wrote."""
   +
   +    def __init__(self) -> None:
   +        super().__init__()
   +        qat = pytest.importorskip("torchao.quantization.qat")
   +        if not hasattr(qat, "Int8DynActInt4WeightQATQuantizer"):
   +            pytest.skip("this torchao no longer ships Int8DynActInt4WeightQATQuantizer")
   +        self._legacy = qat.Int8DynActInt4WeightQATQuantizer(groupsize=self.groupsize)
   +
   +    def on_train_begin(self, ctx) -> None:
   +        if not self.is_prepared:
   +            self._legacy.prepare(ctx.model.net)
   +            self.is_prepared = True
   +
   +    def on_train_end(self, ctx) -> None:
   +        if self.is_prepared and not self.is_converted:
   +            self._legacy.convert(ctx.model.net)
   +            self.is_converted = True
   +
   +
   +def _qat_fit(callback: QATLifecycleCallback):
   +    torch.manual_seed(0)
   +    model = _make_model(hidden_dims=[64, 64])
   +    run = model.train(
   +        params=NNTrainParams(
   +            n_epochs=1,
   +            train_loader=DataLoader(_make_loader(n=32, seed=0).dataset, batch_size=16),
   +            optim=NNOptimParams(name=Optims.SGD, max_lr=1e-2, momentum=0.0, weight_decay=0.0),
   +            overwrite_existing=True,
   +        ),
   +        callbacks=[callback],
   +        train_step_fn=qat_train_step_factory(),
   +        salt=type(callback).__name__,
   +    )
   +    return model, run
   +
   +
   +def _layout(net: torch.nn.Module) -> dict[str, tuple[type, torch.dtype, tuple[int, ...]]]:
   +    return {key: (type(value), value.dtype, tuple(value.shape)) for key, value in net.state_dict().items()}
   +
   +
   +def test_a_checkpoint_converted_by_the_legacy_quantizer_still_loads(tmp_path, monkeypatch):
   +    """FEAT-199: a LAST checkpoint converted by Int8DynActInt4WeightQATQuantizer
   +    reloads through from_checkpoint and from_pretrained with the outputs it
   +    had, and holds the very keys, dtypes and shapes a QATConfig run writes."""
   +    from nnx.nn.enum.checkpoints import Checkpoints
   +    from nnx.nn.params.nn_checkpoint import NNCheckpoint, NNCheckpointTransform
   +
   +    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
   +    monkeypatch.chdir(tmp_path)
   +    legacy, run = _qat_fit(_LegacyQuantizerQAT())
   +    current, _ = _qat_fit(QATLifecycleCallback())
   +    assert _layout(legacy.net) == _layout(current.net)
   +    checkpoint = NNCheckpoint.load(run=run.id, type=Checkpoints.LAST)
   +    assert checkpoint is not None
   +    assert checkpoint.transforms == (
   +        NNCheckpointTransform(name="torchao_qat", version=1, options={"qat_config": "8da4w", "groupsize": 32}),
   +    )
   +    legacy.save_pretrained(str(tmp_path / "hub"))
   +    probe = torch.randn(4, 32, generator=torch.Generator().manual_seed(1))
   +    legacy.net.eval()
   +    with torch.no_grad():
   +        expected = legacy.net(probe)
   +    for reloaded in (NNModel.from_checkpoint(checkpoint), NNModel.from_pretrained(str(tmp_path / "hub"))):
   +        reloaded.net.eval()
   +        with torch.no_grad():
   +            assert torch.equal(reloaded.net(probe), expected)
   +
   +
   +def test_the_converted_net_equals_the_legacy_quantizers(tiny_model):
   +    """FEAT-199: QATConfig plus the plain-tensor storage gives the converted
   +    net the legacy quantizer gave, bit for bit, with plain tensors only."""
   +    import copy
   +
   +    class _Ctx:
   +        def __init__(self, model):
   +            self.model = model
   +
   +    legacy = copy.deepcopy(tiny_model)
   +    callback = _LegacyQuantizerQAT()
   +    callback.on_train_begin(_Ctx(legacy))
   +    callback.on_train_end(_Ctx(legacy))
   +    current = QATLifecycleCallback()
   +    current.on_train_begin(_Ctx(tiny_model))
   +    current.on_train_end(_Ctx(tiny_model))
   +    assert _layout(tiny_model.net) == _layout(legacy.net)
   +    for key, value in tiny_model.net.state_dict().items():
   +        assert type(value) is torch.Tensor and torch.equal(value, legacy.net.state_dict()[key]), key
   +    probe = torch.randn(8, 32, generator=torch.Generator().manual_seed(2))
   +    with torch.no_grad():
   +        assert torch.equal(tiny_model.net(probe), legacy.net(probe))
   +
   +
   +def test_qat_refuses_a_torchao_older_than_the_floor(monkeypatch):
   +    """FEAT-199: QATConfig needs torchao 0.17; an older install is named."""
   +    import torchao
   +
   +    monkeypatch.setattr(torchao, "__version__", "0.16.0")
   +    for build in (QATLifecycleCallback, qat_train_step_factory):
   +        with pytest.raises(ImportError, match=r"QAT needs torchao>=0\.17 \(QATConfig\), found 0\.16\.0"):
   +            build()
   ```

4. **`examples/15_qat_classifier.py`.** Stop naming the legacy quantizer:

   ```diff
   --- a/examples/15_qat_classifier.py
   +++ b/examples/15_qat_classifier.py
   @@ -18,8 +18,9 @@
         — ``NNModel.train`` re-saves it after ``on_train_end`` fires, so
         the on-disk state carries the int4 scales/zeros, not the pre-convert
         FP32 tensors. ``NNModel.from_checkpoint`` reloads it: the checkpoint
   -     records the ``torchao_qat`` transform, and the loader replays the
   -     same prepare→convert before it loads the quantized state dict,
   +     records the ``torchao_qat`` transform, and the loader rebuilds the
   +     converted layers (empty ``Int8DynActInt4WeightLinear`` modules) before
   +     it loads the quantized state dict,
         and ``check_reload`` asserts that the reloaded model gives the
         converted model's validation logits. Accuracy alone could not show
         a broken reload: a corrupted checkpoint can keep every prediction.
   @@ -208,7 +209,7 @@
    
        callback = QATLifecycleCallback(qat_config="8da4w")
        step_fn = qat_train_step_factory(qat_config="8da4w")
   -    print("QATLifecycleCallback initialized; quantizer = Int8DynActInt4WeightQATQuantizer")
   +    print(f"QATLifecycleCallback initialized; base config = {type(callback.base_config).__name__}")
        print("qat_train_step_factory returned the default supervised step")
        print("(QAT integration happens via the callback's on_train_begin/end hooks).\n")
    
   @@ -244,9 +245,10 @@
        # ---- Checkpoint round-trip. The LAST checkpoint is re-saved AFTER
        # ``on_train_end`` runs, so it holds the CONVERTED weights — the int4
        # scales/zeros are on disk, not the pre-convert FP32 tensors. A fresh
   -    # net must go through the same prepare→convert (with the same
   +    # net must first get the same converted layers (with the same
        # groupsize — the scales/zeros shapes depend on it) before it can
   -    # absorb the quantized state dict.
   +    # absorb the quantized state dict; from_checkpoint does that from the
   +    # recorded torchao_qat transform.
        print("\n" + "=" * 60)
        print("Phase 5: checkpoint round-trip (quantized state persists)")
        print("=" * 60)
   ```

5. **`docs/concepts.md`**, the `nnx.quantize` paragraph. Replace [L2430](https://github.com/thekaveh/NNx/blob/747ac31/docs/concepts.md#L2430):

   ```markdown
   - The QAT path is a paradigm-style `TrainStepFn` factory that fake-quants during training and converts on commit.
   ```

   with:

   ```markdown
   - The QAT path is a paradigm-style `TrainStepFn` factory that fake-quants during training and converts on commit. It runs torchao's `QATConfig` around `Int8DynamicActivationIntxWeightConfig(weight_dtype=torch.int4, weight_granularity=PerGroup(groupsize))` and needs torchao 0.17 or later. Each converted layer is a torchao `Int8DynActInt4WeightLinear` holding plain tensors, so a converted model saves to safetensors and the Hub.
   ```

   Replace [L2437](https://github.com/thekaveh/NNx/blob/747ac31/docs/concepts.md#L2437):

   ```markdown
   - A converted `LAST` checkpoint records its `qat_config` and `groupsize`. The ordinary `NNModel.from_checkpoint()` path therefore reconstructs quantized inference without consumer-side prepare/convert calls. Legacy converted checkpoints without that recipe fail with a targeted migration error.
   ```

   with:

   ```markdown
   - A converted `LAST` checkpoint records its `qat_config` and `groupsize`. The ordinary `NNModel.from_checkpoint()` path therefore rebuilds the converted layers, empty, and loads the saved tensors into them, without consumer-side prepare/convert calls. A checkpoint converted by an earlier release (torchao's `Int8DynActInt4WeightQATQuantizer`) holds the same tensors under the same keys and loads the same way. Legacy converted checkpoints without that recipe fail with a targeted migration error.
   ```

6. **`docs/external-contracts.md`**, the Quantization row ([L29](https://github.com/thekaveh/NNx/blob/747ac31/docs/external-contracts.md#L29)). Replace the third cell `PTQ INT8 and QAT 8da4w quantizer APIs` with:

   ```markdown
   PTQ INT8; QAT 8da4w through `QATConfig` with `Int8DynamicActivationIntxWeightConfig`, stored as `Int8DynActInt4WeightLinear`
   ```

7. **Regenerate `docs/api.md`** (the callback's docstring is in it): `uv run python -m scripts.docs.build_api_reference`.

8. **`CHANGELOG.md`**, under `## [Unreleased]` → `### Changed`, add:

   ```markdown
   - **QAT runs on torchao's `QATConfig`.** `QATLifecycleCallback` prepares and converts with `QATConfig` around `Int8DynamicActivationIntxWeightConfig(weight_dtype=torch.int4, weight_granularity=PerGroup(groupsize))` instead of the legacy `Int8DynActInt4WeightQATQuantizer`, and no longer triggers torchao's `TorchAODType` deprecation warning. Between prepare and convert the swapped layers are `FakeQuantizedLinear`. The converted layers are still `Int8DynActInt4WeightLinear` with the same tensors, bit for bit, and the checkpoint transform stays `torchao_qat` version 1, so QAT checkpoints and Hub artifacts written by earlier releases load unchanged; the reload no longer runs a quantizer. The callback's `quantizer` attribute is replaced by `base_config`. QAT refuses a torchao older than 0.17 with `ImportError` naming the found version.
   ```

**Worker setup.** Branch from `develop` after FEAT-119 (#968) has merged. `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] The new and rewritten tests fail on `develop` before the change: `test_qat_lifecycle_callback_prepares_and_converts` (`no fake-quantized Linear found`) and `test_qat_refuses_a_torchao_older_than_the_floor` (`DID NOT RAISE ImportError`). Check: `uv run pytest tests/test_quantize_qat.py -q -k "floor or prepares_and_converts"`
- [ ] `test_a_checkpoint_converted_by_the_legacy_quantizer_still_loads` passes: the legacy `LAST` checkpoint records `("torchao_qat", 1)`, matches a new run's state-dict layout, and reloads through `from_checkpoint` and `from_pretrained` with outputs equal to the trained model's. Check: `uv run pytest tests/test_quantize_qat.py::test_a_checkpoint_converted_by_the_legacy_quantizer_still_loads -q`
- [ ] `test_the_converted_net_equals_the_legacy_quantizers` passes: every state-dict entry is a plain `torch.Tensor` equal to the legacy one, and the outputs are equal. Check: `uv run pytest tests/test_quantize_qat.py::test_the_converted_net_equals_the_legacy_quantizers -q`
- [ ] The whole QAT suite passes, and so do the suites that save, reload or refuse QAT models. Check: `uv run pytest tests/test_quantize_qat.py tests/test_train_end_checkpoint.py tests/test_hub_mixin.py tests/test_hub_load_preflight.py tests/test_checkpoint_safetensors.py tests/test_peft_dora.py tests/test_model_recipes.py tests/test_bundle_validation.py tests/test_compile_execution.py -q`
- [ ] The QAT tests pass on the floor release too. Check: `uv run --with "torchao==0.17.0" pytest tests/test_quantize_qat.py tests/test_train_end_checkpoint.py -q`
- [ ] Example 15 still runs, reloads with a max logit difference of 0 and passes its smoke tests. Check: `uv run pytest tests/test_examples_smoke.py -q -k "qat"`
- [ ] No code builds the legacy quantizer or reads `quantizer`. Check: `grep -rn "Int8DynActInt4WeightQATQuantizer(" src/ examples/` returns 0 lines and `grep -rn "_build_quantizer\|\.quantizer\b" src/ examples/ tests/` returns 0 lines
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] `docs/api.md` is regenerated and the docs build is clean. Check: `uv run python -m scripts.docs.build_docs --check`
- [ ] `CHANGELOG.md` has the `### Changed` bullet of step 8. Check: `grep -c "QAT runs on torchao's" CHANGELOG.md` prints `1`

## Evidence

| Location | What it shows |
|---|---|
| [quantize/qat.py L85-L111](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/quantize/qat.py#L85-L111) | `_build_quantizer`: the legacy quantizer and its hand-rolled import guard |
| [quantize/qat.py L245](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/quantize/qat.py#L245) | The factory validates through `_build_quantizer` |
| [quantize/qat.py L293-L304](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/quantize/qat.py#L293-L304) | The callback stores `self.quantizer` |
| [quantize/qat.py L306-L341](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/quantize/qat.py#L306-L341) | `on_train_begin`: refusals, `prepare`, the "prepared nothing" check |
| [quantize/qat.py L343-L373](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/quantize/qat.py#L343-L373) | `on_train_end`: rollback and `convert` |
| [nn/nn_model.py L1098-L1118](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L1098-L1118) | The checkpoint replay runs the quantizer on a fresh net |
| [nn/nn_model.py L4808-L4824](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L4808-L4824) | `save_pretrained` refuses tensor-subclass weights |
| [transforms.py L78](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L78) and [L619-L621](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L619-L621) | `QAT_TRANSFORM` and `_is_qat_conversion` |
| [_optional.py L30](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/_optional.py#L30) and [L44-L69](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/_optional.py#L44-L69) | torchao's extra and `require`'s message |
| [pyproject.toml L157](https://github.com/thekaveh/NNx/blob/747ac31/pyproject.toml#L157) | The `quantize` extra's torchao floor |
| [tests/test_quantize_qat.py L196-L203](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_quantize_qat.py#L196-L203) | The assertion that names the legacy prepared layer |
| [tests/test_hub_mixin.py L681-L708](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_hub_mixin.py#L681-L708) | Converted QAT models save to and reload from the Hub today |
| [tests/test_train_end_checkpoint.py L213-L285](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_train_end_checkpoint.py#L213-L285) | The `LAST` checkpoint keys and transform a QAT run writes |
| [examples/15_qat_classifier.py L211](https://github.com/thekaveh/NNx/blob/747ac31/examples/15_qat_classifier.py#L211) | The example prints the legacy quantizer's name |
| [nnx_mapping_posttraining_b.md L942-L954](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_b.md#L942-L954) | PB QR-7: the migration and its verified prepare/convert types |
| [libraries_specialized_infra.md L67](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/libraries_specialized_infra.md#L67) and [L381](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/libraries_specialized_infra.md#L381) | LS: `QATConfig` is the recommended entry point; the quantizer is legacy |
| [torchao 0.18.0 wheel](https://files.pythonhosted.org/packages/c4/4d/485477bb8f05bd501016059c6d8abd742f830cb1b24ab7704e086c7cc35a/torchao-0.18.0-py3-none-any.whl) | `qat/api.py` L41-L75 (`QATConfig`), `qat/fake_quantize_config.py` L439-L460 (8da4w inference), `qat/linear.py` L184-L300 (legacy quantizer), `linear_quant_modules.py` L388 (`Int8DynActInt4WeightLinear`) |
| [roadmap report](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md) | The roadmap study |

## Scope

**In:** `QATConfig` prepare and convert; plain-tensor storage of the converted layers; a replay that runs no quantizer; the torchao floor check; tests; example 15; docs; CHANGELOG.

**Out:**
- More recipes (`"4w"` with `Int4WeightOnlyConfig`, `"8da8w"`) and a config-generic `QuantSpec` (PB QR-7, LS opportunity 5). Each needs its own stored layout and transform options; no plan ticket covers them yet.
- Bumping `QAT_TRANSFORM` to version 2, which PB QR-7 proposes. The stored tensors do not change, so version 1 stays correct and older NNx releases keep loading new checkpoints.
- PB QR-7's `QATLifecycleCallback(export="quantized_linear")`, converting into FEAT-195's `QuantizedLinear`. When torchao drops `Int8DynActInt4WeightLinear`, that container is the place to move the stored layers to.
- Routing the PTQ and 2:4 torchao imports through `require`: #885 (FIX-128).

## Dependencies

**Blocked by:** FEAT-119 (#968) (see History: it renames the `qat.py` helpers this ticket's patches use).
**Blocks:** none.
**Related:** #885 (FIX-128, open; same import guard, compatible), #957 (FEAT-108, open), #924 (FEAT-075, open), #944 (FEAT-095, open), #968 (FEAT-119, open), #1136 (FIX-151, open), #113, #87, #509, #940, #526.
