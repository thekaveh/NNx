---
id: FEAT-194
title: "[FEAT-194] Add nnx.capture for activation statistics over named modules"
labels: ["enhancement", "area: model-transforms", "priority: P2", "roadmap: 2026-12-03"]
sources: ["PB Q14 P-CALIB-CAPTURE", "PB Q3", "GB P-CALIB-CAPTURE", "code/post_b/09_gptq.py", "code/post_b/14_wanda.py"]
depends_on: []
related_issues: [906, 1142]
status: READY
---

**Category:** Model transforms · **Priority:** P2 · **Size:** M · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-194: Add a module `nnx.capture` with one function, `capture(model, data, targets=("blocks.*",), stats=("inputs", "input_sq_sum", "hessian"), max_batches=None)`. It runs calibration batches through a model and returns, for every matched `nn.Linear`, the inputs that entered it and their streaming statistics: the per-channel sum of squares (Wanda) and the Hessian `2XᵀX/n` (GPTQ, SparseGPT). Hooks are always removed and training modes always restored. GPTQ (FEAT-197) and Wanda (FEAT-198) build on it.

## Context

**What happens today.** NNx has no way to collect what enters a layer over a calibration set. Every calibration-based method in the roadmap study wrote its own forward hooks. GPTQ ([`code/post_b/09_gptq.py` L191-L205](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_b/09_gptq.py#L191-L205)):

```python
def capture_hessians(net, forward, targets):
    stats, hooks = {}, []
    for name, mod in targets:
        stats[name] = [torch.zeros(mod.in_features, mod.in_features), 0]
        def hook(m, inp, out, name=name):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
            s = stats[name]; s[0] += 2 * x.T @ x; s[1] += x.shape[0]
        hooks.append(mod.register_forward_hook(hook))
    try:
        with torch.no_grad():
            forward()
    finally:
        for h in hooks:
            h.remove()
    return {n: s[0] / s[1] for n, s in stats.items()}
```

Wanda ([`code/post_b/14_wanda.py` L109-L119](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_b/14_wanda.py#L109-L119)) has a second hook class, `InputNormStat`, which accumulates the mean squared input per channel. The study counted 12–31 lines of such glue per method, with the same idea each time (PB Q3).

NNx's existing hooks do not aggregate. `nnx.viz.activation_map` captures one output for a plot. The name `nnx.calibration` is taken: it is probability calibration (`src/nnx/calibration.py`, temperature scaling), so the new module is `nnx.capture` (plan conflict 11).

**Why it matters.** GPTQ (FEAT-197) needs each Linear's Hessian, Wanda (FEAT-198) needs each input channel's norm, and the study's GB section uses raw inputs to train sparse autoencoders. One tested helper replaces per-method hooks that would each have to get hook removal, eval mode, `no_grad`, device placement and batch unpacking right.

**History.**
- #906 (FIX-149) made the pruning selection match a Linear on every registration path (`_matched_linears`, [`src/nnx/prune/_select.py` L24-L36](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/prune/_select.py#L24-L36)): "a Linear shared by two names is selected through either and pruned once". `capture` reuses that function, so it selects exactly what `magnitude_prune` selects.
- #1142 (FIX-157, open) only rewrites the `nnx.prune` package docstring. It does not touch `_select.py`.
- No board issue covers activation capture.

**Background for the worker.**
- *Forward pre-hook*: `module.register_forward_pre_hook(fn)` makes PyTorch call `fn(module, args)` before every `module.forward(*args)`. It returns a handle whose `.remove()` unregisters it. For an `nn.Linear`, `args[0]` is the input `X` of shape `(..., in_features)`.
- *Rows*: a Linear applies the same weight to every position, so a `(batch, seq, in)` input is `batch·seq` independent rows. `capture` flattens every leading axis: `x.reshape(-1, in_features)`.
- *GPTQ Hessian*: GPTQ (Frantar et al., "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers", 2022, arXiv:2210.17323) quantizes a layer's weight `W` to minimise `‖XWᵀ − XŴᵀ‖²` over calibration rows `X`. The Hessian of that error is `H = 2XᵀX/n` (`in × in`), and GPTQ needs only `H`, not `X`. SparseGPT (Frantar & Alistarh, 2023, arXiv:2301.00774) uses the same `H`.
- *Wanda input norm*: Wanda (Sun et al., "A Simple and Effective Pruning Approach for Large Language Models", 2023, arXiv:2306.11695) scores weight `W[i, j]` by `|W[i, j]| · ‖X[:, j]‖₂`, the column norm of the input over all calibration rows. `input_sq_sum[j] = Σ_rows x[j]²` is that norm squared. The script's `InputNormStat` keeps a running mean instead of a sum. That rescales every column by the same positive factor, so Wanda's ranking within a row does not change.
- *Streaming reduction*: `input_sq_sum` and `hessian` are added to batch by batch, so their memory does not grow with the data. Only `"inputs"` keeps every row.
- *Training modes*: `_capture_training_modes(net)` / `_restore_training_modes(modes)` (`src/nnx/utils.py` L30-L51) snapshot and restore every submodule's `training` flag exactly, including mixed train/eval trees. `NNModel.predict` uses the same pair.
- *How an `NNModel` reads a batch*: `NNModel._split_inference_batch(batch)` ([`nn/nn_model.py` L6526-L6540](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L6526-L6540)) returns `(args, kwargs, target)`. It handles a bare tensor, a 1-tuple, a supervised `(X, y)` tuple (through the net's `unpack_batch`) and a model's `batch_adapter`. `_to_device(value, device)` ([L2672-L2676](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L2672-L2676)) moves anything with `.to`.
- *Block-sequential calibration*: GPTQ, SparseGPT and Wanda calibrate block `b` on the outputs of the blocks before it after those blocks were already quantized or pruned. With `capture`, a method calls it once per block with `targets=f"blocks.{b}.*"` and re-runs the full forward each time (PB Q3 "Gaps": fine for small models; caching block inputs is a later follow-up).

**Proposal.**

1. **New file `src/nnx/capture.py`**, with exactly this content:

   ```python
   """Activation statistics over named Linears: :func:`capture`.

   Weight-quantization and pruning methods that use calibration data (GPTQ,
   SparseGPT, Wanda, AWQ) all start the same way: run a few batches through the
   model and record what enters each targeted ``nn.Linear``. :func:`capture`
   does that once for every method. It hooks every ``nn.Linear`` of the net one
   of whose dotted paths matches ``targets`` (fnmatch globs, the selection
   ``nnx.prune.magnitude_prune`` uses), runs ``data`` through the net in eval
   mode under ``no_grad``, and returns, per Linear, an :class:`InputStats` with
   the statistics asked for:

   - ``"inputs"``: every input row, ``(n_rows, in_features)`` float32 on the CPU
     (leading axes such as batch and sequence are flattened into rows);
   - ``"input_sq_sum"``: the per-channel sum of squares ``sum_rows x**2``,
     ``(in_features,)`` float32 on the Linear's device (Wanda's input norm,
     squared);
   - ``"hessian"``: ``2 X^T X / n_rows``, ``(in_features, in_features)`` float32
     on the Linear's device (the GPTQ / SparseGPT Hessian of the layer-wise
     squared error).

   ``input_sq_sum`` and ``hessian`` are reduced batch by batch, so only
   ``"inputs"`` grows with the data. Every hook is removed and every
   submodule's training mode is restored when the call returns or raises. A
   block-sequential method (block ``b`` calibrated on the outputs of the
   already-modified blocks before it) calls :func:`capture` once per block with
   that block's pattern.
   """

   from __future__ import annotations

   from collections.abc import Iterable, Iterator, Sequence
   from dataclasses import dataclass
   from typing import TYPE_CHECKING, Any, Optional, Union

   import torch
   from torch import nn

   from ._validation import require_count
   from .prune._select import _matched_linears
   from .utils import _capture_training_modes, _restore_training_modes

   if TYPE_CHECKING:
       from .nn.nn_model import NNModel

   __all__ = ["STATS", "InputStats", "capture"]

   STATS = ("inputs", "input_sq_sum", "hessian")
   """The statistic names :func:`capture` accepts."""

   _OWNER = "nnx.capture.capture"


   @dataclass(frozen=True)
   class InputStats:
       """What :func:`capture` recorded for one ``nn.Linear``: the number of
       input rows it saw, and each requested statistic (``None`` when not
       requested)."""

       n_rows: int
       inputs: Optional[torch.Tensor] = None
       input_sq_sum: Optional[torch.Tensor] = None
       hessian: Optional[torch.Tensor] = None


   class _Accumulator:
       """The running sums of one Linear, fed by its forward pre-hook."""

       def __init__(self, path: str, linear: nn.Linear, stats: tuple[str, ...]) -> None:
           self.path, self.n_rows, self.batch = path, 0, 0
           device, width = linear.weight.device, linear.in_features
           self.rows: Optional[list[torch.Tensor]] = [] if "inputs" in stats else None
           self.sq_sum = torch.zeros(width, device=device) if "input_sq_sum" in stats else None
           self.gram = torch.zeros(width, width, device=device) if "hessian" in stats else None

       def __call__(self, module: nn.Module, args: tuple[Any, ...]) -> None:
           x = args[0].detach()
           x = x.reshape(-1, x.shape[-1]).to(dtype=torch.float32)
           if not bool(torch.isfinite(x).all()):
               raise ValueError(f"{_OWNER}: the input of {self.path} in batch {self.batch} is not finite (NaN or inf)")
           self.n_rows += x.shape[0]
           if self.rows is not None:
               self.rows.append(x.to(device="cpu", copy=True))
           if self.sq_sum is not None:
               self.sq_sum += x.pow(2).sum(0)
           if self.gram is not None:
               self.gram += 2 * x.T @ x

       def result(self) -> InputStats:
           return InputStats(
               n_rows=self.n_rows,
               inputs=None if self.rows is None else torch.cat(self.rows),
               input_sq_sum=self.sq_sum,
               hessian=None if self.gram is None else self.gram / self.n_rows,
           )


   def _batches(data: Any) -> Iterator[Any]:
       if isinstance(data, torch.Tensor):
           yield data
           return
       if not isinstance(data, Iterable) or isinstance(data, (str, bytes)):
           raise TypeError(
               f"{_OWNER} takes a tensor (one batch) or an iterable of batches (a DataLoader), got {type(data).__name__}"
           )
       yield from data


   def _module_call(net: nn.Module, batch: Any) -> tuple[tuple[Any, ...], dict[str, Any]]:
       """How a bare ``nn.Module`` reads a batch: a tensor is the input; a tuple
       or list is ``(inputs, targets, ...)`` and its first item is the input."""
       if isinstance(batch, (tuple, list)) and batch and isinstance(batch[0], torch.Tensor):
           batch = batch[0]
       if not isinstance(batch, torch.Tensor):
           raise TypeError(
               f"{_OWNER}: a bare nn.Module takes tensor batches or (inputs, targets) tuples, got "
               f"{type(batch).__name__}; wrap the module in an NNModel with a batch adapter for other batches"
           )
       device = next((p.device for p in net.parameters()), None)
       return ((batch if device is None else batch.to(device)),), {}


   def capture(
       model: Union[NNModel, nn.Module],
       data: Any,
       targets: Union[str, Sequence[str]] = ("blocks.*",),
       stats: Sequence[str] = STATS,
       max_batches: Optional[int] = None,
   ) -> dict[str, InputStats]:
       """Record the inputs of every matched ``nn.Linear`` over calibration data.

       Args:
           model: an :class:`~nnx.NNModel` (its ``net`` runs; each batch is read
               as :meth:`~nnx.NNModel.predict` reads a loader batch and moved to
               ``model.device``) or a bare ``nn.Module`` (a tensor batch is the
               input; an ``(inputs, targets, ...)`` tuple's first item is; it
               moves to the device of the module's first parameter).
           data: one input batch as a tensor, or an iterable of batches (a
               ``DataLoader``). Targets in a batch are ignored.
           targets: fnmatch globs against the dotted paths of ``model.net``;
               one string is one glob. Every ``nn.Linear`` (subclasses
               included) one of whose registration paths matches is hooked,
               once. The default selects every Linear under ``blocks``
               (``TransformerNN``'s and ``ViTNN``'s blocks).
           stats: which statistics to record, a non-empty subset of
               :data:`STATS`; see the module docstring.
           max_batches: stop after this many batches; ``None`` reads all of
               ``data``.

       Returns:
           ``{path: InputStats}`` in registration order.

       Raises:
           TypeError: ``model`` is neither an ``NNModel`` nor an ``nn.Module``;
               ``data`` is not a tensor or an iterable; ``targets`` or
               ``stats`` holds a non-string; a bare module gets a batch that is
               not a tensor or an ``(inputs, ...)`` tuple.
           ValueError: an unknown, repeated or empty ``stats``; no Linear
               matches ``targets``; ``max_batches`` is not an integer ``>= 1``;
               ``data`` holds no batch; a matched Linear never ran in the
               forward; an input is not finite (the message names the Linear
               and the batch index).
       """
       from .nn.nn_model import NNModel, _to_device

       if isinstance(model, NNModel):
           net = model.net
       elif isinstance(model, nn.Module):
           net = model
       else:
           raise TypeError(f"{_OWNER} takes an NNModel or an nn.Module, got {type(model).__name__}")
       patterns = (targets,) if isinstance(targets, str) else tuple(targets)
       if not patterns or not all(isinstance(pattern, str) for pattern in patterns):
           raise TypeError(f"{_OWNER}: targets must be a glob string or a non-empty sequence of them, got {targets!r}")
       wanted = (stats,) if isinstance(stats, str) else tuple(stats)
       if not all(isinstance(name, str) for name in wanted):
           raise TypeError(f"{_OWNER}: stats must be names from {list(STATS)}, got {stats!r}")
       unknown = [name for name in wanted if name not in STATS]
       if unknown or not wanted or len(set(wanted)) != len(wanted):
           raise ValueError(f"{_OWNER}: stats must be distinct names from {list(STATS)}, got {list(wanted)}")
       if max_batches is not None:
           max_batches = require_count(max_batches, "max_batches", owner=_OWNER, minimum=1)
       matched = _matched_linears(net, patterns)
       if not matched:
           raise ValueError(f"{_OWNER}: no nn.Linear of the net matches {list(patterns)}")

       accumulators = [_Accumulator(path, linear, wanted) for path, linear in matched]
       modes = _capture_training_modes(net)
       handles = [linear.register_forward_pre_hook(acc) for (_, linear), acc in zip(matched, accumulators, strict=True)]
       seen = 0
       try:
           net.eval()
           with torch.no_grad():
               for index, batch in enumerate(_batches(data)):
                   if max_batches is not None and index >= max_batches:
                       break
                   for acc in accumulators:
                       acc.batch = index
                   if isinstance(model, NNModel):
                       args, kwargs, _ = model._split_inference_batch(batch)
                       args = tuple(_to_device(value, model.device) for value in args)
                       kwargs = {name: _to_device(value, model.device) for name, value in kwargs.items()}
                   else:
                       args, kwargs = _module_call(net, batch)
                   net(*args, **kwargs)
                   seen += 1
       finally:
           for handle in handles:
               handle.remove()
           _restore_training_modes(modes)
       if seen == 0:
           raise ValueError(f"{_OWNER}: data held no batch")
       idle = [acc.path for acc in accumulators if acc.n_rows == 0]
       if idle:
           raise ValueError(
               f"{_OWNER}: {idle} never ran in the forward, so they have no statistics; leave them out of targets"
           )
       return {acc.path: acc.result() for acc in accumulators}
   ```

   Notes on the code:
   - `capture` hooks with a forward *pre*-hook, so the recorded input is what the Linear received, before it runs.
   - The statistics stay on the Linear's device (`linear.weight.device`), so a GPU caller gets GPU tensors for GPTQ. `inputs` moves to the CPU, because it grows with the data.
   - Every input is converted to float32 before it is accumulated, as the study's scripts do (`.float()`). A float16 or bfloat16 model therefore gets float32 statistics.
   - A raised error (a non-finite input) propagates out of the forward, and the `finally` block still removes every hook and restores the modes.
   - The net runs as `net(*args, **kwargs)`, not through `NNModel._net_forward`, so a compile or DDP session is not involved.

2. **`src/nnx/__init__.py`**: add `capture,` to the `from . import (...)` list after `calibration,` (L35). In `__all__`, after `"calibration",` (L469), add:

   ```python
       # Activation statistics over named Linears (FEAT-194)
       "capture",
   ```

   `nnx.capture` is the module, as `nnx.calibration` is. Do not re-export the `capture` function at top level, because it would shadow the module.

3. **New test file `tests/test_capture.py`**, with exactly this content:

   ```python
   """FEAT-194: nnx.capture.capture records the inputs of named Linears."""

   from __future__ import annotations

   import pytest
   import torch
   from torch import nn
   from torch.utils.data import DataLoader, TensorDataset

   import nnx
   from nnx import Activations, Devices, Losses, Nets, NNModel, NNModelParams, NNParams, NNTransformerParams
   from nnx.capture import STATS, InputStats, capture
   from nnx.prune._select import _matched_linears


   def _mlp() -> NNModel:
       torch.manual_seed(0)
       return NNModel(
           net_params=NNParams(
               input_dim=6, output_dim=3, hidden_dims=[8, 5], dropout_prob=0.0, activation=Activations.RELU
           ),
           params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
       )


   def _lm() -> NNModel:
       torch.manual_seed(0)
       return NNModel(
           net_params=NNTransformerParams(
               input_dim=32,
               output_dim=32,
               vocab_size=32,
               n_layers=2,
               d_model=16,
               n_heads=2,
               max_seq_len=8,
               hidden_dims=None,
               dropout_prob=0.0,
           ),
           params=NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
       )


   def _inputs(n: int = 40) -> torch.Tensor:
       return torch.randn(n, 6, generator=torch.Generator().manual_seed(1))


   def test_capture_is_a_public_module():
       assert nnx.capture.capture is capture and "capture" in nnx.__all__
       assert STATS == ("inputs", "input_sq_sum", "hessian")


   def test_statistics_equal_the_hand_computed_ones():
       model, X = _mlp(), _inputs()
       out = capture(model, X, targets="layers.0")
       assert list(out) == ["layers.0"]
       got = out["layers.0"]
       assert isinstance(got, InputStats) and got.n_rows == 40
       assert torch.equal(got.inputs, X)
       torch.testing.assert_close(got.input_sq_sum, X.pow(2).sum(0))
       torch.testing.assert_close(got.hessian, 2 * X.T @ X / 40)


   def test_a_loader_is_reduced_batch_by_batch_and_max_batches_stops_it():
       model, X = _mlp(), _inputs()
       loader = DataLoader(TensorDataset(X, torch.zeros(40, dtype=torch.long)), batch_size=16)
       whole = capture(model, X, targets=("layers.*",), stats=("hessian", "input_sq_sum"))
       streamed = capture(model, loader, targets=("layers.*",), stats=("hessian", "input_sq_sum"))
       for path in whole:
           assert streamed[path].inputs is None and streamed[path].n_rows == 40
           torch.testing.assert_close(streamed[path].hessian, whole[path].hessian)
           torch.testing.assert_close(streamed[path].input_sq_sum, whole[path].input_sq_sum)
       assert capture(model, loader, targets="layers.0", stats=("inputs",), max_batches=2)["layers.0"].n_rows == 32


   def test_a_later_layer_sees_what_the_net_feeds_it():
       model, X = _mlp(), _inputs()
       seen = []
       handle = model.net.get_submodule("layers.1").register_forward_pre_hook(lambda m, a: seen.append(a[0].clone()))
       model.net.eval()
       with torch.no_grad():
           model.net(X)
       handle.remove()
       torch.testing.assert_close(capture(model, X, targets="layers.1", stats=("inputs",))["layers.1"].inputs, seen[0])


   def test_transformer_rows_are_tokens_and_qkv_sees_norm1():
       model = _lm()
       ids = torch.randint(0, 32, (3, 8), generator=torch.Generator().manual_seed(2))
       out = capture(model, ids, stats=("inputs",))
       assert "lm_head" not in out and "blocks.0.attn.w_qkv" in out
       normed = []
       handle = model.net.get_submodule("blocks.0.norm1").register_forward_hook(lambda m, a, o: normed.append(o))
       with torch.no_grad():
           model.net.eval()
           model.net(ids)
       handle.remove()
       assert out["blocks.0.attn.w_qkv"].n_rows == 24
       torch.testing.assert_close(out["blocks.0.attn.w_qkv"].inputs, normed[0].reshape(24, 16))


   def test_the_selection_is_magnitude_prunes():
       model = _lm()
       ids = torch.randint(0, 32, (2, 8))
       assert list(capture(model, ids, targets="blocks.1.*", stats=("input_sq_sum",))) == [
           path for path, _ in _matched_linears(model.net, ("blocks.1.*",))
       ]


   def test_hooks_are_removed_and_modes_restored_even_on_error():
       model, X = _mlp(), _inputs()
       model.net.train()
       model.net.get_submodule("layers.1").eval()
       bad = X.clone()
       bad[3, 2] = float("nan")
       with pytest.raises(ValueError, match=r"the input of layers\.0 in batch 0 is not finite"):
           capture(model, bad, targets="layers.*")
       assert all(not m._forward_pre_hooks for m in model.net.modules())
       assert model.net.training and not model.net.get_submodule("layers.1").training
       capture(model, X, targets="layers.*")
       assert all(not m._forward_pre_hooks for m in model.net.modules())
       assert model.net.training and not model.net.get_submodule("layers.1").training


   def test_a_bare_module_takes_tensors_and_input_target_tuples():
       net = nn.Sequential(nn.Linear(6, 4), nn.ReLU(), nn.Linear(4, 2))
       X = _inputs()
       by_tensor = capture(net, X, targets="*", stats=("hessian",))
       by_tuple = capture(net, [(X, torch.zeros(40))], targets="*", stats=("hessian",))
       assert list(by_tensor) == ["0", "2"]
       torch.testing.assert_close(by_tensor["2"].hessian, by_tuple["2"].hessian)
       with pytest.raises(TypeError, match="a bare nn.Module takes tensor batches"):
           capture(net, [{"x": X}], targets="*")


   @pytest.mark.parametrize(
       ("kwargs", "error", "match"),
       [
           ({"stats": ("hessians",)}, ValueError, "stats must be distinct names"),
           ({"stats": ()}, ValueError, "stats must be distinct names"),
           ({"stats": ("inputs", "inputs")}, ValueError, "stats must be distinct names"),
           ({"targets": ("blocks.*",)}, ValueError, r"no nn.Linear of the net matches \['blocks.\*'\]"),
           ({"targets": (1,)}, TypeError, "targets must be a glob string"),
           ({"max_batches": 0}, ValueError, "requires max_batches >= 1, got 0"),
           ({"max_batches": 1.0}, ValueError, "requires max_batches to be an integer"),
           ({"data": []}, ValueError, "data held no batch"),
           ({"data": 3}, TypeError, "takes a tensor"),
           ({"model": "net"}, TypeError, "takes an NNModel or an nn.Module, got str"),
       ],
   )
   def test_refusals(kwargs, error, match):
       call = {"model": _mlp(), "data": _inputs(), "targets": "layers.*"} | kwargs
       with pytest.raises(error, match=match):
           capture(**call)


   def test_a_linear_the_forward_never_calls_is_refused():
       net = nn.ModuleDict({"used": nn.Linear(6, 2), "idle": nn.Linear(6, 2)})
       net.forward = lambda x: net["used"](x)  # type: ignore[method-assign]
       with pytest.raises(ValueError, match=r"\['idle'\] never ran in the forward"):
           capture(net, _inputs(), targets="*")
   ```

4. **`tests/test_public_api_exports.py`**: in `test_specialized_public_facades_are_available_from_top_level` (list starts L54), add `"capture",` after `"bundles",`.

5. **Docs.**
   1. `docs/concepts.md` §16: after the paragraph that starts "In either bake mode, `magnitude_prune` refuses every matched Linear whose `weight` is parametrized" (L2446) and before the `**nnx.surgery**` paragraph (L2448), add:

      "**`nnx.capture`** records what enters named Linears over calibration data, for methods that need it (GPTQ, SparseGPT, Wanda). `nnx.capture.capture(model, data, targets=("blocks.*",), stats=("inputs", "input_sq_sum", "hessian"), max_batches=None)` hooks every `nn.Linear` whose dotted path matches a glob in `targets` (the selection `magnitude_prune` uses). It runs `data` (one tensor batch, or a `DataLoader`) through the net in eval mode under `no_grad`, reading each batch as `predict` does. It returns `{path: InputStats}` with `n_rows` and the requested statistics: `inputs` (every input row, float32 on the CPU), `input_sq_sum` (per-channel `Σ x²`) and `hessian` (`2XᵀX / n_rows`). The last two stay on the layer's device. Only `inputs` grows with the data. Hooks are removed and training modes restored even when the call raises. A non-finite input, a Linear the forward never calls, and a glob that matches nothing are refused. For a block-sequential method, call it once per block (`targets="blocks.0.*"`, then `"blocks.1.*"`, …) after modifying the earlier blocks."
   2. `scripts/docs/api_reference_catalog.txt`: after the §12.1 entries (the last one is `@api nnx.quantize.qat.QATLifecycleCallback`, L931), add a blank line and:

      ```
      ### 12.2. Calibration capture (`nnx.capture`)

      Inputs and their streaming statistics for every matched `nn.Linear`, over calibration batches: the data GPTQ, SparseGPT and Wanda start from.

      @api nnx.capture.capture

      @api nnx.capture.InputStats
      ```
   3. Regenerate `docs/api.md` with `uv run python -m scripts.docs.build_api_reference`. `tests/test_docs_projection.py::test_canonical_api_reference_is_portable_and_covers_recent_public_signatures` asserts that `docs/api.md` equals the rendered catalog.

6. **CHANGELOG.md**, under `## [Unreleased]`, `### Added`: ``- **`nnx.capture`: calibration statistics over named Linears.** `nnx.capture.capture(model, data, targets, stats, max_batches)` runs calibration batches through a model and returns each matched `nn.Linear`'s input rows, per-channel sum of squares and `2XᵀX/n` Hessian, reduced batch by batch. Hooks are removed and training modes restored even on error.``

**Worker setup.** Branch from `develop`. `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] `tests/test_capture.py` exists with the content of step 3 (19 test items). It fails on `develop` before the change (`ModuleNotFoundError: nnx.capture`). Check: `uv run pytest tests/test_capture.py -q`
- [ ] `test_statistics_equal_the_hand_computed_ones`: for the first Linear of a FeedFwd net, `inputs` equals the data, `input_sq_sum` equals `X.pow(2).sum(0)`, and `hessian` equals `2 * X.T @ X / 40`. Check: `uv run pytest tests/test_capture.py::test_statistics_equal_the_hand_computed_ones -q`
- [ ] `test_a_loader_is_reduced_batch_by_batch_and_max_batches_stops_it`: three loader batches give the same `hessian` and `input_sq_sum` as one tensor batch; `max_batches=2` stops after 32 rows. Check: `uv run pytest tests/test_capture.py::test_a_loader_is_reduced_batch_by_batch_and_max_batches_stops_it -q`
- [ ] `test_transformer_rows_are_tokens_and_qkv_sees_norm1`: on a 2-block `TransformerNN`, the default targets skip `lm_head`, and `blocks.0.attn.w_qkv`'s 24 input rows equal `blocks.0.norm1`'s output flattened to `(24, 16)`. Check: `uv run pytest tests/test_capture.py::test_transformer_rows_are_tokens_and_qkv_sees_norm1 -q`
- [ ] `test_the_selection_is_magnitude_prunes`: the returned paths equal `_matched_linears(net, patterns)`. Check: `uv run pytest tests/test_capture.py::test_the_selection_is_magnitude_prunes -q`
- [ ] `test_hooks_are_removed_and_modes_restored_even_on_error`: after a refused non-finite input and after a successful call, no module has a forward pre-hook, and a mixed train/eval tree keeps its flags. Check: `uv run pytest tests/test_capture.py::test_hooks_are_removed_and_modes_restored_even_on_error -q`
- [ ] `test_refusals` (10 cases) and `test_a_linear_the_forward_never_calls_is_refused` raise the exact error types and messages of step 1. Check: `uv run pytest tests/test_capture.py -q -k "refus"`
- [ ] `nnx.capture` is public: `test_capture_is_a_public_module` and the facades list in `tests/test_public_api_exports.py`. Check: `uv run pytest tests/test_public_api_exports.py tests/test_imports.py -q`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] `docs/api.md` is regenerated and the docs build is clean. Check: `uv run python -m scripts.docs.build_docs --check`
- [ ] `CHANGELOG.md` has the `### Added` bullet of step 6. Check: `grep -c "nnx.capture" CHANGELOG.md`

## Evidence

| Location | What it shows |
|---|---|
| [prune/_select.py L13-L36](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/prune/_select.py#L13-L36) | `_patterns` and `_matched_linears`, the selection `capture` reuses |
| [utils.py L30-L51](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/utils.py#L30-L51) | `_capture_training_modes` / `_restore_training_modes` |
| [nn/nn_model.py L6526-L6540](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L6526-L6540) | `_split_inference_batch`, how `predict` reads a batch |
| [nn/nn_model.py L2672-L2676](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L2672-L2676) | `_to_device` |
| [_validation.py L140-L176](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/_validation.py#L140-L176) | `require_count`, the shared count check and its message |
| [__init__.py L31-L64](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/__init__.py#L31-L64) | The eager `from . import (...)` list (`calibration` at L35) |
| [__init__.py L468-L469](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/__init__.py#L468-L469) | `"calibration"` in `__all__`, the pattern to follow |
| [tests/test_public_api_exports.py L54-L94](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_public_api_exports.py#L54-L94) | The facade list a test pins |
| [nn/net/transformer_layers.py L320-L360](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_layers.py#L320-L360) | `TransformerBlock`: `norm1` feeds `attn` (`w_qkv`) |
| [code/post_b/09_gptq.py L191-L205](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_b/09_gptq.py#L191-L205) | The study's Hessian capture hook |
| [code/post_b/14_wanda.py L109-L119](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_b/14_wanda.py#L109-L119) | The study's Wanda input-norm hook |
| [nnx_mapping_posttraining_b.md L169-L208](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_b.md#L169-L208) | PB Q3: no capture idiom today; the name `nnx.capture` |
| [nnx_mapping_posttraining_b.md L831-L871](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_b.md#L831-L871) | PB P-CALIB-CAPTURE change list |
| [nnx_mapping_generative_b.md L1024-L1050](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_generative_b.md#L1024-L1050) | GB P-CALIB-CAPTURE (output capture for SAEs) |
| [roadmap report](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md) | The roadmap study |

## Scope

**In:** `nnx.capture` (`capture`, `InputStats`, `STATS`), its export, tests, the concepts paragraph, the API catalog entry, CHANGELOG.

**Out:**
- Capturing module *outputs* or non-Linear modules (GB's `capture_activations`, `output_index`, `flatten`, `to_disk`, `replace_output`). SAE training needs these, and no plan ticket covers them yet. A Linear's input already covers the residual stream entering a block's projections.
- A `blockwise(...)` iterator and caching block inputs between blocks (PB Q3 "Gaps"). FEAT-197 and FEAT-198 call `capture` once per block.
- PB's extra statistics `abs_mean`, `abs_max` and reservoir-sampled `rows` (AWQ, which has no plan ticket), and a `max_hessian_dim` guard.
- Moving `_matched_linears` out of `nnx.prune` into a shared module (PB suggested `src/nnx/_select.py`). `capture` imports it from `nnx.prune._select`.

## Dependencies

**Blocked by:** none.
**Blocks:** FEAT-197, FEAT-198.
**Related:** #906 (the selection rule), #1142 (FIX-157, open; `nnx.prune` docstring only).
