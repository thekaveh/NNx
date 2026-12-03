---
id: FEAT-147
title: "[FEAT-147] Rescale accumulated gradients with one foreach call"
labels: ["enhancement", "area: training", "priority: P2", "roadmap: 2026-12-03"]
sources: ["PERF §2(c) and §3 rank 12", "R: Measured hot spots and Ranked avenues rank 4"]
depends_on: []
related_issues: [576, 928]
status: READY
---

**Category:** Training · **Priority:** P2 · **Size:** M · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-147: Two places rescale gradients with one `mul_` per tensor in a Python loop: the default step's `_scale_gradients` (`nn_model.py` L1941), which runs at every committed update, and the update engine's `_assign_gradients` (`_update_engine.py` L421), which scales each loss term's buffer before summing. On a GPU each `mul_` is a separate kernel launch. Add one helper, `scale_in_place(tensors, factor)`, that multiplies all dense float32 and float64 tensors of one device and dtype with a single `torch._foreach_mul_`, keeps `mul_` for every other tensor, and does nothing when the factor is exactly 1. Use it in both places. Every updated weight stays bit-identical to today's.

## Context

**What happens today.**

`src/nnx/nn/nn_model.py` L1941-L1944:

```python
def _scale_gradients(module: torch.nn.Module, factor: float) -> None:
    for parameter in module.parameters():
        if parameter.grad is not None:
            parameter.grad.mul_(factor)
```

`default_train_step` calls it at every committed update (L3329-L3341): by `1 / W` (the window's loss denominator) when the loss is normalized, by `accumulate_grad_batches / cycle_size` for a short last window, and by the DDP world size factors. The default step back-propagates `loss × N` (`_loss_terms`, L1732) and rescales afterwards, so a one-batch window is scaled by `1 / N`, not by 1.

`src/nnx/_update_engine.py`, `UpdateEngine._assign_gradients` (L421-L451), for each parameter and each term of the window:

```python
                    scale = _term_scale(window.reduction, window.weight, window.denominator)
                    contribution = grad * scale if self._out_of_place else grad.mul_(scale)
```

so a window with T terms over P trained parameters launches up to T × P multiplies.

**Why it matters.** The roadmap study ([reports/NNx research and ecosystem roadmap.md](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md), "Ranked avenues" rank 4; [performance_avenues.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/performance_avenues.md) §2(c) and §3 rank 12) lists the rescale loop among the per-step costs a hand-written loop does not pay. Measured for this ticket at `747ac31` (CPU, torch 2.15, one rescale call): 6 tensors 29.2 → 25.8 µs; 30 tensors 181.4 → 143.7 µs. The larger gain is on GPU, where P launches become one per device and dtype; that was not measured.

**History.**
- #576 (FEAT-054) made the engine accumulate each term's gradients in place in per-term buffers and release them before the optimizer steps. It also added the out-of-place fallback (`self._out_of_place`) for buffers that may share memory or that autograd refuses. This ticket scales in place only where #576 already does (`not self._out_of_place`) and keeps the out-of-place products unchanged.
- Open #928 (FEAT-079) extracts helpers from `_train_impl` and states that tests patching `nn_model._scale_gradients` need no new target. This ticket keeps `_scale_gradients` as a function in `nn_model.py`, so `tests/ddp_scenarios.py` L1291-L1305 and `tests/test_precision_execution.py` L153-L168, which replace it, keep working.

**Correction to the plan.** The plan and the study say to skip the rescale "for one-batch windows" because its factor is 1. At `747ac31` a one-batch window is scaled by `1 / N` (above). A factor of exactly 1 happens for a summed engine term of weight 1, a DDP world of 1 with an additive loss, or a window with one valid target. `scale_in_place` returns early for exactly that factor, which matches `mul_(1.0)` bit for bit.

**Background for the worker.**
- *`torch._foreach_mul_(tensors, scalar)`* multiplies a list of tensors in place in one multi-tensor kernel per device and dtype (PyTorch's "foreach" ops; `torch.optim` and `clip_grad_norm_` use them). It exists at NNx's torch floor (2.4) and is not feature-detected. The list must be dense (strided) tensors; sparse gradients (`nn.Embedding(sparse=True)`) keep `mul_`.
- *Bit identity.* For float32 and float64, `_foreach_mul_` gives the same bits as one `mul_` per tensor; this ticket checked it on CPU, including NaN, inf, -0.0 and a denormal. For float16 and bfloat16 on CPU it does not: in a check for this ticket, `_foreach_mul_` by 1/3 rounded differently from `mul_`. So half and bfloat16 gradients keep `mul_`. NNx's mixed precision keeps parameters float32 in every mode (`src/nnx/precision.py` L20-L21), so nearly every gradient takes the foreach path.
- *Term scale.* `_term_scale(reduction, weight, denominator)` (L559-L565) is `weight / denominator` for a normalized term and `weight` for a summed one. Scaling all of a term's buffers first and then summing performs the same products and additions in the same order as today's per-parameter loop.

**Proposal.**

1. `src/nnx/_update_engine.py`: add the helper directly above `def gradients_finite` (L522):

   ```python
   # The dtypes whose ``torch._foreach_mul_`` products equal one ``mul_`` each,
   # bit for bit: on CPU, half and bfloat16 foreach round the scalar to the
   # tensor's dtype first, which ``mul_`` does not.
   _FOREACH_SCALE_DTYPES = (torch.float32, torch.float64)


   def scale_in_place(tensors: Iterable[torch.Tensor], factor: float) -> None:
       """Multiply each tensor by ``factor`` in place, with exactly the products
       one ``mul_`` each gives: one ``torch._foreach_mul_`` per device and dtype
       for dense float32 / float64 tensors, ``mul_`` for any other (FEAT-147).
       A factor of exactly 1 changes nothing, so nothing runs."""
       if factor == 1.0:
           return
       groups: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
       for tensor in tensors:
           if tensor.dtype in _FOREACH_SCALE_DTYPES and tensor.layout == torch.strided:
               groups.setdefault((tensor.device, tensor.dtype), []).append(tensor)
           else:
               tensor.mul_(factor)
       for group in groups.values():
           torch._foreach_mul_(group, factor)
   ```

   `Iterable` is already imported (L56). The helper raises nothing.

2. Same file, `UpdateEngine._assign_gradients` (L421-L451):
   - Replace the last docstring sentence "An out-of-place window sums out of place: its buffers may share memory, as ``torch.autograd.grad``'s gradients can.\"\"\"" with:

     ```text
     An out-of-place window sums out of place: its buffers may
     share memory, as ``torch.autograd.grad``'s gradients can. In place,
     each term's buffers are scaled first, with one multi-tensor multiply
     per device and dtype (FEAT-147)."""
     ```

   - Insert as the first statements of the body, before `for j, param in enumerate(self._params):`:

     ```python
             if self._fused is None and not self._out_of_place:
                 for window in self._terms.values():
                     if not window.grads:
                         continue
                     buffers = [
                         grad
                         for grad, param in zip(window.grads, self._params, strict=True)
                         if grad is not None and param.requires_grad
                     ]
                     if buffers:
                         scale_in_place(buffers, _term_scale(window.reduction, window.weight, window.denominator))
     ```

     The `param.requires_grad` filter matches the loop below, which skips (and never scales) a buffer whose parameter was frozen during the window.

   - In the loop, replace the two lines

     ```python
                         scale = _term_scale(window.reduction, window.weight, window.denominator)
                         contribution = grad * scale if self._out_of_place else grad.mul_(scale)
     ```

     with:

     ```python
                         if self._out_of_place:
                             contribution = grad * _term_scale(window.reduction, window.weight, window.denominator)
                         else:
                             contribution = grad  # scaled in place above
     ```

   A one-microbatch window (`self._fused is not None`) is not scaled here today and stays so.

3. `src/nnx/nn/nn_model.py`:
   - L46: change the import to `from .._update_engine import gradients_finite, scale_in_place, scaler_step, warn_unowned_trainables`.
   - Replace the body of `_scale_gradients` (L1941-L1944) with:

     ```python
     def _scale_gradients(module: torch.nn.Module, factor: float) -> None:
         """Multiply every gradient of ``module`` by ``factor`` in place (one
         multi-tensor multiply per device and dtype; nothing when ``factor`` is
         exactly 1, FEAT-147)."""
         scale_in_place([parameter.grad for parameter in module.parameters() if parameter.grad is not None], factor)
     ```

   The callers at L3329-L3341 do not change.

4. Tests: append to `tests/test_objective_engine.py` (it already imports `UpdateEngine`, `LossTerm`, `NNModel`, `NNParams`, `NNModelParams`, `NNOptimParams`, `NNTrainParams`, `Nets`, `Devices`, `Losses`, `Activations` and `set_seed`):

   ```python
   # --- FEAT-147: multi-tensor gradient scaling ---------------------------------------


   _BITS = {
       torch.float64: torch.int64,
       torch.float32: torch.int32,
       torch.float16: torch.int16,
       torch.bfloat16: torch.int16,
   }


   def _same_bits(actual: torch.Tensor, expected: torch.Tensor) -> bool:
       if actual.is_sparse:
           actual, expected = actual.coalesce().to_dense(), expected.coalesce().to_dense()
       return torch.equal(actual.view(_BITS[actual.dtype]), expected.view(_BITS[expected.dtype]))


   def _one_mul_each(tensors, factor):
       """The rescale before FEAT-147: one ``mul_`` per gradient, a factor of 1 included."""
       for tensor in tensors:
           tensor.mul_(factor)


   _CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


   @pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_CUDA)])
   @pytest.mark.parametrize("factor", [1 / 3, 0.1, 7.5, 1 / 2048])
   def test_scale_in_place_gives_the_products_of_one_mul_each(monkeypatch, factor, device):
       """FEAT-147: float32 and float64 tensors go through one torch._foreach_mul_
       per device and dtype, half, bfloat16 and sparse ones through mul_; every
       result has the bits of tensor.mul_(factor), NaN, inf and -0.0 included."""
       from nnx._update_engine import scale_in_place

       generator = torch.Generator().manual_seed(147)
       dtypes = (torch.float32, torch.float64, torch.float16, torch.bfloat16)
       tensors = [torch.randn(n, generator=generator).to(device, dtype) for dtype in dtypes for n in (1, 33, 1025)]
       tensors.append(torch.tensor([float("nan"), float("inf"), -0.0, 1e-45], device=device))
       tensors.append(torch.sparse_coo_tensor([[0, 2]], [1.5, -2.0], (4,)).to(device))
       expected = [tensor.clone().mul_(factor) for tensor in tensors]
       calls = []
       real = torch._foreach_mul_

       def spy(group, scalar):
           calls.append((group[0].dtype, len(group)))
           return real(group, scalar)

       monkeypatch.setattr(torch, "_foreach_mul_", spy)
       scale_in_place(tensors, factor)
       assert all(_same_bits(actual, wanted) for actual, wanted in zip(tensors, expected, strict=True))
       assert sorted(calls, key=str) == [(torch.float32, 4), (torch.float64, 3)]


   def test_scale_in_place_by_exactly_one_runs_nothing(monkeypatch):
       from nnx._update_engine import scale_in_place

       monkeypatch.setattr(torch, "_foreach_mul_", lambda *args: pytest.fail("a factor of 1 launched a multiply"))
       tensor = torch.tensor([1.5, float("nan"), -0.0])
       before = tensor.clone()
       scale_in_place([tensor], 1.0)
       assert _same_bits(tensor, before)


   def _engine_window(scale) -> list[torch.Tensor]:
       """Three microbatches of a normalized and a summed term (weights 1 and 0.5)
       over three parameters, one of them frozen, then one SGD step."""
       import nnx._update_engine as engine_module

       torch.manual_seed(147)
       params = [
           torch.nn.Parameter(torch.randn(5, 4)),
           torch.nn.Parameter(torch.randn(4)),
           torch.nn.Parameter(torch.randn(3)),
       ]
       params[2].requires_grad_(False)
       engine = UpdateEngine(optimizers={"default": torch.optim.SGD(params, lr=0.1)})
       generator = torch.Generator().manual_seed(7)
       real = engine_module.scale_in_place
       engine_module.scale_in_place = scale
       try:
           for index in range(3):
               x = torch.randn(6, 5, generator=generator)
               hidden = x @ params[0] + params[1]
               count = 6 - index  # unequal denominators
               engine.accumulate(
                   [
                       LossTerm("fit", (hidden[:count] ** 2).sum(), count),
                       LossTerm("l1", hidden.abs().sum(), reduction="sum", weight=0.5),
                   ],
                   closes_window=index == 2,
               )
           engine.commit(epoch_idx=0, batch_idx=2)
       finally:
           engine_module.scale_in_place = real
       return [param.detach().clone() for param in params]


   def test_an_accumulated_window_updates_bit_for_bit_as_with_one_mul_each():
       """FEAT-147: the engine scales each term's buffers with one multi-tensor
       multiply; the committed weights equal those of one mul_ per buffer."""
       from nnx._update_engine import scale_in_place

       for mine, theirs in zip(_engine_window(scale_in_place), _engine_window(_one_mul_each), strict=True):
           assert _same_bits(mine, theirs)


   @pytest.mark.parametrize("accumulate", [1, 3])
   def test_the_default_step_updates_bit_for_bit_as_with_one_mul_each(tmp_path, monkeypatch, accumulate):
       """FEAT-147: the default step's window rescale (1 / W with ignored targets,
       a short last window) leaves the weights of one mul_ per gradient."""
       import nnx.nn.nn_model as nn_model_module

       def fit(scale, where):
           monkeypatch.setattr(nn_model_module, "scale_in_place", scale)
           monkeypatch.chdir(tmp_path)
           generator = torch.Generator().manual_seed(147)
           X = torch.randn(70, 6, generator=generator)
           Y = torch.randint(0, 4, (70,), generator=generator)
           Y[::5] = -100
           set_seed(0)
           model = NNModel(
               net_params=NNParams(
                   input_dim=6, output_dim=4, hidden_dims=[8], dropout_prob=0.0, activation=Activations.RELU
               ),
               params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
           )
           optim = NNOptimParams.builder().sgd(max_lr=0.1).accumulate_grad(accumulate).build()
           loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X, Y), batch_size=16)
           model.train(params=NNTrainParams(n_epochs=2, seed=0, train_loader=loader, optim=optim), salt=where)
           return [p.detach().clone() for p in model.net.parameters()]

       from nnx._update_engine import scale_in_place

       for mine, theirs in zip(fit(scale_in_place, "foreach"), fit(_one_mul_each, "one-mul-each"), strict=True):
           assert _same_bits(mine, theirs)
   ```

   `_one_mul_each` is today's behaviour, so each bit-identity test compares the new helper with the old loop in the same process. The engine test patches the module global because `_assign_gradients` looks `scale_in_place` up at call time.

5. `CHANGELOG.md`, under `## [Unreleased]` → `### Changed` (L9), add as the last bullet of that list:

   ```markdown
   - **Gradient rescaling uses one multi-tensor multiply.** The default step's window rescale and the objective engine's per-term scaling multiply all float32 and float64 gradients of one device and dtype with a single `torch._foreach_mul_` instead of one `mul_` per parameter, and skip a factor of exactly 1. Updated weights are bit-identical.
   ```

6. No docs page describes the rescale loop, so no docs change. `scale_in_place` is internal (`nnx._update_engine`), not exported; `docs/api.md` does not change. No config field, run id or checkpoint key changes.

**Worker setup.** Branch from `develop`. `uv sync --frozen --all-extras` installs torch and every extra the tests need. The CUDA case of the first test skips without a GPU.

## Acceptance criteria

- [ ] `scale_in_place` gives the bits of one `mul_` per tensor for float32, float64, float16, bfloat16 and sparse tensors at four factors, calling `torch._foreach_mul_` once for the float32 group and once for the float64 group. Check: `uv run pytest tests/test_objective_engine.py -q -k scale_in_place_gives`
- [ ] A factor of exactly 1 launches no multiply and leaves the tensor's bits unchanged. Check: `uv run pytest tests/test_objective_engine.py -q -k by_exactly_one`
- [ ] An accumulated three-microbatch engine window with a normalized and a summed term and a frozen parameter commits bit-identical weights. Check: `uv run pytest tests/test_objective_engine.py -q -k accumulated_window_updates_bit_for_bit`
- [ ] The default step with `accumulate_grad` 1 and 3, ignored targets and a short last window trains bit-identical weights. Check: `uv run pytest tests/test_objective_engine.py -q -k default_step_updates_bit_for_bit`
- [ ] The tests that replace `_scale_gradients` and the engine, precision and DDP suites pass unchanged. Check: `uv run pytest tests/test_objective_engine.py tests/test_precision_execution.py tests/test_ddp_adapter.py tests/test_ddp_resume.py tests/test_trainer.py -q`
- [ ] Written first: the new tests fail on `develop` (`scale_in_place` does not exist). Check: `uv run pytest tests/test_objective_engine.py -q -k "scale_in_place or one_mul_each"` on `develop` with only the tests added
- [ ] Neither rescale site keeps a per-parameter `mul_` loop. Check: `grep -n "grad.mul_(scale)\|parameter.grad.mul_(factor)" src/nnx/_update_engine.py src/nnx/nn/nn_model.py` prints nothing
- [ ] The CHANGELOG bullet is under `## [Unreleased]` → `### Changed`. Check: `grep -n "Gradient rescaling uses one multi-tensor multiply" CHANGELOG.md`
- [ ] Lint, format and types are clean. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/ && uv run pyright --warnings`
- [ ] The docs build is clean. Check: `uv run python -m scripts.docs.build_docs --check`

## Evidence

| Link | What it shows |
|---|---|
| [nn_model.py L1941-L1944](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L1941-L1944) | `_scale_gradients`: one `mul_` per parameter |
| [nn_model.py L3322-L3341](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L3322-L3341) | Its four calls at a committed update (1 / W, short window, DDP) |
| [nn_model.py L1717-L1732](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L1717-L1732) | `_loss_terms` back-propagates `loss × N`, so even a one-batch window rescales by 1 / N |
| [_update_engine.py L421-L451](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/_update_engine.py#L421-L451) | `_assign_gradients`: `grad.mul_(scale)` per term and parameter |
| [_update_engine.py L280-L298](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/_update_engine.py#L280-L298) | When a window turns out of place (hooks or a refused buffer) |
| [_update_engine.py L559-L565](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/_update_engine.py#L559-L565) | `_term_scale` |
| [ddp_scenarios.py L1291-L1305](https://github.com/thekaveh/NNx/blob/747ac31/tests/ddp_scenarios.py#L1291-L1305) | A test that replaces `nn_model._scale_gradients`; stays valid |
| [performance_avenues.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/performance_avenues.md) | §2(c) residual per-step costs include `_scale_gradients`; §3 rank 12 |

## Scope

**In:** `scale_in_place`; its use in `_assign_gradients` (in-place windows) and `_scale_gradients`; the tests and CHANGELOG line.

**Out:** the out-of-place engine path (its products are already single tensor ops); a foreach path for half and bfloat16 gradients (not bit-identical on CPU); back-propagating the mean loss directly for one-batch windows (it changes the numerator design of the default step); the gradient-clipping and finiteness checks; a sync-free step.

## Dependencies

**Blocked by:** none.
**Blocks:** none.
**Related:** #576 (FEAT-054), #928 (FEAT-079, open).
