---
id: FEAT-198
title: "[FEAT-198] Add Wanda pruning"
labels: ["enhancement", "area: model-transforms", "priority: P3", "roadmap: 2026-12-03"]
sources: ["PB Q14 P-PRUNE-REGISTRY", "PB Q9", "code/post_b/14_wanda.py", "code/post_b/14_wanda.out"]
depends_on: ["FEAT-194", "FIX-163"]
related_issues: [906, 1142, 525]
status: READY
---

**Category:** Model transforms · **Priority:** P3 · **Size:** M · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-198: Add `nnx.prune.prune(model, sparsity, targets, *, method="wanda", data=None, n_m=None, sequential=True, max_batches=None, keep_mask=False)`. With `method="wanda"`, each weight is scored by its magnitude times the norm of its input channel over calibration data (from FEAT-194's `nnx.capture`), and the lowest scores are zeroed **within each output row**. `method="magnitude"` scores by magnitude alone, also within each row. `n_m=(2, 4)` produces 2:4 semi-structured sparsity, and `keep_mask=True` keeps the zeros through fine-tuning (FIX-163). On the study's LM at 50% sparsity, Wanda's KL to the dense model was 7.14e-3, against 1.08e-2 for NNx's per-layer `magnitude_prune`.

## Context

**What happens today.** `nnx.prune` has two functions ([`src/nnx/prune/__init__.py` L30-L38](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/prune/__init__.py#L30-L38)):

```python
from .magnitude import magnitude_prune
from .semi_structured import semi_structured_24

__all__ = [
    "magnitude_prune",
    "semi_structured_24",
]
```

`magnitude_prune` calls `torch.nn.utils.prune.l1_unstructured`, which compares magnitudes across the whole weight matrix of a layer, and it reads no data. `semi_structured_24` converts weights that are already 2:4 sparse for CUDA inference, and it does not choose the zeros. Nothing in NNx uses activations to decide what to prune.

The roadmap study pruned a trained 2-block NNx LM to 50% ([`code/post_b/14_wanda.out` L3-L10](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_b/14_wanda.out#L3-L10)):

```
[LM 50% NNx magnitude_prune (per layer)] ppl 2.4244 KL 1.08e-02  zeros 0.500  2:4-valid False
[LM 50% magnitude per row              ] ppl 2.4145 KL 8.49e-03  zeros 0.500  2:4-valid False
[LM 50% Wanda                          ] ppl 2.4042 KL 7.14e-03  zeros 0.500  2:4-valid False
[LM 50% SparseGPT                      ] ppl 2.3966 KL 1.57e-03  zeros 0.500  2:4-valid False
[LM 50% magnitude 2:4                  ] ppl 2.4265 KL 1.43e-02  zeros 0.500  2:4-valid True
[LM 50% Wanda 2:4                      ] ppl 2.4246 KL 1.70e-02  zeros 0.500  2:4-valid True
[LM 50% SparseGPT 2:4                  ] ppl 2.3962 KL 2.15e-03  zeros 0.500  2:4-valid True
[LM 50% torchao WandaSparsifier (one pass, per-layer compare)] ppl 2.4389 KL 2.20e-02  zeros 0.500
```

The MLP result ([L15](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_b/14_wanda.out#L15)): accuracy 0.928 dense, 0.873 after NNx `magnitude_prune` at 50%, and 0.910 after Wanda at 50%.

**Why it matters.** Wanda is the standard one-shot LLM pruning baseline, and it costs one forward pass per layer. The comparison within each row matters: torchao's `WandaSparsifier` compares scores across the whole layer and measured KL 2.20e-2, three times Wanda's 7.14e-3. With 2:4 the study's tiny LM did *not* favour Wanda (1.70e-2 vs magnitude 1.43e-2). This ticket therefore asserts the Wanda-beats-magnitude property only for unstructured sparsity.

**History.**
- #906 (FIX-149): pruning patterns match a Linear on every registration path. `prune` uses the same `_matched_linears`, directly and through `nnx.capture`.
- #525 (FIX-058): GGUF export refuses unbaked masks. With `keep_mask=True` the layers are `MaskedLinear` (FIX-163), so run `bake_masks(model)` before GGUF export.
- #1142 (FIX-157, open) rewrites the `nnx.prune` docstring paragraph L18-L21. This ticket adds its own paragraph at the end of the docstring and leaves those lines alone.
- FIX-163 (lands first) adds `MaskedLinear`, `keep_masks`, `bake_masks` and the private helpers `_plan_masks(model, patterns)` (validate a `prune_mask` recipe, change nothing) and `_apply_masks(model, plan)` (create or narrow the masks) in `src/nnx/prune/masked.py`. FEAT-194 (lands first) adds `nnx.capture.capture`.

**Background for the worker.**
- *Wanda*: Sun, Liu, Bair and Kolter, "A Simple and Effective Pruning Approach for Large Language Models" (2023, arXiv:2306.11695). Score `S[i, j] = |W[i, j]| · ‖X[:, j]‖₂`, where `X` holds the layer's calibration input rows. In each output row `i`, zero the `k = int(in_features · sparsity)` lowest scores. A weight that multiplies a large-activation input channel counts for more, which plain magnitude misses. No weight update follows; the remaining weights keep their values.
- *Per-row vs per-layer comparison*: comparing within each row makes every output neuron lose the same fraction of inputs. Comparing across a layer can strip whole rows. The Wanda paper reports per-output comparison as essential for LLMs, and the study's torchao measurement above agrees.
- *`input_sq_sum`*: FEAT-194's per-channel `Σ_rows x[j]²`. `sqrt(input_sq_sum)` is exactly `‖X[:, j]‖₂`.
- *N:M sparsity*: at most `N` nonzeros in every `M` consecutive weights along the input dimension. NVIDIA Ampere-and-later GPUs run 2:4 sparse matmuls faster (Mishra et al., "Accelerating Sparse Deep Neural Networks", 2021, arXiv:2104.08378). `n_m=(n, m)` keeps the `n` highest scores in each group, so `sparsity` must be `1 − n/m`. `nnx.prune.semi_structured_24` then converts a 2:4 weight for CUDA inference.
- *Sequential calibration*: the Wanda reference prunes block by block, calibrating each block on the outputs of the already-pruned blocks before it. Here `sequential=True` goes further: it prunes one Linear at a time in registration order, and each Linear's statistics come from a fresh `capture` over the net with the earlier Linears already pruned. That costs one pass over `data` per Linear. With `sequential=False`, one pass calibrates every target on the dense net.
- *Stable sort*: `torch.sort(..., stable=True)` keeps equal scores in index order, so ties (for example, entries that are already zero) are broken the same way on every run.
- *Reference implementation*: the study's `wanda_prune_` ([`code/post_b/14_wanda.py` L123-L137](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_b/14_wanda.py#L123-L137)) is the core below, with one difference: for `n_m=(n, m)` the script prunes the `n` lowest of each group, while this ticket keeps the `n` highest. Both give the same result for 2:4.

**Proposal.**

1. **New file `src/nnx/prune/methods.py`**, with exactly this content:

   ```python
   """Row-wise pruning with calibration data: :func:`prune` (Wanda and per-row magnitude).

   Wanda (Sun et al., 2023) scores each weight by ``|W[i, j]| * ||X[:, j]||_2``,
   its magnitude times the norm of the input channel it multiplies over a few
   calibration batches, and zeros the lowest-scoring entries **within each
   output row**. ``method="magnitude"`` uses ``|W[i, j]|`` alone, compared within
   each row as well; :func:`~nnx.prune.magnitude_prune` compares a whole layer.
   With ``n_m=(n, m)``, every group of ``m`` consecutive inputs of a row keeps
   its ``n`` highest scores (N:M semi-structured sparsity, e.g. 2:4).
   """

   from __future__ import annotations

   from collections.abc import Iterator, Sequence
   from typing import TYPE_CHECKING, Any, Optional, Union

   import torch
   from torch import nn

   from .._reparameterization import legacy_reparameterizations, weight_reparameterization
   from .._validation import require_finite_real, shown
   from ._select import _matched_linears
   from .masked import MaskedLinear

   if TYPE_CHECKING:
       from ..nn.nn_model import NNModel

   __all__ = ["METHODS", "prune"]

   METHODS = ("wanda", "magnitude")
   """The scores :func:`prune` accepts."""

   _OWNER = "nnx.prune.prune"


   def _computed_weight(module: nn.Module) -> Optional[str]:
       """What recomputes ``module.weight`` from other tensors, or ``None`` for a plain parameter."""
       kind = weight_reparameterization(module)
       if kind is None and "weight" in legacy_reparameterizations(module)[0]:
           kind = "an unbaked prune mask"
       return kind


   def _pruned_entries(score: torch.Tensor, sparsity: float, n_m: Optional[tuple[int, int]]) -> torch.Tensor:
       """``True`` where an entry is pruned: per row, the ``int(in_features *
       sparsity)`` lowest scores; with ``n_m=(n, m)``, the ``m - n`` lowest of
       every ``m`` consecutive columns. Ties keep the lower column index (a
       stable sort), so the result is deterministic."""
       out_features, in_features = score.shape
       if n_m is None:
           k = int(in_features * sparsity)
           order = torch.sort(score, dim=1, stable=True).indices[:, :k]
           return torch.zeros_like(score, dtype=torch.bool).scatter_(1, order, True)
       n, m = n_m
       groups = score.reshape(out_features, in_features // m, m)
       order = torch.sort(groups, dim=2, stable=True).indices[:, :, : m - n]
       return torch.zeros_like(groups, dtype=torch.bool).scatter_(2, order, True).reshape(out_features, in_features)


   def _check_n_m(n_m: Any, sparsity: float) -> Optional[tuple[int, int]]:
       if n_m is None:
           return None
       if (
           not isinstance(n_m, tuple)
           or len(n_m) != 2
           or any(isinstance(v, bool) or not isinstance(v, int) for v in n_m)
           or not 0 < n_m[0] < n_m[1]
       ):
           raise ValueError(f"{_OWNER}: n_m must be a tuple (n, m) of integers with 0 < n < m, got {n_m!r}")
       n, m = n_m
       if abs(sparsity - (1 - n / m)) > 1e-9:
           raise ValueError(
               f"{_OWNER}: n_m={n_m!r} keeps {n} of every {m} weights, so sparsity must be {1 - n / m!r}, got {sparsity!r}"
           )
       return n, m


   def prune(
       model: Union[NNModel, nn.Module],
       sparsity: float,
       targets: Union[str, Sequence[str]],
       *,
       method: str = "wanda",
       data: Any = None,
       n_m: Optional[tuple[int, int]] = None,
       sequential: bool = True,
       max_batches: Optional[int] = None,
       keep_mask: bool = False,
   ) -> int:
       """Zero the lowest-scoring fraction of each output row of every matched Linear.

       Args:
           model: an :class:`~nnx.NNModel` (its ``net`` is pruned) or an
               ``nn.Module``. Mutated in place.
           sparsity: the fraction of each row to zero, in ``[0, 1)``; each row
               loses ``int(in_features * sparsity)`` entries.
           targets: fnmatch globs against the dotted paths of the net, as
               :func:`nnx.capture.capture` and :func:`magnitude_prune` take
               them; one string is one glob.
           method: ``"wanda"`` (``|W| * ||X_j||``, needs ``data``) or
               ``"magnitude"`` (``|W|``, reads no data).
           data: calibration batches for ``"wanda"``: a tensor, a list of
               batches or a ``DataLoader`` (read as :func:`nnx.capture.capture`
               reads them). Not a one-shot iterator, since ``sequential``
               reads it once per Linear.
           n_m: ``(n, m)`` keeps the ``n`` highest scores of every ``m``
               consecutive inputs of a row; ``sparsity`` must then be
               ``1 - n / m``.
           sequential: when ``True`` (default), prune one Linear at a time in
               registration order, each calibrated on what the already-pruned
               Linears before it feed it (one pass over ``data`` per Linear).
               When ``False``, one pass calibrates every target on the dense
               net. Ignored by ``"magnitude"``.
           max_batches: read at most this many batches per pass.
           keep_mask: keep the zeros through later training with a recorded
               :class:`MaskedLinear` (see :func:`keep_masks`); needs an
               ``NNModel``.

       Returns:
           The number of Linears pruned.

       Raises:
           TypeError: ``keep_mask`` or ``sequential`` is not a bool;
               ``keep_mask=True`` with a bare module; ``data`` is a one-shot
               iterator; anything :func:`nnx.capture.capture` raises as
               ``TypeError``.
           ValueError: ``sparsity`` outside ``[0, 1)``; an unknown ``method``;
               ``"wanda"`` without ``data``; ``"magnitude"`` with ``data`` or
               ``max_batches``; a malformed ``n_m``, a ``sparsity`` other than
               ``1 - n / m``, or a target whose ``in_features`` ``m`` does not
               divide; no Linear matches; a target whose weight is computed
               (a parametrization, a legacy ``weight_norm`` / ``spectral_norm``
               or an unbaked prune mask); anything :func:`nnx.capture.capture`
               raises as ``ValueError``.
           nnx.transforms.RecipeError: with ``keep_mask=True``, everything
               :func:`keep_masks` refuses.

           Every check above runs before any weight changes, except a capture
           error found during a sequential pass, which leaves the Linears
           pruned before it pruned.
       """
       from ..capture import capture
       from ..nn.nn_model import NNModel
       from .masked import _apply_masks, _plan_masks

       sparsity = require_finite_real(
           sparsity,
           "sparsity",
           owner=_OWNER,
           minimum=0,
           maximum=1,
           exclusive_max=True,
           domain_message=f"{_OWNER} sparsity must be in [0, 1), got {shown(sparsity, real=True)}",
       )
       if method not in METHODS:
           raise ValueError(f"{_OWNER}: method must be one of {list(METHODS)}, got {method!r}")
       for name, flag in (("sequential", sequential), ("keep_mask", keep_mask)):
           if flag is not True and flag is not False:
               raise TypeError(f"{_OWNER} {name} must be a bool, got {flag!r}")
       if method == "wanda" and data is None:
           raise ValueError(f"{_OWNER}(method='wanda') needs calibration data")
       if method == "magnitude" and (data is not None or max_batches is not None):
           raise ValueError(f"{_OWNER}(method='magnitude') reads no calibration data; drop data and max_batches")
       if isinstance(data, Iterator):  # a generator: a second pass would find it empty
           raise TypeError(
               f"{_OWNER}: data is a one-shot iterator ({type(data).__name__}); pass a tensor, a list of batches "
               "or a DataLoader"
           )
       pairs = _check_n_m(n_m, sparsity)
       model_ = model if isinstance(model, NNModel) else None
       if keep_mask and model_ is None:
           raise TypeError(
               f"{_OWNER}(keep_mask=True) records the masks on an NNModel, got {type(model).__name__}; pass the model, "
               "not its net"
           )
       net = model_.net if model_ is not None else model
       if not isinstance(net, nn.Module):
           raise TypeError(f"{_OWNER} takes an NNModel or an nn.Module, got {type(model).__name__}")
       patterns = (targets,) if isinstance(targets, str) else tuple(targets)
       if not patterns or not all(isinstance(pattern, str) for pattern in patterns):
           raise TypeError(f"{_OWNER}: targets must be a glob string or a non-empty sequence of them, got {targets!r}")
       matched = _matched_linears(net, patterns)
       if not matched:
           raise ValueError(f"{_OWNER}: no nn.Linear of the net matches {list(patterns)}")
       computed = [f"{path or '<root>'} ({kind})" for path, linear in matched if (kind := _computed_weight(linear))]
       if computed:
           raise ValueError(
               f"{_OWNER}: {', '.join(computed)} {'have' if len(computed) > 1 else 'has'} a computed weight, which "
               "this function cannot zero; bake or remove it first. Nothing was modified."
           )
       if pairs is not None:
           uneven = [path or "<root>" for path, linear in matched if linear.in_features % pairs[1]]
           if uneven:
               raise ValueError(
                   f"{_OWNER}: n_m={pairs!r} needs in_features divisible by {pairs[1]}; {', '.join(uneven)} "
                   "are not. Nothing was modified."
               )
       plan = _plan_masks(model_, patterns) if keep_mask and model_ is not None else None

       def passes() -> Iterator[list[tuple[str, nn.Linear]]]:
           if sequential and method == "wanda":
               yield from ([target] for target in matched)
           else:
               yield matched

       for group in passes():
           stats = (
               capture(model, data, targets=[path for path, _ in group], stats=("input_sq_sum",), max_batches=max_batches)
               if method == "wanda"
               else {}
           )
           with torch.no_grad():
               for path, linear in group:
                   if isinstance(linear, MaskedLinear):
                       linear.weight.mul_(linear.mask)  # score the weight the forward uses
                   score = linear.weight.detach().abs().float()
                   if method == "wanda":
                       sq_sum = stats[path].input_sq_sum
                       assert sq_sum is not None
                       score = score * sq_sum.sqrt().unsqueeze(0)
                   linear.weight.masked_fill_(_pruned_entries(score, sparsity, pairs), 0)
       if plan is not None and model_ is not None:
           _apply_masks(model_, plan)
       return len(matched)
   ```

   Notes on the code:
   - `nnx.capture` imports `nnx.prune._select`, which runs `nnx/prune/__init__.py`. `methods.py` therefore imports `capture` inside `prune`, not at module top, to avoid an import cycle.
   - `prune` writes zeros straight into the weight (`masked_fill_` under `no_grad`). It never uses `torch.nn.utils.prune`, so there is nothing to bake. A computed weight (a `parametrize` parametrization, a legacy `weight_norm` / `spectral_norm` hook, or an unbaked torch prune mask) would not keep the zeros, so it is refused before anything changes.
   - With `keep_mask=True`, `_plan_masks` validates the `prune_mask` recipe before any weight changes, and `_apply_masks` records it after the prune. A target that is already a recorded `MaskedLinear` is first multiplied by its mask, so its score uses the weight the forward uses. Its mask is then narrowed rather than recorded twice.
   - `isinstance(data, Iterator)` catches a generator. `sequential=True` reads `data` once per Linear, and a generator would be empty after the first pass, leaving the net half pruned.

2. **`src/nnx/prune/__init__.py`** (as FIX-163 leaves it): add `from .methods import prune` after the `.masked` import. Add `"prune",` to `__all__` after `"magnitude_prune",`. At the end of the docstring, after FIX-163's paragraph and before the closing `"""`, add:

   ```
   :func:`prune` compares scores within each output row instead of across a
   layer: ``method="wanda"`` scores each weight by its magnitude times the norm
   of its input channel over calibration data (:mod:`nnx.capture`), and
   ``n_m=(2, 4)`` makes the result 2:4 semi-structured.
   ```

3. **New test file `tests/test_prune_wanda.py`**, with exactly this content:

   ```python
   """FEAT-198: nnx.prune.prune (Wanda and per-row magnitude, N:M, keep_mask)."""

   from __future__ import annotations

   import copy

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
       NNOptimParams,
       NNParams,
       NNTrainParams,
   )
   from nnx.capture import capture
   from nnx.prune import MaskedLinear, magnitude_prune, prune
   from nnx.transforms import RecipeError


   def _mlp(seed: int = 0) -> NNModel:
       torch.manual_seed(seed)
       return NNModel(
           net_params=NNParams(
               input_dim=32, output_dim=4, hidden_dims=[128, 128], dropout_prob=0.0, activation=Activations.RELU
           ),
           params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
       )


   def _outlier_inputs(seed: int = 0) -> torch.Tensor:
       """Inputs whose first four features are six times larger: the case Wanda is built for."""
       g = torch.Generator().manual_seed(seed)
       mix = torch.randn(32, 32, generator=g) * 0.3 + torch.eye(32)
       mix[:, :4] *= 6
       return torch.randn(1024, 32, generator=g) @ mix


   def _kl_to_dense(dense: NNModel, pruned: NNModel, X: torch.Tensor) -> float:
       dense.net.eval()
       pruned.net.eval()
       with torch.no_grad():
           ref = F.log_softmax(dense.net(X), -1)
           out = F.log_softmax(pruned.net(X), -1)
       return float(F.kl_div(out, ref, log_target=True, reduction="batchmean"))


   def test_the_reference_layer_reproduces_the_study():
       """The roadmap study's single-layer test (14_wanda.py, same seed and setup):
       output MSE 0.049 for Wanda vs 0.814 for per-row magnitude."""
       torch.manual_seed(0)
       lin = nn.Linear(64, 32)
       X = torch.randn(512, 64)
       X[:, :3] *= 20
       dense = lin.weight.detach().clone()
       wanda, magnitude = copy.deepcopy(lin), copy.deepcopy(lin)
       assert prune(wanda, 0.5, "*", data=[X[:256], X[256:]]) == 1
       prune(magnitude, 0.5, "*", method="magnitude")
       error = {
           name: float((X @ (m.weight.detach() - dense).T).pow(2).mean()) for name, m in (("w", wanda), ("m", magnitude))
       }
       assert error["w"] == pytest.approx(0.049, abs=1e-3)
       assert error["m"] == pytest.approx(0.814, abs=1e-3)
       assert int((wanda.weight == 0).sum(1).min()) == 32  # every row loses exactly half


   @pytest.mark.parametrize("seed", [0, 1, 2])
   def test_wanda_stays_closer_to_the_dense_model_than_magnitude(seed):
       dense, X = _mlp(seed), _outlier_inputs(seed)
       wanda, per_row, per_layer = copy.deepcopy(dense), copy.deepcopy(dense), copy.deepcopy(dense)
       prune(wanda, 0.5, "layers.*", data=X[:512])
       prune(per_row, 0.5, "layers.*", method="magnitude")
       magnitude_prune(per_layer.net, 0.5, "layers.*")
       kl = {name: _kl_to_dense(dense, m, X[512:]) for name, m in (("w", wanda), ("r", per_row), ("l", per_layer))}
       assert kl["w"] < kl["r"] and kl["w"] < kl["l"]


   def test_sequential_calibrates_each_layer_on_the_pruned_ones_before_it():
       model, X = _mlp(), _outlier_inputs()
       expected = copy.deepcopy(model)
       for path in ("layers.0", "layers.1", "layers.2"):
           layer = expected.net.get_submodule(path)
           sq = capture(expected, X[:256], targets=path, stats=("input_sq_sum",))[path].input_sq_sum
           score = layer.weight.detach().abs() * sq.sqrt().unsqueeze(0)
           k = int(layer.in_features * 0.5)
           with torch.no_grad():
               layer.weight.scatter_(1, torch.sort(score, dim=1, stable=True).indices[:, :k], 0.0)
       prune(model, 0.5, "layers.*", data=X[:256])
       for path in ("layers.0", "layers.1", "layers.2"):
           assert torch.equal(model.net.get_submodule(path).weight, expected.net.get_submodule(path).weight)
       one_pass = _mlp()
       prune(one_pass, 0.5, "layers.*", data=X[:256], sequential=False)
       assert torch.equal(one_pass.net.get_submodule("layers.0").weight, model.net.get_submodule("layers.0").weight)


   def test_n_m_gives_a_valid_two_four_pattern():
       model, X = _mlp(), _outlier_inputs()
       loader = DataLoader(TensorDataset(X[:256], torch.zeros(256, dtype=torch.long)), batch_size=64)
       prune(model, 0.5, "layers.*", data=loader, n_m=(2, 4), max_batches=2)
       for path in ("layers.0", "layers.1", "layers.2"):
           weight = model.net.get_submodule(path).weight
           groups = (weight.reshape(weight.shape[0], -1, 4) != 0).sum(-1)
           assert int(groups.max()) <= 2 and float((weight == 0).float().mean()) == 0.5


   def test_keep_mask_keeps_the_wanda_zeros_through_training(tmp_path, monkeypatch):
       monkeypatch.chdir(tmp_path)
       monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
       model, X = _mlp(), _outlier_inputs()
       prune(model, 0.5, "layers.*", data=X[:256], keep_mask=True)
       assert [t.name for t in model._topology_transforms] == ["prune_mask"]
       model.train(
           NNTrainParams(
               n_epochs=1,
               train_loader=DataLoader(TensorDataset(X[:256], torch.randint(0, 4, (256,))), batch_size=64),
               optim=NNOptimParams.builder().adamw(max_lr=1e-2).build(),
               overwrite_existing=True,
           )
       )
       for path in ("layers.0", "layers.1", "layers.2"):
           layer = model.net.get_submodule(path)
           assert isinstance(layer, MaskedLinear) and float((layer.weight == 0).float().mean()) == 0.5


   def _weight_normed() -> NNModel:
       model = _mlp()
       torch.nn.utils.parametrizations.weight_norm(model.net.get_submodule("layers.1"))
       return model


   @pytest.mark.parametrize(
       ("make", "kwargs", "error", "match"),
       [
           (_mlp, {"method": "sparsegpt"}, ValueError, r"method must be one of \['wanda', 'magnitude'\]"),
           (_mlp, {"data": None}, ValueError, r"\(method='wanda'\) needs calibration data"),
           (_mlp, {"method": "magnitude"}, ValueError, "reads no calibration data"),
           (_mlp, {"data": (x for x in [torch.zeros(2, 32)])}, TypeError, "one-shot iterator"),
           (_mlp, {"n_m": (4, 2)}, ValueError, r"n_m must be a tuple \(n, m\)"),
           (_mlp, {"n_m": (1, 4)}, ValueError, "so sparsity must be 0.75"),
           (_mlp, {"sparsity": 1.0}, ValueError, r"sparsity must be in \[0, 1\)"),
           (_mlp, {"targets": "blocks.*"}, ValueError, "no nn.Linear of the net matches"),
           (_mlp, {"keep_mask": 1}, TypeError, "keep_mask must be a bool"),
           (_weight_normed, {}, ValueError, r"layers\.1 \(parametrized by _WeightNorm\) has a computed weight"),
       ],
   )
   def test_refusals_change_nothing(make, kwargs, error, match):
       model = make()
       before = {k: v.clone() for k, v in model.net.state_dict().items()}
       call = {"sparsity": 0.5, "targets": "layers.*", "data": _outlier_inputs()[:64]} | kwargs
       with pytest.raises(error, match=match):
           prune(model, **call)
       assert all(torch.equal(v, before[k]) for k, v in model.net.state_dict().items())


   def test_uneven_n_m_and_keep_mask_on_a_net_are_refused():
       net = nn.Sequential(nn.Linear(6, 4), nn.ReLU(), nn.Linear(4, 2))
       with pytest.raises(ValueError, match=r"needs in_features divisible by 4; 0 are not"):
           prune(net, 0.5, "*", method="magnitude", n_m=(2, 4))
       with pytest.raises(TypeError, match="pass the model, not its net"):
           prune(net, 0.5, "*", method="magnitude", keep_mask=True)
       model = _mlp()
       model.net.get_submodule("layers.0").register_forward_hook(lambda m, i, o: o)
       with pytest.raises(RecipeError, match="forward hook"):
           prune(model, 0.5, "layers.*", method="magnitude", keep_mask=True)
   ```

   `test_the_reference_layer_reproduces_the_study` uses the study's seed and setup ([`14_wanda.py` L177-L188](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_b/14_wanda.py#L177-L188)), so it asserts the measured 0.049 and 0.814 (within 1e-3). The KL test asserts only the ordering, on three seeds of a small untrained MLP with large input features. Wanda's KL was about half of either magnitude variant on all five seeds tried while this ticket was prepared.

4. **Docs.**
   1. `docs/concepts.md` §16: after the paragraph FIX-163 adds ("To fine-tune a pruned model and keep it sparse, …"), add:

      "`nnx.prune.prune(model, sparsity, targets, method="wanda", data=calib)` prunes with calibration data. Each weight scores `|W[i, j]| · ‖X[:, j]‖₂` (Wanda, arXiv:2306.11695), and each output row loses its `int(in_features · sparsity)` lowest scores. `method="magnitude"` scores `|W|` alone, still within each row, while `magnitude_prune` compares across the layer. `n_m=(2, 4)` keeps the two highest scores of every four inputs, which `semi_structured_24` can then convert on CUDA. By default (`sequential=True`) the Linears are pruned one at a time in registration order, each calibrated on the already-pruned layers before it, at one pass over `data` per Linear. `data` is a tensor, a list of batches or a `DataLoader`, read as `nnx.capture.capture` reads it. Pass `keep_mask=True` (with the `NNModel`) to keep the zeros through fine-tuning."
   2. `scripts/docs/api_reference_catalog.txt` §10.1: after `@api nnx.prune.semi_structured.semi_structured_24` and FIX-163's three entries, add a blank line and `@api nnx.prune.methods.prune`.
   3. Regenerate `docs/api.md` with `uv run python -m scripts.docs.build_api_reference`.

5. **CHANGELOG.md**, under `## [Unreleased]`, `### Added`: ``- **Wanda pruning: `nnx.prune.prune`.** `prune(model, sparsity, targets, method="wanda", data=calib)` zeros, in each output row, the weights with the lowest `|W| · ‖X‖` over calibration data. `method="magnitude"` compares magnitudes within each row, `n_m=(2, 4)` gives 2:4 sparsity, and `keep_mask=True` keeps the zeros through fine-tuning.``

**Worker setup.** Branch from `develop` after FIX-163 and FEAT-194 have merged. `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] `tests/test_prune_wanda.py` exists with the content of step 3 (18 test items). It fails on `develop` before the change (`ImportError: cannot import name 'prune' from 'nnx.prune'`). Check: `uv run pytest tests/test_prune_wanda.py -q`
- [ ] `test_the_reference_layer_reproduces_the_study`: output MSE 0.049 for Wanda and 0.814 for per-row magnitude (±1e-3), and every row loses exactly 32 of 64 weights. Check: `uv run pytest tests/test_prune_wanda.py::test_the_reference_layer_reproduces_the_study -q`
- [ ] `test_wanda_stays_closer_to_the_dense_model_than_magnitude` (3 seeds): Wanda's KL to the dense model is below both per-row magnitude and `magnitude_prune`. Check: `uv run pytest tests/test_prune_wanda.py::test_wanda_stays_closer_to_the_dense_model_than_magnitude -q`
- [ ] `test_sequential_calibrates_each_layer_on_the_pruned_ones_before_it`: the sequential result equals a hand-built loop of `capture` plus per-row pruning; `sequential=False` gives the same first layer. Check: `uv run pytest tests/test_prune_wanda.py::test_sequential_calibrates_each_layer_on_the_pruned_ones_before_it -q`
- [ ] `test_n_m_gives_a_valid_two_four_pattern`: every group of 4 inputs keeps at most 2 nonzeros, and each layer is exactly 50% zero. Check: `uv run pytest tests/test_prune_wanda.py::test_n_m_gives_a_valid_two_four_pattern -q`
- [ ] `test_keep_mask_keeps_the_wanda_zeros_through_training`: after one epoch of AdamW, every pruned layer is a `MaskedLinear` and still 50% zero. Check: `uv run pytest tests/test_prune_wanda.py::test_keep_mask_keeps_the_wanda_zeros_through_training -q`
- [ ] `test_refusals_change_nothing` (10 cases) and `test_uneven_n_m_and_keep_mask_on_a_net_are_refused` raise the exact types and messages of step 1, and the refused calls leave the state dict unchanged. Check: `uv run pytest tests/test_prune_wanda.py -q -k "refus"`
- [ ] The existing prune, capture and export tests still pass. Check: `uv run pytest tests/test_prune_magnitude.py tests/test_prune_keep_masks.py tests/test_prune_semi_structured.py tests/test_capture.py tests/test_public_api_exports.py -q`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] `docs/api.md` is regenerated and the docs build is clean. Check: `uv run python -m scripts.docs.build_docs --check`
- [ ] `CHANGELOG.md` has the `### Added` bullet of step 5. Check: `grep -c "Wanda pruning" CHANGELOG.md`

## Evidence

| Location | What it shows |
|---|---|
| [prune/__init__.py L1-L38](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/prune/__init__.py#L1-L38) | Two pruning functions today; docstring and exports |
| [prune/magnitude.py L39-L45](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/prune/magnitude.py#L39-L45) | `magnitude_prune` signature: patterns, per-layer L1 |
| [prune/magnitude.py L118-L141](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/prune/magnitude.py#L118-L141) | Two-phase selection and the parametrized-weight refusal `prune` mirrors |
| [prune/_select.py L24-L36](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/prune/_select.py#L24-L36) | `_matched_linears` |
| [_reparameterization.py L34-L84](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/_reparameterization.py#L34-L84) | `legacy_reparameterizations`, `weight_reparameterization` |
| [_validation.py L50-L92](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/_validation.py#L50-L92) | `require_finite_real`, the sparsity check |
| [code/post_b/14_wanda.py L109-L137](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_b/14_wanda.py#L109-L137) | The study's Wanda core (`InputNormStat`, `wanda_prune_`) |
| [code/post_b/14_wanda.py L177-L188](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_b/14_wanda.py#L177-L188) | The reference single-layer test the new test reproduces |
| [code/post_b/14_wanda.py L200-L230](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_b/14_wanda.py#L200-L230) | Block-sequential LM pruning in the study |
| [code/post_b/14_wanda.out L1-L15](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_b/14_wanda.out#L1-L15) | All measured numbers quoted above |
| [nnx_mapping_posttraining_b.md L516-L531](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_b.md#L516-L531) | PB Q9 takeaway |
| [nnx_mapping_posttraining_b.md L973-L993](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_b.md#L973-L993) | PB P-PRUNE-REGISTRY change list |
| [roadmap report](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md) | The roadmap study |

## Scope

**In:** `nnx.prune.prune` with `"wanda"` and `"magnitude"` (per row), `n_m`, `sequential`, `max_batches`, `keep_mask`; tests; docs; CHANGELOG.

**Out:**
- SparseGPT (the study's best, KL 1.57e-3). It needs the Hessian from `capture(stats=("hessian",))` and an OBS weight update; no plan ticket covers it yet.
- PB's `bake(model)` and `is_n_m(weight, n, m)`. FIX-163's `bake_masks` covers baking, and the 2:4 check is the one line in the test.
- `semi_structured_24` refusing a weight that is not already 2:4 (PB P-PRUNE-REGISTRY behaviour bullet).
- Caching block inputs so that sequential pruning does not re-run the whole forward (FEAT-194 Scope Out).
- Changing `magnitude_prune` to compare per row: it keeps torch's per-layer behaviour; `prune(method="magnitude")` is the per-row variant.

## Dependencies

**Blocked by:** FEAT-194, FIX-163.
**Blocks:** none.
**Related:** #906, #525, #1142 (FIX-157, open; different docstring lines). Assumes FIX-163 provides `_plan_masks(model, patterns)` and `_apply_masks(model, plan)` in `src/nnx/prune/masked.py` and the `MaskedLinear.mask` buffer, as its Proposal gives them. Assumes FEAT-194 provides `nnx.capture.capture(model, data, targets, stats, max_batches)` returning `{path: InputStats}` with `input_sq_sum` on the Linear's device.
