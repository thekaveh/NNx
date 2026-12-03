---
id: FEAT-146
title: "[FEAT-146] Build Adam and AdamW with fused=True where torch supports it"
labels: ["enhancement", "area: training", "priority: P2", "roadmap: 2026-12-03"]
sources: ["PERF §2(g) and §3 rank 4", "R: Measured hot spots and Ranked avenues rank 2"]
depends_on: []
related_issues: [502, 928, 948]
status: READY
---

**Category:** Training · **Priority:** P2 · **Size:** M · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-146: `Optims.ADAM`, `Optims.ADAM_AMSGRAD` and `Optims.ADAMW` build `torch.optim.Adam` / `AdamW` without a `fused=` argument, so torch runs its default implementation: a per-parameter Python loop on CPU and the multi-tensor ("foreach") path on CUDA. Torch's fused kernel does the whole update in one kernel per device and dtype and is about 2.5x faster per Adam step on CPU. Pass `fused=True` when torch has a fused kernel for every parameter's device and dtype, detected at run time from the installed torch; otherwise leave `fused` unset, exactly as today. Record per optimizer whether it ran fused in `metadata.yaml`, never in the run id. Fused updates differ from the default in the last bits (about 3e-8 after 50 FP32 steps), so the tests compare with a tolerance.

## Context

**What happens today.** `src/nnx/nn/enum/optims.py`, `Optims.__call__` (L120-L156), builds the Adam family like this:

```python
            case Optims.ADAM:
                assert isinstance(momentum, tuple)
                return optim.Adam(
                    params_or_groups,
                    lr=lr_start,
                    betas=momentum,
                    weight_decay=weight_decay,
                    eps=eps,
                )
```

`ADAMW` (L138-L146) and `ADAM_AMSGRAD` (L147-L156) are the same with `optim.AdamW` and `amsgrad=True`. `grep -rn "fused=" src/nnx` finds no optimizer argument. Both `NNModel.train` (`nn_model.py` L5370) and `Trainer.train` (`trainer.py` L519) reach this code through `nnx.build_optimizer` (`optimizers.py` L372-L407).

When neither `fused` nor `foreach` is given, torch's `adam()` calls `_default_to_fused_or_foreach(params, differentiable, use_fused=False)`: it never picks fused by itself. The torch source says why: "give the fused impl bake-in time before making it the default, even if it is typically faster".

**Why it matters.** The roadmap study ([reports/NNx research and ecosystem roadmap.md](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md), "Measured hot spots", "Ranked avenues" rank 2; [performance_avenues.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/performance_avenues.md) §2(g)) measured one Adam step over a small transformer's 30 tensors (0.82 M parameters) on CPU: default 2,037 µs, `foreach=True` 2,220 µs, `fused=True` 821 µs. Measured again for this ticket at `747ac31` (torch 2.15, CPU, 1 thread, 30 tensors, 0.49 M parameters, best of 5 × 50 steps): 1,462 µs default, 572 µs fused.

**History.**
- #502 (FIX-035) made a stateful resume refuse changed optimizer hyperparameters, comparing the recorded configuration (`_check_resume_hyperparameters`). `fused` is not in the configuration, so a resume never refuses over it.
- Open #948 (FEAT-099) proposes a shared reader for `metadata.yaml` records. It lands after this ticket (P3) and leaves `_load_fused_optimizers` unchanged.
- Open #928 (FEAT-079) extracts helpers from `NNModel._train_impl`. It does not move the run-record chain this ticket edits (Proposal step 4), but its line numbers shift if it lands first; find the chain by its text.
- The plan orders this ticket before FEAT-155 (parameter names in optimizer groups); both touch the optimizer-building path (`nn/enum/optims.py`, `optimizers.py`), so FEAT-155 lands second.

**Background for the worker.**
- *Fused optimizer kernels* (PyTorch, `torch.optim.Adam(fused=True)`): the whole Adam update for all parameters of one device and dtype runs in one kernel (`torch._fused_adam_` / `torch._fused_adamw_`) instead of one Python iteration per parameter. The result is mathematically the same update but rounds differently, so weights differ in the last bits. `fused=True` refuses `differentiable=True` (NNx never sets it) and any parameter that is not a floating-point tensor on a supported device.
- *Which devices have fused kernels.* `torch.utils._foreach_utils._get_fused_kernels_supported_devices()` lists them. In the torch release sources: 2.3.1 returns `["cuda", "xpu", <privateuse1>]`; 2.4.0 and 2.4.1 add `"cpu"`; 2.5.0 adds `"mps"`; later versions add `"hpu"` and `"mtia"`. NNx's floor is torch 2.4 (`pyproject.toml` L88, `"torch>=2.4"`), so CPU fusion exists at the floor; MPS fusion needs torch 2.5. The helper exists at the floor; the code still catches an `ImportError` (a private module can move) and then builds unfused.
- *Dtypes.* The fused Adam kernels take float64, float32, float16 and bfloat16 parameters. The proposal checks exactly these four, which is stricter than torch's own `torch.is_floating_point` check.
- *Resume.* `torch.optim.Optimizer.load_state_dict` replaces each parameter group with the saved group, `fused` flag included. NNx restores the optimizer at `nn_model.py` L1050 after building it, so a resumed run keeps the implementation its checkpoint was saved with: a run saved before this ticket continues unfused, bit for bit as before. That is why metadata is recorded after the resume restore (Proposal step 4).
- *Loss scaling.* Fused Adam sets `_step_supports_amp_scaling`, so `GradScaler.step` hands it the scale and inf flag instead of unscaling first. `scaler_step` (`_update_engine.py` L483-L495) already judges a skipped step by the lowered scale, "a fused optimizer included", so no change is needed there.

**Proposal.**

1. `src/nnx/nn/enum/optims.py`: after `from typing import Optional, Union` add `import torch` above `from torch import nn, optim`, and add these definitions between the imports and `def resolve_param_groups`:

   ```python
   # The parameter dtypes torch's fused Adam / AdamW kernels accept.
   _FUSED_DTYPES = (torch.float64, torch.float32, torch.float16, torch.bfloat16)


   def _fused_device_types() -> frozenset[str]:
       """The device types this torch has fused optimizer kernels for: CUDA
       and XPU, CPU from torch 2.4, MPS from torch 2.5. Empty when the torch
       helper that lists them is missing (FEAT-146)."""
       try:
           from torch.utils._foreach_utils import _get_fused_kernels_supported_devices
       except ImportError:
           return frozenset()
       return frozenset(_get_fused_kernels_supported_devices())


   def fused_adam_supported(params_or_groups: list[dict]) -> bool:
       """Whether torch's fused Adam / AdamW kernel accepts every parameter in
       ``params_or_groups``: each on a device type with fused kernels in this
       torch, each of a float dtype the kernel takes (FEAT-146)."""
       devices = _fused_device_types()
       params = [param for group in params_or_groups for param in group["params"]]
       return bool(params) and all(param.device.type in devices and param.dtype in _FUSED_DTYPES for param in params)


   def uses_fused(optimizer: optim.Optimizer) -> bool:
       """Whether every parameter group of ``optimizer`` runs torch's fused
       kernel — the value run metadata records (FEAT-146)."""
       return bool(optimizer.param_groups) and all(group.get("fused") is True for group in optimizer.param_groups)
   ```

   `resolve_param_groups` always returns a list of group dicts with a `"params"` list, so `fused_adam_supported` reads it directly. Frozen parameters stay in the check: torch 2.4's `Adam.__init__` checks every parameter of every group when `fused=True`.

2. Same file, `Optims.__call__`:
   - Append this paragraph to the docstring, after "ADAMW applies it as decoupled weight decay.":

     ```text
     The Adam family is built with ``fused=True`` when torch has a fused
     kernel for every parameter's device and dtype
     (:func:`fused_adam_supported`); otherwise ``fused`` stays unset and
     torch picks its default implementation, as before (FEAT-146).
     ```

   - Directly after the momentum normalisation (`momentum = float(momentum)`, L119) and before `match self:`, add:

     ```python
             # FEAT-146: torch's fused Adam / AdamW kernel where it exists for every
             # parameter; None keeps torch's own choice (foreach on CUDA, the
             # per-parameter loop on CPU), which is what every build used before.
             fused = True if adam and fused_adam_supported(params_or_groups) else None
     ```

   - Add `fused=fused,` as the last keyword argument of the three Adam constructors (`case Optims.ADAM`, `case Optims.ADAMW`, `case Optims.ADAM_AMSGRAD`). The SGD cases do not change.

   The fallback is `None` (torch's default), not `foreach=True`: on CUDA torch's default already is foreach, and on CPU an explicit foreach is slower than the default loop (2,220 vs 2,037 µs in the study).

3. `src/nnx/nn/params/nn_run.py`, following the `compile` record (FEAT-029):
   - After `_load_compile` (it ends at L847), add:

     ```python
     def _load_fused_optimizers(metadata: Optional[Mapping[str, Any]]) -> Optional[dict[str, bool]]:
         """Which optimizers ran torch's fused kernel, from ``metadata.yaml``
         (FEAT-146); ``None`` for runs written before it or when unreadable."""
         record = metadata.get("fused_optimizers") if metadata is not None else None
         if not isinstance(record, dict) or not all(
             isinstance(name, str) and isinstance(fused, bool) for name, fused in record.items()
         ):
             return None
         return dict(record)
     ```

   - In `class NNRun`, after the `compile` field (L915), add:

     ```python
         # Whether each optimizer ran torch's fused kernel (FEAT-146), by name
         # ("default" for NNModel.train). Runtime only — never part of state()
         # or the run id; written to metadata.yaml.
         fused_optimizers: Optional[dict[str, bool]] = field(repr=False, compare=False, default=None)
     ```

   - After `with_compile` (L1151-L1152), add:

     ```python
         def with_fused_optimizers(self, value: Optional[dict[str, bool]]) -> NNRun:
             return replace(self, fused_optimizers=value)
     ```

   - In the metadata write, after `metadata["compile"] = self.compile.record()` (L1289), add:

     ```python
             if self.fused_optimizers is not None:
                 metadata["fused_optimizers"] = dict(self.fused_optimizers)
     ```

   - In `NNRun.load`, after `compile=_load_compile(metadata),` (L1450), add `fused_optimizers=_load_fused_optimizers(metadata),`.

   `state()` does not change, so no run id changes.

4. Record the flag after the resume restore, where precision and compile are recorded:
   - `src/nnx/nn/nn_model.py`: add `from .enum.optims import uses_fused` after `from .enum.nets import Nets` (L115). In `_train_impl`, extend the chain at L5780-L5784 to:

     ```python
                 run = (
                     run.with_resume_status(resume_status)
                     .with_precision(precision)
                     .with_compile(_record_of(compile_session))
                     .with_fused_optimizers({"default": uses_fused(optimizer)})  # after a resume restored its state
                 )
     ```

   - `src/nnx/trainer/trainer.py`: add `from ..nn.enum.optims import uses_fused` after `from ..nn.enum.checkpoints import Checkpoints` (L58). Replace L773 (`run = run.with_resume_status(resume_status).with_precision(precision)`) with:

     ```python
                 run = (
                     run.with_resume_status(resume_status)
                     .with_precision(precision)
                     .with_fused_optimizers({name: uses_fused(optimizer) for name, optimizer in optimizers.items()})
                 )
     ```

   A registered optimizer factory (`NNOptimFactoryParams`) builds its own optimizer; `uses_fused` records whatever it built.

5. `tests/test_optims_adamw.py`, `test_adamw_matches_native_adamw_with_param_group_overrides` (L38-L78) compares NNx's AdamW with a native unfused `torch.optim.AdamW` using `torch.equal`, so it fails once NNx builds fused. Make the native optimizer use the same kernel: add, as the last argument of `native = torch.optim.AdamW(...)` (after `eps=1e-6,`, L60):

   ```python
           fused=optimizer.param_groups[0]["fused"],  # FEAT-146: the same kernel NNx chose
   ```

   The test then still asserts bit-identical weights and moments.

6. New file `tests/test_optims_fused.py`:

   ```python
   """FEAT-146: the Adam family runs torch's fused kernel where torch has one.

   `Optims.ADAM`, `ADAM_AMSGRAD` and `ADAMW` pass `fused=True` when every
   parameter sits on a device type with fused kernels (CPU from torch 2.4) and
   has a float dtype the kernel takes; otherwise they leave `fused` unset as
   before. Run metadata records the choice per optimizer; the run id never
   sees it.
   """

   from __future__ import annotations

   import pytest
   import torch
   from torch import nn
   from torch.utils.data import DataLoader, TensorDataset

   import nnx.nn.enum.optims as optims_module
   from nnx import (
       Activations,
       Devices,
       Losses,
       Nets,
       NNModel,
       NNModelParams,
       NNOptimParams,
       NNParams,
       NNRun,
       NNTrainParams,
       Optims,
       build_optimizer,
   )
   from nnx.nn.enum.optims import fused_adam_supported, uses_fused

   ADAM_FAMILY = [Optims.ADAM, Optims.ADAM_AMSGRAD, Optims.ADAMW]


   def _adam(name: Optims, weight_decay: float = 0.0) -> NNOptimParams:
       return NNOptimParams(name=name, max_lr=1e-3, momentum=(0.9, 0.999), weight_decay=weight_decay)


   def _net(dtype: torch.dtype = torch.float32) -> nn.Module:
       torch.manual_seed(0)
       return nn.Sequential(nn.Linear(8, 32), nn.GELU(), nn.Linear(32, 3)).to(dtype)


   @pytest.mark.parametrize("name", ADAM_FAMILY, ids=lambda name: name.name)
   def test_the_adam_family_is_built_fused_on_cpu(name):
       optimizer = build_optimizer(_net(), _adam(name))
       assert [group["fused"] for group in optimizer.param_groups] == [True]
       assert uses_fused(optimizer)


   def test_sgd_and_unsupported_devices_keep_torchs_default(monkeypatch):
       sgd = build_optimizer(_net(), NNOptimParams.builder().sgd(max_lr=1e-2).build())
       assert not uses_fused(sgd)
       assert all(group.get("fused") is None for group in sgd.param_groups)
       monkeypatch.setattr(optims_module, "_fused_device_types", lambda: frozenset({"cuda"}))
       adam = build_optimizer(_net(), _adam(Optims.ADAM))
       assert [group["fused"] for group in adam.param_groups] == [None]
       assert not uses_fused(adam)


   def test_fused_adam_supported_checks_every_parameter():
       float_group = {"params": [nn.Parameter(torch.zeros(2))]}
       complex_group = {"params": [nn.Parameter(torch.zeros(2, dtype=torch.complex64))]}
       assert fused_adam_supported([float_group])
       assert not fused_adam_supported([float_group, complex_group])
       assert not fused_adam_supported([{"params": []}])


   @pytest.mark.parametrize(("dtype", "tol"), [(torch.float32, 1e-6), (torch.float64, 1e-12)], ids=["float32", "float64"])
   @pytest.mark.parametrize("name", ADAM_FAMILY, ids=lambda name: name.name)
   def test_fused_steps_stay_within_tolerance_of_the_default(name, dtype, tol, monkeypatch):
       """50 steps through NNx's fused build and through the default build
       (fusion switched off) leave weights equal within ``tol``; the kernels
       round differently, so they are not bit-identical."""

       def fifty_steps() -> torch.Tensor:
           net = _net(dtype)
           optimizer = build_optimizer(net, _adam(name, weight_decay=1e-2))
           generator = torch.Generator().manual_seed(1)
           for _ in range(50):
               x = torch.randn(16, 8, generator=generator).to(dtype)
               y = torch.randint(0, 3, (16,), generator=generator)
               optimizer.zero_grad()
               nn.functional.cross_entropy(net(x), y).backward()
               optimizer.step()
           return torch.cat([param.detach().flatten() for param in net.parameters()])

       fused = fifty_steps()
       monkeypatch.setattr(optims_module, "fused_adam_supported", lambda groups: False)
       default = fifty_steps()
       torch.testing.assert_close(fused, default, atol=tol, rtol=tol)


   def _model() -> NNModel:
       torch.manual_seed(0)
       return NNModel(
           net_params=NNParams(input_dim=4, output_dim=2, hidden_dims=[8], dropout_prob=0.0, activation=Activations.RELU),
           params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
       )


   def _train_params(optim: NNOptimParams, n_epochs: int = 1, **extra) -> NNTrainParams:
       generator = torch.Generator().manual_seed(0)
       data = TensorDataset(torch.randn(32, 4, generator=generator), torch.randint(0, 2, (32,), generator=generator))
       return NNTrainParams(n_epochs=n_epochs, seed=0, train_loader=DataLoader(data, batch_size=8), optim=optim, **extra)


   def test_run_metadata_records_the_fused_flag_outside_the_run_id(tmp_path, monkeypatch):
       monkeypatch.chdir(tmp_path)
       monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
       adam = NNOptimParams.builder().adam(max_lr=1e-2).build()
       fused = _model().train(params=_train_params(adam), salt="fused")
       assert fused.fused_optimizers == {"default": True}
       assert NNRun.load(fused.id).fused_optimizers == {"default": True}
       sgd = _model().train(params=_train_params(NNOptimParams.builder().sgd(max_lr=1e-2).build()))
       assert NNRun.load(sgd.id).fused_optimizers == {"default": False}
       monkeypatch.setattr(optims_module, "fused_adam_supported", lambda groups: False)
       unfused = _model().train(params=_train_params(adam, overwrite_existing=True), salt="fused")
       assert unfused.fused_optimizers == {"default": False}
       assert unfused.id == fused.id


   def test_a_resumed_run_keeps_the_implementation_its_checkpoint_used(tmp_path, monkeypatch):
       """load_state_dict restores each group's saved ``fused`` flag, so a run
       saved before FEAT-146 continues unfused, and metadata says so."""
       monkeypatch.chdir(tmp_path)
       monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
       adam = NNOptimParams.builder().adam(max_lr=1e-2).build()
       with monkeypatch.context() as patch:
           patch.setattr(optims_module, "fused_adam_supported", lambda groups: False)
           first = _model().train(params=_train_params(adam, n_epochs=1))
       resumed = _model().train(params=_train_params(adam, n_epochs=2, resume_from_run_id=first.id))
       assert resumed.fused_optimizers == {"default": False}
   ```

   The tests monkeypatch module attributes of `nnx.nn.enum.optims`, which `Optims.__call__` looks up at call time, so they take effect.

7. `tests/test_trainer.py`: append (it reuses the file's `_gan_like_model`, `_two_optimizer_params` and `_two_step`, L1281-L1333; "body" is Adam, "head" is SGD):

   ```python
   def test_trainer_run_metadata_records_the_fused_flag_per_optimizer(tmp_path, monkeypatch):
       """FEAT-146: the Adam "body" optimizer runs fused on CPU, the SGD "head" does not."""
       from nnx import NNRun

       monkeypatch.chdir(tmp_path)
       monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
       run = Trainer(_gan_like_model()).train(params=_two_optimizer_params(1), trainer_step_fn=_two_step)
       assert run.fused_optimizers == {"body": True, "head": False}
       assert NNRun.load(run.id).fused_optimizers == {"body": True, "head": False}
   ```

8. `docs/concepts.md`, §3.1, after the paragraph that ends "Per-group `NNParamGroupSpec` overrides apply to both exactly as for the other variants." (L228), add:

   ```markdown
   **Fused kernels.** `Optims.ADAM`, `ADAM_AMSGRAD` and `ADAMW` pass `fused=True` to torch when every parameter is on a device type with fused optimizer kernels in the installed torch (CUDA and XPU; CPU from torch 2.4; MPS from torch 2.5) and has a float64, float32, float16 or bfloat16 dtype. Otherwise `fused` stays unset and torch uses its default (foreach on CUDA, a per-parameter loop on CPU). The fused kernel rounds differently, so weights can differ from an unfused build in the last bits; the run id does not change. `metadata.yaml` records the outcome under `fused_optimizers` (`{default: true}` for `NNModel.train`, one entry per named optimizer for the Trainer), and `NNRun.load(id).fused_optimizers` reads it back. A resumed run keeps the implementation its checkpoint was saved with, because `load_state_dict` restores each group's `fused` flag. SGD variants and registered factories are unchanged.
   ```

9. `CHANGELOG.md`, under `## [Unreleased]` → `### Changed` (L9), add as the last bullet of that list:

   ```markdown
   - **Adam, AdamW and AMSGrad use torch's fused kernel where it exists.** `Optims.ADAM`, `ADAM_AMSGRAD` and `ADAMW` pass `fused=True` when every parameter is on a device with fused optimizer kernels (CUDA, XPU, CPU from torch 2.4, MPS from torch 2.5) and has a float dtype the kernel takes: about 2.5x faster per step on CPU. Weights can differ from earlier builds in the last bits; run ids do not change. `metadata.yaml` records the choice per optimizer under `fused_optimizers` (`NNRun.fused_optimizers`), and a resumed run keeps its checkpoint's implementation.
   ```

10. `docs/api.md` lists `NNRun`'s signature and its `with_*` methods, so regenerate it: `uv run python -m scripts.docs.build_api_reference`. `fused_adam_supported` and `uses_fused` stay in `nnx.nn.enum.optims` and are not added to `nnx.__all__` (neither is their neighbour `resolve_param_groups`).

**Worker setup.** Branch from `develop`. `uv sync --frozen --all-extras` installs torch and every extra the tests need. The tests run on CPU; with torch ≥ 2.4 CPU has fused kernels, so no GPU is needed.

## Acceptance criteria

- [ ] On CPU, `Optims.ADAM`, `ADAM_AMSGRAD` and `ADAMW` build optimizers whose every group has `fused=True`; SGD keeps `fused=None`; an Adam over parameters on a device without fused kernels keeps `fused=None`. Check: `uv run pytest tests/test_optims_fused.py -q -k "built_fused or default or every_parameter"`
- [ ] 50 fused steps stay within 1e-6 (FP32) and 1e-12 (FP64) of the unfused build for all three optimizers. Check: `uv run pytest tests/test_optims_fused.py -q -k tolerance`
- [ ] `metadata.yaml` records `fused_optimizers` (`{"default": True}` for Adam, `{"default": False}` for SGD), `NNRun.load` reads it back, and the run id is the same whether or not the run was fused. Check: `uv run pytest tests/test_optims_fused.py -q -k metadata`
- [ ] A run saved unfused resumes unfused and records `{"default": False}`. Check: `uv run pytest tests/test_optims_fused.py -q -k resumed`
- [ ] The Trainer records one entry per named optimizer (`{"body": True, "head": False}`). Check: `uv run pytest tests/test_trainer.py -q -k fused_flag_per_optimizer`
- [ ] NNx's AdamW still equals a native AdamW built with the same `fused` flag, bit for bit. Check: `uv run pytest tests/test_optims_adamw.py -q`
- [ ] The default configurations' run ids are unchanged. Check: `uv run pytest tests/test_optimizer_factories.py -q -k test_builtin_run_ids_are_unchanged`
- [ ] The optimizer, resume, precision and trainer suites pass. Check: `uv run pytest tests/test_optimizer_factories.py tests/test_optims_adamw.py tests/test_trainer.py tests/test_precision_execution.py tests/test_objective_engine.py -q`
- [ ] Written first: the new tests fail on `develop` (`fused_adam_supported` does not exist). Check: `uv run pytest tests/test_optims_fused.py -q` on `develop` with only the test file added
- [ ] The concepts paragraph and the CHANGELOG bullet are in place. Check: `grep -n "Fused kernels" docs/concepts.md && grep -n "Adam, AdamW and AMSGrad use torch's fused kernel" CHANGELOG.md`
- [ ] `docs/api.md` is regenerated and shows `with_fused_optimizers`. Check: `uv run python -m scripts.docs.build_api_reference && git diff --exit-code docs/api.md && grep -n "with_fused_optimizers" docs/api.md`
- [ ] Lint, format and types are clean. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/ && uv run pyright --warnings`
- [ ] The docs build is clean. Check: `uv run python -m scripts.docs.build_docs --check`

## Evidence

| Link | What it shows |
|---|---|
| [optims.py L120-L164](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/enum/optims.py#L120-L164) | The five optimizer constructors; none passes `fused=` |
| [optimizers.py L372-L407](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/optimizers.py#L372-L407) | `build_optimizer` dispatches built-ins through `Optims` for `NNModel` and `Trainer` |
| [nn_model.py L1043-L1053](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L1043-L1053) | Resume restores each optimizer with `load_state_dict`, which brings the saved `fused` flag back |
| [nn_model.py L5780-L5784](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L5780-L5784) | Where `NNModel.train` records resume status, precision and compile on the run |
| [trainer.py L773](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/trainer/trainer.py#L773) | Where `Trainer.train` records resume status and precision |
| [nn_run.py L912-L915](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/params/nn_run.py#L912-L915) | The `compile` record field this ticket copies (runtime only, not in the run id) |
| [nn_run.py L1281-L1289](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/params/nn_run.py#L1281-L1289) | `metadata.yaml` write of `resume`, `precision`, `compile` |
| [_update_engine.py L483-L495](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/_update_engine.py#L483-L495) | `scaler_step` already handles a fused optimizer's skipped step |
| [test_optims_adamw.py L38-L78](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_optims_adamw.py#L38-L78) | The bit-equality test against a native AdamW that must use the same kernel |
| [test_optimizer_factories.py L508-L513](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_optimizer_factories.py#L508-L513) | Pinned built-in run ids |
| [performance_avenues.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/performance_avenues.md) | §1 (no `fused=`; torch's default never fuses), §2(g) (2,037 → 821 µs), §3 rank 4 |

## Scope

**In:** `fused=True` for the three Adam-family `Optims` when supported; `fused_adam_supported`, `uses_fused`; `NNRun.fused_optimizers` in `metadata.yaml`; the recording in `NNModel.train` and `Trainer.train`; the adamw test update; the new tests, docs and CHANGELOG lines.

**Out:** a fused SGD (the SGD variants keep torch's default); `foreach=` for any optimizer; `capturable=` and CUDA graphs; changing the `fused` flag of a resumed optimizer; optimizers built by registered factories; parameter names in groups (FEAT-155).

## Dependencies

**Blocked by:** none.
**Blocks:** FEAT-155 (lands after this ticket by the plan's optimizer-factory order), FEAT-099 (#948) (it rewrites the `metadata.yaml` readers beside the one this ticket adds).
**Related:** #502 (FIX-035), #928 (FEAT-079, open), #948 (FEAT-099, open).
