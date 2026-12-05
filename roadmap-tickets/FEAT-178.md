---
id: FEAT-178
title: "[FEAT-178] Export a model as a torch.export / AOTInductor package"
labels: ["enhancement", "area: interoperability", "priority: P3", "roadmap: 2026-12-03"]
sources: ["ML phase 1", "LS opportunity 6", "R: Verdict by meaning"]
depends_on: ["FEAT-177"]
related_issues: [956, 865, 994]
status: READY
---

**Category:** Interoperability · **Priority:** P3 · **Size:** M · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`

## Summary

FEAT-178: NNx exports to ONNX, safetensors, the Hub and GGUF, but not to PyTorch's own deployment format: a `.pt2` package compiled ahead of time by AOTInductor. That package runs from Python or C++ without NNx or the model's Python code. This ticket adds `NNModel.to_pt2(path, example_input, *, dynamic_batch=True)`, which feature-detects torch ≥ 2.6. A test loads the package for the three FEAT-177 models and matches every logit at batches 1, 2, 3 and 7.

## Context

**What happens today.** `NNModel` has `to_onnx` (`src/nnx/nn/nn_model.py` L4338-L4551) and no other compiled export. `grep -rn --include="*.py" "aoti\|torch\.export\.export" src/nnx` finds nothing; the only `torch.export` use is `Dim` in `to_onnx`'s dynamo branch (L4466).

**What the roadmap study says.** The roadmap study ([reports/NNx research and ecosystem roadmap.md](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md#L625)) recommends that other languages consume NNx's artifacts, "`.pt2`/AOTInductor and ONNX first", because TorchScript is deprecated. Phase 1 of its plan ([L637](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md#L637)) is "`.pt2` export and executed ONNX parity for `TransformerNN` and `ConvNN`". FEAT-177 is the ONNX half; this ticket is the `.pt2` half.

**What was measured for this ticket** (torch 2.15.0, CPU, gcc):

| Model (`nnx.export_conformance`) | Compile | Package | Largest logit error, batches 1/2/3/7 |
|---|---|---|---|
| `MODEL` (`FeedFwdNN` 4-8-2) | 25 s | 1.69 MB | 0.0 |
| `TRANSFORMER_MODEL` | 23–25 s | 1.88 MB | 1.9e-6 |
| `CONV_MODEL` | 15–20 s | 1.71 MB | 0.0 |

Compile time rose to about 105 s on a loaded machine. The test file below took 96 s in total. Every refusal left nothing on disk, and every module's mixed train/eval mode was restored.

**Torch floor.** NNx supports torch ≥ 2.4 (`pyproject.toml` L88). Read in the torch sources:
- `torch._inductor.aoti_compile_and_package` and `torch._inductor.aoti_load_package` first appear in torch 2.6.0 (`torch/_inductor/__init__.py` L51 and L178); 2.4.1 and 2.5.1 have neither.
- `aoti_compile_and_package(..., package_path=...)` asserts that `package_path` is a `str` ending in `.pt2` (2.6.0 L109; 2.15.0 has the same check). NNx's partial files end in `.partial`, so the compile writes to `<partial>.pt2` and then moves it onto the partial.
- `torch.export.export` and `torch.export.Dim` exist at 2.4, but are reached only after the 2.6 check.

So `to_pt2` raises `RuntimeError` on torch < 2.6, and its tests skip there (the `floor-deps` lane runs torch 2.4.1). The method was run only on torch 2.15.0.

**Departure from the plan.** The plan asks for a conformance profile that loads the package. `nnx.export_conformance` records are ONNX-specific: their stages are `onnx.checker` and an ONNX Runtime session, `Profile.requires` names `onnx` / `onnxruntime`, and `validate_record` checks those fields. A `.pt2` record would need a second record format, and #994 (DEC-018) kept that module as it is. This ticket therefore proves parity with a pytest file that reuses FEAT-177's model templates and `build_model`, the same batches and the same tolerances (`rtol=1e-4, atol=1e-5`). A recorded `.pt2` profile is out of scope.

**History.**
- FEAT-107 (#956, open, P3) lands before this ticket. It adds `src/nnx/_onnx.py` with the shared example placement `example_inputs(example_input, *, net, device)`, which `to_onnx` and `netron_export` call. `to_pt2` calls it too (step 1) instead of copying `to_onnx`'s old normalization.
- #865 (FIX-108) landed on develop in #1168 (`a237f15`): `to_onnx` now stages its export in a hidden directory so its external-data file keeps the final name. A `.pt2` package is one file, so it does not apply.
- #994 (DEC-018, option A chosen on 2026-12-05): see the departure above.

**Background for the worker.**
- **`torch.export`:** captures a module's forward into an `ExportedProgram`, a graph with no Python control flow left (PyTorch 2.x, `torch.export.export(module, args, dynamic_shapes=...)`). `Dim("batch", min=1)` marks a dimension as symbolic. An example of size 1 in that dimension is fixed as a constant, so the example must have at least 2 rows.
- **AOTInductor:** TorchInductor's ahead-of-time mode. It compiles an `ExportedProgram` to C++/CUDA kernels in a shared library and packages it as a `.pt2` zip (`torch._inductor.aoti_compile_and_package`, torch ≥ 2.6). `torch._inductor.aoti_load_package(path)` returns a callable; C++ loads the same file with `torch::inductor::AOTIModelPackageLoader`. It needs a C++ compiler at compile time; the CI lanes already compile with Inductor (`tests/test_compile_execution.py`).
- **Partial files:** `_atomic_io.reserve_partial(path)` creates a hidden file beside `path`; `_atomic_io.commit_partial` flushes it and renames it onto `path`; `_atomic_io.discard_partial` deletes it. They live in `nnx._atomic_io` once FEAT-071 (#920) and FEAT-073 (#922) have landed (before them they were `nn_run`'s `_reserve_partial` / `_commit_partial` / `_discard_partial`), and FEAT-073 adds `from .. import _atomic_io` to `nn_model.py` and a test that forbids importing them from `nn_run`. `export_state_dict` uses the same three (L5182-L5187). Since #865 (#1168), `to_onnx` stages in a hidden directory instead (`_reserve_export_dir` / `_commit_export_dir` / `_discard_export_dir`), because its exporter writes external data beside the file; a `.pt2` package is one file, so `to_pt2` keeps the partial file.
- **Mode capture:** `_capture_training_modes(net)` records every module's `training` flag, and `_restore_training_modes` puts them back. This is the non-destructive contract in `docs/concepts.md` §13.2.

**Proposal.**

1. Apply this diff to `src/nnx/nn/nn_model.py`. It adds `to_pt2` right after `to_onnx` (which ends with `return path`: L4551 at `a237f15`, L4512 once FIX-129 (#886) and FEAT-107 (#956) have landed; the hunk header uses the latter and the diff applies by its context lines). Every helper it uses is already imported at the top of the module: the partial-file helpers through `from .. import _atomic_io`, which FEAT-073 (#922) adds, and `example_inputs` through FEAT-107's `from .._onnx import example_inputs, export_accepts_dynamo, export_kwargs`. `example_inputs(example_input, net=..., device=...)` is the placement `to_onnx` and `netron_export` share: one tensor or array becomes a 1-tuple, an array goes through a writable copy, and a floating input takes the net's floating dtype before the move to the device:

   ```diff
   --- a/src/nnx/nn/nn_model.py
   +++ b/src/nnx/nn/nn_model.py
   @@ -4511,6 +4511,104 @@
                )
            return path
    
   +    def to_pt2(
   +        self,
   +        path: Union[str, os.PathLike[str]],
   +        example_input: Union[torch.Tensor, tuple, np.ndarray],
   +        *,
   +        dynamic_batch: bool = True,
   +    ) -> str:
   +        """Compile the network ahead of time into a ``torch.export`` / AOTInductor ``.pt2`` package.
   +
   +        The package runs without NNx or Python model code: load it with
   +        ``torch._inductor.aoti_load_package(path)`` in Python, or with
   +        ``torch::inductor::AOTIModelPackageLoader`` in C++, and call it with
   +        the same positional tensors as the network.
   +
   +        Args:
   +            path: output file; must end in ``.pt2``. Missing parent
   +                directories are created.
   +            example_input: a tensor (or tuple of tensors for multi-input
   +                nets) with realistic shape and dtype, as for :meth:`to_onnx`.
   +                Floating inputs take the network's dtype; tensors move to
   +                the model's device, which the package is compiled for.
   +            dynamic_batch: when True (default), dimension 0 of every input
   +                is dynamic, so the package accepts any batch size; the
   +                example then needs a batch of 2 or more (``torch.export``
   +                fixes a batch of 1 as a constant). When False, the package
   +                accepts only the example's shapes.
   +
   +        Returns the path written. The network is put in eval mode for the
   +        capture and every module's mode is restored afterwards. The package
   +        is written beside ``path`` and renamed onto it only once complete,
   +        so a failed compile leaves an existing file untouched.
   +
   +        Compiling needs a C++ compiler (AOTInductor builds a shared library)
   +        and takes tens of seconds even for a small network. The package
   +        checks no input shapes beyond what the kernels need: a wrong
   +        feature width fails inside a kernel, not with a shape message.
   +
   +        Raises:
   +            RuntimeError: torch older than 2.6 (no
   +                ``torch._inductor.aoti_compile_and_package``).
   +            TypeError: a mapping example (keyword inputs).
   +            ValueError: a ``path`` not ending in ``.pt2``, or
   +                ``dynamic_batch=True`` with an example batch smaller than 2.
   +            Nothing is written on any of these refusals.
   +        """
   +        import torch._inductor  # not loaded by `import torch` on every version
   +
   +        compile_and_package = getattr(torch._inductor, "aoti_compile_and_package", None)
   +        if compile_and_package is None:
   +            raise RuntimeError(
   +                f"to_pt2() requires torch>=2.6 (torch._inductor.aoti_compile_and_package); this is torch "
   +                f"{torch.__version__}. Upgrade torch, or export with to_onnx()."
   +            )
   +        if isinstance(example_input, Mapping) or (
   +            isinstance(example_input, (tuple, list)) and any(isinstance(e, Mapping) for e in example_input)
   +        ):
   +            raise TypeError(
   +                "to_pt2() passes positional tensor inputs only; export a keyword-input module through a wrapper "
   +                "module whose forward takes them positionally"
   +            )
   +        target = os.fspath(path)
   +        if not target.endswith(".pt2"):
   +            raise ValueError(f"to_pt2() writes a .pt2 package; got path {target!r}")
   +        example = example_inputs(example_input, net=self.net, device=self.device)
   +        dynamic_shapes = None
   +        if dynamic_batch:
   +            if any(tensor.dim() == 0 or tensor.shape[0] < 2 for tensor in example):
   +                raise ValueError(
   +                    "to_pt2(dynamic_batch=True) needs an example batch of 2 or more rows: torch.export "
   +                    "specializes a batch of 1 to a constant. Pass a larger example, or dynamic_batch=False."
   +                )
   +            from torch.export import Dim
   +
   +            batch = Dim("batch", min=1)
   +            dynamic_shapes = tuple({0: batch} for _ in example)
   +        Path(target).parent.mkdir(parents=True, exist_ok=True)
   +        partial = _atomic_io.reserve_partial(target)
   +        training_modes = _capture_training_modes(self.net)
   +        self.net.eval()
   +        try:
   +            try:
   +                program = torch.export.export(self.net, example, dynamic_shapes=dynamic_shapes)
   +            finally:
   +                _restore_training_modes(training_modes)
   +            staged = partial + ".pt2"  # AOTInductor writes the package itself, to a path ending in .pt2
   +            try:
   +                compile_and_package(program, package_path=staged)
   +                os.replace(staged, partial)
   +            except BaseException:
   +                with contextlib.suppress(FileNotFoundError):
   +                    os.unlink(staged)
   +                raise
   +            _atomic_io.commit_partial(partial, target)
   +        except BaseException:
   +            _atomic_io.discard_partial(partial)
   +            raise
   +        return target
   +
        @classmethod
        def from_checkpoint(
            cls,
   ```

2. Add `tests/test_to_pt2.py`:

   ```python
   """FEAT-178: ``NNModel.to_pt2`` compiles a network with ``torch.export`` and AOTInductor, and the
   package computes the network's logits at every batch size."""
   
   from __future__ import annotations
   
   import os
   
   import numpy as np
   import pytest
   import torch
   import torch._inductor
   
   from nnx.export_conformance import CONV_MODEL, MODEL, TRANSFORMER_MODEL, build_model
   
   needs_aoti = pytest.mark.skipif(
       not hasattr(torch._inductor, "aoti_compile_and_package"), reason="to_pt2 needs torch>=2.6 (AOTInductor packages)"
   )
   
   
   def _inputs(config, batch: int, seed: int) -> torch.Tensor:
       generator = torch.Generator().manual_seed(seed)
       if config["net"] == "transformer":  # int64 token ids
           return torch.randint(0, config["vocab_size"], (batch, config["max_seq_len"]), generator=generator)
       return torch.randn(batch, config["input_dim"], generator=generator)
   
   
   def _modes(net: torch.nn.Module) -> list[tuple[str, bool]]:
       return [(name, module.training) for name, module in net.named_modules()]
   
   
   @needs_aoti
   @pytest.mark.parametrize("config", [MODEL, TRANSFORMER_MODEL, CONV_MODEL], ids=["feedfwd", "transformer", "conv"])
   def test_a_pt2_package_computes_the_networks_logits_at_every_batch(tmp_path, config):
       model = build_model(config)
       model.net.train()
       next(module for module in model.net.modules() if module is not model.net).eval()  # a mixed mode to restore
       modes = _modes(model.net)
       path = model.to_pt2(tmp_path / "out" / "model.pt2", _inputs(config, 2, 7))
       assert path == str(tmp_path / "out" / "model.pt2")
       assert sorted(os.listdir(tmp_path / "out")) == ["model.pt2"]
       assert _modes(model.net) == modes
       runner = torch._inductor.aoti_load_package(path)
       for batch in (1, 2, 3, 7):
           x = _inputs(config, batch, 1000 + batch)
           got = runner(x)
           expected = np.asarray(model.predict(x).logits)
           np.testing.assert_allclose(got.detach().numpy(), expected, rtol=1e-4, atol=1e-5)
   
   
   @needs_aoti
   def test_a_fixed_batch_package_accepts_a_one_row_example(tmp_path):
       model = build_model(MODEL)
       path = model.to_pt2(tmp_path / "model.pt2", _inputs(MODEL, 1, 7), dynamic_batch=False)
       x = _inputs(MODEL, 1, 1001)
       got = torch._inductor.aoti_load_package(path)(x)
       np.testing.assert_allclose(got.detach().numpy(), np.asarray(model.predict(x).logits), rtol=1e-4, atol=1e-5)
   
   
   @needs_aoti
   def test_refused_exports_write_nothing(tmp_path):
       model = build_model(MODEL)
       out = tmp_path / "out"
       with pytest.raises(ValueError, match=r"to_pt2\(\) writes a \.pt2 package; got path '.*model\.bin'"):
           model.to_pt2(out / "model.bin", torch.randn(2, 4))
       with pytest.raises(ValueError, match=r"to_pt2\(dynamic_batch=True\) needs an example batch of 2 or more rows"):
           model.to_pt2(out / "model.pt2", torch.randn(1, 4))
       with pytest.raises(TypeError, match=r"to_pt2\(\) passes positional tensor inputs only"):
           model.to_pt2(out / "model.pt2", {"x": torch.randn(2, 4)})
       assert not out.exists()
   
   
   def test_a_torch_without_aotinductor_packages_is_refused_before_anything_is_written(tmp_path, monkeypatch):
       monkeypatch.delattr(torch._inductor, "aoti_compile_and_package", raising=False)
       with pytest.raises(RuntimeError, match=r"to_pt2\(\) requires torch>=2\.6"):
           build_model(MODEL).to_pt2(tmp_path / "out" / "model.pt2", torch.randn(2, 4))
       assert not (tmp_path / "out").exists()
   
   
   def test_a_failed_compile_keeps_the_previous_package(tmp_path, monkeypatch):
       target = tmp_path / "model.pt2"
       target.write_bytes(b"previous")
   
       def failing_compile(program, package_path):
           with open(package_path, "wb") as handle:
               handle.write(b"half")
           raise RuntimeError("compiler failed")
   
       monkeypatch.setattr(torch._inductor, "aoti_compile_and_package", failing_compile, raising=False)
       with pytest.raises(RuntimeError, match="compiler failed"):
           build_model(MODEL).to_pt2(target, torch.randn(2, 4))
       assert target.read_bytes() == b"previous"
       assert sorted(p.name for p in tmp_path.iterdir()) == ["model.pt2"]
   ```

   Notes on the test file:
   - It imports the model templates and `build_model` from `nnx.export_conformance` (FEAT-177), so a `.pt2` claim covers exactly the models the ONNX claim covers.
   - The four compile tests are skipped on torch < 2.6 (`needs_aoti`). The refusal test is skipped there too, because the torch check comes first. The other two tests patch `torch._inductor` and run on every lane.
   - The reference is `model.predict(x).logits`, NNx's eval-mode forward, as `nnx.export_conformance` uses.

3. Docs:
   - `docs/capabilities.md`: after the ONNX bullet (L200-L204), add

     ```markdown
     - **`.pt2` export** (torch ≥ 2.6, no extra). `NNModel.to_pt2(path, example_input)`
       captures the network with `torch.export` and compiles it with AOTInductor
       into one `.pt2` package that Python (`torch._inductor.aoti_load_package`)
       and C++ (`torch::inductor::AOTIModelPackageLoader`) load without NNx.
       Compiling needs a C++ compiler. `tests/test_to_pt2.py` matches every logit
       of the three models of [Export conformance](export-conformance.md) §1 at
       batches 1, 2, 3 and 7.
     ```
   - `docs/export-conformance.md`, second table of §1 ("Every other export stays at the level its evidence supports"), add a row after the quantized INT8 row:

     ```markdown
     | `.pt2` package (`NNModel.to_pt2`, torch ≥ 2.6) | `tests/test_to_pt2.py` loads it with `torch._inductor.aoti_load_package` and compares every logit for the feed-forward, transformer and conv models above at batches 1, 2, 3 and 7 (`rtol=1e-4`, `atol=1e-5`) | executed by PyTorch's AOTInductor runtime (not ONNX; no conformance record) |
     ```
   - `docs/concepts.md` §13.2 list (L1888): after the line `` - `NNModel.to_onnx` `` add the line `` - `NNModel.to_pt2` ``.
   - Regenerate `docs/api.md` (`@api nnx.nn.nn_model.NNModel` renders every public method): `uv run python -m scripts.docs.build_api_reference`.

4. `CHANGELOG.md`, `[Unreleased]` → `### Added` (L65):

   ```markdown
   - **`.pt2` export.** `NNModel.to_pt2(path, example_input, *, dynamic_batch=True)` compiles the network with `torch.export` and AOTInductor into a package that Python and C++ load without NNx. Needs torch ≥ 2.6 and a C++ compiler; older torch raises `RuntimeError`.
   ```

**Worker setup.** Branch from `develop` after FEAT-177, FEAT-073 (#922) and FEAT-107 (#956) have merged. `uv sync --frozen --extra dev` (torch 2.15.0 from `uv.lock`). A C++ compiler must be on `PATH` (`g++` or `clang++`; the CI images have one). Set `TORCHINDUCTOR_COMPILE_THREADS=1` on a machine with little memory.

## Acceptance criteria

- [ ] `test_a_pt2_package_computes_the_networks_logits_at_every_batch` (feedfwd, transformer, conv): the package is the only file in its new directory, every module's mode is restored, and the loaded package matches `predict` at batches 1, 2, 3 and 7 within `rtol=1e-4, atol=1e-5`. Check: `uv run pytest tests/test_to_pt2.py -k every_batch`
- [ ] `test_a_fixed_batch_package_accepts_a_one_row_example`: `dynamic_batch=False` with a one-row example compiles and matches. Check: `uv run pytest tests/test_to_pt2.py -k fixed_batch`
- [ ] `test_refused_exports_write_nothing`: a `.bin` path, a one-row example with a dynamic batch, and a mapping example raise `ValueError`, `ValueError` and `TypeError` with the messages of step 1; the output directory is not created. Check: `uv run pytest tests/test_to_pt2.py -k refused`
- [ ] `test_a_torch_without_aotinductor_packages_is_refused_before_anything_is_written`: `RuntimeError` "to_pt2() requires torch>=2.6"; nothing created. Check: `uv run pytest tests/test_to_pt2.py -k without_aotinductor`
- [ ] `test_a_failed_compile_keeps_the_previous_package`: a compile that writes half a package and raises leaves the old `model.pt2` byte for byte and no other file. Check: `uv run pytest tests/test_to_pt2.py -k failed_compile`
- [ ] On the FEAT-177 branch without step 1, all 7 tests fail (`AttributeError: 'NNModel' object has no attribute 'to_pt2'`). Check: `uv run pytest tests/test_to_pt2.py` reports 7 failed
- [ ] The existing export and mode-restoring tests still pass. Check: `uv run pytest tests/test_to_onnx_inputs.py tests/test_inference_helpers_preserve_training_mode.py tests/test_compile_execution.py`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] `docs/api.md` is regenerated and the docs build passes. Check: `uv run python -m scripts.docs.build_api_reference && uv run python -m scripts.docs.build_docs --check`
- [ ] The CHANGELOG bullet of step 4 is under `[Unreleased]` → `### Added`. Check: `grep -n "\.pt2. export" CHANGELOG.md`

## Evidence

| Location | What it shows |
|---|---|
| [nn_model.py L4338-L4551](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L4338-L4551) | `to_onnx`: example normalization, `Dim("batch", min=1)` and mode restore that `to_pt2` follows |
| [nn_model.py L5182-L5187](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L5182-L5187) | `export_state_dict`: the partial file that `to_pt2` follows |
| [nn_model.py L3-L19, L112, L136-L144](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L112) | `contextlib`, `Mapping`, `Path`, `_capture_training_modes`, `_restore_training_modes` already imported; the partial-file helpers come from `nnx._atomic_io` after FEAT-073 (#922), and `example_inputs` from `nnx._onnx` after FEAT-107 (#956) |
| [pyproject.toml L88](https://github.com/thekaveh/NNx/blob/747ac31/pyproject.toml#L88) | `torch>=2.4` |
| [docs/capabilities.md L200-L204](https://github.com/thekaveh/NNx/blob/747ac31/docs/capabilities.md#L200-L204) | The export bullets |
| [docs/concepts.md L1878-L1890](https://github.com/thekaveh/NNx/blob/747ac31/docs/concepts.md#L1878-L1890) | §13.2 non-destructive helpers list |
| [docs/export-conformance.md L26-L38](https://github.com/thekaveh/NNx/blob/747ac31/docs/export-conformance.md#L26-L38) | "Every other export" table |
| [Roadmap report L625](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md#L625), [L637](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md#L637) | `.pt2`/AOTInductor first for other languages; phase 1 |
| [Libraries note L520-L526](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/libraries_specialized_infra.md#L520-L526) | Opportunity 6 |
| torch 2.4.1, 2.5.1, 2.6.0, 2.15.0 sources: `torch/_inductor/__init__.py` | `aoti_compile_and_package` / `aoti_load_package` from 2.6.0; `.pt2` suffix assertion |
| #956, #865, #994 | Shared export arguments; external data; conformance module placement |

## Scope

**In:** `NNModel.to_pt2`, `tests/test_to_pt2.py`, the capabilities, export-conformance and concepts lines, the CHANGELOG bullet.

**Out:**
- A recorded `.pt2` conformance profile in `nnx.export_conformance` (needs a second record format; see #994).
- GPU packages (the method compiles for the model's device, but only CPU is tested), `inductor_configs`, several models in one package.
- `GenerativeNNModel` generation loops (only the network's forward is exported) and keyword-input networks (refused, as in `to_onnx`).
- Graph networks: `to_onnx` refuses them through `onnx_export_unsupported`; `to_pt2` does not check that flag and is untested on them, so `torch.export`'s own error surfaces.
- An input-shape guard in front of the package.

## Dependencies

**Blocked by:** FEAT-177 (`TRANSFORMER_MODEL`, `CONV_MODEL` and `build_model` for the transformer and conv nets), FEAT-073 (#922) (it moves the partial-file helpers this ticket's diff calls into `nnx._atomic_io`), FEAT-107 (#956) (`nnx._onnx.example_inputs`, which `to_pt2` calls).
**Blocks:** none.
**Related:** #865, #994; FEAT-177.
