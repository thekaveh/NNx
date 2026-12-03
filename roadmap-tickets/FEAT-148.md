---
id: FEAT-148
title: "[FEAT-148] Let NNx-built DataLoaders use workers and pinned memory"
labels: ["enhancement", "area: data", "priority: P2", "roadmap: 2026-12-03"]
sources: ["PERF §1 and §3 rank 8", "R: Measured hot spots and Ranked avenues rank 5"]
depends_on: []
related_issues: [222]
status: READY
---

**Category:** Data · **Priority:** P2 · **Size:** M · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`

## Summary

FEAT-148: The three dataset wrappers that build plain `DataLoader`s, `NNDataset`, `NNTabularDataset` and `NNPreferenceDataset`, always build them in-process (`num_workers=0`) and unpinned, and training copies every batch to the device with a blocking `.to(device)`. A GPU then waits for each batch to be loaded and copied. Add `n_workers: int = 0`, `pin_memory: bool = False` and `persistent_workers: bool = False` to these three classes and pass them to all of their loaders; seed workers with the existing `dataloader_worker_init_fn`. In training, copy a pinned CPU tensor to an accelerator with `non_blocking=True`. The defaults build exactly today's loaders, `state()` records an option only when it differs from its default, and no run id changes.

## Context

**What happens today.** Every loader the wrappers build takes only a dataset, a batch size and `shuffle`:
- `src/nnx/nn/dataset/nn_dataset.py` L155-L173: `DataLoader(shuffle=True, dataset=train_dataset, batch_size=resolved_batch_sizes[0])`, and the same for validation and test.
- `src/nnx/nn/dataset/nn_tabular_dataset.py` L462-L479: `DataLoader(train_ds, batch_size=resolved_batch_sizes[0], shuffle=True)`, and so on.
- `src/nnx/nn/dataset/nn_preference_dataset.py` L218-L232: the same pattern.

The supervised forward moves each batch with `_to_device` (`nn_model.py` L2672-L2676: `to(device)`) and `Y = Y.to(self.device)` (L6591), never with `non_blocking`. `grep -rn "pin_memory\|persistent_workers\|non_blocking" src/nnx` finds only `lr_finder.py`'s check for a live persistent-worker iterator.

**Which class owns the settings.** The dataset wrappers, for three reasons:
- They are where NNx builds a `DataLoader` a user trains from, and they already own the per-loader setting `batch_sizes`.
- `NNTrainParams` does not build loaders: `train_loader` / `val_loader` accept any re-iterable of batches (`nn_train_params.py` L257-L262), and rebuilding a caller's `DataLoader` with workers would drop its sampler, generator and collate function.
- `NNGraphDataset` already owns `n_workers` (L122, default 4) for its neighbor loader, with `worker_init_fn=dataloader_worker_init_fn` (L226-L236) and an omit-unless-used `state()` entry (L261-L263). This ticket gives the three other wrappers the same field name, `n_workers`, rather than torch's `num_workers`, so all four wrappers spell it alike.

**Why it matters.** PyTorch's performance tuning guide recommends `num_workers > 0` to overlap loading with training and `pin_memory=True` for faster asynchronous host-to-GPU copies. The roadmap study ([reports/NNx research and ecosystem roadmap.md](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md), "Measured hot spots", "Ranked avenues" rank 5; [performance_avenues.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/performance_avenues.md) §1 and §3 rank 8) found no way to ask an NNx-built loader for either. The gain depends on the workload (image decoding and augmentation gain most) and was not measured.

**History.** #222 (FIX-012) made resume read `train_loader.num_workers` through a safe capability check (`_loader_num_workers`, `nn_model.py` L263-L274) and kept the warning "exact warm-resume continuity requires train_loader.num_workers=0; worker-local RNG state cannot be reconstructed" (L1063-L1069). That warning now also fires for a wrapper built with `n_workers > 0`, which is correct.

**Background for the worker.**
- *Workers* (`DataLoader(num_workers=N)`): N subprocesses load and collate batches in parallel. The main process still draws the shuffle order and one base seed per epoch from the global torch RNG, in the same order as with `num_workers=0`, so a dataset without random transforms yields the same batches; checked for this ticket by training identical weights (see the test in step 8). A random transform running in a worker draws from that worker's stream, so augmented runs differ from in-process ones. Workers need a picklable dataset; the wrappers' `Subset`, `SplitView`, `TensorDataset` and `_PreferenceCorpus` are.
- *`worker_init_fn`*: `nnx.seeding.dataloader_worker_init_fn` (`seeding.py` L314-L324) seeds each worker's NumPy and Python `random` from torch's per-worker seed, as `NNGraphDataset` already does.
- *`persistent_workers=True`* keeps the workers alive between epochs. The loader then draws the base seed only once, so later epochs consume fewer global random numbers and the run differs from one without it. torch refuses it with `num_workers=0`; NNx refuses earlier with its own message.
- *Pinned memory and `non_blocking`*: `pin_memory=True` makes the loader return batches in page-locked host memory. A copy from pinned memory with `tensor.to(device, non_blocking=True)` is queued on the current CUDA stream and returns at once; the kernels that read the batch run after it on the same stream, and the caching host allocator keeps the pinned block alive until the copy finishes. Without a GPU, torch warns that pinned memory is not used and the option does nothing. Only host-to-device copies are made non-blocking; nothing is copied back without blocking.
- `Tensor.is_pinned()`, `non_blocking=`, `num_workers`, `pin_memory` and `persistent_workers` all exist at NNx's torch floor (2.4); nothing is feature-detected.

**Proposal.**

1. `src/nnx/nn/dataset/nn_dataset_base.py`:
   - Change `from typing import Optional, Protocol` to `from typing import Any, Optional, Protocol`, and add below it:

     ```python

     from ..._validation import require_count
     from ...seeding import dataloader_worker_init_fn
     ```

   - After `class NNDatasetBase` (end of file), add the two private helpers:

     ```python
     def _loader_options(dataset: Any, owner: str) -> dict[str, Any]:
         """The ``DataLoader`` keyword arguments that ``dataset``'s ``n_workers``,
         ``pin_memory`` and ``persistent_workers`` ask for, after validating them
         (``n_workers`` is normalized to ``int`` in place). Empty at the defaults,
         so a default dataset builds exactly the loaders it built before
         (FEAT-148). Workers get :func:`~nnx.seeding.dataloader_worker_init_fn`."""
         n_workers = require_count(dataset.n_workers, "n_workers", owner=owner, minimum=0)
         object.__setattr__(dataset, "n_workers", n_workers)
         for name in ("pin_memory", "persistent_workers"):
             value = getattr(dataset, name)
             if not isinstance(value, bool):
                 raise ValueError(f"{owner}.{name} must be a bool, got {value!r}")
         if dataset.persistent_workers and n_workers == 0:
             raise ValueError(f"{owner}.persistent_workers=True needs n_workers > 0, got n_workers=0")
         options: dict[str, Any] = {}
         if n_workers:
             options["num_workers"] = n_workers
             options["worker_init_fn"] = dataloader_worker_init_fn
         if dataset.pin_memory:
             options["pin_memory"] = True
         if dataset.persistent_workers:
             options["persistent_workers"] = True
         return options


     def _loader_state(dataset: Any) -> dict[str, Any]:
         """The loader options a dataset's ``state()`` records: only those that
         differ from their defaults, so a default dataset's state is unchanged
         (FEAT-148)."""
         state: dict[str, Any] = {}
         if dataset.n_workers:
             state["n_workers"] = dataset.n_workers
         if dataset.pin_memory:
             state["pin_memory"] = True
         if dataset.persistent_workers:
             state["persistent_workers"] = True
         return state
     ```

   The refusals, all `ValueError`, are: from `require_count`, "`<Owner> requires n_workers >= 0, got -1`" and "`<Owner> requires n_workers to be an integer >= 0, got 1.0 of type float`"; "`<Owner>.pin_memory must be a bool, got 'yes'`" (likewise for `persistent_workers`); "`<Owner>.persistent_workers=True needs n_workers > 0, got n_workers=0`".

2. In each of the three wrappers, add these fields as the last fields of the class:

   ```python
       # FEAT-148: DataLoader workers, pinned host memory and persistent
       # workers for all three loaders. The defaults build today's loaders
       # (in-process, unpinned); state() records only a non-default value.
       n_workers: int = 0
       pin_memory: bool = False
       persistent_workers: bool = False
   ```

   and append this paragraph to the class docstring:

   ```text
   ``n_workers``, ``pin_memory`` and ``persistent_workers`` go to all
   three ``DataLoader``s (FEAT-148). The defaults (``0``, ``False``,
   ``False``) load in the training process, unpinned, as before;
   ``persistent_workers=True`` needs ``n_workers > 0``. Workers are seeded
   with :func:`nnx.seeding.dataloader_worker_init_fn`. ``state()`` records
   an option only when it differs from its default.
   ```

   The options are validated directly after `batch_sizes`, so a bad option fails before any dataset factory, tokenizer or split runs (the FIX-022 rule the batch sizes follow).

3. `src/nnx/nn/dataset/nn_dataset.py` (`NNDataset`):
   - Import: `from .nn_dataset_base import NNDatasetBase, _loader_options, _loader_state`.
   - Fields after `eval_transform` (L79).
   - After `requested = require_batch_sizes(self.batch_sizes, owner="NNDataset")` (L95) add `options = _loader_options(self, "NNDataset")`.
   - Add `**options` as the last argument of the three `DataLoader(...)` calls (L156, L166, L172).
   - After the `eval_transform` state block (L196), before `object.__setattr__(self, "_state", state)` (L198), add `state.update(_loader_state(self))`.

4. `src/nnx/nn/dataset/nn_tabular_dataset.py` (`NNTabularDataset`):
   - Same import change.
   - Fields after `standardizer` (L198).
   - After `requested = require_batch_sizes(self.batch_sizes, owner="NNTabularDataset")` (L215) add `options = _loader_options(self, "NNTabularDataset")`.
   - `**options` as the last argument of the three `DataLoader(...)` calls (L465, L473, L478).
   - Before `object.__setattr__(self, "_state", state)` (L503) add `state.update(_loader_state(self))`.

5. `src/nnx/nn/dataset/nn_preference_dataset.py` (`NNPreferenceDataset`):
   - Same import change.
   - Fields after `seed` (L129).
   - After `requested = require_batch_sizes(self.batch_sizes, owner="NNPreferenceDataset")` (L161) add `options = _loader_options(self, "NNPreferenceDataset")`.
   - `**options` as the last argument of the three `DataLoader(...)` calls (L221, L226, L231).
   - In the `_state` dict (L244-L254), add `**_loader_state(self),` after `pad_token_id=self.pad_token_id,` (L253).

6. `src/nnx/nn/nn_model.py`:
   - Replace `_to_device` (L2672-L2676) with:

     ```python
     def _copies_async(value: Any, device: torch.device) -> bool:
         """Whether ``value``'s copy to ``device`` may run without blocking the
         host: a pinned CPU tensor going to an accelerator (FEAT-148). The copy
         is queued on the current stream, before the kernels that read it."""
         return (
             device.type != "cpu"
             and isinstance(value, torch.Tensor)
             and value.device.type == "cpu"
             and value.is_pinned()
         )


     def _to_device(value: Any, device: torch.device) -> Any:
         """Move a tensor (or anything with ``.to``, e.g. a graph batch) to the
         device; other values pass through. A pinned CPU tensor is copied with
         ``non_blocking=True`` (FEAT-148)."""
         to = getattr(value, "to", None)
         if not callable(to):
             return value
         return to(device, non_blocking=True) if _copies_async(value, device) else to(device)
     ```

     The `device.type != "cpu"` test comes first, so a CPU model never calls `is_pinned()`.

   - In `_fwd_outputs`, replace `Y = Y.to(self.device)` (L6591) with `Y = Y.to(self.device, non_blocking=_copies_async(Y, self.device))`. A target without `.to` still fails here as before.

   `_to_device` also serves `predict()`'s `_inference_forward` (L6522-L6523), `link_tasks.py`, `ranking.py` and `viz/summary.py`, which therefore copy pinned batches without blocking too.

7. Docs:
   - `docs/quickstart-recipes.md` §2.5, after the paragraph that ends "`NNGraphDataset(sampler="full")` rejects every explicit size, since the whole graph is always one batch." (before `### 2.6. Custom metrics`), add:

     ```markdown
     **Loader workers and pinned memory.** `NNDataset`, `NNTabularDataset` and
     `NNPreferenceDataset` also take `n_workers` (default `0`: load in the
     training process), `pin_memory` (default `False`) and `persistent_workers`
     (default `False`; needs `n_workers > 0`), and pass them to all three of
     their `DataLoader`s. Workers are seeded with
     `nnx.seeding.dataloader_worker_init_fn`. `pin_memory=True` helps a CUDA
     model only: training then copies each pinned batch with
     `non_blocking=True`. The shuffle order does not depend on `n_workers`, so
     a dataset without random transforms yields the same batches. Random
     transforms in workers draw from per-worker streams, `persistent_workers=True`
     draws fewer numbers from the global stream, and an exact warm resume needs
     `n_workers=0` (NNx warns otherwise). `NNGraphDataset` keeps its own
     `n_workers` (default `4`) for the neighbor sampler. `state()` records an
     option only when it differs from its default; loaders never enter a run id.
     ```

   - `CHANGELOG.md`, under `## [Unreleased]` → `### Added` (L65), add as the last bullet of that list:

     ```markdown
     - **Dataset loaders can use workers and pinned memory.** `NNDataset`, `NNTabularDataset` and `NNPreferenceDataset` take `n_workers`, `pin_memory` and `persistent_workers` (defaults `0`, `False`, `False`: the loaders they built before) and pass them to their train, validation and test `DataLoader`s, seeding workers with `dataloader_worker_init_fn`. Training copies a pinned batch to an accelerator with `non_blocking=True`. Run ids do not change.
     ```

   - `docs/api.md` shows the three classes' signatures: regenerate it with `uv run python -m scripts.docs.build_api_reference`. The helpers are private and are not exported.

8. Tests: append to `tests/test_dataset_batch_sizes.py`, which already defines `_CountingVision`, `_CountingTokenizer` and `_TRIPLES` and imports `np`, `pd`, `pytest`, `torch` and the NNx classes used below:

   ```python
   # --- FEAT-148: loader workers, pinned memory, persistent workers -------------------

   LOADER_KINDS = ["vision", "tabular", "preference"]
   _LOADER_OPTIONS = ("n_workers", "pin_memory", "persistent_workers")


   def _with_options(kind: str, tmp_path, tokenizer=None, **options):
       if kind == "vision":
           return NNDataset(
               ds_class=_CountingVision,
               root_dir=str(tmp_path),
               download=False,
               batch_sizes=(8, None, None),
               seed=0,
               **options,
           )
       if kind == "tabular":
           frame = pd.DataFrame({"x": np.arange(20, dtype=float), "y": np.arange(20) % 2})
           return NNTabularDataset(
               df=frame, feature_cols=["x"], target_col="y", batch_sizes=(4, None, None), seed=0, **options
           )
       return NNPreferenceDataset(
           prompts=["p"] * _TRIPLES,
           chosen=["c"] * _TRIPLES,
           rejected=["r"] * _TRIPLES,
           tokenizer=tokenizer or _CountingTokenizer(),
           batch_sizes=(4, None, None),
           seed=0,
           **options,
       )


   def _loaders(ds) -> list:
       return [loader for loader in (ds.train_loader, ds.val_loader, ds.test_loader) if loader is not None]


   @pytest.mark.parametrize("kind", LOADER_KINDS)
   def test_default_loader_options_build_todays_loaders_and_state(kind, tmp_path):
       ds = _with_options(kind, tmp_path)
       for loader in _loaders(ds):
           assert (loader.num_workers, loader.pin_memory, loader.persistent_workers) == (0, False, False)
           assert loader.worker_init_fn is None
       assert not set(_LOADER_OPTIONS) & set(ds.state())


   @pytest.mark.parametrize("kind", LOADER_KINDS)
   def test_loader_options_reach_every_loader_and_the_state(kind, tmp_path):
       from nnx.seeding import dataloader_worker_init_fn

       ds = _with_options(kind, tmp_path, n_workers=np.int64(2), pin_memory=True, persistent_workers=True)
       assert ds.n_workers == 2 and type(ds.n_workers) is int
       for loader in _loaders(ds):
           assert (loader.num_workers, loader.pin_memory, loader.persistent_workers) == (2, True, True)
           assert loader.worker_init_fn is dataloader_worker_init_fn
       assert {name: ds.state()[name] for name in _LOADER_OPTIONS} == {
           "n_workers": 2,
           "pin_memory": True,
           "persistent_workers": True,
       }


   @pytest.mark.parametrize("kind", LOADER_KINDS)
   @pytest.mark.parametrize(
       ("options", "message"),
       [
           (dict(n_workers=-1), r"requires n_workers >= 0, got -1"),
           (dict(n_workers=1.0), r"requires n_workers to be an integer >= 0"),
           (dict(pin_memory="yes"), r"\.pin_memory must be a bool, got 'yes'"),
           (dict(persistent_workers=True), r"\.persistent_workers=True needs n_workers > 0, got n_workers=0"),
       ],
   )
   def test_bad_loader_options_fail_before_any_dataset_work(kind, options, message, tmp_path):
       _CountingVision.calls = 0
       tok = _CountingTokenizer()
       with pytest.raises(ValueError, match=message):
           _with_options(kind, tmp_path, tokenizer=tok, **options)
       assert _CountingVision.calls == 0 and tok.calls == 0


   def _seeded_fit(tmp_path, **options):
       from nnx import set_seed

       generator = np.random.default_rng(0)
       frame = pd.DataFrame({"a": generator.normal(size=120), "b": generator.normal(size=120), "y": np.arange(120) % 3})
       ds = NNTabularDataset(
           df=frame, feature_cols=["a", "b"], target_col="y", batch_sizes=(16, None, None), seed=0, **options
       )
       set_seed(0)
       model = NNModel(
           net_params=NNParams(input_dim=2, output_dim=3, hidden_dims=[8], dropout_prob=0.0, activation=Activations.RELU),
           params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
       )
       run = model.train(
           params=NNTrainParams(
               n_epochs=2,
               seed=0,
               train_loader=ds.train_loader,
               val_loader=ds.val_loader,
               optim=NNOptimParams.builder().adam(max_lr=1e-2).build(),
               overwrite_existing=True,
           )
       )
       return run.id, [param.detach().clone() for param in model.net.parameters()]


   def test_worker_processes_train_the_same_weights_under_the_same_run_id(tmp_path, monkeypatch):
       """Two workers serve the same shuffled batches as in-process loading (the
       shuffle and the workers' base seed are drawn in the main process either
       way), so a seeded fit trains identical weights; loaders never enter the
       run id."""
       monkeypatch.chdir(tmp_path)
       monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
       in_process_id, in_process = _seeded_fit(tmp_path)
       workers_id, workers = _seeded_fit(tmp_path, n_workers=2)
       assert workers_id == in_process_id
       assert all(torch.equal(a, b) for a, b in zip(workers, in_process, strict=True))


   def test_a_pinned_batch_is_copied_without_blocking(monkeypatch):
       from nnx.nn.nn_model import _to_device

       calls = []
       real_to = torch.Tensor.to

       def spy(self, *args, **kwargs):
           calls.append(kwargs.get("non_blocking", False))
           return real_to(self, *args, **kwargs)

       monkeypatch.setattr(torch.Tensor, "to", spy)
       batch = torch.ones(2)
       _to_device(batch, torch.device("meta"))  # not pinned
       monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self, *args: True)
       _to_device(batch, torch.device("cpu"))  # pinned, but a CPU model needs no copy
       moved = _to_device(batch, torch.device("meta"))  # pinned, to another device
       assert calls == [False, False, True]
       assert moved.device.type == "meta"


   @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
   def test_a_pinned_loader_trains_on_cuda_like_an_unpinned_one(tmp_path, monkeypatch):
       from nnx import set_seed

       monkeypatch.chdir(tmp_path)
       monkeypatch.setenv("NNX_TQDM_DISABLE", "1")

       def fit(pin_memory: bool) -> list:
           frame = pd.DataFrame({"a": np.linspace(-1, 1, 64), "y": np.arange(64) % 2})
           ds = NNTabularDataset(
               df=frame, feature_cols=["a"], target_col="y", batch_sizes=(8, None, None), seed=0, pin_memory=pin_memory
           )
           set_seed(0)
           model = NNModel(
               net_params=NNParams(
                   input_dim=1, output_dim=2, hidden_dims=[8], dropout_prob=0.0, activation=Activations.RELU
               ),
               params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CUDA, loss=Losses.CROSS_ENTROPY),
           )
           model.train(
               params=NNTrainParams(
                   n_epochs=2,
                   seed=0,
                   train_loader=ds.train_loader,
                   optim=NNOptimParams.builder().adam(max_lr=1e-2).build(),
                   overwrite_existing=True,
               )
           )
           return [param.detach().cpu() for param in model.net.parameters()]

       for pinned, unpinned in zip(fit(True), fit(False), strict=True):
           torch.testing.assert_close(pinned, unpinned, atol=1e-6, rtol=1e-6)
   ```

   The pinned-copy test fakes `is_pinned` and copies to the `meta` device, because a CPU-only machine cannot allocate pinned memory. The CUDA test skips without a GPU.

**Worker setup.** Branch from `develop`. `uv sync --frozen --all-extras` installs torch and every extra the tests need (the vision test needs `torchvision`, which the `vision` extra installs). The worker test starts two subprocesses; it takes about two seconds.

## Acceptance criteria

- [ ] At the defaults, all three wrappers build loaders with `num_workers=0`, `pin_memory=False`, `persistent_workers=False` and no `worker_init_fn`, and their `state()` has no new key. Check: `uv run pytest tests/test_dataset_batch_sizes.py -q -k default_loader_options`
- [ ] `n_workers=np.int64(2), pin_memory=True, persistent_workers=True` reach every loader of every wrapper (with `dataloader_worker_init_fn`), `n_workers` is normalized to `int`, and `state()` records the three options. Check: `uv run pytest tests/test_dataset_batch_sizes.py -q -k reach_every_loader`
- [ ] A negative or non-integer `n_workers`, a non-bool flag and `persistent_workers=True` with `n_workers=0` raise `ValueError` with the messages of Proposal step 1, before any dataset factory or tokenizer call. Check: `uv run pytest tests/test_dataset_batch_sizes.py -q -k bad_loader_options`
- [ ] A seeded tabular fit with `n_workers=2` trains bit-identical weights under the same run id as with `n_workers=0`. Check: `uv run pytest tests/test_dataset_batch_sizes.py -q -k same_weights_under_the_same_run_id`
- [ ] `_to_device` passes `non_blocking=True` only for a pinned CPU tensor going to a non-CPU device. Check: `uv run pytest tests/test_dataset_batch_sizes.py -q -k copied_without_blocking`
- [ ] The default configurations' run ids are unchanged. Check: `uv run pytest tests/test_optimizer_factories.py -q -k test_builtin_run_ids_are_unchanged`
- [ ] The existing dataset, resume and training suites pass unchanged, including FIX-012's worker warning tests. Check: `uv run pytest tests/test_dataset_batch_sizes.py tests/test_nn_dataset.py tests/test_preprocessing.py tests/test_paradigms_dpo.py tests/test_resume_parity.py tests/test_train_integration.py tests/test_component_resume.py -q`
- [ ] Written first: the new tests fail on `develop` (the wrappers reject `n_workers`). Check: `uv run pytest tests/test_dataset_batch_sizes.py -q -k "loader_options or same_weights or without_blocking"` on `develop` with only the tests added
- [ ] On a CUDA machine, a pinned loader trains the same weights as an unpinned one within 1e-6. Check: `uv run pytest tests/test_dataset_batch_sizes.py -q -k pinned_loader_trains_on_cuda` (skips without CUDA)
- [ ] The recipe paragraph and CHANGELOG bullet are in place. Check: `grep -n "Loader workers and pinned memory" docs/quickstart-recipes.md && grep -n "Dataset loaders can use workers and pinned memory" CHANGELOG.md`
- [ ] `docs/api.md` is regenerated and shows `n_workers` in all three signatures. Check: `uv run python -m scripts.docs.build_api_reference && git diff --exit-code docs/api.md && grep -c "persistent_workers: 'bool' = False" docs/api.md`
- [ ] Lint, format and types are clean. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/ && uv run pyright --warnings`
- [ ] The docs build is clean. Check: `uv run python -m scripts.docs.build_docs --check`

## Evidence

| Link | What it shows |
|---|---|
| [nn_dataset.py L155-L173](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/dataset/nn_dataset.py#L155-L173) | `NNDataset`'s three loaders: no workers, no pinning |
| [nn_tabular_dataset.py L462-L479](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/dataset/nn_tabular_dataset.py#L462-L479) | `NNTabularDataset`'s three loaders |
| [nn_preference_dataset.py L218-L232](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/dataset/nn_preference_dataset.py#L218-L232) | `NNPreferenceDataset`'s three loaders |
| [nn_graph_dataset.py L122-L135](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/dataset/nn_graph_dataset.py#L122-L135) | The existing `n_workers` field and its seeding note |
| [nn_graph_dataset.py L226-L263](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/dataset/nn_graph_dataset.py#L226-L263) | `worker_init_fn=dataloader_worker_init_fn`; `n_workers` in `state()` only for the neighbor sampler |
| [nn_train_params.py L257-L262](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/params/nn_train_params.py#L257-L262) | `train_loader` accepts any re-iterable and is runtime-only |
| [nn_model.py L2672-L2676](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L2672-L2676) | `_to_device`: blocking `to(device)` |
| [nn_model.py L6580-L6591](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L6580-L6591) | `_fwd_outputs` moves inputs and `Y` |
| [nn_model.py L1029-L1069](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L1029-L1069) | The resume warning for loaders with workers (#222) |
| [seeding.py L314-L324](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/seeding.py#L314-L324) | `dataloader_worker_init_fn` |
| [performance_avenues.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/performance_avenues.md) | §1 (loaders with `num_workers=0`, blocking `.to()`), §3 rank 8 |

## Scope

**In:** `n_workers`, `pin_memory`, `persistent_workers` on `NNDataset`, `NNTabularDataset` and `NNPreferenceDataset`; the two private helpers; non-blocking copies of pinned CPU tensors in `_to_device` and `_fwd_outputs`; the tests, recipe paragraph, CHANGELOG bullet and regenerated `docs/api.md`.

**Out:**
- `NNGraphDataset` (it already has `n_workers`; its full-batch loader is one in-memory batch).
- Loaders NNx builds internally for other features: `distributed.ShardedLoader` (L421, in-process by design under DDP), `graph_tasks.py` L245, `paradigms/offline_distillation.py` L431, `embeddings/contrastive_trainer.py` L452.
- `prefetch_factor`, `pin_memory_device`, and an automatic `pin_memory` default for CUDA models.
- Non-blocking copies in objectives, the Trainer's user steps and other `.to(device)` calls that do not go through `_to_device`.
- Restoring worker-local RNG state on resume (the warning stays).

## Dependencies

**Blocked by:** none.
**Blocks:** none.
**Related:** #222 (FIX-012).
