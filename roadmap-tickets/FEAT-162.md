---
id: FEAT-162
title: "[FEAT-162] Add an MLflow logger"
labels: ["enhancement", "area: training", "priority: P2", "roadmap: 2026-12-03"]
sources: ["LS opportunity 3 (logging)", "LT top-10 item 2"]
depends_on: ["FEAT-161"]
related_issues: [1136, 885, 886, 999]
status: READY
---

**Category:** Training · **Priority:** P2 · **Size:** M · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`

## Summary

FEAT-162: NNx logs to TensorBoard and W&B only; `docs/comparison.md` lists MLflow as "Not shipped". Add `nnx.loggers.MLflowLogger(experiment, run_name=None, tracking_uri=None)` on FEAT-161's `Logger` base. It creates one MLflow run per fit, logs the NNx run's flattened configuration as params, every epoch's scalars as metrics, and `nnx.run_id`, `nnx.provenance_fingerprint` and `nnx.attempt_id` as tags, and ends the run as `FINISHED`, `FAILED` or `KILLED`. `mlflow` is imported through `nnx._optional.require` and installed by a new `mlflow` extra.

## Context

**What happens today.** `docs/comparison.md` §3.8 (L130–L134):

```markdown
| Aspect | NNx | Lightning loggers |
|---|---|---|
| TensorBoard | Yes (basic) | Yes (rich) |
| Weights & Biases | Yes (basic) | Yes (rich) |
| MLflow / Comet / Neptune / Aim | Not shipped | Yes |
```

`nnx._optional.DOMAIN_EXTRAS` (`src/nnx/_optional.py` L25–L41 at `a237f15`; L31–L52 after FIX-151 (#1136)) has no `mlflow` entry, and `pyproject.toml` has no `mlflow` extra.

**Why it matters.** MLflow is the most common self-hosted experiment tracker. The roadmap study (reports/NNx research and ecosystem roadmap.md, [report](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md)) puts "a Logger protocol with MLflow/CSV" second in its top-10 list (training-frameworks survey), and its infrastructure survey says how: "an MLflow logger should log `run.id`, the attempt id and the manifest SHA-256 as tags", so an MLflow run leads back to NNx's content-addressed run and its provenance.

**History.**
- FEAT-161 adds the `Logger` base (`log_hparams`, `log_metrics`, `finalize`), the tags `nnx.run_id` / `nnx.provenance_fingerprint` / `nnx.attempt_id`, and `src/nnx/loggers.py`. This ticket adds one class to that file.
- FIX-151 (#1136, open, P2) lands before this ticket. It registers `tensorboard`, `wandb` and four other packages in `DOMAIN_EXTRAS` (after `"onnxscript"`, ending with `"IPython": ("notebook", "ipython"),`), rewrites the `_optional.py` module docstring, and replaces the hard-coded set in `tests/test_optional_extras.py` with a scan of `src/nnx` that reads import statements and `require("<module>", ...)` literals. Steps 2 and 3 are written against the code as FIX-151 leaves it.
- #885 and #886 (FIX-128, FIX-129, open) route other on-use imports through `nnx._optional.require`; this ticket follows the same pattern from the start.
- #999 (DEC-023, decided on 2026-12-05: option B, both stay extras) is about the `dev` and `docs` extras only; a user-facing `mlflow` extra is outside that decision.

**Background for the worker.**
- *MLflow tracking*: an MLflow *experiment* (found by name) holds *runs*; a run has *params* (strings, one value each), *metrics* (float series indexed by `step`), *tags* (strings) and a status (`RUNNING`, `FINISHED`, `FAILED`, `KILLED`). `mlflow.MlflowClient(tracking_uri=...)` is the explicit client API: `get_experiment_by_name`, `create_experiment`, `create_run(experiment_id, run_name=, tags=)`, `log_batch(run_id, metrics=, params=)`, `set_terminated(run_id, status=)`. Using the client, not the fluent `mlflow.start_run()`, keeps NNx off MLflow's process-global "active run".
- *MLflow limits* (`mlflow.utils.validation`): a param value is at most 6000 characters; one `log_batch` takes at most 100 params and 1000 metrics.
- *`mlflow-skinny`*: the MLflow tracking client without the server, UI and ML-library dependencies; `import mlflow` works with it. Version 3.18.0 resolves in NNx's lock (see step 4).
- *File store*: a `file:` tracking URI stores runs in a directory. MLflow 3.x keeps it in maintenance mode and raises when it is opened unless `MLFLOW_ALLOW_FILE_STORE=true` is set (`mlflow/environment_variables.py`: "Set to ``True`` to opt out of the error raised when instantiating the file-based stores"). The tests set it; users pass an `http(s)://` server URI or set it themselves.
- *`nnx._optional.require(module, feature)`* (L50–L69 at `a237f15`, L61–L80 after FIX-151) imports a registered package and, when it is missing, raises `ImportError(f"{feature} needs {package}: {install_hint(package)}")`, where `install_hint` gives `pip install "thekaveh-nnx[<extra>]" (or pip install <requirement>)`.
- *Run-id invariant*: callbacks are not part of `NNRun.state()`; nothing here changes a run id.

**Proposal.**

1. `src/nnx/loggers.py` (from FEAT-161):
   - Imports: add `import time` after `import os`, and `from ._optional import require` before `from .nn.callbacks import Logger`.
   - `__all__ = ["CSVLogger", "Logger", "MLflowLogger"]`; extend the module docstring's first sentence to name `MLflowLogger`.
   - After `__all__` add:
     ```python
     # MLflow's limits (mlflow.utils.validation): a param value holds at most
     # 6000 characters and one log_batch call at most 100 params / 1000 metrics.
     _MLFLOW_PARAM_VALUE_LIMIT = 6000
     _MLFLOW_PARAMS_PER_BATCH = 100
     _MLFLOW_METRICS_PER_BATCH = 1000
     _MLFLOW_STATUS = {"completed": "FINISHED", "failed": "FAILED", "cancelled": "KILLED"}
     ```
   - At the end of the file:

```python
class MLflowLogger(Logger):
    """Log a fit's configuration, per-epoch scalars and NNx identity to an MLflow run.

    Args:
        experiment: the MLflow experiment's name; created when it does not exist.
        run_name: the MLflow run's name. ``None`` lets MLflow generate one.
        tracking_uri: where MLflow stores the run, e.g. ``"file:///path/mlruns"``
            or ``"http://host:5000"``. ``None`` uses MLflow's own resolution
            (``MLFLOW_TRACKING_URI``, then its default store).

    Each fit starts one MLflow run at ``on_train_begin``. Its params are the
    NNx run's flattened ``NNRun.state()`` (values as ``str``; a value longer
    than 6000 characters, MLflow's limit, is cut to 6000); its tags are
    ``nnx.run_id`` and, with a provenance manifest,
    ``nnx.provenance_fingerprint`` and ``nnx.attempt_id``. Each epoch logs
    every scalar at ``step=epoch_idx``. ``on_train_end`` ends the run as
    ``FINISHED``, ``FAILED`` or ``KILLED`` (a ``KeyboardInterrupt``).

    Raises:
        ImportError: ``mlflow`` is not installed; the message names the
            ``mlflow`` extra.
        ValueError: ``experiment`` is empty.
    """

    distributed = "writer"  # rank behaviour under DDP (FEAT-030): logs on the writer rank only

    def __init__(self, experiment: str, run_name: Optional[str] = None, tracking_uri: Optional[str] = None) -> None:
        if not isinstance(experiment, str) or not experiment:
            raise ValueError(f"MLflowLogger: experiment must be a non-empty string, got {experiment!r}")
        self._mlflow = require("mlflow", "MLflowLogger")
        self.experiment = experiment
        self.run_name = run_name
        self.tracking_uri = tracking_uri
        self._client: Any = None
        self.mlflow_run_id: Optional[str] = None

    def log_hparams(self, run_id: str, hparams: Mapping[str, Any], tags: Mapping[str, str]) -> None:
        """Start the MLflow run with ``tags`` and log ``hparams`` as its params."""
        from mlflow.entities import Param

        client = self._mlflow.MlflowClient(tracking_uri=self.tracking_uri)
        found = client.get_experiment_by_name(self.experiment)
        experiment_id = found.experiment_id if found is not None else client.create_experiment(self.experiment)
        run = client.create_run(experiment_id, run_name=self.run_name, tags=dict(tags))
        self._client = client
        self.mlflow_run_id = run.info.run_id
        params = [Param(key, str(value)[:_MLFLOW_PARAM_VALUE_LIMIT]) for key, value in hparams.items()]
        for start in range(0, len(params), _MLFLOW_PARAMS_PER_BATCH):
            client.log_batch(self.mlflow_run_id, params=params[start : start + _MLFLOW_PARAMS_PER_BATCH])

    def log_metrics(self, step: int, values: Mapping[str, float]) -> None:
        """Log every scalar at ``step``."""
        from mlflow.entities import Metric

        if self.mlflow_run_id is None:
            raise RuntimeError("MLflowLogger.log_metrics called before on_train_begin started the MLflow run")
        timestamp = int(time.time() * 1000)
        metrics = [Metric(key, float(value), timestamp, step) for key, value in values.items()]
        for start in range(0, len(metrics), _MLFLOW_METRICS_PER_BATCH):
            self._client.log_batch(self.mlflow_run_id, metrics=metrics[start : start + _MLFLOW_METRICS_PER_BATCH])

    def finalize(self, status: str) -> None:
        """End the MLflow run with the status matching ``status``."""
        if self.mlflow_run_id is not None:
            self._client.set_terminated(self.mlflow_run_id, status=_MLFLOW_STATUS[status])
```

   With `mlflow` missing, `MLflowLogger("x")` raises `ImportError: MLflowLogger needs mlflow: pip install "thekaveh-nnx[mlflow]" (or pip install 'mlflow-skinny>=3.0')`.

2. `src/nnx/_optional.py`, as FIX-151 (#1136) leaves it:
   - In `DOMAIN_EXTRAS`, on a new line directly after `"wandb": ("wandb", "wandb"),`, add `"mlflow": ("mlflow", "'mlflow-skinny>=3.0'"),`.
   - In the module docstring's extras list (L8 after FIX-151), replace ``` ``tensorboard``, ``wandb`` and ``notebook`` ``` with ``` ``tensorboard``, ``wandb``, ``mlflow`` and ``notebook`` ```. Change only those words; do not re-wrap the paragraph (ruff ignores E501 here). The docstring's `import nnx` sentence stays true: `mlflow` is imported only inside `MLflowLogger`.

3. `tests/test_optional_extras.py`: no edit. FIX-151's `test_the_registry_covers_every_optional_package_nnx_imports_on_use` scans `src/nnx` and finds `require("mlflow", ...)` and the `from mlflow.entities import ...` lines of step 1, so it fails until step 2's entry exists. `test_every_registered_package_names_an_extra_that_installs_it` is parametrized over the registry, so it checks that step 4's `mlflow` extra lists `mlflow-skinny`.

4. `pyproject.toml` `[project.optional-dependencies]`, after `wandb = ["wandb>=0.16"]`:
   ```toml
   # `mlflow` backs nnx.loggers.MLflowLogger (FEAT-162). The skinny package is
   # the tracking client without the server, UI and ML-library extras.
   mlflow = ["mlflow-skinny>=3.0"]
   ```
   Refresh the lock with `uv lock`, using uv 0.13.9 (the version `.github/workflows/ci.yml` pins at L56), so the lock header stays `revision = 5`. With that extra, the lock gains `mlflow-skinny` 3.18.0 and 15 dependencies (`cachetools`, `cloudpickle`, `databricks-sdk`, `fastapi`, `gitdb`, `gitpython`, `google-auth`, `pyasn1`, `pyasn1-modules`, `python-dotenv`, `python-multipart`, `smmap`, `sqlparse`, `starlette`, `uvicorn`) and changes no existing pin. The CI lane `lint-and-test` (Python 3.11–3.14) installs every extra with `uv sync --frozen --all-extras` (L62) and runs `uv lock --check` (L70), so the MLflow tests run there and a stale lock fails it.

5. Exports, `src/nnx/__init__.py`: change FEAT-161's `from .loggers import CSVLogger` to `from .loggers import CSVLogger, MLflowLogger`, and add `"MLflowLogger",` after `"CSVLogger",` in `__all__` (`# Callbacks`). The import is safe on a core install: `mlflow` is imported only in `MLflowLogger.__init__`.

6. Docs:
   - `docs/concepts.md` §5, the "Built-in callbacks:" list (L646) and the listener list at L29, and the `README.md` L318 listener list: insert ", `MLflowLogger`" directly after FEAT-161's "`CSVLogger`". On FEAT-161's text the two concepts lists then end "`WandbCallback`, `Logger`, `CSVLogger`, `MLflowLogger`." and the README list ends "`WandbCallback`, `CSVLogger`, `MLflowLogger`).". Make this README edit before the `build_pypi_readme` run in the next bullet.
   - `README.md` §2 install block, after the `wandb` line: `pip install "thekaveh-nnx[mlflow]"              # MLflowLogger (mlflow-skinny)` (the comment starts in the same column as its neighbours). `tests/test_docs_projection.py::test_install_guidance_separates_the_release_from_the_current_source` requires every extra to appear there. Then `uv run python -m scripts.docs.build_pypi_readme` (`tests/test_pypi_publication.py` compares `PYPI_README.md` with its render).
   - `docs/comparison.md` §3.8: replace the row `| MLflow / Comet / Neptune / Aim | Not shipped | Yes |` with ``| MLflow | Yes (`MLflowLogger`, `mlflow` extra) | Yes |`` and `| Comet / Neptune / Aim | Not shipped | Yes |`.
   - `docs/concepts.md` §5, FEAT-161's **Loggers** paragraph: add after its last sentence: "`MLflowLogger(experiment, run_name=None, tracking_uri=None)` (`mlflow` extra) creates one MLflow run per fit: the flattened `NNRun.state()` as params, the epoch scalars as metrics at `step=epoch_idx`, the NNx tags, and `FINISHED` / `FAILED` / `KILLED` at the end. MLflow 3 refuses a `file:` tracking URI unless `MLFLOW_ALLOW_FILE_STORE=true` is set; a tracking server (`http://…`) needs nothing."
   - `docs/capabilities.md` Callbacks bullet: after FEAT-161's "with `CSVLogger`" add "and `MLflowLogger` (`mlflow` extra)".
   - `scripts/docs/api_reference_catalog.txt` §7.1: after `@api nnx.loggers.CSVLogger` add `@api nnx.loggers.MLflowLogger`; then `uv run python -m scripts.docs.build_api_reference`.

7. `CHANGELOG.md`, `## [Unreleased]`, `### Added` (L65), as the last bullet of that list:
   ``- **MLflow logger.** `nnx.MLflowLogger(experiment, run_name=None, tracking_uri=None)` (`pip install "thekaveh-nnx[mlflow]"`) logs each fit as an MLflow run: the NNx configuration as params, every epoch's scalars as metrics, `nnx.run_id` and the provenance fingerprint and attempt id as tags, and the final status.``

8. Tests:
   - New file `tests/test_mlflow_logger.py`. It starts with `pytest.importorskip("mlflow")`, then imports `MLflowLogger` and FEAT-161's helpers `from tests.test_loggers import _Boom, _model, _params` (both with `# noqa: E402`). An autouse fixture sets `monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")`; each test uses `uri = (tmp_path / "mlruns").as_uri()`, `monkeypatch.chdir(tmp_path)` and `NNX_TQDM_DISABLE=1`, and reads results with `mlflow.MlflowClient(tracking_uri=uri)`.
     - `test_mlflow_logger_records_params_metrics_tags_and_status`: `MLflowLogger("nnx-test", run_name="toy", tracking_uri=uri)`, 2 epochs with `provenance=ExperimentManifest()`. The MLflow run has status `FINISHED` and name `toy`; tags `nnx.run_id == run.id`, `nnx.provenance_fingerprint` and `nnx.attempt_id` equal `load_provenance(run.id)`'s; params `id == run.id` and `train.optim.max_lr == "0.01"`; `get_metric_history(..., "val/loss")` has steps `[0, 1]` and the epoch records' `val_edp.loss` values; the experiment `nnx-test` exists.
     - `test_mlflow_logger_ends_a_failed_fit_as_failed`: `_Boom(RuntimeError("boom"))` after the logger; the fit raises and the MLflow run's status is `FAILED`.
     - `test_mlflow_logger_reuses_an_existing_experiment`: two loggers on experiment `"shared"`, fits of 1 and 2 epochs (two distinct NNx run ids); `search_runs` on the experiment returns both MLflow runs.
     - `test_mlflow_logger_cuts_long_param_values_and_batches_many_params`: call `log_hparams` directly with 250 params plus `"long": "x" * 7000`, then `finalize("completed")`; the run has 251 params, `long == "x" * 6000`, `p249 == "249"`.
     - `test_mlflow_logger_refuses_an_empty_experiment`: `MLflowLogger("")` raises `ValueError` matching `MLflowLogger: experiment must be a non-empty string, got ''`.
   - In `tests/test_loggers.py` (runs without `mlflow`): `test_mlflow_logger_names_the_extra_when_mlflow_is_missing`: `monkeypatch.setitem(sys.modules, "mlflow", None)`; `MLflowLogger("nnx-test")` raises `ImportError` whose message is exactly `MLflowLogger needs mlflow: pip install "thekaveh-nnx[mlflow]" (or pip install 'mlflow-skinny>=3.0')`.

**Worker setup.** Branch from `develop` after FEAT-161 and FIX-151 (#1136) have merged. `uv sync --frozen --all-extras` installs torch and every extra the tests need, `mlflow-skinny` included once step 4's lock is committed; before that, run `uv lock` (uv 0.13.9) and then `uv sync --all-extras`.

## Acceptance criteria

- [ ] The new tests fail on `develop` before the change. Check: `uv run pytest tests/test_mlflow_logger.py tests/test_loggers.py -k mlflow` fails on `develop` (no `MLflowLogger`).
- [ ] With `mlflow-skinny` installed, the MLflow tests run (none skipped) and pass against a file-store URI. Check: `uv run pytest tests/test_mlflow_logger.py -rs` reports 5 passed, 0 skipped.
- [ ] Without `mlflow`, the logger names the extra. Check: `uv run pytest tests/test_loggers.py::test_mlflow_logger_names_the_extra_when_mlflow_is_missing`
- [ ] The registry and the extra agree. Check: `uv run pytest tests/test_optional_extras.py`
- [ ] The lock includes the extra and CI's lock check passes. Check: `uv lock --check` (uv 0.13.9) exits 0 and `grep -c 'name = "mlflow-skinny"' uv.lock` prints `1`.
- [ ] The new name is exported; README lists the extra; the PyPI README matches. Check: `uv run pytest tests/test_public_api_exports.py tests/test_docs_projection.py tests/test_pypi_publication.py`
- [ ] Docs describe the logger; `docs/api.md` and `PYPI_README.md` are regenerated. Check: `uv run python -m scripts.docs.build_api_reference && uv run python -m scripts.docs.build_pypi_readme && git diff --exit-code docs/api.md PYPI_README.md && uv run python -m scripts.docs.build_docs --check`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes (with `mlflow-skinny` installed, the `mlflow.entities` imports resolve). Check: `uv run pyright --warnings`
- [ ] The CHANGELOG `### Added` bullet from step 7 is present. Check: `grep -c "MLflow logger" CHANGELOG.md` prints `1`.

## Evidence

| Location | What it shows |
|---|---|
| [comparison.md L128-L135](https://github.com/thekaveh/NNx/blob/747ac31/docs/comparison.md#L128-L135) | MLflow "Not shipped" |
| [_optional.py L25-L69](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/_optional.py#L25-L69) | `DOMAIN_EXTRAS`, `install_hint`, `require` (FIX-151 adds six entries and rewrites the docstring) |
| [test_optional_extras.py L24-L47](https://github.com/thekaveh/NNx/blob/a237f15/tests/test_optional_extras.py#L24-L47) | The hard-coded registry set (FIX-151 replaces it with a scan of `src/nnx`) and the per-package extra check |
| [pyproject.toml L130-L132](https://github.com/thekaveh/NNx/blob/747ac31/pyproject.toml#L130-L132) | The `tensorboard` and `wandb` extras the new one sits beside |
| [ci.yml L23-L70](https://github.com/thekaveh/NNx/blob/747ac31/.github/workflows/ci.yml#L23-L70) | `lint-and-test`: uv 0.13.9, `uv sync --frozen --all-extras`, `uv lock --check` |
| [test_docs_projection.py L131-L144](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_docs_projection.py#L131-L144) | Every extra must appear in the README install block |
| [README.md L92-L104](https://github.com/thekaveh/NNx/blob/747ac31/README.md#L92-L104) | The install block |
| [LS](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/libraries_specialized_infra.md) | "An MLflow logger should log `run.id`, the attempt id and the manifest SHA-256 as tags" |
| [LT top 10](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/libraries_training_frameworks.md) | Logger protocol with MLflow / CSV ranked second |
| #1136, #885, #886, #999 | Optional-dependency registry and its derived test; `require` routing; dev/docs extras |

## Scope

**In:** `MLflowLogger`, the `mlflow` registry entry and extra, the lock refresh, exports, docs, tests.

**Out:** MLflow model logging or the model registry (`mlflow.pytorch.log_model`); system metrics; nested runs for `ExperimentPlan` searches; Comet, Neptune or Aim loggers; per-step metrics (FEAT-154's hook).

## Dependencies

**Blocked by:** FEAT-161 (the `Logger` base, `_run_tags`, `src/nnx/loggers.py`), FIX-151 (#1136) (the `_optional.py` docstring and the scanning registry test that steps 2 and 3 build on).
**Blocks:** —
**Related:** #885, #886, #999. Assumes FEAT-161 provides `Logger.log_hparams(run_id, hparams, tags)` with `hparams = flatten_dict(NNRun.state())`, `log_metrics(step, values)` with `step = epoch_idx`, `finalize(status)` with `status` in `{"completed", "failed", "cancelled"}`, and the test helpers `_Boom`, `_model`, `_params` in `tests/test_loggers.py`, as its ticket specifies.
