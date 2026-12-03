---
id: FEAT-149
title: "[FEAT-149] Add a train-step overhead benchmark and a CI job that gates it"
labels: ["enhancement", "github_actions", "area: execution", "priority: P2", "roadmap: 2026-12-03"]
sources: ["PERF §2(a-c) and §3 rank 11", "R: Measured hot spots"]
depends_on: ["FEAT-144"]
related_issues: [242]
status: READY
---

**Category:** Execution · **Priority:** P2 · **Size:** M · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-149: Nothing in NNx measures what its training step costs beyond the network's own work, and no CI job would notice if that cost grew. The roadmap study found that the default supervised step cost about 8–9x a hand-written PyTorch loop on a small model, almost all of it in per-batch scikit-learn metrics (fixed by FEAT-144). Add `scripts/bench/train_step_overhead.py`, which trains a tiny MLP through a plain loop and through `NNModel.train` (no task, a categorical task, and that task through `supervised_objective()`) on one thread, measures process CPU time per optimizer step, keeps the lowest of 7 interleaved runs, prints a JSON report and exits 1 when any NNx path costs more than 3x the plain loop. Add a `train-step-overhead` job to `ci.yml` that runs it and keeps the report as an artifact. The gate is 3x, not the 1.5x the plan proposed: even with FEAT-144 the three paths measure 1.9–2.3x, so 1.5x would always fail.

## Context

**What happens today.** `nnx.benchmarking` (`benchmark_forward`, `compare_compile`, `profile_forward`) measures forward passes only, in eval mode under `no_grad` ("Nothing here trains", `src/nnx/benchmarking.py` L1-L35). `.github/workflows/ci.yml` has no job that times training. `grep -rn "process_time" scripts tests` finds no step-cost check.

**Why it matters.** The roadmap study ([reports/NNx research and ecosystem roadmap.md](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md), "Measured hot spots"; [performance_avenues.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/performance_avenues.md) §2(a-c) and §3 rank 11, "would have caught #1") measured a tiny MLP's NNx step at about 5.8 ms of CPU against 0.64–0.72 ms for a hand-written loop, and 1.33 ms (1.86x) once the metrics were counted instead. A gate keeps a fix like FEAT-144 from quietly regressing.

Measured for this ticket with the script below (CPU, torch 2.15, Python 3.13, 1 thread, 3 to 7 interleaved repeats):

| Path | `develop` at `747ac31` | with FEAT-144 |
|---|---|---|
| plain PyTorch loop | 666–711 µs | 628–728 µs |
| `NNModel.train`, no task | 5,589–5,933 µs (8.35–8.39x) | 1,292–1,382 µs (1.90–2.07x) |
| `TaskSpec.categorical(3)` | 5,925–6,236 µs (8.78–8.90x) | 1,333–1,549 µs (1.96–2.21x) |
| that task through `supervised_objective()` | 5,983 µs (8.42x) | 1,551–1,895 µs (2.17–2.65x) |

The highest ratio, 2.65x, came from a 2-repeat run on a busy machine; every 7-repeat run stayed at or under 2.28x. A full 7-repeat run takes about 30 seconds.

**Correction to the plan.** The plan and the study propose a 1.5x budget. The study's own figure after the metrics fix, 1.86x, already exceeds it, and so does every measurement above. This ticket gates at 3x: it fails today's 8x regression by a wide margin and leaves headroom for CI noise above the 1.9–2.3x that FEAT-144 reaches. Lowering the gate is a one-line change once further step costs are removed (the study's "sync-free step").

**History.**
- #242 (FEAT-020) added the confusion counts FEAT-144 now uses on the hot path.
- The study's research script [code/arch_a/00_overhead.py](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/arch_a/00_overhead.py) times the objective engine on language-model objectives; it is not a gate and does not exercise the default supervised step, so this ticket writes its own benchmark.
- The CI job follows `feature-composition` (`ci.yml` L112-L152): same runner image, pinned action SHAs, `uv` version and sync command, `NNX_TQDM_DISABLE`, and an artifact upload with `if: always()`.

**Background for the worker.**
- *Process CPU time* (`time.process_time()`) counts CPU seconds used by this process, so another job on the same CI machine does not inflate it the way wall time is inflated. With `torch.set_num_threads(1)` every step runs on one core, and the ratio of two CPU times on the same machine is stable across machines.
- *Interleaving and the minimum.* Each repeat runs the plain loop and the three NNx configurations once, in turn; each configuration keeps its lowest result. Noise only ever adds time, so the minimum is the best estimate of the true cost.
- *Step clock.* The NNx side cannot wrap `optimizer.step()`, so it uses NNx's update listeners: a callback appends a function to `ctx.update_listeners` in `on_train_begin` (FEAT-033), which NNx calls after each committed optimizer update. The time between two consecutive updates is one step. The plain loop ticks the same clock after `optimizer.step()`. An epoch's first update only starts the clock, so epoch setup is not counted.
- *Fair comparison.* Both sides use the same data, loader order (a loader with its own seeded generator), initial weights (`torch.manual_seed(0)` before building the model), Adam at lr 1e-3 and batch 32. The plain loop reads `loss.item()` once per step, as most real loops do for logging.

**Proposal.**

1. New file `scripts/bench/__init__.py` (the same one line FEAT-167 uses for its generation benchmark in this directory; if FEAT-167 has landed first, the file already exists and this step is skipped):

   ```python
   """Benchmarks of NNx's training and generation overhead."""
   ```

2. New file `scripts/bench/train_step_overhead.py`, exactly:

   ```python
   """Measure NNx's per-step training overhead against a hand-written PyTorch loop.

   A tiny feed-forward classifier (8 -> 32 -> 16 -> 3, ReLU, batch 32, Adam) trains
   on random data in each repeat once through a plain loop and once through each
   ``NNModel.train`` configuration (no task, ``TaskSpec.categorical(3)``, and that
   task through ``supervised_objective()``), alike in data order, initial weights
   and optimizer. One step costs the process CPU time between two consecutive
   optimizer updates; a run's step cost is the lowest of its epochs' mean step
   costs, and each configuration keeps its lowest run over the repeats. The script
   prints a JSON report and exits 1 when an NNx configuration costs more than
   ``--max-ratio`` times the plain loop.

   Run: ``uv run python -m scripts.bench.train_step_overhead``.
   """

   from __future__ import annotations

   import argparse
   import contextlib
   import copy
   import io
   import json
   import os
   import platform
   import sys
   import tempfile
   import time
   import warnings
   from collections.abc import Callable
   from typing import Any

   import torch
   from torch.utils.data import DataLoader, TensorDataset

   STEPS = 100  # optimizer steps per epoch
   EPOCHS = 3
   BATCH = 32
   INPUT_DIM, HIDDEN_DIMS, CLASSES = 8, [32, 16], 3
   LEARNING_RATE = 1e-3
   DEFAULT_REPEATS = 7
   DEFAULT_MAX_RATIO = 3.0
   CONFIGS = ("default", "task", "objective")


   def _data() -> TensorDataset:
       generator = torch.Generator().manual_seed(0)
       X = torch.randn(STEPS * BATCH, INPUT_DIM, generator=generator)
       Y = torch.randint(0, CLASSES, (STEPS * BATCH,), generator=generator)
       return TensorDataset(X, Y)


   def _loader(data: TensorDataset) -> DataLoader:
       return DataLoader(data, batch_size=BATCH, shuffle=True, generator=torch.Generator().manual_seed(0))


   def _model(task: bool) -> Any:
       from nnx import Activations, Devices, Losses, Nets, NNModel, NNModelParams, NNParams, TaskSpec

       torch.manual_seed(0)
       return NNModel(
           net_params=NNParams(
               input_dim=INPUT_DIM,
               output_dim=CLASSES,
               hidden_dims=HIDDEN_DIMS,
               dropout_prob=0.0,
               activation=Activations.RELU,
           ),
           params=NNModelParams(
               net=Nets.FEED_FWD,
               device=Devices.CPU,
               loss=Losses.CROSS_ENTROPY,
               task=TaskSpec.categorical(CLASSES) if task else None,
           ),
       )


   class _StepClock:
       """The mean CPU time between consecutive optimizer updates, per epoch;
       an epoch's first update starts its clock."""

       def __init__(self) -> None:
           self.per_epoch: list[float] = []
           self._deltas: list[float] = []
           self._last: float | None = None

       def start_epoch(self) -> None:
           self._deltas, self._last = [], None

       def tick(self, *_: Any) -> None:
           now = time.process_time()
           if self._last is not None:
               self._deltas.append(now - self._last)
           self._last = now

       def end_epoch(self) -> None:
           self.per_epoch.append(sum(self._deltas) / len(self._deltas))


   def _raw_step_cost(data: TensorDataset) -> float:
       """A plain loop: zero_grad, forward, cross-entropy, backward, step, and a
       host read of the loss as most loops do for logging."""
       net = copy.deepcopy(_model(task=False).net)
       net.train()
       optimizer = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE)
       clock = _StepClock()
       for _ in range(EPOCHS):
           clock.start_epoch()
           for X, Y in _loader(data):
               optimizer.zero_grad()
               loss = torch.nn.functional.cross_entropy(net(X), Y)
               loss.backward()
               optimizer.step()
               if loss.item() != loss.item():
                   raise FloatingPointError("the plain loop diverged")
               clock.tick()
           clock.end_epoch()
       return min(clock.per_epoch)


   def _nnx_step_cost(data: TensorDataset, config: str) -> float:
       from nnx import Callback, NNOptimParams, NNTrainParams, supervised_objective

       clock = _StepClock()

       class _Clock(Callback):
           def on_train_begin(self, ctx: Any) -> None:
               ctx.update_listeners.append(clock.tick)

           def on_epoch_begin(self, ctx: Any) -> None:
               clock.start_epoch()

           def on_epoch_end(self, ctx: Any) -> None:
               clock.end_epoch()

       params = NNTrainParams(
           n_epochs=EPOCHS,
           seed=0,
           train_loader=_loader(data),
           optim=NNOptimParams.builder().adam(max_lr=LEARNING_RATE).build(),
           save_phase_checkpoints=False,
           overwrite_existing=True,
       )
       quiet = io.StringIO()
       with contextlib.redirect_stdout(quiet), warnings.catch_warnings():
           warnings.simplefilter("ignore")
           objective = supervised_objective() if config == "objective" else None
           _model(task=config != "default").train(params=params, callbacks=[_Clock()], objective=objective)
       return min(clock.per_epoch)


   def measure(repeats: int) -> dict[str, float]:
       """The lowest step cost, in seconds, of the plain loop (``"raw"``) and of
       each NNx configuration over ``repeats`` interleaved runs."""
       data = _data()
       runs: dict[str, Callable[[], float]] = {
           "raw": lambda: _raw_step_cost(data),
           **{config: (lambda config=config: _nnx_step_cost(data, config)) for config in CONFIGS},
       }
       best = dict.fromkeys(runs, float("inf"))
       for _ in range(repeats):  # interleaved, so a busy machine slows every configuration alike
           for name, run in runs.items():
               best[name] = min(best[name], run())
       return best


   def main(argv: list[str] | None = None) -> int:
       parser = argparse.ArgumentParser(
           description="Measure NNx's per-step training overhead against a plain PyTorch loop."
       )
       parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS, help="interleaved runs per configuration")
       parser.add_argument(
           "--max-ratio", type=float, default=DEFAULT_MAX_RATIO, help="fail above this NNx / plain-loop step cost"
       )
       parser.add_argument("--output", default=None, help="also write the JSON report to this file")
       args = parser.parse_args(argv)
       if args.repeats < 1 or args.max_ratio <= 0:
           parser.error("--repeats must be at least 1 and --max-ratio positive")
       os.environ["NNX_TQDM_DISABLE"] = "1"
       torch.set_num_threads(1)
       with tempfile.TemporaryDirectory() as workdir:  # the runs NNx writes
           previous = os.getcwd()
           os.chdir(workdir)
           try:
               best = measure(args.repeats)
           finally:
               os.chdir(previous)
       ratios = {name: best[name] / best["raw"] for name in CONFIGS}
       report = {
           "torch": torch.__version__,
           "python": platform.python_version(),
           "threads": torch.get_num_threads(),
           "steps_per_epoch": STEPS,
           "epochs": EPOCHS,
           "repeats": args.repeats,
           "max_ratio": args.max_ratio,
           "step_cpu_us": {name: round(seconds * 1e6, 1) for name, seconds in best.items()},
           "ratio": {name: round(value, 3) for name, value in ratios.items()},
           "passed": all(value <= args.max_ratio for value in ratios.values()),
       }
       text = json.dumps(report, indent=2)
       print(text)
       if args.output:
           with open(args.output, "w", encoding="utf-8") as handle:
               handle.write(text + "\n")
       return 0 if report["passed"] else 1


   if __name__ == "__main__":
       sys.exit(main())
   ```

   `_nnx_step_cost` imports NNx inside the function so that `--help` works quickly. Each NNx run writes a small run directory; `main` runs everything inside a temporary directory and returns to the previous working directory afterwards. `overwrite_existing=True` lets the 7 repeats reuse one run id per configuration.

3. New file `tests/test_bench_train_step_overhead.py` (the real measurement runs only in the CI job; these tests replace `measure` with fixed costs):

   ```python
   """The train-step overhead benchmark's report and exit code (FEAT-149).

   The measurement itself runs in the ``train-step-overhead`` CI job; these
   tests replace it with fixed step costs."""

   from __future__ import annotations

   import json

   import pytest
   import torch

   from scripts.bench import train_step_overhead as bench


   @pytest.fixture(autouse=True)
   def _restore_process_settings(monkeypatch):
       """``main`` sets one torch thread and ``NNX_TQDM_DISABLE`` for the process;
       put both back for the tests that follow."""
       monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
       threads = torch.get_num_threads()
       yield
       torch.set_num_threads(threads)


   def _costs(default: float) -> dict[str, float]:
       return {"raw": 1e-3, "default": default, "task": 2e-3, "objective": 2e-3}


   def test_the_report_names_every_configuration_and_passes_under_the_gate(monkeypatch, capsys, tmp_path):
       monkeypatch.setattr(bench, "measure", lambda repeats: _costs(2.5e-3))
       output = tmp_path / "report.json"
       assert bench.main(["--repeats", "1", "--output", str(output)]) == 0
       report = json.loads(capsys.readouterr().out)
       assert report == json.loads(output.read_text(encoding="utf-8"))
       assert report["threads"] == 1 and report["repeats"] == 1 and report["max_ratio"] == 3.0
       assert report["step_cpu_us"] == {"raw": 1000.0, "default": 2500.0, "task": 2000.0, "objective": 2000.0}
       assert report["ratio"] == {"default": 2.5, "task": 2.0, "objective": 2.0}
       assert report["passed"] is True


   def test_a_configuration_above_the_gate_exits_1(monkeypatch, capsys):
       monkeypatch.setattr(bench, "measure", lambda repeats: _costs(3.1e-3))
       assert bench.main([]) == 1
       assert json.loads(capsys.readouterr().out)["passed"] is False
       assert bench.main(["--max-ratio", "4"]) == 0


   @pytest.mark.parametrize("argv", [["--repeats", "0"], ["--max-ratio", "0"]])
   def test_bad_arguments_are_refused(argv):
       with pytest.raises(SystemExit) as refused:
           bench.main(argv)
       assert refused.value.code == 2
   ```

4. `.github/workflows/ci.yml`: add this job between `feature-composition` (ends L152) and `export-conformance:` (L154), with one blank line before and after it:

   ```yaml
     train-step-overhead:
       # The train-step overhead gate (FEAT-149): a tiny MLP's step through
       # NNModel.train (no task, a categorical task, and that task through
       # supervised_objective()) must cost at most 3x a plain PyTorch loop,
       # measured on one thread in process CPU time (lowest of 7 interleaved
       # runs). Not a required check; the JSON report is kept as an artifact.
       name: train-step-overhead
       runs-on: ubuntu-26.04
       timeout-minutes: 15
       steps:
         - name: Checkout
           uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1
           with:
             persist-credentials: false

         - name: Set up Python
           uses: actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0 # v7.1.0
           with:
             python-version: "3.12"

         - name: Install uv
           uses: astral-sh/setup-uv@1db35dd8eee11c5894872e0b383ae6c406cf738d # v10.4.0
           with:
             enable-cache: false
             version: "0.13.9"

         - name: Sync package from the frozen lock
           run: uv sync --frozen --all-extras --python "3.12"

         - name: Measure and gate the train-step overhead
           env:
             NNX_TQDM_DISABLE: "1"
           run: uv run --frozen python -m scripts.bench.train_step_overhead --output train-step-overhead.json

         - name: Upload the overhead report
           if: always()
           uses: actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9 # v7.0.2
           with:
             name: train-step-overhead
             path: train-step-overhead.json
             retention-days: 30
   ```

   It is not added to the branch ruleset's required checks, like `feature-composition` and `export-conformance`.

5. `.github/dependabot.yml`: the new job adds one `astral-sh/setup-uv` step, which `tests/test_docs_projection.py::test_dependabot_config_lists_every_uv_bump_hand_edit` counts. Change L35 "A uv bump needs 15 hand edits:" to "A uv bump needs 16 hand edits:", and L39 "step (13: ci.yml 4, docs.yml 3, mps.yml 2, release.yml 3," to "step (14: ci.yml 5, docs.yml 3, mps.yml 2, release.yml 3,".

6. `CONTRIBUTING.md` §6, replace L203-L204 ("They also include the feature-composition, export-conformance, installed-profile and `floor-deps` lanes.") with:

   ```markdown
     mkdocs on Python 3.11–3.14. They also include the feature-composition,
     train-step-overhead, export-conformance, installed-profile and `floor-deps`
     lanes. `train-step-overhead` fails when NNx's training step on a tiny MLP
     costs more than 3x a plain PyTorch loop; reproduce it locally with
     `uv run python -m scripts.bench.train_step_overhead`.
   ```

   Its first line is L203 unchanged.

7. `pyrightconfig.json`: add `"scripts/bench",` to `include`, after `"scripts/docs",` (L4), so `uv run pyright --warnings` checks the script. If FEAT-167 has landed first, the entry already exists and this step is skipped.

8. `CHANGELOG.md`: no entry; the change is maintainer tooling, not part of the package. `docs/api.md` does not change.

**Worker setup.** Branch from `develop` after FEAT-144 has merged; before it, the gate fails at about 8.4x (that failure is the expected evidence for the "fails today" AC). `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] The script prints a JSON report with `torch`, `python`, `threads` (1), `steps_per_epoch`, `epochs`, `repeats`, `max_ratio`, `step_cpu_us` for `raw`, `default`, `task`, `objective`, `ratio` for the three NNx paths and `passed`; `--output` writes the same JSON. Check: `uv run pytest tests/test_bench_train_step_overhead.py -q -k report_names`
- [ ] A path above `--max-ratio` makes the script exit 1, and `--max-ratio 4` lets the same costs pass. Check: `uv run pytest tests/test_bench_train_step_overhead.py -q -k above_the_gate`
- [ ] `--repeats 0` and `--max-ratio 0` exit with status 2. Check: `uv run pytest tests/test_bench_train_step_overhead.py -q -k bad_arguments`
- [ ] With FEAT-144 merged, the benchmark passes locally with every ratio under 3.0. Check: `uv run python -m scripts.bench.train_step_overhead --output /dev/null; echo "exit $?"` prints `"passed": true` and `exit 0`
- [ ] On `develop` before FEAT-144 the benchmark fails (ratios about 8.4x). Check: `uv run python -m scripts.bench.train_step_overhead --repeats 1; echo "exit $?"` on a checkout of `747ac31` with the script copied in prints `exit 1`
- [ ] The CI job runs on the pinned image with the pinned actions, and the uv hand-edit count matches. Check: `uv run pytest tests/test_ci_runner_image.py tests/test_docs_projection.py tests/test_pypi_publication.py -q`
- [ ] The `train-step-overhead` job passes on the pull request and its run has a `train-step-overhead` artifact holding `train-step-overhead.json`. Check: `gh api repos/thekaveh/NNx/commits/<head-sha>/check-runs --jq '.check_runs[] | select(.name == "train-step-overhead") | .conclusion'` prints `success`
- [ ] Lint, format and types are clean, the script included. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/ && uv run pyright --warnings`
- [ ] The docs build is clean. Check: `uv run python -m scripts.docs.build_docs --check`

## Evidence

| Link | What it shows |
|---|---|
| [benchmarking.py L1-L35](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/benchmarking.py#L1-L35) | The existing benchmarks are forward-only |
| [ci.yml L112-L152](https://github.com/thekaveh/NNx/blob/747ac31/.github/workflows/ci.yml#L112-L152) | `feature-composition`, the job the new one copies |
| [dependabot.yml L35-L40](https://github.com/thekaveh/NNx/blob/747ac31/.github/dependabot.yml#L35-L40) | The uv hand-edit count the new setup-uv step changes |
| [test_docs_projection.py L444-L468](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_docs_projection.py#L444-L468) | The test that counts setup-uv steps against that comment |
| [CONTRIBUTING.md L201-L207](https://github.com/thekaveh/NNx/blob/747ac31/CONTRIBUTING.md#L201-L207) | The CI lanes list and the required checks |
| [pyrightconfig.json L1-L13](https://github.com/thekaveh/NNx/blob/747ac31/pyrightconfig.json#L1-L13) | The scripts pyright checks |
| [performance_avenues.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/performance_avenues.md) | §2(a-c): 5.8 ms vs 0.64–0.72 ms per step, 1.86x after counting; §3 rank 11 (benchmark + CI budget) |

## Scope

**In:** the benchmark script and its package file, the unit tests, the CI job, the dependabot count, the CONTRIBUTING lanes paragraph and the pyright include.

**Out:** a public `nnx.benchmarking.benchmark_train_step` API (the study's sketch); GPU or wall-clock benchmarks; transformer, objective-engine LM or Trainer paths; making the job a required check; lowering the gate below 3x (a follow-up once the per-step host reads are gone).

## Dependencies

**Blocked by:** FEAT-144 (without it the gate fails at about 8.4x).
**Blocks:** none.
**Related:** #242 (FEAT-020); FEAT-167 (adds `scripts/bench/generate_throughput.py` to the same directory); DEC-023 (#999) (undecided; rebase note: under its option A every workflow `uv sync --frozen --all-extras` gains ` --all-groups`, so if option A lands first, step 4's new `uv sync --frozen --all-extras --python "3.12"` line gets it too; if this ticket lands first, DEC-023's grep covers that line).
