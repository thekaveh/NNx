---
id: FEAT-157
title: "[FEAT-157] Add warmup-stable-decay and constant LR schedulers"
labels: ["enhancement", "area: training", "priority: P2", "roadmap: 2026-12-03"]
sources: ["AB §14 P-SCHED (S part)", "AB §11 (Core 18 WSD)", "AB §9 (constant STEP workaround)", "code/arch_b/18_wsd_mup.py"]
depends_on: []
related_issues: [236, 506, 546, 547]
status: READY
---

**Category:** Training · **Priority:** P2 · **Size:** M · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-157: NNx's `Schedulers` enum has no warmup-stable-decay (WSD) schedule and no explicit constant schedule, so a run that wants either has to hide a `LambdaLR` inside an optimizer factory. Add `Schedulers.WSD` (linear warm-up, a constant phase, then a linear, cosine or 1-sqrt decay to 0 over the last `decay_fraction` of the schedule) and `Schedulers.CONSTANT`, with builder methods, exact formulas, horizon checks and run ids unchanged for every existing configuration.

## Context

**What happens today.** The enum stops at five kinds (`src/nnx/nn/enum/schedulers.py` L21–L26):

```python
class Schedulers(Enum):
    REDUCE_LR_ON_PLATEAU = "reduce_lr_on_plateau"
    STEP = "step"
    COSINE_ANNEALING = "cosine_annealing"
    ONE_CYCLE = "one_cycle"
    LINEAR_WARMUP_DECAY = "linear_warmup_decay"
```

The closest kind, `LINEAR_WARMUP_DECAY`, starts decaying right after the warm-up (L114–L124):

```python
                def _lr_lambda(step: int) -> float:
                    if step < warmup_steps:
                        # step+1: the first step already trains (on the
                        # epoch clock, a 0.0 factor at step 0 would train
                        # the entire first epoch at LR=0).
                        return float(step + 1) / float(max(1, warmup_steps))
                    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                    return max(0.0, 1.0 - progress)

                return lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
```

And with no scheduler set, `NNTrainParams` uses a `ReduceLROnPlateau` default, so "no schedule" is not expressible.

**Why it matters.** WSD's long constant phase does not depend on the run length: a run can be extended, or several cooldowns started from one stable-phase checkpoint, and only the short final decay is tied to the horizon (Hägele et al. 2024). Cosine and `LINEAR_WARMUP_DECAY` tie every step's LR to the horizon. The roadmap study (reports/NNx research and ecosystem roadmap.md, [report](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md)) had to build WSD as an optimizer factory hook in `code/arch_b/18_wsd_mup.py` (`adamw_wsd`), and listed `Schedulers.CONSTANT` as needed because the default is a plateau scheduler.

**History.**
- #236 (FEAT-014) added scheduler clocks: a horizon counts epochs (`clock="epoch"`, default) or committed optimizer updates (`clock="optimizer_update"`). WSD works on both clocks like `LINEAR_WARMUP_DECAY`.
- #506 (FIX-039) made `ExperimentPlan.validate()` run the scheduler's own horizon check (`_horizon_problem`) before a fit; WSD's checks go into that same function so plans refuse a bad WSD early.
- #546 (FIX-078) scoped the `warmup_steps > total_steps` check to `LINEAR_WARMUP_DECAY`, "so other runs load again": a field another kind never reads stays valid. This ticket follows that rule: `decay_fraction` and `decay_shape` are range-checked whenever set, but only `WSD` requires and reads them.
- #547 (FIX-079) is about `ONE_CYCLE`'s per-group peaks; WSD, like `LINEAR_WARMUP_DECAY`, is a multiplier on each group's own LR, so no peak logic is needed.

**Background for the worker.**
- *`NNSchedulerParams`* (`src/nnx/nn/params/nn_scheduler_params.py`): a frozen dataclass and tagged union. `kind` selects the scheduler; the five plateau fields (`min_lr`, `factor`, `patience`, `cooldown`, `threshold`) are always required; variant knobs (`step_size`, `T_max`, `max_lr`, `total_steps`, `warmup_steps`) default to `None`. `Schedulers.__call__(optimizer, params, n_epochs, n_updates=...)` builds the torch scheduler.
- *Horizon*: the number of scheduler steps the schedule spans. `total_steps` when set; otherwise `n_epochs` on the epoch clock or the run's planned optimizer updates on the update clock (`budget(...)` inside `__call__`).
- *`_horizon_problem`* (L127–L171): the pure check shared by the build and by plan validation; it returns an error string or `None`.
- *`HORIZON_KINDS`* (`src/nnx/_scheduler_clock.py` L47): kinds with a hard `total_steps` budget; the update clock refuses to step past it, and a resume needs an explicit `total_steps`.
- *`LambdaLR`*: torch's scheduler that sets each group's LR to `initial_lr × factor(step)`. A plain function as the factor is not saved in `state_dict()`; the factor is rebuilt from the run configuration on resume, as `LINEAR_WARMUP_DECAY` does today.
- *Run-id invariant*: fields at their default (`None`) are omitted from `state()`, so every existing configuration keeps its run id ("broken-three-times" rule, `src/nnx/nn/params/nn_transformer_params.py` module docstring).
- *WSD* (warmup-stable-decay): introduced as the training schedule of MiniCPM (Hu et al., 2024, "MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies", arXiv:2404.06395): warm up, hold the LR constant, then decay quickly over a short final phase. Hägele et al. (2024, "Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations", arXiv:2405.18392) showed a cooldown of about 20% of the run matches cosine, and that the "1-sqrt" cooldown shape beats linear. Their reference code is `wsd_schedule` in `src/optim/utils.py` of the repository epfml/schedules-and-scaling; the formulas below follow it.

**The formulas.** Let `N` be the resolved horizon (`total_steps`, else the default horizon above), `W` the warm-up length (`warmup_steps`, else the existing `_warmup_steps` default: a tenth of `n_epochs` on the epoch clock, a tenth of `N` on the update clock, at least 1), `D = int(decay_fraction × N)` (floor, as the reference's `n_anneal_steps`) and `S = N − D` (the reference's `n_hold`). At scheduler step `s` (0-based), each group's LR is its base LR times:

| Phase | Steps | Factor |
|---|---|---|
| warm-up | `s < W` | `(s + 1) / W` |
| stable | `W ≤ s < S` | `1` |
| decay | `s ≥ S` | `shape(p)` with `p = min(1, (s − S) / D)` |

with `shape(p) = 1 − p` (`"linear"`), `(1 + cos(π p)) / 2` (`"cosine"`) or `1 − √p` (`"1-sqrt"`). The factor is 1 at the first decay step and reaches 0 at `s = N`. Two deliberate differences from the reference code: the warm-up starts at `1/W` (NNx's `LINEAR_WARMUP_DECAY` convention, so the first epoch never trains at a near-zero LR) instead of `1/100`, and the final LR is 0 (the reference's `final_lr_factor=0`). Example: `W=3, N=20, decay_fraction=0.25` gives `D=5, S=15`; the LR is `lr/3, 2lr/3, lr, …, lr` through step 15, below `lr` from step 16, and 0 at step 20.

`CONSTANT` is `LambdaLR` with factor 1 at every step.

**Proposal.**

1. `src/nnx/nn/enum/schedulers.py`:
   - Imports: add `import math` and then `from collections.abc import Callable` above `from enum import Enum`, so the standard-library block reads `import math`, `from collections.abc import Callable`, `from enum import Enum`, `from typing import TYPE_CHECKING, Any, Optional` (ruff's import order).
   - Add two members after `LINEAR_WARMUP_DECAY`: `WSD = "wsd"` and `CONSTANT = "constant"`.
   - Add two cases at the end of the `match self:` block in `__call__`:
     ```python
                 case Schedulers.WSD:
                     total_steps = budget(params.total_steps, "total_steps")
                     _refuse(_horizon_problem(self, params, n_epochs=n_epochs, n_updates=n_updates))
                     warmup_steps = _warmup_steps(params, total_steps, n_epochs=n_epochs)
                     assert params.decay_fraction is not None and params.decay_shape is not None
                     decay_steps = _decay_steps(params.decay_fraction, total_steps)
                     decay_shape = params.decay_shape

                     def _wsd_lambda(step: int) -> float:
                         return wsd_factor(
                             step,
                             warmup_steps=warmup_steps,
                             total_steps=total_steps,
                             decay_steps=decay_steps,
                             decay_shape=decay_shape,
                         )

                     return lr_scheduler.LambdaLR(optimizer, lr_lambda=_wsd_lambda)
                 case Schedulers.CONSTANT:
                     return lr_scheduler.LambdaLR(optimizer, lr_lambda=_constant_factor)
     ```
   - Add, between the class and `_horizon_problem`:
     ```python
     # WSD cooldown shapes (Hägele et al. 2024, arXiv:2405.18392): the LR factor
     # at decay progress p in [0, 1], from 1 at p = 0 to 0 at p = 1.
     WSD_DECAY_SHAPES: dict[str, Callable[[float], float]] = {
         "linear": lambda p: 1.0 - p,
         "cosine": lambda p: 0.5 * (1.0 + math.cos(math.pi * p)),
         "1-sqrt": lambda p: 1.0 - math.sqrt(p),
     }


     def wsd_factor(step: int, *, warmup_steps: int, total_steps: int, decay_steps: int, decay_shape: str) -> float:
         """The warmup-stable-decay LR multiplier at scheduler step ``step``.

         ``(step + 1) / warmup_steps`` during the warm-up (``step < warmup_steps``);
         ``1.0`` while ``step < total_steps - decay_steps``; then
         ``WSD_DECAY_SHAPES[decay_shape](p)`` with
         ``p = min(1, (step - (total_steps - decay_steps)) / decay_steps)``.
         """
         if step < warmup_steps:
             return float(step + 1) / float(warmup_steps)
         stable_end = total_steps - decay_steps
         if step < stable_end:
             return 1.0
         return WSD_DECAY_SHAPES[decay_shape](min(1.0, (step - stable_end) / decay_steps))


     def _constant_factor(step: int) -> float:
         """CONSTANT's LR multiplier: the optimizer's own LR at every step."""
         return 1.0


     def _decay_steps(decay_fraction: float, total_steps: int) -> int:
         """A WSD schedule's decay length: ``int(decay_fraction * total_steps)``
         (floor), as in Hägele et al.'s reference ``wsd_schedule``."""
         return int(decay_fraction * total_steps)


     def _wsd_problem(warmup_steps: int, total_steps: int, decay_fraction: float) -> Optional[str]:
         """Why a WSD schedule over ``total_steps`` has no decay step or a
         warm-up that runs into its decay, or ``None``."""
         decay_steps = _decay_steps(decay_fraction, total_steps)
         if decay_steps < 1:
             return (
                 f"decay_fraction ({decay_fraction}) leaves the wsd schedule no decay step: "
                 f"int({decay_fraction} * total_steps {total_steps}) = 0"
             )
         if warmup_steps + decay_steps > total_steps:
             return (
                 f"warmup_steps ({warmup_steps}) + decay steps ({decay_steps}) must be <= the wsd schedule's "
                 f"total_steps ({total_steps}): the warm-up would run into the decay"
             )
         return None
     ```
   - In `_horizon_problem`: change the first test to `if kind not in (Schedulers.ONE_CYCLE, Schedulers.LINEAR_WARMUP_DECAY, Schedulers.WSD):`, and replace the final `return None` with:
     ```python
         if kind is Schedulers.WSD and params.decay_fraction is not None:
             return _wsd_problem(_warmup_steps(params, total_steps, n_epochs=n_epochs), total_steps, params.decay_fraction)
         return None
     ```
     Add to its docstring's list: "- A WSD schedule whose decay has no step, or whose warm-up runs into its decay."

2. `src/nnx/nn/params/nn_scheduler_params.py`:
   - Import: `from ..enum.schedulers import WSD_DECAY_SHAPES, Schedulers, _wsd_problem`.
   - Fields: change the `warmup_steps` comment to `# LINEAR_WARMUP_DECAY, WSD` and add after it:
     ```python
         decay_fraction: Optional[float] = None  # WSD: the share of total_steps spent decaying, in (0, 1]
         decay_shape: Optional[str] = None  # WSD: "linear", "cosine" or "1-sqrt"
     ```
   - In `__post_init__`, directly before the comment `# NumPy scalars become plain floats, so state() serializes (run.yaml).`, add:
     ```python
             if self.decay_fraction is not None:
                 require_finite_real(
                     self.decay_fraction,
                     "decay_fraction",
                     owner="NNSchedulerParams",
                     minimum=0.0,
                     maximum=1.0,
                     exclusive_min=True,
                     domain_message=f"NNSchedulerParams requires 0 < decay_fraction <= 1 when set, got {self.decay_fraction}",
                 )
             if self.decay_shape is not None:
                 if self.decay_shape not in WSD_DECAY_SHAPES:
                     raise ValueError(
                         f"NNSchedulerParams decay_shape must be one of {sorted(WSD_DECAY_SHAPES)}, got {self.decay_shape!r}"
                     )
                 object.__setattr__(self, "decay_shape", plain_str(self.decay_shape))
             if self.kind == Schedulers.WSD and (self.decay_fraction is None or self.decay_shape is None):
                 raise ValueError(
                     "NNSchedulerParams kind=wsd requires decay_fraction and decay_shape "
                     f"(builder: .wsd(...)); got decay_fraction={self.decay_fraction!r}, decay_shape={self.decay_shape!r}"
                 )
     ```
     and add `"decay_fraction"` to the tuple of the `plain_real` loop that follows (`("factor", "min_lr", "threshold", "max_lr", "decay_fraction")`).
   - At the end of `__post_init__` (after the `LINEAR_WARMUP_DECAY` warm-up check), add:
     ```python
             # A WSD schedule needs a decay step, and its warm-up may not run into
             # the decay. A default total_steps / warm-up is checked at the build.
             if self.kind == Schedulers.WSD and self.warmup_steps is not None and self.total_steps is not None:
                 assert self.decay_fraction is not None
                 problem = _wsd_problem(self.warmup_steps, self.total_steps, self.decay_fraction)
                 if problem is not None:
                     raise ValueError(f"NNSchedulerParams: {problem}")
     ```
   - `state()`: after the `warmup_steps` entry, add
     ```python
             # FEAT-157: omitted when unset, like the other variant knobs.
             if self.decay_fraction is not None:
                 d["decay_fraction"] = self.decay_fraction
             if self.decay_shape is not None:
                 d["decay_shape"] = self.decay_shape
     ```
   - `from_state()`: pass `decay_fraction=state.get("decay_fraction"), decay_shape=state.get("decay_shape"),` after `warmup_steps=...`.

3. `src/nnx/nn/params/nn_scheduler_params_builder.py`:
   - Add `"decay_fraction"` and `"decay_shape"` to `_PARAMS_FIELDS` after `"warmup_steps"` (`tests/test_builder_branching.py` L447 asserts it equals the dataclass's init fields).
   - Add, before `build()`, following the pattern of `linear_warmup_decay`:
     ```python
         def wsd(
             self,
             *,
             warmup_steps: int,
             total_steps: int,
             decay_fraction: float,
             decay_shape: str,
             min_lr: float,
             factor: float,
             patience: int,
             cooldown: int,
             threshold: float,
         ) -> NNSchedulerParamsBuilder:
             """Warmup-stable-decay: linear warm-up over `warmup_steps`, the
             optimizer's LR until the last `int(decay_fraction * total_steps)`
             steps, then a `decay_shape` ("linear", "cosine" or "1-sqrt") decay
             to 0 at `total_steps`.
             """
             self._set_variant(
                 {
                     "kind": Schedulers.WSD,
                     "warmup_steps": warmup_steps,
                     "total_steps": total_steps,
                     "decay_fraction": decay_fraction,
                     "decay_shape": decay_shape,
                     "min_lr": min_lr,
                     "factor": factor,
                     "patience": patience,
                     "cooldown": cooldown,
                     "threshold": threshold,
                 }
             )
             return self

         def constant(
             self,
             *,
             min_lr: float,
             factor: float,
             patience: int,
             cooldown: int,
             threshold: float,
         ) -> NNSchedulerParamsBuilder:
             """The optimizer's LR at every step (an explicit no-op schedule)."""
             self._set_variant(
                 {
                     "kind": Schedulers.CONSTANT,
                     "min_lr": min_lr,
                     "factor": factor,
                     "patience": patience,
                     "cooldown": cooldown,
                     "threshold": threshold,
                 }
             )
             return self
     ```
   - In `build()`, change the error text to `"NNSchedulerParamsBuilder: call one of .reduce_on_plateau(...), .step(...), .cosine_annealing(...), .one_cycle(...), .linear_warmup_decay(...), .wsd(...), or .constant(...) before .build() — a variant selects the scheduler kind and sets the required plateau-shape fields."` and the docstring's "Raises" list and "names the five methods" to name the seven methods. `tests/test_nn_scheduler_params_builder.py::test_builder_build_without_variant_raises` matches `NNSchedulerParamsBuilder.*\.reduce_on_plateau.*\.step` and still passes; change "five variant methods" in its docstring to "seven variant methods".

4. `src/nnx/_scheduler_clock.py` L47: `HORIZON_KINDS = frozenset({"one_cycle", "linear_warmup_decay", "wsd"})`.

5. `src/nnx/nn/nn_model.py` `_check_resume_horizon` L319: change `str(kind) == "linear_warmup_decay"` to `str(kind) in ("linear_warmup_decay", "wsd")` (an epoch-clock resume with the default warm-up would warm up over another length), and in its docstring "A resumed one-cycle / warmup-decay schedule" to "A resumed one-cycle / warmup-decay / WSD schedule".

6. `src/nnx/plans.py` `_update_budget_problem` L1328–L1333: add `Schedulers.WSD: "total_steps",` to the mapping.

7. Docs:
   - `docs/capabilities.md` L17–L18: replace "`STEP`, `COSINE_ANNEALING`, `ONE_CYCLE` and `LINEAR_WARMUP_DECAY`." with "`STEP`, `COSINE_ANNEALING`, `ONE_CYCLE`, `LINEAR_WARMUP_DECAY`, `WSD` (warmup-stable-decay with a linear, cosine or 1-sqrt decay) and `CONSTANT`."
   - `docs/concepts.md` §2.4, L104–L106: replace "`NNSchedulerParams.builder()` has five variant methods: `reduce_on_plateau`, `step`, `cosine_annealing`, `one_cycle` and `linear_warmup_decay`." with "`NNSchedulerParams.builder()` has seven variant methods: `reduce_on_plateau`, `step`, `cosine_annealing`, `one_cycle`, `linear_warmup_decay`, `wsd` and `constant`."
   - `docs/concepts.md` §2.5 (Scheduler clocks): add a paragraph at its end:
     ```markdown
     **Warmup-stable-decay.** `NNSchedulerParams.builder().wsd(warmup_steps=W, total_steps=N, decay_fraction=f, decay_shape=..., ...)` warms up linearly over `W` steps (factor `(s + 1) / W`), holds the optimizer's LR, and decays over the last `D = int(f × N)` steps to 0 at step `N`: `1 − p` (`"linear"`), `(1 + cos πp) / 2` (`"cosine"`) or `1 − √p` (`"1-sqrt"`), with `p` the fraction of the decay done. The schedule follows Hägele et al. (2024, arXiv:2405.18392) and MiniCPM (arXiv:2404.06395). A decay with no step (`D < 1`) or a warm-up that runs into the decay (`W + D > N`) is refused. `constant()` keeps the optimizer's LR at every step.
     ```
   - `README.md` L293: `# Or: STEP, ONE_CYCLE, LINEAR_WARMUP_DECAY, WSD, CONSTANT`, then `uv run python -m scripts.docs.build_pypi_readme`.
   - Regenerate `docs/api.md`: `uv run python -m scripts.docs.build_api_reference`.

8. `CHANGELOG.md`, `## [Unreleased]`, `### Added` (L65), as the last bullet of that list:
   ``- **Warmup-stable-decay and constant schedulers.** `Schedulers.WSD` (builder `.wsd(...)`) warms up linearly, holds the LR, and decays over the last `decay_fraction` of `total_steps` to 0 with a linear, cosine or 1-sqrt shape; `Schedulers.CONSTANT` (`.constant(...)`) keeps the optimizer's LR. Both work on the epoch and optimizer-update clocks; existing configurations keep their run ids.``

9. Tests, appended to `tests/test_schedulers.py` (add `import math` and `import pytest` to its imports):
   - A helper `_reference_wsd(step, *, warmup, total, fraction, shape)` transcribing Hägele et al.'s `wsd_schedule` with `final_lr_factor=0` and NNx's `(step + 1) / warmup` ramp: `n_anneal = int(fraction * total)`, `n_hold = total - n_anneal`, then the three phases of the table above.
   - `test_wsd_follows_the_reference_formula`, parametrized over `"linear"`, `"cosine"`, `"1-sqrt"`: `Schedulers.WSD(opt, _base_params(kind=Schedulers.WSD, warmup_steps=3, total_steps=20, decay_fraction=0.25, decay_shape=shape), n_epochs=20)` is a `LambdaLR`; record the LR for 21 steps (`opt.step(); sched.step()`); assert it equals `1e-2 * _reference_wsd(s, ...)` with `abs=1e-12`, that `lrs[0] == 1e-2 / 3`, `lrs[2] == lrs[14] == lrs[15] == 1e-2`, `lrs[16] < 1e-2` and `lrs[20] == 0.0`.
   - `test_constant_keeps_the_optimizer_lr`: five steps of `Schedulers.CONSTANT` keep `1e-2`.
   - `test_wsd_refuses_an_incomplete_or_impossible_schedule`, parametrized: only `decay_fraction` or only `decay_shape` → `kind=wsd requires decay_fraction and decay_shape`; `decay_fraction=0.0` and `1.5` → `0 < decay_fraction <= 1 when set, got 0.0` / `got 1.5`; `decay_shape="exp"` → `decay_shape must be one of ['1-sqrt', 'cosine', 'linear']`; `decay_fraction=0.01, warmup_steps=2, total_steps=20` → `decay_fraction (0.01) leaves the wsd schedule no decay step: int(0.01 * total_steps 20) = 0`; `decay_fraction=0.5, warmup_steps=11, total_steps=20` → `warmup_steps (11) + decay steps (10) must be <= the wsd schedule's total_steps (20)`.
   - `test_wsd_default_horizon_is_checked_at_build`: `warmup_steps=4, decay_fraction=0.5`, no `total_steps`, `n_epochs=6` → the build raises `warmup_steps \(4\) \+ decay steps \(3\)`.
   - `test_wsd_and_constant_state_round_trip_and_builder`: `.wsd(warmup_steps=2, total_steps=10, decay_fraction=0.2, decay_shape="1-sqrt", min_lr=0.0, factor=0.5, patience=0, cooldown=0, threshold=0.0).build().state()` equals `{"min_lr": 0.0, "factor": 0.5, "cooldown": 0, "patience": 0, "threshold": 0.0, "kind": "wsd", "total_steps": 10, "warmup_steps": 2, "decay_fraction": 0.2, "decay_shape": "1-sqrt"}` and round-trips through `from_state`; `.constant(...)` has `kind == "constant"`, no `decay_fraction`, and round-trips.
   - `test_wsd_trains_on_the_update_clock`: a 2-epoch `NNModel.train` (16 rows, batch 4: 8 updates) with `.wsd(warmup_steps=2, total_steps=8, decay_fraction=0.25, decay_shape="linear", ...).clock("optimizer_update")` and SGD `max_lr=0.1`; `LRMonitor().update_history` LRs equal `[0.1 * _reference_wsd(s, warmup=2, total=8, fraction=0.25, shape="linear") for s in range(1, 9)]`.

**Worker setup.** Branch from `develop`. `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] Written first: the new tests fail on `develop` before the change. Check: `uv run pytest tests/test_schedulers.py -k "wsd or constant"` on `develop` with only the tests added
- [ ] WSD matches the reference formula for all three shapes, on the epoch clock. Check: `uv run pytest tests/test_schedulers.py::test_wsd_follows_the_reference_formula`
- [ ] WSD matches it on the optimizer-update clock in a real fit. Check: `uv run pytest tests/test_schedulers.py::test_wsd_trains_on_the_update_clock`
- [ ] CONSTANT keeps the LR. Check: `uv run pytest tests/test_schedulers.py::test_constant_keeps_the_optimizer_lr`
- [ ] Bad WSD configurations are refused with the messages above, also for a default horizon. Check: `uv run pytest tests/test_schedulers.py::test_wsd_refuses_an_incomplete_or_impossible_schedule tests/test_schedulers.py::test_wsd_default_horizon_is_checked_at_build`
- [ ] State round-trips, and the builder fields match the dataclass. Check: `uv run pytest tests/test_schedulers.py::test_wsd_and_constant_state_round_trip_and_builder tests/test_builder_branching.py`
- [ ] Existing scheduler states and run ids are unchanged. Check: `uv run pytest tests/test_params_round_trip.py tests/test_optimizer_factories.py::test_builtin_run_ids_are_unchanged`
- [ ] The scheduler, clock, plan and resume suites pass. Check: `uv run pytest tests/test_schedulers.py tests/test_scheduler_clocks.py tests/test_nn_scheduler_params_builder.py tests/test_experiment_plan.py tests/test_plan_execution.py tests/test_exact_resume.py tests/test_resume_parity.py`
- [ ] Docs list the new kinds and the formula; `docs/api.md` and the PyPI README are regenerated. Check: `uv run python -m scripts.docs.build_api_reference && uv run python -m scripts.docs.build_pypi_readme && git diff --exit-code docs/api.md PYPI_README.md && uv run python -m scripts.docs.build_docs --check`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] The CHANGELOG `### Added` bullet from step 8 is present. Check: `grep -c "Warmup-stable-decay and constant schedulers" CHANGELOG.md` prints `1`.

## Evidence

| Location | What it shows |
|---|---|
| [schedulers.py L21-L26](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/enum/schedulers.py#L21-L26) | The five kinds today |
| [schedulers.py L34-L124](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/enum/schedulers.py#L34-L124) | `__call__`, `budget(...)`, the `LINEAR_WARMUP_DECAY` lambda |
| [schedulers.py L127-L186](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/enum/schedulers.py#L127-L186) | `_horizon_problem`, `_warmup_steps`, `_refuse` |
| [nn_scheduler_params.py L22-L181](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/params/nn_scheduler_params.py#L22-L181) | Fields, validation (#546 scoping at L108-L121), omit-when-default `state()`, `from_state()` |
| [nn_scheduler_params_builder.py L39-L52](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/params/nn_scheduler_params_builder.py#L39-L52) | `_PARAMS_FIELDS` |
| [nn_scheduler_params_builder.py L216-L274](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/params/nn_scheduler_params_builder.py#L216-L274) | `linear_warmup_decay` and `build()`'s message |
| [_scheduler_clock.py L45-L47](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/_scheduler_clock.py#L45-L47) | `HORIZON_KINDS` |
| [nn_model.py L293-L335](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L293-L335) | `_check_resume_horizon` |
| [plans.py L1323-L1345](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/plans.py#L1323-L1345) | `_update_budget_problem` |
| [test_params_round_trip.py L537-L556](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_params_round_trip.py#L537-L556) | The scheduler state-key invariant |
| [test_builder_branching.py L447](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_builder_branching.py#L447) | `_PARAMS_FIELDS` must equal the init fields |
| [AB §14](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_architecture_b.md) | P-SCHED (WSD kind S, CONSTANT, registry and branching M) |
| [18_wsd_mup.py](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/arch_b/18_wsd_mup.py) | WSD built as a factory hook today |
| epfml/schedules-and-scaling `src/optim/utils.py` `wsd_schedule` | The reference formulas (hold to `n_iterations - int(fract_decay * n_iterations)`, then linear / cosine / sqrt decay) |
| #236, #506, #546, #547 | Clocks; plan-time horizon checks; per-kind field scoping; per-group peaks |

## Scope

**In:** `Schedulers.WSD` and `Schedulers.CONSTANT`; `decay_fraction` and `decay_shape` fields; builder `.wsd()` and `.constant()`; horizon, plan and resume checks; docs; tests.

**Out:** a non-zero final LR (`final_lr_frac` in the study), other decay shapes (exponential, square), a scheduler registry and branching a WSD run from a stable-phase checkpoint (the study's P-SCHED M items), μP (P-MUP).

## Dependencies

**Blocked by:** —
**Blocks:** FEAT-074 (#923) (it moves `_check_resume_horizon`, which this ticket edits, out of `nn_model.py`)
**Related:** #236, #506, #546, #547
