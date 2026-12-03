---
id: FEAT-203
title: "[FEAT-203] Add a conformal risk-control basis to select_threshold"
labels: ["enhancement", "area: decisions", "priority: P3", "roadmap: 2026-12-03"]
sources: ["GB §7 P-CONFORMAL (CRC basis)", "abstention.py L1198-L1220"]
depends_on: ["FEAT-201"]
related_issues: [218, 890, 1004]
status: READY
---

**Category:** Decisions · **Priority:** P3 · **Size:** M · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-203: `select_threshold` only meets its risk ceiling on the tuning split, and `ThresholdSelection` refuses any basis but `"empirical"`. Add `basis="conformal_risk_control"`: the threshold is chosen so that `(incorrect + 1) / (total + 1) <= risk_ceiling` on the tuning split, which bounds the joint risk `P(accepted and wrong)` of a new exchangeable row by the ceiling in expectation (Angelopoulos et al. 2022, Theorem 1). The default basis and every existing selection stay unchanged.

## Context

**What happens today.** The basis is fixed (`src/nnx/abstention.py`, `ThresholdSelection.__post_init__`, L1219-L1220):

```python
        if self.basis != "empirical":
            raise AbstentionError(f"a selection's basis is 'empirical', got {self.basis!r}")
```

and feasibility is the selective risk on the tuning rows (`_best`, L1042-L1048):

```python
def _best(points: Sequence[CurvePoint], ceiling: float) -> Optional[CurvePoint]:
    """The feasible point (deployable, some row accepted, risk within the
    ceiling) with the highest coverage. Equal coverage means the same
    accepted set, hence the same risk; the higher, more conservative
    threshold then wins."""
    feasible = [p for p in points if p.deployable and p.risk is not None and p.risk <= ceiling]
    return max(feasible, key=lambda p: (p.accepted, p.threshold), default=None)
```

**Why it matters.** An empirical ceiling says nothing about new rows. The roadmap study ([`15_conformal.py`](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/gen_b/15_conformal.py) L117-L121 and L142-L148, [`15_conformal.out`](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/gen_b/15_conformal.out)) showed on an NNx classifier with 1200 tuning rows:
- `select_threshold` (empirical, selective-risk ceiling 0.1) gave test `P(accepted and wrong) = 0.083`;
- a conformal risk-control threshold at `alpha = 0.05` gave mean test `P(accepted and wrong) = 0.0493` over 300 re-splits (sd 0.0084); one single split reached 0.057, which is allowed because the guarantee is an expectation.

Measured for this ticket with the code below (a 1500-row Dirichlet pool, 300 re-splits of 500 tuning rows, ceiling 0.05): mean joint risk 0.04880 for `max_probability`, 0.04868 for `margin`.

**History.**
- #218 (FEAT-008) put "guaranteed error rates" out of scope and wrote "The ceiling is empirical." The `basis` field exists (L1198) and is serialized, but only `"empirical"` loads. This ticket adds the second value; the empirical path is untouched.
- #1004 made `test_split_id` required on `select_threshold`; nothing here changes that.
- #890 (FIX-133): #1176 rewrote §19's **Threshold selection** bullet on develop (`docs/concepts.md` L2697-L2704 at `a237f15`) and added a paragraph to §18, so the lines cited here moved down 7. This ticket edits the **Choosing a threshold** bullet (L2710-L2715) and adds a bullet after it; the lines do not overlap.

**Background for the worker.**
- **Conformal risk control (CRC)** (Angelopoulos, Bates, Fisch, Lei & Schuster, "Conformal Risk Control", 2022, arXiv 2208.02814, Theorem 1). Let each tuning row `i` have a loss `L_i(t)` in `[0, B]` that never increases as the parameter `t` increases. Choose `t_hat` as the smallest `t` with `(n / (n + 1)) * mean_i L_i(t) + B / (n + 1) <= alpha`. If the `n` tuning rows and a new row are exchangeable, then `E[L_new(t_hat)] <= alpha`, where the expectation is over the tuning draw and the new row.
- **The loss used here.** `L_i(t) = 1` when row `i` is accepted at threshold `t` (score `>= t`) and its prediction is wrong, else 0. It is in `[0, 1]` (`B = 1`) and never increases with `t`. Then `n * mean_i L_i(t)` is the selection point's `incorrect` count and `n` its `total`, so the CRC condition is `(incorrect + 1) / (total + 1) <= risk_ceiling`. The guaranteed quantity is the **joint** risk `P(accepted and wrong)`, not the selective risk `incorrect / accepted`: a ratio is not monotone in `t`, so CRC does not apply to it.
- **Why the data-dependent candidates are safe.** `select_threshold` evaluates candidate thresholds taken from the tuning scores. The proof needs only that the chosen `t_hat` satisfies the `n`-row condition: then `(incorrect_{n+1}(t_hat)) / (n + 1) <= (incorrect_n(t_hat) + 1) / (n + 1) <= alpha`, so `t_hat` is feasible for the oracle that sees all `n + 1` rows. The oracle's smallest feasible threshold `t*` is a symmetric function of the `n + 1` rows, so `E[L_new(t*)] <= alpha`, and `t* <= t_hat` with a non-increasing loss gives `L_new(t_hat) <= L_new(t*)`. Any candidate set and the existing tie rule (highest coverage, then the higher threshold) keep the guarantee. "No feasible policy" is the accept-none case, whose loss is 0.
- **Exact comparison.** `(incorrect + 1) / (total + 1) <= ceiling` is compared with `fractions.Fraction`, reading the ceiling as the decimal it prints as (`Fraction(repr(ceiling))`), so `0.05` means exactly `1/20`, as FEAT-201 reads `alpha`. The bound is met with equality often (`5 / 100`), so the comparison must not depend on float rounding.
- `CurvePoint(threshold, accepted, incorrect, total)` (`abstention.py` L1003-L1039): one candidate's counts on the tuning split; `risk = incorrect / accepted` (`None` with nothing accepted); `deployable` is False for the accept-none endpoint.
- `ThresholdSelection` (L1171-L1337): the `JsonArtifact` `select_threshold` returns. Its `__post_init__` recomputes `_best(points, risk_ceiling)` and refuses a stored `policy` that is not that best point, so `_best` must know the basis. `state()` already writes `"basis"` (L1282), so no state key is added and every existing selection's id is unchanged.
- `MAX_DEFAULT_CANDIDATES` and `candidates=`: unchanged.
- **Assumes FEAT-201 provides** the §30 conformal section in `docs/concepts.md` that the new bullet links to; no code from FEAT-201 is used.

**Proposal.** All edits are in `src/nnx/abstention.py` unless named otherwise.

1. Imports: add `from fractions import Fraction` after `from dataclasses import dataclass` (L67).

2. `__all__` (L93): add `"BASES",` as the first entry. After the `REASONS` docstring (L123) add:

   ```python
   BASES = ("empirical", "conformal_risk_control")
   """How :func:`select_threshold` reads ``risk_ceiling``: the selective risk met on the tuning split, or the
   conformal risk-control bound on ``P(accepted and wrong)`` (Angelopoulos et al. 2022)."""
   ```

3. Replace `_best` (L1042-L1048) with:

   ```python
   def _basis(value: Any) -> str:
       if value not in BASES:
           raise AbstentionError(f"basis must be one of {BASES}, got {value!r}")
       return value


   def _feasible(point: CurvePoint, ceiling: float, basis: str) -> bool:
       """Whether a deployable point that accepts some row meets ``ceiling``:
       its selective risk (``"empirical"``), or the conformal risk-control bound
       ``(incorrect + 1) / (total + 1) <= ceiling`` in exact arithmetic
       (``"conformal_risk_control"``)."""
       if not point.deployable or point.risk is None:
           return False
       if basis == "empirical":
           return point.risk <= ceiling
       return Fraction(point.incorrect + 1, point.total + 1) <= Fraction(repr(ceiling))


   def _best(points: Sequence[CurvePoint], ceiling: float, basis: str = "empirical") -> Optional[CurvePoint]:
       """The feasible point (see :func:`_feasible`) with the highest coverage.
       Equal coverage means the same accepted set, hence the same risk; the
       higher, more conservative threshold then wins."""
       feasible = [p for p in points if _feasible(p, ceiling, basis)]
       return max(feasible, key=lambda p: (p.accepted, p.threshold), default=None)
   ```

4. `ThresholdSelection`:
   - Docstring, old text (L1178-L1179):

     ```text
         accept-none endpoint. ``basis`` is ``"empirical"``: the ceiling was met
         on ``split_id``, which does not guarantee it anywhere else.
     ```

     New text:

     ```text
         accept-none endpoint. ``basis`` is ``"empirical"`` (the selective risk
         met the ceiling on ``split_id``, which does not guarantee it anywhere
         else) or ``"conformal_risk_control"`` (``(incorrect + 1) / (total + 1)``
         met it, which bounds ``P(accepted and wrong)`` on new exchangeable rows
         in expectation).
     ```

   - `__post_init__`: replace the two lines `if self.basis != "empirical":` / `raise AbstentionError(f"a selection's basis is 'empirical', got {self.basis!r}")` (L1219-L1220) with `object.__setattr__(self, "basis", _basis(self.basis))`, and change `best = _best(points, self.risk_ceiling)` (L1241) to `best = _best(points, self.risk_ceiling, self.basis)`.
   - `require()`: replace its body's `raise` with

     ```python
             if self.policy is None:
                 bound = (
                     f"risk <= {self.risk_ceiling}"
                     if self.basis == "empirical"
                     else f"the conformal risk-control bound (incorrect + 1) / (total + 1) <= {self.risk_ceiling}"
                 )
                 raise AbstentionError(
                     f"no feasible policy: no {self.kind} threshold reaches {bound} on split "
                     f"{self.split_id!r} with any accepted row"
                 )
             return self.policy
     ```

     The empirical message is unchanged character for character.

5. `select_threshold`:
   - add the keyword `basis: str = "empirical",` after `candidates: Optional[Iterable[float]] = None,`;
   - after `ceiling = _unit(risk_ceiling, "risk_ceiling")` add `selection_basis = _basis(basis)`;
   - change `best = _best(points, ceiling)` to `best = _best(points, ceiling, selection_basis)`;
   - pass `basis=selection_basis,` to the returned `ThresholdSelection(...)` directly before `calibration_override=declared.override,`;
   - docstring, old text (L1370-L1371):

     ```text
         temperature was fitted. The ceiling is empirical — met on this split, not
         guaranteed.
     ```

     New text:

     ```text
         temperature was fitted. With ``basis="empirical"`` (the default) the
         ceiling is the selective risk met on this split, not guaranteed
         elsewhere. With ``basis="conformal_risk_control"`` a candidate is
         feasible when ``(incorrect + 1) / (total + 1) <= risk_ceiling`` (exact
         arithmetic):
         if the tuning rows and new rows are exchangeable, the chosen policy's
         joint risk ``P(accepted and wrong)`` on a new row is at most the
         ceiling in expectation over tuning draws (Angelopoulos et al.,
         "Conformal Risk Control", 2022, Theorem 1). A ceiling below
         ``1 / (total + 1)`` has no feasible policy.
     ```

6. Module docstring, old text (L56-L57):

   ```text
   named validation split — never the test split — against a risk ceiling that
   is **empirical** (measured on that split, not guaranteed elsewhere). The
   ```

   New text:

   ```text
   named validation split — never the test split — against a risk ceiling that
   is **empirical** by default (measured on that split, not guaranteed
   elsewhere); ``basis="conformal_risk_control"`` bounds ``P(accepted and
   wrong)`` on new rows instead, in expectation. The
   ```

7. `docs/concepts.md` §19:
   - **Choosing a threshold**, old text (L2711-L2712):

     ```text
       risk is at or below the ceiling, or returns `"no_feasible_policy"`. The
       ceiling is **empirical**: it held on the validation split, which does not
     ```

     New text (the rest of the bullet is unchanged):

     ```text
       risk is at or below the ceiling, or returns `"no_feasible_policy"`. With
       the default `basis="empirical"` the ceiling is **empirical**: it held on
       the validation split, which does not
     ```
   - Directly after that bullet add:

     ```text
     - **Conformal risk control.** `select_threshold(...,
       basis="conformal_risk_control")` reads `risk_ceiling` as a bound on the
       joint risk `P(accepted and wrong)` of a new row, not on the selective
       risk. It picks the highest coverage whose `(incorrect + 1) / (total + 1)`
       on the tuning split is at or below the ceiling (Angelopoulos et al.,
       "Conformal Risk Control", 2022). When the tuning rows and new rows are
       exchangeable, the chosen policy's joint risk is at most the ceiling on
       average over tuning draws; one draw can exceed it. A ceiling below
       `1 / (total + 1)` has no feasible policy. The selection records `basis`;
       the policy it holds is an ordinary policy. Conformal prediction sets
       (§30) give the matching guarantee for label sets.
     ```

8. `tests/test_public_api_exports.py`, `test_abstention_api_is_public_and_complete`: add `"BASES",` to `expected`.

9. `CHANGELOG.md`, `[Unreleased]` → `### Added`:

   ```text
   - **Conformal risk-control thresholds.** `select_threshold(..., basis="conformal_risk_control")` picks the highest-coverage threshold whose `(incorrect + 1) / (total + 1)` on the tuning split is at or below `risk_ceiling`, which bounds `P(accepted and wrong)` on new exchangeable rows in expectation (Angelopoulos et al. 2022). `ThresholdSelection` now loads either basis; `"empirical"` stays the default and unchanged.
   ```

10. New `tests/test_abstention_crc.py`:

    ```python
    """Conformal risk-control basis of select_threshold (FEAT-203)."""

    from __future__ import annotations

    from fractions import Fraction

    import numpy as np
    import pytest

    from nnx.abstention import AbstentionError, ThresholdSelection, select_threshold

    LABELS = ("a", "b", "c", "d", "e")


    def _pool(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        p = rng.dirichlet(np.full(len(LABELS), 0.6), size=n)
        y = np.array([rng.choice(len(LABELS), p=row) for row in p], dtype=np.int64)
        return p, y


    def _select(p, y, **kwargs):
        options = {
            "kind": "max_probability",
            "risk_ceiling": 0.05,
            "split_id": "conformal",
            "test_split_id": "test",
            "basis": "conformal_risk_control",
        }
        options.update(kwargs)
        return select_threshold(p, y, labels=LABELS, model_id="m", **options)


    def test_the_crc_threshold_is_the_lowest_meeting_the_inflated_bound():
        p, y = _pool(500, seed=0)
        selection = _select(p, y)
        policy = selection.require()
        score = p.max(axis=1)
        wrong = p.argmax(axis=1) != y

        def bound(t):
            return Fraction(int(((score >= t) & wrong).sum()) + 1, 501)

        assert bound(policy.threshold) <= Fraction(1, 20)
        lower = np.sort(np.unique(score))
        below = lower[lower < policy.threshold]
        assert below.size == 0 or bound(below[-1]) > Fraction(1, 20)
        assert selection.basis == "conformal_risk_control"
        assert ThresholdSelection.from_json(selection.to_json()) == selection


    @pytest.mark.parametrize("kind", ["max_probability", "margin"])
    def test_mean_joint_risk_over_300_resplits_is_at_most_the_ceiling(kind):
        p, y = _pool(1500, seed=1)
        risks = []
        for r in range(300):
            perm = np.random.default_rng(1000 + r).permutation(1500)
            cal, test = perm[:500], perm[500:]
            policy = _select(p[cal], y[cal], kind=kind).require()
            report = policy.apply(p[test], labels=LABELS, model_id="m").report(y[test])
            risks.append(report.incorrect / report.total)
        assert np.mean(risks) <= 0.05
        assert np.mean(risks) > 0.045  # not trivially conservative


    def test_the_empirical_basis_is_unchanged_and_default():
        p, y = _pool(500, seed=2)
        default = select_threshold(
            p, y, kind="max_probability", risk_ceiling=0.1, split_id="v", test_split_id="t", labels=LABELS, model_id="m"
        )
        assert default.basis == "empirical"
        assert default.state()["basis"] == "empirical"


    def test_an_unknown_basis_is_refused():
        p, y = _pool(50, seed=3)
        with pytest.raises(
            AbstentionError, match=r"basis must be one of \('empirical', 'conformal_risk_control'\), got 'crc'"
        ):
            _select(p, y, basis="crc")


    def test_a_ceiling_below_one_over_n_plus_one_has_no_feasible_policy():
        p, y = _pool(50, seed=4)
        selection = _select(p, y, risk_ceiling=0.01)
        assert selection.status == "no_feasible_policy"
        with pytest.raises(AbstentionError, match="conformal risk-control bound"):
            selection.require()


    def test_a_crc_selection_whose_policy_is_not_the_crc_best_is_refused():
        p, y = _pool(500, seed=5)
        selection = _select(p, y)
        state = selection.state()
        state["basis"] = "empirical"
        with pytest.raises(AbstentionError, match="best feasible candidate"):
            ThresholdSelection.from_state(state)
    ```

    The two 300-re-split tests take about 6 s each.

11. Regenerate `docs/api.md` (the `select_threshold` and `ThresholdSelection` docstrings appear there): `uv run python -m scripts.docs.build_api_reference`.

No config field, run-id input or torch API is involved: `ThresholdSelection.state()` already holds `"basis"`, so an empirical selection serializes exactly as before.

**Worker setup.** Branch from `develop` after FEAT-201 has merged. `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] `tests/test_abstention_crc.py` passes: the lowest threshold meeting the exact bound, mean joint risk over 300 re-splits in `(0.045, 0.05]` for `max_probability` and `margin`, the empirical default, the unknown-basis refusal, the no-feasible case with its message, and a tampered basis refused on load. Check: `uv run pytest tests/test_abstention_crc.py -q`
- [ ] Written first: the new file fails on `develop` before the change (`select_threshold` has no `basis`). Check: `uv run pytest tests/test_abstention_crc.py -q`
- [ ] The existing abstention suite passes unchanged, including the stored-selection literal with `"basis": "empirical"` (`tests/test_abstention.py` L1434). Check: `uv run pytest tests/test_abstention.py -q`
- [ ] `BASES` is exported. Check: `uv run pytest tests/test_public_api_exports.py -q -k abstention`
- [ ] §19 has the **Conformal risk control** bullet. Check: `grep -c "Conformal risk control.\*\*" docs/concepts.md` prints 1
- [ ] `docs/api.md` is current and the docs build passes. Check: `uv run python -m scripts.docs.build_api_reference && git diff --exit-code docs/api.md && uv run python -m scripts.docs.build_docs --check`
- [ ] The CHANGELOG bullet is under `[Unreleased]` → `### Added`. Check: `grep -n "Conformal risk-control thresholds" CHANGELOG.md`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`

## Evidence

| Location | What it shows |
|---|---|
| [abstention.py L1003-L1039](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/abstention.py#L1003-L1039) | `CurvePoint`: `accepted`, `incorrect`, `total`, `deployable` |
| [abstention.py L1042-L1048](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/abstention.py#L1042-L1048) | `_best`: selective-risk feasibility |
| [abstention.py L1171-L1199](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/abstention.py#L1171-L1199) | `ThresholdSelection` docstring and the `basis` field |
| [abstention.py L1219-L1220](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/abstention.py#L1219-L1220) | the refusal of any other basis |
| [abstention.py L1241-L1265](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/abstention.py#L1241-L1265) | the stored policy must be `_best`'s; `require()` message |
| [abstention.py L1340-L1422](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/abstention.py#L1340-L1422) | `select_threshold` |
| [concepts.md L2710-L2715](https://github.com/thekaveh/NNx/blob/a237f15/docs/concepts.md#L2710-L2715) | §19 **Choosing a threshold**: "The ceiling is **empirical**" |
| [test_abstention.py L1428-L1440](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_abstention.py#L1428-L1440) | stored-selection literal that must keep loading |
| [15_conformal.py](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/gen_b/15_conformal.py) | `crc_lambda` (L117-L121) and the 300-re-split validity loop (L142-L148) |
| [15_conformal.out](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/gen_b/15_conformal.out) | CRC mean joint risk 0.0493 (sd 0.0084); empirical selection 0.083 |
| [nnx_mapping_generative_b.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_generative_b.md) | §7 P-CONFORMAL change list, item 2 (basis, refuse selective risk) |
| #218, #1004, #890 | empirical ceiling by design; required `test_split_id`; §19 docs fix (#1176) |

## Scope

**In:** `basis="conformal_risk_control"` in `select_threshold` and `ThresholdSelection`, `BASES`, docstrings, §19 docs, tests, CHANGELOG.

**Out:**
- a `risk="selective"` option under this basis: CRC does not apply to a ratio (see Background), so it is not offered;
- a general `fit_risk_control(loss_table, lambdas, ...)` for arbitrary monotone losses (the study's FNR example): not planned;
- `risk_coverage_curve` changes: none; it reports counts, from which either bound can be read;
- a `set_size` policy kind: FEAT-202.

## Dependencies

**Blocked by:** FEAT-201 (plan order; §30 is linked from the new bullet).
**Blocks:** none.
**Related:** #218, #890, #1004. FEAT-202 changes the `_kind(...)` calls two lines above this ticket's edits in `ThresholdSelection.__post_init__` and `select_threshold`; the two merge cleanly in either order.
