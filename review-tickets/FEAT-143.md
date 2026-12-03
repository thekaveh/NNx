---
id: FEAT-143
title: "[FEAT-143] Remove the inert noqa: BLE001 markers from tests/ddp_scenarios.py and example 11"
labels: ["enhancement", "area: packaging", "priority: P3", "review: 2026-11-27"]
sources: ["sweep note on FEAT-067"]
depends_on: []
related_issues: [916]
status: READY
---

**Category:** Packaging · **Priority:** P3 · **Size:** S · **Evidence:** read at `9dff2a3` (develop)

## Summary

FEAT-143: #916 (FEAT-067) removed the inert `# noqa: BLE001` markers from `src/nnx` and left 21 outside it: 20 in `tests/ddp_scenarios.py` and one in `examples/11_tinystories_lm.py`. Ruff does not select the BLE rules, so these suppress nothing. This ticket removes them, keeps the reason text as a plain comment, and extends FEAT-067's guard test to every folder ruff checks.

## Context

**What happens today.** `pyproject.toml` L230:

```toml
select = ["E", "F", "W", "B", "I", "UP"]
```

and, for example, `tests/ddp_scenarios.py` L567 and L717, and `examples/11_tinystories_lm.py` L121:

```python
        except BaseException as error:  # noqa: BLE001 - recorded for the test
```

```python
            except BaseException as error:  # noqa: BLE001
```

```python
    except Exception as e:  # noqa: BLE001
```

The 21 markers:
- with the reason "recorded for the test" (10): `tests/ddp_scenarios.py` L567, L610, L638, L739, L759, L777, L944, L966, L988, L1336;
- bare (11): `tests/ddp_scenarios.py` L717, L819, L833, L850, L858, L881, L921, L979, L1193, L1271, and `examples/11_tinystories_lm.py` L121.

`scripts/` has none.

FEAT-067's guard (`tests/test_pypi_publication.py` L375–L388) scans only the imported package:

```python
    package = pathlib.Path(nnx.__file__).parent
    marked = [
        f"{path.relative_to(package)}:{number}"
        for path in package.rglob("*.py")
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if "BLE001" in line
    ]
    assert marked == []
```

**Why it matters.** A suppression for a rule that is off is noise, and it suggests a lint check that does not run. Nothing stops new markers outside `src/nnx`.

**History.** #916 (FEAT-067) put these out of scope: "The same inert markers in `tests/ddp_scenarios.py` (21) and `examples/11_tinystories_lm.py` (1); this ticket covers the package only." (The count in `tests/ddp_scenarios.py` is 20.) It kept each marker's reason as a plain comment and deleted the bare ones; this ticket does the same.

**Background for the worker.**
- `noqa: BLE001`: a ruff suppression for flake8-blind-except's "do not catch blind `Exception`". It has an effect only when `BLE` is in `[tool.ruff.lint] select` (`pyproject.toml` L226–L230).
- Folders ruff checks: CI runs `ruff check src/ tests/ examples/ scripts/`.
- `repo_file(*parts)` (`tests/_repo_files.py` L30–L43): returns `ROOT / *parts`. If the path is missing, it skips the test in an extracted sdist and fails it in a repository checkout. The sdist ships `src/` and `tests/` but not `examples/` or `scripts/` (`MANIFEST.in`).
- `tokenize`: the standard-library tokenizer. `tokenize.COMMENT` tokens are exactly the `#` comments, so a string that mentions `BLE001` (the guard's own docstring and code) is not a marker.

**Decisions taken here.**
- The guard matches comment tokens, not lines. The guard file is in `tests/`, and its own docstring and its `"BLE001" in ...` check contain the code, so FEAT-067's line scan would report the guard itself once it scans `tests/`.
- Two tests: `src/nnx` and `tests/` stay in the existing test, which runs in an sdist too. `examples/` and `scripts/` go in a new test through `repo_file`, which skips in an sdist and fails in a checkout if a folder goes missing. `scripts/` has no marker today and is included because ruff checks it.

**Proposal.**
1. In `tests/ddp_scenarios.py`, on the ten lines ending `  # noqa: BLE001 - recorded for the test`, replace that ending with `  # recorded for the test`. On the ten lines ending `  # noqa: BLE001`, delete that ending. The `except` clauses do not change. One command does both:

   ```bash
   sed -i 's/  # noqa: BLE001 - recorded for the test$/  # recorded for the test/; s/  # noqa: BLE001$//' tests/ddp_scenarios.py examples/11_tinystories_lm.py
   ```

2. That command also changes `examples/11_tinystories_lm.py` L121 to `    except Exception as e:`.

3. In `tests/test_pypi_publication.py`, add `import tokenize` after `import re` (L29), and replace `test_no_blind_except_marker_while_the_rule_is_off` (L375–L388) with:

   ```python
   def _skip_if_blind_except_is_linted() -> None:
       select = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))["tool"]["ruff"]["lint"]["select"]
       if "BLE" in select:
           pytest.skip("BLE is enabled: the markers are meaningful")


   def _blind_except_markers(folder: pathlib.Path) -> list[str]:
       """``<folder>/<file>:<line>`` of every comment under ``folder`` that names BLE001."""
       marked = []
       for path in sorted(folder.rglob("*.py")):
           with tokenize.open(path) as source:
               for token in tokenize.generate_tokens(source.readline):
                   if token.type == tokenize.COMMENT and "BLE001" in token.string:
                       marked.append(f"{path.relative_to(folder.parent).as_posix()}:{token.start[0]}")
       return marked


   def test_no_blind_except_marker_while_the_rule_is_off():
       """FEAT-067, FEAT-143: ruff does not select BLE, so a `noqa: BLE001` in the
       package or the tests suppresses nothing; none may be added until BLE is
       enabled."""
       _skip_if_blind_except_is_linted()
       package = pathlib.Path(nnx.__file__).parent
       tests = pathlib.Path(__file__).parent
       assert _blind_except_markers(package) + _blind_except_markers(tests) == []


   def test_no_blind_except_marker_in_examples_or_scripts_while_the_rule_is_off():
       """FEAT-143: the same for the repository-only folders ruff checks."""
       _skip_if_blind_except_is_linted()
       assert _blind_except_markers(repo_file("examples")) + _blind_except_markers(repo_file("scripts")) == []
   ```

   `repo_file` is already imported (L39) and `_PYPROJECT` is defined at L41.

4. No CHANGELOG entry: no behaviour changes (as for FEAT-067).

**Worker setup.** Branch from `develop`. `uv sync --frozen --all-extras` installs what `tests/test_pypi_publication.py` imports; the edits themselves need no torch.

## Acceptance criteria

- [ ] With only step 3 applied, both guard tests fail on `develop`: the first lists the 20 `tests/ddp_scenarios.py` lines, the second `examples/11_tinystories_lm.py:121`. Check: `uv run pytest tests/test_pypi_publication.py::test_no_blind_except_marker_while_the_rule_is_off tests/test_pypi_publication.py::test_no_blind_except_marker_in_examples_or_scripts_while_the_rule_is_off`
- [ ] After steps 1–2, both pass, and the rest of the module passes. Check: `uv run pytest tests/test_pypi_publication.py`
- [ ] No marker comment is left in any folder ruff checks. Check: `grep -rnE "#.*noqa.*BLE001" src tests examples scripts` prints nothing
- [ ] The ten reasons survive as plain comments. Check: `grep -c "# recorded for the test$" tests/ddp_scenarios.py` prints `10`
- [ ] Only comments changed in the two edited files. Check: `uv run python -m py_compile tests/ddp_scenarios.py examples/11_tinystories_lm.py` exits 0, and `git diff -U0 origin/develop -- tests/ddp_scenarios.py examples/11_tinystories_lm.py | grep -c "^[-+] .*except"` prints `42`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: both commands

## Evidence

| Location | What it shows |
|---|---|
| [pyproject.toml L226-L230](https://github.com/thekaveh/NNx/blob/9dff2a3/pyproject.toml#L226-L230) | `select` without `BLE` |
| [test_pypi_publication.py L375-L388](https://github.com/thekaveh/NNx/blob/9dff2a3/tests/test_pypi_publication.py#L375-L388) | FEAT-067's guard: the package only, line scan |
| [test_pypi_publication.py L25-L41](https://github.com/thekaveh/NNx/blob/9dff2a3/tests/test_pypi_publication.py#L25-L41) | imports, `repo_file`, `_PYPROJECT` |
| [ddp_scenarios.py L567](https://github.com/thekaveh/NNx/blob/9dff2a3/tests/ddp_scenarios.py#L567), [L717](https://github.com/thekaveh/NNx/blob/9dff2a3/tests/ddp_scenarios.py#L717), [L988](https://github.com/thekaveh/NNx/blob/9dff2a3/tests/ddp_scenarios.py#L988), [L1336](https://github.com/thekaveh/NNx/blob/9dff2a3/tests/ddp_scenarios.py#L1336) | markers with and without a reason (all 20 listed above) |
| [11_tinystories_lm.py L121](https://github.com/thekaveh/NNx/blob/9dff2a3/examples/11_tinystories_lm.py#L121) | the example's bare marker |
| [_repo_files.py L30-L43](https://github.com/thekaveh/NNx/blob/9dff2a3/tests/_repo_files.py#L30-L43) | `repo_file`: skip in an sdist, fail in a checkout |
| [MANIFEST.in L1-L6](https://github.com/thekaveh/NNx/blob/9dff2a3/MANIFEST.in#L1-L6) | the sdist ships `tests/` |
| #916 | FEAT-067: the package's markers and the guard; these 21 out of scope |

## Scope

**In:** the 21 markers, the guard test's helper and its second test.

**Out:** enabling ruff's BLE rules and marking every deliberate broad `except` (no ticket, as in FEAT-067).

## Dependencies

**Blocked by:** none
**Blocks:** none
**Related:** #916
