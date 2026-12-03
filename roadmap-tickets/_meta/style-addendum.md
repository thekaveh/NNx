# Style addendum for the roadmap batch (overrides style.md where they differ)

Read `review-tickets/_meta/style.md` first. It is the base style guide. Then apply these overrides.

## A. Paths and baseline

- **Output:** one file per ticket at `roadmap-tickets/<ID>.md`.
- **Plan (binding):** `roadmap-tickets/_meta/plan.md`. Use its titles verbatim. Follow its labels, dependencies and conflict resolutions.
- **Code baseline:** develop at `747ac31`, in a read-only checkout (`git worktree add <dir> 747ac31`). Never modify it. Never run `git stash`, `git checkout` or `git switch` in it.
  - To try code, copy the files you need into a scratch directory outside the repository.
  - Use the project's environment (`uv sync --frozen --all-extras`, torch 2.x CPU is enough) and run it with `PYTHONPATH=<worktree>/src`.
- **Research sources:**
  - The report: `reports/NNx research and ecosystem roadmap.md`.
  - The notes and scripts: `research_notes/NNx research and ecosystem roadmap/` (`*.md` and `code/*/*.py` with `.out` files).
  - The study measured at develop `5235014`. Its line numbers can be off by a few lines at `747ac31`. Re-check every line you cite in the worktree.
- **Board issues:** export the board's open and closed issues with their full bodies, and grep them.
  - Before writing, grep for your ticket's topic (function names, file names, keywords).
  - Link every open or closed issue that overlaps under **Related**, and quote what it decided under **History**.
  - If an open issue already covers part of your ticket, narrow your ticket to what is left and say so.
  - If an open issue covers all of it, set `status: DROP` and explain in the body.

## B. Front matter

```
---
id: FEAT-145
title: "[FEAT-145] Use SDPA's is_causal instead of a float mask, and drop the mask for one-token decode"
labels: ["enhancement", "area: inference", "area: numerics", "priority: P1", "roadmap: 2026-12-03"]
sources: ["R: Measured hot spots", "PERF §3 rank 3", "AA"]
depends_on: []
related_issues: [1000]
status: READY
---
```

- The batch label is `roadmap: 2026-12-03`, not `review: 2026-11-27`.
- `sources` names the plan's source codes (R, INV, AA, AB, PA, PB, GA, GB, PERF, LT, LS, ML) with a section.

## C. Header line

`**Category:** <Area> · **Priority:** Px · **Size:** S|M|L · **Evidence:** read at \`747ac31\` (develop); measured in the roadmap study at \`5235014\``

Drop the second clause when the ticket cites no measurement.

## D. Permalinks

- **Code at the baseline:** `https://github.com/thekaveh/NNx/blob/747ac31/<path>#L12-L20`.
- **The research artefacts** (report, notes, scripts) live on the working branch at commit `173f95b`. Link them as `https://github.com/thekaveh/NNx/blob/173f95b/<url-encoded path>`. Spaces become `%20`. Example: `https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/arch_a/00_overhead.py`.
- Never use a local path (`/tmp/…`, `/home/…`) in a ticket body. The linter refuses it.

## E. What these tickets add beyond the base guide

1. **Background for the worker** must also explain each research concept the ticket uses, in 1–3 plain sentences, with the paper or library it comes from (title, year, and arXiv id or repo name).
   - Examples: what QK-norm is, what GQA does to the KV cache, what flow matching trains, what LAC and APS conformal scores are, what Schedule-Free's train/eval modes swap.
   - The worker has never read the paper.
2. **Reference implementation.** When a research script in `code/` already implements the feature on top of NNx, say so in the Proposal.
   - Lift its code into the final code you give, after checking it against `747ac31`.
   - Give exact numbers the script measured (e.g. "the script's toy: GPTQ error 69.9 vs round-to-nearest 132.5") and use them as test thresholds only when the test reproduces the same seed and setup. Otherwise give a structural assertion (A < B) and a fixed seed.
3. **Final code.** For every new public function or class, give:
   - the full signature with types and defaults;
   - the docstring's first line;
   - every refusal with its exact error type and message;
   - the body, either as final code or as a step-by-step sketch precise enough that two workers would write the same thing.
4. **Exports and docs.**
   - Say where the new public name is exported (`src/nnx/__init__.py` `__all__`, or a subpackage `__init__`). Check how neighbouring names are exported and follow that pattern.
   - Say which docs page gets a section, and give its text.
   - Say whether `docs/api.md` must be regenerated (`uv run python -m scripts.docs.build_api_reference`).
   - Check for a test that asserts the public export list (grep `tests/` for `__all__`). If one exists, list it as a test to update.
5. **Run-id invariant.** When a ticket adds a config field (params dataclass, scheduler kind, objective spec, train option), it includes:
   - the `state()` omit-when-default code, following the module's existing pattern (see `nn_transformer_params.py`'s module docstring: the "broken-three-times" invariant);
   - an AC with a test proving that a default config's `run.id` is unchanged. Use an existing run-id stability test if one exists; grep `tests/` for `run.id` / `run_id` stability tests.
6. **Torch floor.**
   - Find NNx's minimum torch in `pyproject.toml`.
   - Every torch API you use must exist at that floor, or be feature-detected with the exact fallback stated.
   - Check this in the installed torch's source (`<venv>/lib/python3.13/site-packages/torch/…`) and say which torch version added the API. If you cannot establish it, feature-detect.
7. **Optional dependencies.**
   - Use `nnx._optional` (read `src/nnx/_optional.py` and follow its registry pattern).
   - Add the extra to `pyproject.toml` `[project.optional-dependencies]`.
   - Say how `uv.lock` is refreshed (`uv lock`), and name the CI lane that installs it.
8. **Size.** S ≈ under 150 changed lines with tests; M ≈ 150–500; L ≈ more than 500.
   - If your ticket is bigger than its planned size, say so in your report to the coordinator. Do not split it yourself.
9. **Tone.** No mention of the study's tooling, of agents or of AI models. Refer to the research as "the roadmap study (reports/NNx research and ecosystem roadmap.md)" with its permalink.
10. **DEC tickets.** Options must be concrete and executable. Each option gets its own "If option X, the worker does:" numbered list.

## F. Self-check before you finish

Run the linter:

```
python3 roadmap-tickets/_meta/lint.py --quiet
```

It must report no problems for your IDs. Then re-read each ticket as a junior engineer who knows Python and PyTorch but nothing about NNx. Fix every place where that reader would have to guess.
