# 21. Contributing to NNx

Thanks for being interested in contributing. NNx is a small library; the goal is to keep it small, tested, and useful for the existing notebook consumers while inviting new ones.

## 1. Getting set up

```bash
git clone https://github.com/thekaveh/NNx.git
cd NNx
python -m pip install -r requirements-tools.txt
uv sync --all-extras --frozen
uv run pre-commit install       # optional but recommended
```

Diagram fallback generation also needs the native Cairo library: install it
with `brew install cairo` on macOS or `sudo apt-get install libcairo2` on
Debian/Ubuntu. CairoSVG itself is pinned (`cairosvg==2.9.1`) in the `docs` extra.

`--all-extras` installs every optional stack, including the `vision`,
`graph` and `plots` domains that `import nnx` never loads. A change to the
core / extra split is checked against an installed wheel per profile with
`scripts/smoke_core_install.py` (CI's `installed-profiles` job). Run it from a
clean environment outside the checkout with `PYTHONPATH` unset.

Verify a clean baseline:

```bash
uv run pytest -n logical --dist loadgroup  # full suite, on every CPU (pytest-xdist)
uv run ruff check src/ tests/ examples/ scripts/  # lint
uv run ruff format --check src/ tests/ examples/ scripts/  # format check
uv run pyright --warnings              # type check
uv run python -m scripts.docs.extract_architecture_svg --check
uv run python -m scripts.docs.build_docs --check
uv run python -m scripts.docs.build_docs
uv run mkdocs build --strict           # generated docs (gates CI)
```

Repository Markdown is canonical. `docs/manifest.yaml` is the single page
inventory and each source H1 begins with its manifest number;
`scripts.docs.build_docs` generates ignored `mkdocs.yml`,
`generated/site`, and `generated/wiki` projections. Do not edit generated
outputs. A successful push to `main` publishes the same canonical content to
GitHub Pages and the repository wiki. To publish again without a push, run
`gh workflow run docs.yml --ref main`. Pull requests get the strict docs build
from `ci.yml`; the docs workflow runs only on `main`.

![NNx documentation projection](docs/assets/docs-projection.png)

These generated files are tracked, so a change to their source needs a new copy
in the same commit. A test or `build_docs --check` fails when one is stale:

- `docs/api.md` comes from the public docstrings:
  `uv run python -m scripts.docs.build_api_reference`.
- `PYPI_README.md` comes from `README.md`:
  `uv run python -m scripts.docs.build_pypi_readme`.
- `docs/feature-composition.md` comes from `docs/feature-composition.yaml`:
  `uv run python scripts/check_feature_composition.py --render`.
- The diagrams in `docs/assets` come from the HTML masters:
  `uv run python -m scripts.docs.extract_architecture_svg`.

Diagram HTML masters first flow through
`scripts.docs.extract_architecture_svg`. The site selects SVG assets while the
repository and wiki select PNG fallbacks. CI checks canonical GitHub links,
tracked-file ownership, placeholder markers, stale API signatures and diagrams,
projection determinism, generated links, and a strict MkDocs build before
publication.

`docs/assets/nnx-social-preview.png` is the image GitHub shows when someone
shares a link to the repository. GitHub does not read it from the repository:
after changing it, a maintainer uploads it under Settings → General → Social
preview.

Useful env vars:

- `NNX_TQDM_DISABLE=1` silences the training progress bar. Set this in CI / non-TTY contexts, and in any test that drives `NNModel.train()` or `Trainer.train()` (the test suite's `conftest.py` already does this session-wide). Accepts `1` / `true` / `yes`, case-insensitive.

## 2. Workflow

1. **Open an issue first** for non-trivial changes — saves churn if the design is off. Tiny fixes can go straight to PR.
2. **Branch from `develop`.** Name branches descriptively (`fix/...`, `feat/...`, `docs/...`, `refactor/...`).
3. **Write tests.** Every PR that changes behavior should land with a focused test that fails before the change and passes after it. Put the test in the module named after the code it covers (for example `tests/test_calibration.py`).
4. **Keep PRs small.** One coherent change per PR is much easier to review than a sweeping mix.

## 3. What we care about

- **Strict back-compat for the existing notebook consumer.** Don't rename, remove, or restructure public APIs without a migration path. Preserve existing `runs/<id>/` artifacts; on-disk evolution requires a versioned, backward-compatible reader. New fields on params dataclasses must omit themselves from `.state()` when set to their defaults (preserves `run.id` hashes). See the omit-when-default regression tests in `tests/test_params_round_trip.py` (search for `test_nn_*_state_omits_*_when_*`) for the canonical pattern.
- **State / from_state round-trip.** Every params dataclass with a `state()` method must round-trip cleanly through `from_state(state())`. The contract is enforced by `tests/test_params_round_trip.py`.
- **Tests run on CPU and finish fast.** Keep new tests under a few seconds; build small `TensorDataset`s inline in the test.
- **One-line update to `CHANGELOG.md` under `[Unreleased]`** for any user-visible change.

## 4. Style

- **Ruff** enforces formatting and a curated lint rule set (`E F W B I UP`). Run `ruff check --fix src/ tests/ examples/ scripts/` and `ruff format src/ tests/ examples/ scripts/` before pushing. Pre-commit handles both automatically when installed.
- **Type annotations** are encouraged on new code. We type-check with pyright (basic mode) in CI, with `--strict` planned over time.
- **Docstrings** on public functions / classes explain the *why* (constraints, edge cases) — not just the *what*. Multi-paragraph is fine when warranted.
- **Comments** explain non-obvious decisions, hidden constraints, or surprising behavior. Don't narrate code that's already self-documenting.

## 5. Testing

```bash
uv run pytest -n logical --dist loadgroup  # full suite, on every CPU (pytest-xdist)
uv run pytest tests/test_evaluate_regressions.py::test_n7_evaluate_aggregates_across_batches
uv run pytest -k "graph"               # name filter
uv run pytest -n logical --dist loadgroup --cov=nnx --cov-report=term-missing  # with coverage
```

Tests must not write into the repository root. Use `tmp_path`, and `monkeypatch.chdir` when the code under test uses relative paths. Run pyright with the project environment first on `PATH`, as `uv run pyright --warnings` does; a bare `pyright` picks up the shell's Python and reports errors that CI does not.

Tests live under `tests/`. The `conftest.py` holds a few shared fixtures and hygiene guards. They include a session-wide `NNX_TQDM_DISABLE`, the telemetry opt-outs `MLFLOW_DISABLE_TELEMETRY=true` and `DO_NOT_TRACK=true` (so no test run reports usage to MLflow), a per-test `env_snapshot` cache reset and a dynamo-dispatch skip guard. Otherwise it is intentionally minimal. Add a shared fixture there when boilerplate repeats across several tests, not preemptively.

### 5.1. Feature combinations

`docs/feature-composition.yaml` records which feature **combinations** are
verified, unsupported or unverified. Each has a stable scenario ID (`TC-01`,
`CR-03`, `MT-01`, ...), its profile and the pytest node ids that prove it.
[Feature composition](docs/feature-composition.md) renders it.

A change can move a boundary: what two features do together, what is
refused, or a test being renamed. Review the scenario IDs such a change
touches; `grep` the registry for the feature or the test file. Update their
`status`, `expected` and `tests`:

```bash
uv run python scripts/check_feature_composition.py --check                 # schema, unique IDs, every node id collected
uv run python scripts/check_feature_composition.py --check --run --report composition.json  # run and gate them
uv run python scripts/check_feature_composition.py --render                # refresh the committed page (no evidence)
```

An import, a skip, an xfail or a setup / teardown failure is never proof of a
combination. A verified scenario lists tests that assert its behaviour and pass
in every phase. An unsupported one links an executed negative test (or the
exact documented limitation). The CI `feature-composition` job fails when a
verified row fails or loses coverage.

The gate is strict only on a published evidence profile: the same OS,
Python version and device (`cpu` is Linux, Python 3.12). There, `--run` also
fails when an extra in the profile's `dependencies` (under
`evidence_profiles`) is not installed. Run it after `uv sync --all-extras`.
Elsewhere, rows needing a missing extra are simply not judged.

#### 5.1.1. GPU evidence

The registry publishes two evidence profiles: `cpu` (the CI docs job) and
`cuda`. The CUDA rows are TC-06 FP16 AMP, TC-10 BF16 AMP and TC-11 two-GPU
NCCL DDP. They are verified only by a report from the `cuda` profile. On CPU
their tests skip and the page shows them *unverified*. To produce that report:

- **GPU runner:** register a self-hosted runner labelled `self-hosted, linux,
  x64, gpu`. TC-11 needs two CUDA devices. Then set the repository variable
  `NNX_GPU_RUNNER` to `true`. The docs workflow's `GPU composition
  evidence` job then runs the scenarios on it, and the docs build renders the
  page from both reports. While the runner is offline, the docs build, the
  Pages deploy and the wiki publish wait with that job: the build needs it.
  A run waits up to GitHub's 24-hour queue limit, and the docs workflow's
  concurrency group holds the next run on the same branch behind it. Unset
  `NNX_GPU_RUNNER` while the runner is offline; the job is then skipped and
  the page shows the CUDA rows *unverified*.
- **Manual run** on a Linux machine with Python 3.12 and CUDA:

    ```bash
    uv sync --frozen --all-extras --python 3.12
    uv run python scripts/check_feature_composition.py --run --report composition-cuda.json
    uv run python scripts/check_feature_composition.py --render --report composition.json --report composition-cuda.json
    ```

    Each `--report` counts for the profile it ran on; a report from a profile the
    registry does not list, or from other sources, renders *unverified*.

    The render with reports rewrites `docs/feature-composition.md` with
    their evidence. Do not commit that page: the committed one is rendered
    without evidence, which `--check` enforces. Restore it with `--render`
    alone.

Change `docs/external-contracts.md` and the matrix rows only from executed
evidence: a CUDA report whose listed tests passed in every phase.

### 5.2. MPS tests

MPS (Apple silicon) has no float64 and its own random-number generator. The
tests that need the device are marked `@pytest.mark.mps` (never a bare
`skipif` on `torch.backends.mps.is_available()`). Without an MPS device they
skip, so every hosted CI lane skips them. With `NNX_REQUIRE_MPS=1` they fail
instead.

Each MPS fix also has a CPU pin that runs on every lane, in
`tests/test_mps_cpu_pins.py` or beside the code's other tests. Hand the fixed
code an `OffCPU` / `ReportsMPS` tensor, or install `fake_mps_generator`, from
`tests/_mps.py`. The pin must fail when the fix is reverted. A path that
builds a tensor on the MPS device has no CPU pin; an `mps` test covers it.

- **MPS runner:** register a self-hosted runner labelled `self-hosted, macos,
  arm64` on an Apple-silicon Mac, then set the repository variable
  `NNX_MPS_RUNNER` to `true`. The `MPS tests` job of the `MPS` workflow
  (`.github/workflows/mps.yml`) then probes
  `torch.backends.mps.is_built()` and `is_available()` and fails without a
  usable device. It runs `pytest tests -m mps` with `NNX_REQUIRE_MPS=1` and
  fails on any skip. The `mps-gate-without-mps` job runs the same probe and
  tests on a hosted Linux runner, which has no MPS, and must see every `mps`
  test fail with the gate message. Each GPU step of the `mps-evidence` job runs under the command in
  the repository variable `NNX_MPS_GPU_WRAPPER`. To share the Mac's GPU with
  other work, set it to a command on the runner machine that waits until the
  GPU is free and then runs its arguments, passing stdin through, and exits
  with their exit status. When it gives up, it must exit non-zero, so a busy
  GPU fails the run instead of skipping it. The step's shell splits the value
  on whitespace and reads quotes, `~` and `$NAME` in it as plain characters,
  so write the command and its arguments as absolute paths without spaces. The
  job also fails when the JUnit report shows a failed or errored test,
  whatever the wrapper returned. Unset, each step runs its command
  directly. Pull requests from forks and from Dependabot never run on it. While the
  runner is offline, a run waits in its queue; it is a workflow of its own,
  so the CI run is not held, and a newer commit replaces the waiting run.
  Unset the variable to stop queuing runs. Hosted macOS
  arm64 runners are not used: their MPS support is unverified
  (actions/runner-images#9254 reports MPS allocation failures).
- **Manual run** on an Apple-silicon Mac:

    ```bash
    uv sync --frozen --all-extras --python 3.12
    NNX_REQUIRE_MPS=1 uv run pytest tests -m mps -rs
    ```

Change the MPS row of `docs/external-contracts.md` §2.1 only from executed
evidence: a run of that job (or the manual run) with no failure or skip.

## 6. Submitting a PR

- Push to your fork and open a PR against `develop`.
- Fill in the PR template (Summary / Test plan).
- Wait for every CI job to go green. The jobs are lint, format, tests and
  mkdocs on Python 3.11–3.14. They also include the feature-composition,
  train-step-overhead, export-conformance, installed-profile and `floor-deps`
  lanes. `train-step-overhead` fails when NNx's training step on a tiny MLP
  costs more than 3x a plain PyTorch loop; reproduce it locally with
  `uv run python -m scripts.bench.train_step_overhead`.
- The branch ruleset requires `lint-and-test` on 3.11–3.14, `pip-audit` on
  3.11–3.12, and `floor-deps` (torch 2.4.1, Python 3.11). Check the other lanes
  before you arm auto-merge.
- The `security.yml` and `release.yml` audits run on every matrix Python.
  They skip only the advisories listed in `.github/pip-audit-ignores.txt`, which
  the owner approved because no fixed release exists.
- Address review comments by pushing new commits; pull requests merge with a merge commit.
- Commit messages carry no attribution footers (`Co-Authored-By:`, `Claude-Session:`,
  or "Generated with" lines). Run `pre-commit install --hook-type commit-msg` once per
  clone; the `no-attribution-trailers` hook then refuses such a message. Check a
  message by hand with `python3 scripts/check_commit_trailers.py <file>`.

## 7. Releases

NNx uses [release-please](https://github.com/googleapis/release-please-action) for automated version bumps, changelog updates, and tagging. Contributors don't touch versions or tags. Write a [Conventional Commit](https://www.conventionalcommits.org/)-style PR title (`feat:`, `fix:`, `chore:`, `docs:`, etc.). For any user-visible change, add a one-line entry under `[Unreleased]` in `CHANGELOG.md`.

The end-to-end flow:

1. Every merge to `main` updates a long-lived "Release" PR maintained by `release-please.yml`. The PR accumulates the next version + `CHANGELOG.md` diff based on the conventional-commit types since the last tag. Before 1.0, `feat:` and `fix:` both trigger a patch bump (`0.X.Y`; `bump-patch-for-minor-pre-major` in `release-please-config.json`). A breaking change (`!` or a `BREAKING CHANGE:` footer) bumps the minor version (`0.X.0`; `bump-minor-pre-major`). To force a minor bump otherwise, add a `Release-As: 0.X.0` footer to a commit.

    The Release PR carries only release-please's own commit. Nothing else pushes to it.

    release-please bumps the version in three places, so the lock and the API-reference check stay consistent:

    - `pyproject.toml`, through its Python updater.
    - The lines marked `x-release-please-version`: the `__version__` fallback in `src/nnx/__init__.py`, the `nnx.__version__` line of `docs/api.md` and the version line of `README.md` / `PYPI_README.md`.
    - The package's version in `uv.lock`, through a toml updater.

    release-please pushes with the maintainer's token in the secret `RELEASE_PLEASE_TOKEN`, so the Release PR's CI, MPS and security runs start by themselves. The required checks come only from these runs. A `gh workflow run` on the release branch passes on the same commit but never counts toward them.

    The secret belongs to the `release-please` GitHub Environment, which only `main` may use. It is a [fine-grained personal access token](https://github.com/settings/personal-access-tokens) for this repository alone, with read and write access to Contents and Pull requests. Set or renew it with `gh secret set RELEASE_PLEASE_TOKEN --env release-please`.

    - **No token:** release-please uses the workflow's own token. GitHub then holds the three runs until a maintainer approves them ("Approve workflows to run").
    - **Expired token:** the Release Please run fails with "Bad credentials". Renew the token and re-run the job. It then creates the release that a failed run missed.

    The CHANGELOG on the release commit is not finalized: release-please's generated list sits above the curated `[Unreleased]` notes. `release.yml` publishes the curated notes as the release body (`scripts/release/finalize_changelog.py --release-notes`). It folds them from the CHANGELOG of the commit the tag names, so `[Unreleased]` entries that reach `main` after the release commit are never published with it.

    The post-release sync of `main` into `develop` (§7.4) finalizes the CHANGELOG against the one the release shipped:

    ```bash
    git show vX.Y.Z:CHANGELOG.md > /tmp/released-changelog.md
    python3 scripts/release/finalize_changelog.py CHANGELOG.md --released /tmp/released-changelog.md
    ```

    It moves the shipped curated notes under the new version heading in place of the generated list. Entries added on `develop` after the release stay in `[Unreleased]`. A shipped entry edited on `develop` after the release is refused, to be fixed by hand. That includes an item appended to a grouped entry such as "Smaller fixes", so start a new entry for a later change. Keep `[Unreleased]` curated: it becomes the release notes.

    The same sync pins the pickled field order the release shipped. A pickle stores the fields of a frozen `slots` class by position, so a later release may only append fields. `tests/test_legacy_record_pickles.py` holds one `_FIELDS_<version>` snapshot per release (`_FIELDS_0_6_0` for 0.6.0) and a guard test for each, which fails when a field is inserted before or between the fields that release had. A snapshot must equal the field order of the tagged commit. Check it against the tag, with `vX.Y.Z` and `X_Y_Z` replaced:

    ```bash
    released="$(mktemp -d)" && git archive vX.Y.Z src | tar -x -C "$released"
    PYTHONPATH="$released/src" uv run python -c 'import dataclasses, sys; import tests.test_legacy_record_pickles as pins; wrong = {c.__name__: n for c, p in pins._FIELDS_X_Y_Z.items() if (n := tuple(s.name for s in dataclasses.fields(c))) != p}; print(wrong or "the snapshot is the released field order"); sys.exit(bool(wrong))'
    ```

    The check prints each class whose released order differs from the snapshot, with the released order. A release without a snapshot gets one in the sync: `_FIELDS_X_Y_Z = {**_FIELDS_<previous version>, ...}` listing the classes that gained fields, plus its guard test. Correct the new snapshot until the check prints `the snapshot is the released field order`. Never edit the snapshot of an earlier release.

    Some changes to `[Unreleased]` reach `main` only through hidden commit types (`chore:`, `ci:`, `test:`). Such a change does not refresh the Release PR until the next visible one. `docs:` is a visible type: a `docs:` commit alone opens a Release PR for a patch version. A pull request's title counts as well, because GitHub puts it in the merge commit.

2. When ready to ship, a maintainer waits for the Release PR's required checks and merges it. Release Please then creates the tag and draft release. It dispatches the top-level `release.yml` workflow with the immutable release commit and tag, even when an earlier step of its run failed. It publishes no release notes itself.
3. `release.yml` runs these steps:
    - It verifies the Release Please commit belongs to `main`.
    - It runs the full test matrix and builds the package.
    - It folds the curated release notes from the CHANGELOG of the release commit, after it checks that the tag names that commit and before anything is published. It refuses a CHANGELOG with two unfinalized release sections above `[Unreleased]`, and the release stops there (§7.2).
    - It smoke-tests the built artifacts per dependency profile, on the floor and current torch, before anything is published.
    - It publishes through PyPI trusted publishing, gated by the `pypi` GitHub Environment's approval rule.
    - It verifies `pip install thekaveh-nnx==X.Y.Z` from a clean environment.
    - It uploads the verified distributions to the draft release and replaces the draft's generated commit list with the curated notes. It then publishes the draft and verifies its attestation.

    Keeping trusted publishing in this top-level workflow ensures its OIDC token and package attestations carry the same PyPI-authorized workflow identity.

The `[project]` version is intentionally static and managed by release-please. **Do not distribute wheels or sdists built from an untagged commit.** After development resumes, such an artifact can contain code newer than the release. It still carries the last release number. Use editable installs for local source work. Distributable artifacts must come from Release Please's dispatched release workflow, which verifies tag/version and tag/commit agreement before publishing. Direct tag pushes do not publish packages.

### 7.1. CI runner image

Every workflow job runs on one pinned GitHub-hosted image, `ubuntu-26.04` (`tests/test_ci_runner_image.py` checks it). The exceptions are the opt-in self-hosted jobs for hardware no hosted image has: the GPU evidence job (§5.1, `self-hosted, linux, x64, gpu`) and the MPS tests job (§5.2, `self-hosted, macos, arm64`). Jobs never run on a moving label such as `ubuntu-latest`. GitHub re-points such a label to new Ubuntu releases without a change in this repository.

Moving to a new image is a deliberate pull request:

1. Change every `runs-on` and the test's `RUNNER` together.
2. Let that pull request's CI run on the new image. Also run the release scripts there; `scripts/release/finalize_changelog.py` runs on the image's system `python3`.
3. Note the result.

apt steps carry their own short `timeout-minutes`, so a package-mirror stall fails fast instead of consuming the job's budget.

### 7.2. Recovering a failed release

A release whose tag exists can be finished after a failure without a new release:

- **`release.yml` failed**, in a test, a checkout or the notes publication, say: re-run its failed jobs. PyPI publishing skips files that are already uploaded, and a release that is already published is verified, not published again. The notes are published again before the draft is.
- **`release.yml` never ran**, because its dispatch failed: a re-run of the Release Please run dispatches nothing. release-please has already labeled the Release PR `autorelease: tagged`, so the re-run reports no new release. Dispatch `release.yml` for the tag instead:

    ```bash
    gh workflow run release-please.yml --ref main -f tag_name=vX.Y.Z
    ```

    The run resolves the tag to its commit and dispatches `release.yml` with both. `release.yml` checks that the commit is on `main` and that the tag names it. A dispatch from any branch other than `main` fails, and it never replaces a pending push run.

- **The notes were refused**, because the tagged CHANGELOG holds two unfinalized release sections: the tagged commit cannot change, so a re-run fails again. Fix a copy of that CHANGELOG by hand, publish its notes on the draft, and dispatch with `keep_draft_notes`. `release.yml` then publishes the draft's notes as they are:

    ```bash
    git show vX.Y.Z:CHANGELOG.md > /tmp/tagged-changelog.md
    # Edit /tmp/tagged-changelog.md: remove or merge the stale release section.
    python3 scripts/release/finalize_changelog.py /tmp/tagged-changelog.md --release-notes vX.Y.Z > /tmp/release-notes.md
    gh release edit vX.Y.Z --notes-file /tmp/release-notes.md
    gh workflow run release-please.yml --ref main -f tag_name=vX.Y.Z -f keep_draft_notes=true
    ```

`tests/test_release_finalize.py` simulates these paths against a local history and a stand-in `gh`. Only a real release shows that GitHub behaves as simulated.

### 7.3. Before 1.0: the package name

NNx installs as `thekaveh-nnx` and imports as `nnx`. The import name is also
used by an unrelated PyPI package (`nnx`, from Flax NNX's prototype), and
"NNX" in search results means Google's Flax NNX. #1258 decided to keep both
names until 1.0. Before the `1.0.0` release PR is merged, re-check:

1. Monthly downloads of `thekaveh-nnx` (pypistats.org).
2. Issues reporting a clash with the PyPI `nnx` package, or time lost to
   confusion with Flax NNX.

If item 2 lists any issue, rename the import before 1.0 as option B of #1258
describes. Otherwise record the numbers in a comment on #1258 and keep the names.

### 7.4. Promoting develop to main

A promotion makes main's tree equal to develop's. A release merge is the only step that puts content on main first, so develop takes that content back before the next promotion.

**Promotion.** Open a pull request from `develop` into `main` and merge it with a merge commit. The head branch may be `develop` itself: the branch ruleset keeps it from being deleted on merge. Afterwards `git diff --quiet origin/main origin/develop` exits 0, until develop moves again. The promotion's merge commit exists only on main and changes no file, so it needs no pull request back into develop. The next post-release sync carries it.

**After a release merge: the post-release sync.** The release commit on main holds the version bump and the new release section of the CHANGELOG. Develop takes both before the next promotion:

1. Branch from `origin/develop` and run `git merge origin/main`. This is a real merge. Never pass `-s ours` here: it keeps develop's tree and drops the release commit's changes, and the next promotion would then set main back to the previous version.
2. Finalize the CHANGELOG with the two commands of §7 item 1, which end in `python3 scripts/release/finalize_changelog.py CHANGELOG.md --released <the changelog the release shipped>`. Commit the result.
3. Open the pull request into `develop` and merge it with a merge commit.

Then check develop. `pyproject.toml` and `.release-please-manifest.json` name the released version. `python3 scripts/release/finalize_changelog.py CHANGELOG.md --check` exits 0. `git merge-base --is-ancestor origin/main origin/develop` exits 0, so main is an ancestor of develop.

**When GitHub will not merge a promotion pull request,** because main holds a commit that develop lacks, do steps 1 and 3 first and open the promotion again. Do step 2 as well when that commit is a release. If step 1 conflicts in code that develop has since moved or changed, keep develop's side of that code.

## 8. Things we won't merge

- Changes that break on-disk format compatibility without a versioned reader.
- Public API renames without a deprecation shim and a `__getattr__` alias for at least one minor version.
- Code without tests.
- Dependencies added to `[project.dependencies]` (the core deps list) when they could go under `[project.optional-dependencies]` instead.

## 9. License

By contributing you agree that your contribution will be licensed under the [Apache License 2.0](LICENSE).
