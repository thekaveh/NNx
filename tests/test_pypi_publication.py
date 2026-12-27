"""Tests that the installed package + PyPI publication are in sync.

Four layers:

1. Local version consistency: pyproject.toml [project] version equals
   nnx.__version__.
2. The editable root package in uv.lock carries that same version.
3. importlib.metadata lookup uses the current distribution name (catches
   the rename regression where src/nnx/__init__.py's _version() argument
   stops matching pyproject's [project] name).
4. PyPI availability (network-gated; a 404 fails): the distribution exists
   on PyPI under the current name.

The post-publish CI smoke job in .github/workflows/release.yml asserts a
stricter contract — that the exact-just-tagged version lands on PyPI
within the propagation window. That's the right place for the strict
assertion; this pytest module is the local feedback loop.

Skip controls:
    NNX_SKIP_PYPI_TESTS=1   force-skip the network test (offline contrib)
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import pathlib
import re
import tokenize
import tomllib
import types
import urllib.error
import urllib.request
import warnings

import pytest
import yaml

import nnx
from tests._repo_files import repo_file

_PYPROJECT = pathlib.Path(__file__).parent.parent / "pyproject.toml"
# Repository-only (the sdist does not ship them): each test that reads one
# resolves it through repo_file(), which skips that test in an sdist.
_LOCKFILE = ("uv.lock",)
_WORKFLOW_DIRECTORY = (".github", "workflows")
_RELEASE_WORKFLOW = (*_WORKFLOW_DIRECTORY, "release.yml")
_RELEASE_PLEASE_WORKFLOW = (*_WORKFLOW_DIRECTORY, "release-please.yml")
_RELEASE_PLEASE_CONFIG = ("release-please-config.json",)
_PRE_COMMIT_CONFIG = (".pre-commit-config.yaml",)
_PYPI_README = _PYPROJECT.parent / "PYPI_README.md"
_PYPI_TIMEOUT_SEC = 5.0
_STUDIO_REQUIRED_APIS = ("NNMoEParams", "NNConvParams", "FeedFwdMoENN", "ConvNN")
# FEAT-051: first-class nnx.* subsystems and the [project] keyword that
# lists each on PyPI. graph_tasks classifies whole graphs, which the
# network-family keyword graph-neural-networks does not say.
_SUBSYSTEM_KEYWORDS = {
    "link_tasks": "link-prediction",
    "graph_tasks": "graph-classification",
    "streaming": "streaming-metrics",
    "provenance": "provenance",
    "preprocessing": "preprocessing",
    "data_splits": "data-splitting",
    "comparison": "multi-seed-comparison",
    "plans": "experiment-tracking",
    "history": "experiment-tracking",
    "bundles": "experiment-tracking",
}


def test_draft_release_please_forces_tag_creation():
    config = json.loads(repo_file(*_RELEASE_PLEASE_CONFIG).read_text(encoding="utf-8"))
    assert config["draft"] is True
    assert config["force-tag-creation"] is True


def test_privileged_release_please_job_installs_no_tools():
    """FIX-033: the write-privileged job no longer refreshes the lock, so it
    installs nothing (release-please bumps uv.lock's version itself)."""
    workflow = repo_file(*_RELEASE_PLEASE_WORKFLOW).read_text(encoding="utf-8")
    assert "setup-uv" not in workflow
    assert "pip install" not in workflow


def test_release_please_pushes_with_a_token_that_only_main_can_read():
    """GitHub holds the runs of a PR pushed with the workflow's own token, so a
    maintainer's token pushes the release PR. Only the job that needs it may
    name it, inside the environment that is limited to main."""
    jobs = yaml.safe_load(repo_file(*_RELEASE_PLEASE_WORKFLOW).read_text(encoding="utf-8"))["jobs"]
    assert jobs["release-please"]["environment"] == {"name": "release-please", "deployment": False}
    (action,) = (
        s for s in jobs["release-please"]["steps"] if s.get("uses", "").startswith("googleapis/release-please")
    )
    # Without the secret, the release PR still opens, and its runs wait for approval.
    assert action["with"]["token"] == "${{ secrets.RELEASE_PLEASE_TOKEN || github.token }}"
    uses = {
        path.name: count
        for path in repo_file(*_WORKFLOW_DIRECTORY).glob("*.yml")
        if (count := path.read_text(encoding="utf-8").count("secrets.RELEASE_PLEASE_TOKEN"))
    }
    assert uses == {"release-please.yml": 1}


def test_all_workflows_use_pinned_uv_action_and_no_unlocked_tool_install():
    workflows = list(repo_file(*_WORKFLOW_DIRECTORY).glob("*.yml"))
    assert workflows
    for path in workflows:
        workflow = path.read_text(encoding="utf-8")
        assert "pip install -r requirements-tools.txt" not in workflow, path
        if "uv " in workflow:
            # A setup-uv bump needs this pin edited by hand; its own Dependabot
            # group keeps the other action bumps from waiting on it (FIX-099).
            # Every step carries it, so a bump that misses one step stays red.
            steps = re.findall(r"astral-sh/setup-uv@.*", workflow)
            assert steps, path
            assert set(steps) == {"astral-sh/setup-uv@36300bab3f61b84e19f32b6bd26b7897f3c7e951 # v10.4.2"}, path


def test_security_runs_for_pushes_and_pull_requests_on_gitflow_branches():
    workflow = repo_file(*_WORKFLOW_DIRECTORY, "security.yml").read_text(encoding="utf-8")

    assert "  push:\n    branches: [main, develop]\n" in workflow
    assert "  pull_request:\n    branches: [main, develop]\n" in workflow


@pytest.mark.parametrize("workflow_path", [(*_WORKFLOW_DIRECTORY, "security.yml"), _RELEASE_WORKFLOW])
def test_audits_skip_only_the_reviewed_vulnerabilities_that_have_no_fix(workflow_path):
    # Python 3.10 is dropped (#759), so no per-interpreter skip list remains.
    # Every Python skips the same reviewed list: advisories with no fixed release.
    workflow = repo_file(*workflow_path).read_text(encoding="utf-8")
    ignores = repo_file(".github", "pip-audit-ignores.txt").read_text(encoding="utf-8")

    assert workflow.count("python -m pip_audit") == 1
    assert workflow.count("--ignore-vuln") == 1
    assert "pip-audit-py310-ignores" not in workflow and 'PYTHON_VERSION" =' not in workflow
    assert "< <(grep -v '^#' .github/pip-audit-ignores.txt)" in workflow
    assert workflow.index("--ignore-vuln") < workflow.index('--progress-spinner off "${ignores[@]}"')
    assert not (_PYPROJECT.parent / ".github" / "pip-audit-py310-ignores.txt").exists()
    # `while read` drops an unterminated last line; a blank line would ignore "".
    assert ignores.endswith("\n")
    entries = [line for line in ignores.splitlines() if not line.startswith("#")]
    assert all(entries)
    assert len({line.split()[0] for line in entries}) == len(entries)
    versions: dict[str, set[str]] = {}
    for package in tomllib.loads(repo_file(*_LOCKFILE).read_text(encoding="utf-8"))["package"]:
        versions.setdefault(package["name"], set()).add(package["version"])
    for line in entries:
        match = re.fullmatch(
            r"(?:CVE-\d{4}-\d+|GHSA(?:-[0-9a-z]{4}){3}|PYSEC-\d{4}-\d+)  # (\S+) (\S+): no fixed release \(.+\); .+",
            line,
        )
        assert match, line
        # An entry holds for the locked version it was reviewed against. A lock
        # that moves the package (to a fix, say) fails here until it is re-checked.
        assert versions.get(match.group(1)) == {match.group(2)}, line


def test_release_build_and_audit_tools_are_resolved_from_uv_lock():
    workflow = repo_file(*_RELEASE_WORKFLOW).read_text(encoding="utf-8")
    pyproject = _PYPROJECT.read_text(encoding="utf-8")

    assert "uv run --frozen --no-sync twine check" in workflow
    assert "uv run --frozen python -m pip_audit" in workflow
    # Exact pins, and the ones the lock resolved (a Dependabot bump moves both).
    lock = (_PYPROJECT.parent / "uv.lock").read_text(encoding="utf-8")
    for tool in ("pip-audit", "twine"):
        locked = re.search(rf'\[\[package\]\]\nname = "{tool}"\nversion = "([^"]+)"', lock)
        assert locked is not None, tool
        assert f'"{tool}=={locked.group(1)}"' in pyproject, tool
    assert workflow.count("uv build --no-build-isolation --python .venv/bin/python") == 2
    assert "uv export --frozen --all-extras --all-groups" in workflow
    assert "uv sync --frozen --only-group release --no-install-project --no-build" in workflow
    assert "uv pip sync --python" in workflow and "--require-hashes smoke-requirements.txt" in workflow
    assert "uv pip install --python" in workflow and "--no-deps --no-build-isolation" in workflow


def test_pre_commit_ruff_version_matches_frozen_ci_version():
    locked = tomllib.loads(repo_file(*_LOCKFILE).read_text(encoding="utf-8"))
    ruff_packages = [package for package in locked["package"] if package["name"] == "ruff"]
    assert len(ruff_packages) == 1

    config = repo_file(*_PRE_COMMIT_CONFIG).read_text(encoding="utf-8")
    match = re.search(
        r"repo: https://github.com/astral-sh/ruff-pre-commit\s+rev: v([^\s]+)",
        config,
    )
    assert match is not None
    assert match.group(1) == ruff_packages[0]["version"]


def test_pre_commit_ruff_hooks_touch_python_files_and_notebooks_as_ci_does():
    # CI runs ruff over examples/, and ruff reads the notebooks there too.
    config = yaml.safe_load(repo_file(*_PRE_COMMIT_CONFIG).read_text(encoding="utf-8"))
    (ruff_repo,) = [repo for repo in config["repos"] if repo["repo"].endswith("/ruff-pre-commit")]
    assert {hook["id"]: hook.get("types_or") for hook in ruff_repo["hooks"]} == {
        "ruff": ["python", "pyi", "jupyter"],
        "ruff-format": ["python", "pyi", "jupyter"],
    }


@pytest.mark.parametrize("category", [DeprecationWarning, FutureWarning])
@pytest.mark.parametrize("state", ["is deprecated.", "is not supported in Python 3.14+ and may break."])
def test_pytest_hides_the_torchscript_deprecation(category, state):
    # Torch changed both: the locked version raises a FutureWarning, with other words on Python 3.14.
    with warnings.catch_warnings(record=True) as shown:  # keeps the filters of [tool.pytest.ini_options]
        warnings.warn(f"`torch.jit.script` {state} Please switch to `torch.compile`.", category, stacklevel=1)
    assert shown == []


def test_package_uses_fresh_absolute_link_pypi_readme():
    repo_file("scripts", "docs", "build_pypi_readme.py")
    from scripts.docs.build_pypi_readme import render

    pyproject = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))
    assert pyproject["project"]["readme"] == "PYPI_README.md"
    text = _PYPI_README.read_text(encoding="utf-8")
    assert text == render()
    assert "https://raw.githubusercontent.com/thekaveh/NNx/main/" in text
    assert "https://github.com/thekaveh/NNx/blob/main/" in text
    banner = (
        '<img src="https://raw.githubusercontent.com/thekaveh/NNx/main/docs/assets/nnx-poster.png" '
        'alt="NNx neural training banner" width="100%">'
    )
    assert banner in text
    assert text.index(banner) < text.index('<h1 align="center">NNx</h1>')
    assert "# 15. NNx" not in text


def test_privileged_wiki_publication_uses_locked_nonbuilding_tool_group():
    workflow = repo_file(*_WORKFLOW_DIRECTORY, "docs.yml").read_text(encoding="utf-8")

    assert "uv sync --frozen --only-group docs-publish --no-install-project --no-build" in workflow
    assert workflow.count("uv run --frozen --no-sync python -m scripts.docs") >= 2


def test_docs_workflow_runs_and_publishes_only_on_main():
    # Pull requests get the strict docs build from ci.yml; the docs workflow
    # publishes the site and the wiki from a push to main or a manual run on main.
    docs = yaml.safe_load(repo_file(*_WORKFLOW_DIRECTORY, "docs.yml").read_text(encoding="utf-8"))
    triggers = docs.get("on", docs.get(True))  # YAML 1.1 reads a bare `on` key as True
    assert set(triggers) == {"push", "workflow_dispatch"}
    assert triggers["push"]["branches"] == ["main"]
    jobs = docs["jobs"]
    for name in ("deploy", "wiki"):
        assert "github.ref == 'refs/heads/main'" in jobs[name]["if"], name
        assert "github.event_name" not in jobs[name]["if"], name  # a manual run on main publishes too
    pages = [step for step in jobs["build"]["steps"] if "pages" in step.get("uses", "")]
    assert len(pages) == 2 and all(step["if"] == "github.ref == 'refs/heads/main'" for step in pages)
    ci = repo_file(*_WORKFLOW_DIRECTORY, "ci.yml").read_text(encoding="utf-8")
    assert "mkdocs build --strict" in ci and "python -m scripts.docs.build_docs" in ci


def _read_pyproject_field(field: str) -> str:
    """Grep a top-level [project] string field from pyproject.toml.

    Hand-rolled instead of parsing the whole file with tomllib.
    """
    text = _PYPROJECT.read_text(encoding="utf-8")
    match = re.search(rf'^{re.escape(field)}\s*=\s*"([^"]+)"', text, flags=re.MULTILINE)
    if not match:
        raise AssertionError(f"pyproject.toml: [project] {field!r} field not found")
    return match.group(1)


def test_pyproject_version_matches_dunder_version():
    """pyproject.toml [project] version == nnx.__version__.

    Mismatch usually means stale egg-info (re-run `pip install -e .`) OR
    src/nnx/__init__.py is looking up the wrong distribution name via
    importlib.metadata.version() and falling through to the
    `0.1.0+local` fallback string. After a distribution-name rename,
    BOTH the [project] name in pyproject.toml AND the lookup key in
    src/nnx/__init__.py must move in lock-step.
    """
    pyproject_version = _read_pyproject_field("version")
    assert nnx.__version__ == pyproject_version, (
        f"nnx.__version__ ({nnx.__version__!r}) doesn't match "
        f"pyproject.toml version ({pyproject_version!r}). Either the venv "
        f"has stale egg-info (re-run `pip install -e .`) or "
        f"src/nnx/__init__.py is looking up the wrong distribution name."
    )


def test_uv_lock_root_package_version_matches_pyproject():
    """Release version bumps must refresh the editable root lock entry."""
    locked = tomllib.loads(repo_file(*_LOCKFILE).read_text(encoding="utf-8"))
    dist_name = _read_pyproject_field("name")
    root_packages = [
        package
        for package in locked["package"]
        if package["name"] == dist_name and package["source"] == {"editable": "."}
    ]

    assert len(root_packages) == 1
    assert root_packages[0]["version"] == _read_pyproject_field("version")


def test_importlib_metadata_lookup_uses_current_dist_name():
    """importlib.metadata.version(<pyproject [project] name>) resolves
    and equals nnx.__version__.

    Regression test: the PR #47 + PR #49 distribution-name renames each
    left src/nnx/__init__.py's _version() argument pointing at the wrong
    name (originally "nnx", then "nnx-pytorch", now "thekaveh-nnx").
    This test ensures the lookup key and the pyproject [project] name
    field stay in lock-step on future renames.
    """
    dist_name = _read_pyproject_field("name")
    try:
        from_metadata = importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError as e:
        raise AssertionError(
            f"importlib.metadata.version({dist_name!r}) raised "
            f"PackageNotFoundError. The venv likely has stale egg-info "
            f"from an earlier install under a different distribution name. "
            f"Run `pip install -e .` to refresh and re-run."
        ) from e
    assert from_metadata == nnx.__version__, (
        f"importlib.metadata.version({dist_name!r}) returned "
        f"{from_metadata!r}, but nnx.__version__ is {nnx.__version__!r}. "
        f"The lookup is hitting a different distribution than pyproject "
        f"claims."
    )


def test_post_publish_smoke_imports_studio_required_apis():
    """The clean-environment PyPI smoke must cover Studio's minimum API set."""
    workflow = repo_file(*_RELEASE_WORKFLOW).read_text(encoding="utf-8")

    for symbol in _STUDIO_REQUIRED_APIS:
        assert f"from nnx import {symbol}" in workflow, (
            f"release.yml post-publish smoke does not import {symbol}; "
            "a release could satisfy the version check while missing Studio's required API"
        )


def test_trusted_publishing_runs_in_the_top_level_release_workflow():
    """PyPI OIDC and attestation identities must name the same workflow."""
    workflow = repo_file(*_RELEASE_WORKFLOW).read_text(encoding="utf-8")
    release_please = repo_file(*_RELEASE_PLEASE_WORKFLOW).read_text(encoding="utf-8")

    assert "workflow_call:" not in workflow
    assert "workflow_dispatch:" in workflow
    assert "gh workflow run release.yml" in release_please
    assert "uses: ./.github/workflows/release.yml" not in release_please
    assert '-f "release_ref=$RELEASE_REF"' in release_please
    assert '-f "tag_name=$RELEASE_TAG"' in release_please
    assert workflow.count("inputs.tag_name != ''") == 6, (
        "release.yml must use the supplied tag_name input to enable tag/version and tag/commit "
        "validation, the release-notes fold, PyPI publication, post-publish verification, and "
        "GitHub release publication"
    )
    # The tag must name the release commit before the irreversible upload.
    assert workflow.index("Assert the tag identifies the release commit") < workflow.index("publish-pypi:")


def test_release_publication_has_one_managed_entry_point():
    workflow = repo_file(*_RELEASE_WORKFLOW).read_text(encoding="utf-8")
    release_please = repo_file(*_RELEASE_PLEASE_WORKFLOW).read_text(encoding="utf-8")

    assert "tags:" not in workflow
    assert "startsWith(github.ref, 'refs/tags/v')" not in workflow
    assert "actions: write" in release_please
    assert "gh workflow run release.yml" in release_please
    assert "Verify tag still identifies the release commit" in workflow
    assert "gh release upload" in workflow
    assert "actions/download-artifact@" in workflow
    assert "overwrite: true" in workflow
    assert "skip-existing: true" in workflow
    assert "Verify PyPI artifact hashes" in workflow
    assert "published == local" in workflow
    assert "gh release verify" in workflow
    assert "already_published=true" in workflow
    assert "Verify exact GitHub release asset hashes" in workflow
    assert "remote == local" in workflow
    assert "release_id=$release_id" in workflow
    assert "releases/{os.environ['RELEASE_ID']}" in workflow
    assert "releases/tags/{os.environ['RELEASE_TAG']}" not in workflow
    assert "Verify new immutable release attestation" in workflow
    assert "uv lock" not in release_please  # FIX-033: release-please bumps uv.lock itself


def test_pypi_lists_the_current_distribution_name():
    """The distribution exists on PyPI under the current name.

    Skipped when:
      - ``NNX_SKIP_PYPI_TESTS=1`` is set
      - network is unreachable (timeout / DNS), or PyPI itself fails (5xx)

    A 404 is a genuine failure (releases exist, so the name drifted), and so
    is a 200 response with a name mismatch (we'd be looking at the wrong
    project on PyPI).
    """
    if os.environ.get("NNX_SKIP_PYPI_TESTS") == "1":
        pytest.skip("NNX_SKIP_PYPI_TESTS=1 set")

    dist_name = _read_pyproject_field("name")
    url = f"https://pypi.org/pypi/{dist_name}/json"

    try:
        with urllib.request.urlopen(url, timeout=_PYPI_TIMEOUT_SEC) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code == 404:
            # Releases exist (0.4.0 onward): a 404 means the distribution
            # name in pyproject.toml no longer matches the published project.
            pytest.fail(f"{dist_name!r} is not on PyPI (404 at {url}): has [project] name drifted?")
        if e.code >= 500:
            pytest.skip(f"PyPI is unavailable (HTTP {e.code})")
        raise
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
        pytest.skip(f"network unreachable for PyPI verification: {e}")

    canonical_name = payload["info"]["name"]
    assert canonical_name.lower() == dist_name.lower(), (
        f"PyPI returned project {canonical_name!r} for the URL {url}, "
        f"but pyproject [project] name is {dist_name!r}. URL was built "
        f"correctly but PyPI is returning a different project."
    )


def test_the_build_backend_pin_matches_the_release_groups():
    """The release builds without isolation, with the release group's
    setuptools; CI's isolated builds use [build-system]. One bump of only
    one of them would ship a wheel built by an untested backend."""
    pyproject = _PYPROJECT.read_text(encoding="utf-8")
    build_system = re.search(r'requires = \["setuptools==([^"]+)"\]', pyproject)
    release_block = re.search(r"^release = \[(.*?)^\]", pyproject, flags=re.M | re.S)
    assert build_system is not None and release_block is not None
    # Exactly one exact pin inside the release group, equal to the backend's.
    assert re.findall(r'"setuptools([^"]*)"', release_block.group(1)) == [f"=={build_system.group(1)}"]


@pytest.mark.parametrize(("module", "keyword"), _SUBSYSTEM_KEYWORDS.items())
def test_first_class_subsystems_have_a_pypi_keyword(module, keyword):
    """Each subsystem bound on nnx and in nnx.__all__ is findable by its keyword."""
    keywords = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))["project"]["keywords"]

    assert isinstance(getattr(nnx, module), types.ModuleType) and module in nnx.__all__
    assert keyword in keywords, f"pyproject.toml [project] keywords has no {keyword!r} for nnx.{module}"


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
    """FEAT-067 and FEAT-143: ruff does not select BLE, so a `noqa: BLE001` in the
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
