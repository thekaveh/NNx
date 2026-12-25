"""FIX-031: the required test jobs run the suite on every core.

The serial suite took ~18.5 min on the slowest required leg (3.11, with
coverage) against a cap raised from 20 to 30 minutes, so it moved to
pytest-xdist. By 2026-12 the suite had grown to ~9,400 tests: a parallel leg
took up to 27 min and one reached the cap, which is now 40. These checks keep
the parallel invocation, its dependency and the shared cap in place."""

from __future__ import annotations

import tomllib
from pathlib import Path

import yaml

from tests._repo_files import repo_file

ROOT = Path(__file__).resolve().parents[1]


def _pytest_runs(workflow: str, job: str) -> list[str]:
    steps = yaml.safe_load(repo_file(".github", "workflows", workflow).read_text(encoding="utf-8"))["jobs"][job][
        "steps"
    ]
    lines = [line.strip() for step in steps for line in str(step.get("run", "")).splitlines()]
    return [line for line in lines if line.startswith("uv run --frozen pytest")]


def test_the_full_suite_runs_in_parallel_in_the_required_job_and_the_release_gate():
    for workflow, job in (("ci.yml", "lint-and-test"), ("release.yml", "test")):
        runs = _pytest_runs(workflow, job)
        assert runs, (workflow, job)
        for run in runs:
            # `-n auto` counts physical cores: 2 workers on a 4-vCPU runner.
            assert " -n logical " in f"{run} ", (workflow, job, run)
            # Each torchrun module's shared launch runs once, on one worker.
            assert " --dist loadgroup" in run, (workflow, job, run)


def test_the_release_gate_has_the_time_limit_of_the_required_job():
    """Both jobs run the same suite: a lower cap on the gate would cancel a release that CI passed."""
    caps = [
        yaml.safe_load(repo_file(".github", "workflows", workflow).read_text(encoding="utf-8"))["jobs"][job][
            "timeout-minutes"
        ]
        for workflow, job in (("ci.yml", "lint-and-test"), ("release.yml", "test"))
    ]
    assert caps == [40, 40]


def test_the_release_gate_restores_the_dataset_copy_that_ci_keeps():
    """A cache is found by its path and key together: a difference in either would send every release back to the download."""
    steps = {
        workflow: [
            step
            for step in yaml.safe_load(repo_file(".github", "workflows", workflow).read_text(encoding="utf-8"))["jobs"][
                job
            ]["steps"]
            if step.get("uses", "").startswith("actions/cache")
        ]
        for workflow, job in (("ci.yml", "lint-and-test"), ("release.yml", "test"))
    }
    (keep,), (restore,) = steps["ci.yml"], steps["release.yml"]
    assert keep["uses"].startswith("actions/cache@") and restore["uses"].startswith("actions/cache/restore@")
    assert keep["with"] == restore["with"] == {"path": "~/.cache/nnx-test-data/Cora/raw", "key": "cora-raw-v1"}


def test_pytest_xdist_is_a_dev_dependency():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert any(spec.startswith("pytest-xdist") for spec in project["optional-dependencies"]["dev"])


def test_every_torchrun_launch_shares_one_worker():
    """A module-scoped torchrun fixture runs once per worker that gets one of
    its tests, and two concurrent 2-rank launches oversubscribe a 4-vCPU
    runner (a launch timed out at 240 s on #453): every test that launches
    torchrun is in the one ``torchrun`` group."""
    for name in ("test_ddp_adapter.py", "test_ddp_resume.py"):
        assert 'pytestmark = pytest.mark.xdist_group("torchrun")' in (ROOT / "tests" / name).read_text(encoding="utf-8")
    smoke = (ROOT / "tests" / "test_examples_smoke.py").read_text(encoding="utf-8")
    for test in (
        "test_the_ddp_example_runs_under_torchrun_with_one_artifact_owner",
        "test_the_ddp_example_terminates_after_an_injected_failure",
    ):
        assert f'@pytest.mark.xdist_group("torchrun")  # one torchrun launch at a time (FIX-031)\ndef {test}(' in smoke
    launchers = sorted(
        path.name
        for path in (ROOT / "tests").glob("test_*.py")
        if "torch.distributed.run" in path.read_text(encoding="utf-8")
    )
    assert launchers == ["test_ci_parallel_suite.py", "test_ddp_adapter.py", "test_examples_smoke.py"], launchers


def test_ci_and_release_check_the_lock_against_pyproject():
    """--frozen syncs never compare uv.lock with pyproject.toml: both gates
    run `uv lock --check`, and Dependabot updates the two together."""
    import yaml

    for workflow, job in (("ci.yml", "lint-and-test"), ("release.yml", "test")):
        steps = yaml.safe_load(repo_file(".github", "workflows", workflow).read_text(encoding="utf-8"))["jobs"][job]
        assert any(step.get("run") == "uv lock --check" for step in steps["steps"]), workflow
    dependabot = yaml.safe_load(repo_file(".github", "dependabot.yml").read_text(encoding="utf-8"))
    ecosystems = {update["package-ecosystem"] for update in dependabot["updates"]}
    assert "uv" in ecosystems and "pip" not in ecosystems
