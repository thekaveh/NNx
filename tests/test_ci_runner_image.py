"""FIX-032: every workflow job runs on one pinned, tested runner image.

``ubuntu-latest`` moves to Ubuntu 26 from October 19, 2026 (and to later
images after that) without a change in this repository. Jobs name the image
they were verified on instead; moving to a new one is a deliberate change
(CONTRIBUTING §7.1), checked by this test and a CI run on the new label. A
package-mirror stall in an apt step fails within its own timeout instead of
consuming the whole job budget (#433 lost 30 minutes to one)."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from tests._repo_files import repo_file

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = sorted(repo_file(".github", "workflows").glob("*.y*ml"))
RUNNER = "ubuntu-26.04"
# The jobs that need hardware no hosted image has. Each runs only on a
# registered self-hosted runner, opted in by its repository variable:
# FEAT-043 CUDA (NNX_GPU_RUNNER), FEAT-050 Apple-silicon MPS (NNX_MPS_RUNNER).
SELF_HOSTED = {
    ("docs.yml", "gpu-evidence"): ["self-hosted", "linux", "x64", "gpu"],
    ("mps.yml", "mps-evidence"): ["self-hosted", "macos", "arm64"],
}
OPT_IN = {
    ("docs.yml", "gpu-evidence"): "NNX_GPU_RUNNER",
    ("mps.yml", "mps-evidence"): "NNX_MPS_RUNNER",
}
APT_STEP_MINUTES = 5


def _jobs():
    for path in WORKFLOWS:
        for name, job in (yaml.safe_load(path.read_text(encoding="utf-8")).get("jobs") or {}).items():
            yield path.name, name, job


def test_the_workflows_exist():
    assert {path.name for path in WORKFLOWS} >= {
        "ci.yml",
        "docs.yml",
        "mps.yml",
        "release.yml",
        "release-please.yml",
        "security.yml",
    }


@pytest.mark.parametrize(("workflow", "job_name", "job"), list(_jobs()), ids=lambda value: str(value)[:40])
def test_every_job_runs_on_the_pinned_image(workflow, job_name, job):
    if "uses" in job:  # a reusable-workflow call runs on the called workflow's image
        return
    expected = SELF_HOSTED.get((workflow, job_name), RUNNER)
    assert job.get("runs-on") == expected, f"{workflow}:{job_name} runs on {job.get('runs-on')!r}"


def test_the_self_hosted_jobs_exist_and_are_opt_in():
    jobs = {(workflow, name): job for workflow, name, job in _jobs()}
    assert OPT_IN.keys() == SELF_HOSTED.keys()
    for key in SELF_HOSTED:
        assert key in jobs, f"{key} is listed as self-hosted but does not exist"
        # skipped unless its runner is registered, and never for a fork's or Dependabot's pull request
        assert jobs[key]["if"].startswith(f"vars.{OPT_IN[key]} == 'true' && ")
        assert "head.repo.full_name == github.repository" in jobs[key]["if"]
        assert "github.event.pull_request.user.login != 'dependabot[bot]'" in jobs[key]["if"], key


def test_the_mps_job_runs_every_mps_test_and_cannot_pass_by_skipping():
    """FEAT-050: the probe fails without a usable MPS device, the tests run
    with NNX_REQUIRE_MPS=1 (an ``mps`` test then fails, not skips), and the
    JUnit report must show tests and no skip."""
    job = dict((name, job) for workflow, name, job in _jobs() if workflow == "mps.yml")["mps-evidence"]
    steps = {step.get("name"): step for step in job["steps"]}
    probe = steps["Probe the MPS device (fails without one)"]["run"]
    assert "torch.backends.mps.is_built()" in probe and "torch.backends.mps.is_available()" in probe
    assert "assert built and available" in probe
    run = steps["Run the MPS tests (a missing device fails, never skips)"]
    assert run["env"]["NNX_REQUIRE_MPS"] == "1"
    assert "pytest tests -m mps " in run["run"]
    assert "assert skipped == 0" in run["run"] and "assert tests > 0" in run["run"]


def test_a_stalled_mps_queue_never_holds_the_ci_run():
    """FEAT-050: a run waits for an offline self-hosted runner up to GitHub's
    24-hour queue limit. The MPS job has a workflow and concurrency group of
    its own, where a newer commit replaces the waiting run, so CI's group
    (which lets pushes finish) never waits behind it."""
    workflows = {path.name: yaml.safe_load(path.read_text(encoding="utf-8")) for path in WORKFLOWS}
    # mps-gate-without-mps runs on a hosted image, so it never waits for the self-hosted runner
    assert set(workflows["mps.yml"]["jobs"]) == {"mps-evidence", "mps-gate-without-mps"}
    assert "self-hosted" not in str(workflows["mps.yml"]["jobs"]["mps-gate-without-mps"]["runs-on"])
    assert workflows["mps.yml"]["concurrency"] == {
        "group": "mps-${{ github.workflow }}-${{ github.ref }}",
        "cancel-in-progress": True,
    }
    assert not any("self-hosted" in str(job.get("runs-on")) for job in workflows["ci.yml"]["jobs"].values())


def test_the_mps_gpu_steps_run_under_the_owners_wrapper_and_no_job_skips_them():
    """DEC-015: GPU sharing on the runner machine is the owner's command, named by the NNX_MPS_GPU_WRAPPER
    repository variable. The workflow names no local service or lock, and no job can skip mps-evidence
    and leave the run green (#572: it fails, not skips)."""
    job = dict((name, job) for workflow, name, job in _jobs() if workflow == "mps.yml")["mps-evidence"]
    assert "needs" not in job and "needs." not in job["if"]
    steps = {step.get("name"): step for step in job["steps"]}
    for name in ("Probe the MPS device (fails without one)", "Run the MPS tests (a missing device fails, never skips)"):
        assert "$NNX_MPS_GPU_WRAPPER uv run --frozen --no-sync " in steps[name]["run"], name
        assert steps[name]["env"]["NNX_MPS_GPU_WRAPPER"] == "${{ vars.NNX_MPS_GPU_WRAPPER }}", name
    text = repo_file(".github", "workflows", "mps.yml").read_text(encoding="utf-8")
    for local in ("8188", "11434", "mac-gpu", "with_mac_gpu_lock", "NNX_MAC_GPU_LOCK"):
        assert local not in text, local
    # FIX-237: the wrapper is the owner's own command, so the report is read whatever it returned,
    # and CONTRIBUTING states everything the two steps need from it.
    check = steps["Run the MPS tests (a missing device fails, never skips)"]["run"]
    assert 'suite.get("failures"' in check and 'suite.get("errors"' in check
    contributing = repo_file("CONTRIBUTING.md").read_text(encoding="utf-8")
    section = " ".join(contributing.split("### 5.2. MPS tests", 1)[1].split("## 6. ", 1)[0].split())
    assert "passing stdin through, and exits with their exit status" in section
    assert "splits the value on whitespace" in section


_JUNIT = (
    '<testsuites><testsuite name="pytest" errors="{errors}" failures="{failures}" skipped="{skipped}" '
    'tests="{tests}"/></testsuites>'
)


@pytest.mark.parametrize(
    ("counts", "message"),
    [
        ({"tests": 22, "skipped": 0, "failures": 0, "errors": 0}, None),
        ({"tests": 22, "skipped": 0, "failures": 1, "errors": 0}, "an MPS test failed"),
        ({"tests": 22, "skipped": 0, "failures": 0, "errors": 1}, "an MPS test failed"),
        ({"tests": 22, "skipped": 1, "failures": 0, "errors": 0}, "an MPS test was skipped"),
        ({"tests": 0, "skipped": 0, "failures": 0, "errors": 0}, "no test is marked mps"),
    ],
    ids=["clean", "failure", "error", "skip", "no-tests"],
)
def test_the_mps_junit_check_fails_on_a_failed_errored_or_skipped_test(tmp_path, counts, message):
    """FIX-237: the check after the wrapped pytest is all that stands between a failed suite and a green run
    when the owner's wrapper returns 0. Run the step's own script on a report with each outcome."""
    job = dict((name, job) for workflow, name, job in _jobs() if workflow == "mps.yml")["mps-evidence"]
    steps = {step.get("name"): step for step in job["steps"]}
    run = steps["Run the MPS tests (a missing device fails, never skips)"]["run"]
    script = run.split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    (tmp_path / "mps-evidence").mkdir()
    (tmp_path / "mps-evidence" / "pytest.xml").write_text(_JUNIT.format(**counts), encoding="utf-8")
    done = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, capture_output=True, text=True, check=False)
    if message is None:
        assert done.returncode == 0, done.stderr
    else:
        assert done.returncode != 0 and message in done.stderr, (done.returncode, done.stderr)


def test_contributing_says_a_stalled_gpu_queue_holds_the_docs_run():
    """FEAT-043: unlike the MPS job, the GPU job is part of the docs
    workflow. The build needs it, the Pages deploy and the wiki publish need
    the build, and the workflow's concurrency group lets a run finish. While
    the runner is offline that run waits, and the next push's run waits
    behind it; CONTRIBUTING's GPU runner note says so and names the remedy."""
    docs = yaml.safe_load(repo_file(".github", "workflows", "docs.yml").read_text(encoding="utf-8"))
    assert docs["concurrency"]["cancel-in-progress"] is False
    jobs = docs["jobs"]
    assert "gpu-evidence" in jobs["build"]["needs"]
    for name in ("deploy", "wiki"):
        assert "build" in jobs[name]["needs"], name
    contributing = repo_file("CONTRIBUTING.md").read_text(encoding="utf-8")
    section = contributing.split("#### 5.1.1. GPU evidence", 1)[1].split("### 5.2.", 1)[0]
    note = " ".join(section.split())
    assert "While the runner is offline, the docs build, the Pages deploy and the wiki publish wait" in note
    assert "Unset `NNX_GPU_RUNNER` while the runner is offline" in note


def test_contributing_7_4_syncs_a_release_merge_with_a_real_merge():
    """FIX-211: after a release merge, develop takes main through a real
    merge and the CHANGELOG is finalized against the released one, as §7
    item 1 says and the 0.5.0 sync did (#843). ``git merge -s ours`` keeps
    develop's tree: it would drop the release commit's version bump and
    release section, and the next promotion would set main back to the
    previous version. A promotion may be a pull request from ``develop``."""
    contributing = repo_file("CONTRIBUTING.md").read_text(encoding="utf-8")
    section = " ".join(contributing.split("### 7.4.", 1)[1].split("\n## ", 1)[0].split())
    assert "every release merge" not in section
    assert "run `git merge origin/main`" in section and "Never pass `-s ours`" in section
    assert "finalize_changelog.py" in section and "--released" in section
    assert "pull request from `develop` into `main`" in section
    assert "(§7.4)" in contributing.split("### 7.1.", 1)[0]  # §7 item 1 points at the procedure


def test_every_apt_step_has_its_own_short_timeout():
    apt_steps = [
        (workflow, job_name, step)
        for workflow, job_name, job in _jobs()
        for step in job.get("steps") or []
        if re.search(r"\bapt(-get)? ", str(step.get("run", "")))
    ]
    assert apt_steps, "the cairo runtime is installed with apt somewhere"
    for workflow, job_name, step in apt_steps:
        minutes = step.get("timeout-minutes")
        assert isinstance(minutes, int) and 0 < minutes <= APT_STEP_MINUTES, (workflow, job_name, step.get("name"))


def test_no_step_writes_under_tmp():
    """On ubuntu-26.04 /tmp is a size-capped tmpfs: the v0.4.0 release's
    artifact smoke test overflowed it installing torch ("Disk quota
    exceeded"). Steps use $RUNNER_TEMP, on the runner's work disk."""
    for workflow, job_name, job in _jobs():
        for step in job.get("steps") or []:
            assert "/tmp" not in str(step.get("run", "")), (workflow, job_name, step.get("name"))


def test_release_artifact_profiles_match_ci_installed_profiles():
    """FIX-209: ``release.yml``'s ``artifact-profiles`` job smoke-tests the
    released wheel over the same profile and torch-pair matrix, with the same
    install command, as ``ci.yml``'s ``installed-profiles`` job, so a release
    cannot stop on a lane that no pull request ran (#1503 pinned only
    ``ci.yml``). The ``current`` pair pins nothing: each profile installs the
    newest torch its own requirements allow, so a torch that an extra cannot
    use yet is held back by that extra's requirement in ``pyproject.toml``,
    and every other profile runs on the newest torch."""
    jobs = {(workflow, name): job for workflow, name, job in _jobs()}
    ci = jobs[("ci.yml", "installed-profiles")]
    release = jobs[("release.yml", "artifact-profiles")]
    assert ci["strategy"]["matrix"] == release["strategy"]["matrix"]
    install = "Install the profile into a clean environment outside the checkout"
    ci_step, release_step = ({step.get("name"): step for step in job["steps"]}[install] for job in (ci, release))
    assert ci_step["run"] == release_step["run"] and ci_step["env"] == release_step["env"]
    (current,) = [entry for entry in ci["strategy"]["matrix"]["include"] if entry["pair"] == "current"]
    assert current == {"pair": "current", "python": "3.12", "torch": "", "torchvision": ""}


def test_the_no_mps_gate_job_fails_every_mps_test_on_a_runner_without_mps():
    """FEAT-050 (#572): the hosted-Linux twin proves the gate without MPS: its
    probe must fail, and every ``mps`` test must fail with the gate message."""
    job = dict((name, job) for workflow, name, job in _jobs() if workflow == "mps.yml")["mps-gate-without-mps"]
    assert job["runs-on"] == RUNNER
    assert "if" not in job  # hosted, so it needs no self-hosted runner
    steps = {step["name"]: step for step in job["steps"]}
    gate = steps["The MPS tests fail with the gate message (never skip, never pass)"]
    assert gate["env"]["NNX_REQUIRE_MPS"] == "1"
    assert "pytest tests -m mps" in gate["run"] and "NNX_REQUIRE_MPS=1 and" in gate["run"]
    assert "torch.backends.mps.is_available()" in steps["The probe fails without an MPS device"]["run"]


def test_the_no_mps_gate_job_installs_no_apt_package():
    """FEAT-062: the hosted gate runs only `pytest -m mps`, and no mps test
    imports cairosvg, so the job installs nothing with apt."""
    job = dict((name, job) for workflow, name, job in _jobs() if workflow == "mps.yml")["mps-gate-without-mps"]
    assert not [step for step in job["steps"] if re.search(r"\bapt(-get)? ", str(step.get("run", "")))]
