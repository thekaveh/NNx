"""The train-step overhead benchmark's report and exit code (FEAT-149).

The measurement itself runs in the ``train-step-overhead`` CI job; these
tests replace it with fixed step costs."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import pytest
import torch
import yaml

from tests._repo_files import repo_file

# Repository-only: the sdist ships tests/ but not scripts/, so a packager
# running its suite skips this module instead of failing collection.
repo_file("scripts", "bench", "train_step_overhead.py")

from scripts.bench import train_step_overhead as bench  # noqa: E402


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


def test_the_benchmark_imports_only_the_standard_library_torch_and_nnx():
    """FIX-206: the benchmark runs on NNx's core install, so it imports nothing an extra provides."""
    tree = ast.parse(Path(bench.__file__).read_text(encoding="utf-8"))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module is not None:
            roots.add(node.module.split(".")[0])
    assert roots - sys.stdlib_module_names == {"torch", "nnx"}


def test_the_ci_job_syncs_the_core_dependencies_only():
    """FIX-206: the train-step-overhead job installs no extra (it installed every extra before)."""
    workflow = yaml.safe_load(repo_file(".github", "workflows", "ci.yml").read_text(encoding="utf-8"))
    runs = [step.get("run", "") for step in workflow["jobs"]["train-step-overhead"]["steps"]]
    assert [run for run in runs if run.startswith("uv sync")] == ['uv sync --frozen --python "3.12"']
    assert not any("--all-extras" in run or "--extra" in run for run in runs)
