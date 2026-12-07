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
