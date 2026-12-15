"""Measure NNx's per-step training overhead against a hand-written PyTorch loop.

A tiny feed-forward classifier (8 -> 32 -> 16 -> 3, ReLU, batch 32, Adam) trains
on random data in each repeat once through a plain loop and once through each
``NNModel.train`` configuration (no task, ``TaskSpec.categorical(3)``, and that
task through ``supervised_objective()``), alike in data order, initial weights
and optimizer. One step costs the process CPU time between two consecutive
optimizer updates; a run's step cost is the lowest of its epochs' mean step
costs, and each configuration keeps its lowest run over the repeats. The script
prints a JSON report and exits 1 when an NNx configuration costs more than
``--max-ratio`` times the plain loop.

Run: ``uv run python -m scripts.bench.train_step_overhead``.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import os
import platform
import sys
import tempfile
import time
import warnings
from collections.abc import Callable
from typing import Any

import torch
from torch.utils.data import DataLoader, TensorDataset

STEPS = 100  # optimizer steps per epoch
EPOCHS = 3
BATCH = 32
INPUT_DIM, HIDDEN_DIMS, CLASSES = 8, [32, 16], 3
LEARNING_RATE = 1e-3
DEFAULT_REPEATS = 7
DEFAULT_MAX_RATIO = 3.0
CONFIGS = ("default", "task", "objective")


def _data() -> TensorDataset:
    generator = torch.Generator().manual_seed(0)
    X = torch.randn(STEPS * BATCH, INPUT_DIM, generator=generator)
    Y = torch.randint(0, CLASSES, (STEPS * BATCH,), generator=generator)
    return TensorDataset(X, Y)


def _loader(data: TensorDataset) -> DataLoader:
    return DataLoader(data, batch_size=BATCH, shuffle=True, generator=torch.Generator().manual_seed(0))


def _model(task: bool) -> Any:
    from nnx import Activations, Devices, Losses, Nets, NNModel, NNModelParams, NNParams, TaskSpec

    torch.manual_seed(0)
    return NNModel(
        net_params=NNParams(
            input_dim=INPUT_DIM,
            output_dim=CLASSES,
            hidden_dims=HIDDEN_DIMS,
            dropout_prob=0.0,
            activation=Activations.RELU,
        ),
        params=NNModelParams(
            net=Nets.FEED_FWD,
            device=Devices.CPU,
            loss=Losses.CROSS_ENTROPY,
            task=TaskSpec.categorical(CLASSES) if task else None,
        ),
    )


class _StepClock:
    """The mean CPU time between consecutive optimizer updates, per epoch;
    an epoch's first update starts its clock."""

    def __init__(self) -> None:
        self.per_epoch: list[float] = []
        self._deltas: list[float] = []
        self._last: float | None = None

    def start_epoch(self) -> None:
        self._deltas, self._last = [], None

    def tick(self, *_: Any) -> None:
        now = time.process_time()
        if self._last is not None:
            self._deltas.append(now - self._last)
        self._last = now

    def end_epoch(self) -> None:
        self.per_epoch.append(sum(self._deltas) / len(self._deltas))


def _raw_step_cost(data: TensorDataset) -> float:
    """A plain loop: zero_grad, forward, cross-entropy, backward, step, and a
    host read of the loss as most loops do for logging."""
    net = copy.deepcopy(_model(task=False).net)
    net.train()
    optimizer = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE)
    clock = _StepClock()
    for _ in range(EPOCHS):
        clock.start_epoch()
        for X, Y in _loader(data):
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(net(X), Y)
            loss.backward()
            optimizer.step()
            if loss.item() != loss.item():
                raise FloatingPointError("the plain loop diverged")
            clock.tick()
        clock.end_epoch()
    return min(clock.per_epoch)


def _nnx_step_cost(data: TensorDataset, config: str) -> float:
    from nnx import Callback, NNOptimParams, NNTrainParams, supervised_objective

    clock = _StepClock()

    class _Clock(Callback):
        def on_train_begin(self, ctx: Any) -> None:
            ctx.update_listeners.append(clock.tick)

        def on_epoch_begin(self, ctx: Any) -> None:
            clock.start_epoch()

        def on_epoch_end(self, ctx: Any) -> None:
            clock.end_epoch()

    params = NNTrainParams(
        n_epochs=EPOCHS,
        seed=0,
        train_loader=_loader(data),
        optim=NNOptimParams.builder().adam(max_lr=LEARNING_RATE).build(),
        save_phase_checkpoints=False,
        overwrite_existing=True,
    )
    quiet = io.StringIO()
    with contextlib.redirect_stdout(quiet), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        objective = supervised_objective() if config == "objective" else None
        _model(task=config != "default").train(params=params, callbacks=[_Clock()], objective=objective)
    return min(clock.per_epoch)


def measure(repeats: int) -> dict[str, float]:
    """The lowest step cost, in seconds, of the plain loop (``"raw"``) and of
    each NNx configuration over ``repeats`` interleaved runs."""
    data = _data()
    runs: dict[str, Callable[[], float]] = {
        "raw": lambda: _raw_step_cost(data),
        **{config: (lambda config=config: _nnx_step_cost(data, config)) for config in CONFIGS},
    }
    best = dict.fromkeys(runs, float("inf"))
    for _ in range(repeats):  # interleaved, so a busy machine slows every configuration alike
        for name, run in runs.items():
            best[name] = min(best[name], run())
    return best


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Measure NNx's per-step training overhead against a plain PyTorch loop."
    )
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS, help="interleaved runs per configuration")
    parser.add_argument(
        "--max-ratio", type=float, default=DEFAULT_MAX_RATIO, help="fail above this NNx / plain-loop step cost"
    )
    parser.add_argument("--output", default=None, help="also write the JSON report to this file")
    args = parser.parse_args(argv)
    if args.repeats < 1 or args.max_ratio <= 0:
        parser.error("--repeats must be at least 1 and --max-ratio positive")
    os.environ["NNX_TQDM_DISABLE"] = "1"
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as workdir:  # the runs NNx writes
        previous = os.getcwd()
        os.chdir(workdir)
        try:
            best = measure(args.repeats)
        finally:
            os.chdir(previous)
    ratios = {name: best[name] / best["raw"] for name in CONFIGS}
    report = {
        "torch": torch.__version__,
        "python": platform.python_version(),
        "threads": torch.get_num_threads(),
        "steps_per_epoch": STEPS,
        "epochs": EPOCHS,
        "repeats": args.repeats,
        "max_ratio": args.max_ratio,
        "step_cpu_us": {name: round(seconds * 1e6, 1) for name, seconds in best.items()},
        "ratio": {name: round(value, 3) for name, value in ratios.items()},
        "passed": all(value <= args.max_ratio for value in ratios.values()),
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
