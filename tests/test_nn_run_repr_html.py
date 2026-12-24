"""Tests for ``NNRun._repr_html_`` — Jupyter rich-display."""

from __future__ import annotations

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from nnx import (
    Activations,
    Devices,
    Losses,
    Nets,
    NNModel,
    NNModelParams,
    NNOptimParams,
    NNParams,
    NNSchedulerParams,
    NNTrainParams,
    Optims,
)


def _tiny_run(tmp_path):
    """Train a tiny FFN for 2 epochs; return the resulting NNRun."""
    X = torch.randn(16, 4)
    y = torch.randint(0, 3, (16,))
    loader = DataLoader(TensorDataset(X, y), batch_size=8)

    model = NNModel(
        net_params=NNParams(
            input_dim=4,
            output_dim=3,
            hidden_dims=[8],
            dropout_prob=0.0,
            activation=Activations.RELU,
        ),
        params=NNModelParams(
            net=Nets.FEED_FWD,
            device=Devices.CPU,
            loss=Losses.CROSS_ENTROPY,
        ),
    )
    return model.train(
        params=NNTrainParams(
            n_epochs=2,
            train_loader=loader,
            optim=NNOptimParams(
                name=Optims.ADAM,
                max_lr=1e-2,
                momentum=(0.9, 0.999),
                weight_decay=0.0,
            ),
            scheduler=NNSchedulerParams(
                min_lr=1e-7,
                factor=0.5,
                patience=1,
                cooldown=1,
                threshold=1e-3,
            ),
        ),
    )


def test_repr_html_returns_html_string(tmp_path, monkeypatch):
    """_repr_html_ returns a non-empty str containing well-formed HTML markers."""
    monkeypatch.chdir(tmp_path)
    run = _tiny_run(tmp_path)
    html = run._repr_html_()
    assert isinstance(html, str)
    assert len(html) > 0
    # Outer container.
    assert html.startswith("<div")


def test_repr_html_contains_config_table(tmp_path, monkeypatch):
    """The HTML includes a <table> showing config values."""
    monkeypatch.chdir(tmp_path)
    run = _tiny_run(tmp_path)
    html = run._repr_html_()
    assert "<table" in html
    # The run.id is the canonical primary identifier; it must appear.
    assert run.id in html


def test_repr_html_contains_metric_chart(tmp_path, monkeypatch):
    """The HTML includes a Plotly chart container."""
    monkeypatch.chdir(tmp_path)
    run = _tiny_run(tmp_path)
    html = run._repr_html_()
    # Plotly's to_html emits a div with class="plotly-graph-div" or
    # an embedded <script>. Either marker is sufficient evidence.
    assert "plotly" in html.lower() or "<script" in html


def test_metric_chart_keeps_its_legend_off_the_error_axis(tmp_path, monkeypatch):
    """Plotly's default legend sits where the right-hand Error axis draws its
    tick numbers and title. The chart lays the legend out in a row pinned to the
    bottom of the figure, so it covers no axis at any width."""
    go = pytest.importorskip("plotly.graph_objects")
    monkeypatch.chdir(tmp_path)
    figures = []
    to_html = go.Figure.to_html
    monkeypatch.setattr(go.Figure, "to_html", lambda self, **kw: figures.append(self) or to_html(self, **kw))
    _tiny_run(tmp_path)._repr_html_()
    (figure,) = figures
    assert figure.layout.yaxis2.side == "right"
    legend = figure.layout.legend
    assert (legend.orientation, legend.yref, legend.yanchor, legend.y) == ("h", "container", "bottom", 0)


def test_repr_html_handles_run_without_idps(tmp_path):
    """When idps is None, _repr_html_ still returns a valid string — just
    the config table, no metric chart."""
    from nnx.nn.params.nn_optim_params import NNOptimParams as _NNOptimParams
    from nnx.nn.params.nn_run import NNRun
    from nnx.nn.params.nn_scheduler_params import NNSchedulerParams as _NNSchedulerParams

    run = NNRun(
        net=NNParams(
            input_dim=4,
            output_dim=3,
            hidden_dims=[8],
            dropout_prob=0.0,
            activation=Activations.RELU,
        ),
        model=NNModelParams(
            net=Nets.FEED_FWD,
            device=Devices.CPU,
            loss=Losses.CROSS_ENTROPY,
        ),
        train=NNTrainParams(
            n_epochs=1,
            train_loader=DataLoader(TensorDataset(torch.randn(8, 4), torch.randint(0, 3, (8,)))),
            optim=_NNOptimParams(name=Optims.ADAM, max_lr=1e-2, momentum=(0.9, 0.999), weight_decay=0.0),
            scheduler=_NNSchedulerParams(min_lr=1e-7, factor=0.5, patience=1, cooldown=1, threshold=1e-3),
        ),
    )
    html = run._repr_html_()
    assert isinstance(html, str)
    assert "<table" in html


def test_repr_html_handles_run_with_empty_idps():
    """`idps=[]` (empty list, distinct from None) hits the same gated
    no-chart branch as `idps=None` and returns valid HTML with the
    config table only.

    Documents the truthy-check fallback in `_repr_html_` — empty lists
    are falsy and so collapse to the same path.
    """
    from nnx.nn.params.nn_optim_params import NNOptimParams as _NNOptimParams
    from nnx.nn.params.nn_run import NNRun
    from nnx.nn.params.nn_scheduler_params import NNSchedulerParams as _NNSchedulerParams

    run = NNRun(
        net=NNParams(
            input_dim=4,
            output_dim=3,
            hidden_dims=[8],
            dropout_prob=0.0,
            activation=Activations.RELU,
        ),
        model=NNModelParams(
            net=Nets.FEED_FWD,
            device=Devices.CPU,
            loss=Losses.CROSS_ENTROPY,
        ),
        train=NNTrainParams(
            n_epochs=1,
            train_loader=DataLoader(TensorDataset(torch.randn(8, 4), torch.randint(0, 3, (8,)))),
            optim=_NNOptimParams(name=Optims.ADAM, max_lr=1e-2, momentum=(0.9, 0.999), weight_decay=0.0),
            scheduler=_NNSchedulerParams(min_lr=1e-7, factor=0.5, patience=1, cooldown=1, threshold=1e-3),
        ),
    )
    # Explicit empty list — same falsy behavior as None.
    run = run.with_idps([])
    html = run._repr_html_()
    assert isinstance(html, str)
    assert "<table" in html
    # Chart absent because idps is empty.
    assert "plotly" not in html.lower()


def test_str_and_repr_html_name_a_registered_factory_without_running_it():
    """FEAT-013: a run whose optimizer is a registered factory is displayed
    by the factory's id@version — no fabricated `momentum` / `name`
    fields — and displaying it needs neither the factory registered nor
    any factory code (the spec is plain data)."""
    from nnx import NNOptimFactoryParams, NNRun, OptimizerFactorySpec, registered_optimizer_factories

    spec = OptimizerFactorySpec(id="tests.display_only", version=3, config={"momentum": 0.9})
    assert ("tests.display_only", 3) not in registered_optimizer_factories()
    run = NNRun(
        net=NNParams(input_dim=4, output_dim=3, hidden_dims=[8], dropout_prob=0.0, activation=Activations.RELU),
        model=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
        train=NNTrainParams(n_epochs=1, optim=NNOptimFactoryParams(factory=spec, max_lr=0.05, weight_decay=1e-4)),
    )
    text = str(run)
    assert "optimizer=tests.display_only@v3 {'momentum': 0.9}" in text and "max_lr=0.05" in text
    # The config is the factory's own; no fabricated `momentum=` / `name=` field.
    assert ", momentum=" not in text and "name=" not in text
    html = run._repr_html_()
    # Escaped like every cell: the config is user data.
    assert "registered factory tests.display_only@v3 {&#x27;momentum&#x27;: 0.9} (max_lr=0.05)" in html


def test_repr_html_escapes_a_factory_config_as_data():
    """A shared run.yaml's factory config renders as text, never markup."""
    from nnx import NNOptimFactoryParams, NNRun, OptimizerFactorySpec

    spec = OptimizerFactorySpec(id="tests.markup", version=1, config={"note": "<img src=x onerror=alert(1)>"})
    run = NNRun(
        net=NNParams(input_dim=4, output_dim=3, hidden_dims=[8], dropout_prob=0.0, activation=Activations.RELU),
        model=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
        train=NNTrainParams(n_epochs=1, optim=NNOptimFactoryParams(factory=spec, max_lr=0.05)),
    )
    html = run._repr_html_()
    assert "<img" not in html and "&lt;img src=x onerror=alert(1)&gt;" in html


def test_str_and_repr_html_name_adamw():
    from nnx import NNRun

    run = NNRun(
        net=NNParams(input_dim=4, output_dim=3, hidden_dims=[8], dropout_prob=0.0, activation=Activations.RELU),
        model=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
        train=NNTrainParams(
            n_epochs=1,
            optim=NNOptimParams(name=Optims.ADAMW, max_lr=1e-3, momentum=(0.9, 0.999), weight_decay=0.01),
        ),
    )
    assert "momentum=(0.9, 0.999)" in str(run)
    assert "adamw (max_lr=0.001)" in run._repr_html_()
