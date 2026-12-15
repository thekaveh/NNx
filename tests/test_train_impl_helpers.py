"""FEAT-079: the helpers extracted from NNModel._train_impl."""

from types import SimpleNamespace

import pytest

from nnx.nn.nn_model import NNModel, _ReportUpdate, _stop_at_update, _UpdateAnnouncer


def test_the_announcer_counts_and_holds_a_listener_error_only_under_ddp_listening():
    calls = []

    def failing(ctx):
        calls.append("failing")
        raise RuntimeError("listener")

    ctx = SimpleNamespace(committed_updates=0, update_listeners=[failing, lambda ctx: calls.append("next")])
    announcer = _UpdateAnnouncer(ctx, [])
    with pytest.raises(RuntimeError, match="listener"):
        announcer()
    announcer.ddp_listening = True
    announcer()
    assert ctx.committed_updates == 2 and [str(e) for e in announcer.errors] == ["listener"]
    assert calls == ["failing", "failing"]  # the held error stops the round


def test_the_reporter_closes_the_window_reports_and_announces():
    events = []
    window = SimpleNamespace(close=lambda: events.append("close"))
    ctx = SimpleNamespace(committed_updates=0, update_listeners=[lambda ctx: events.append("announce")])
    reporter = _ReportUpdate(
        lambda *names: events.append("clock"), window, ctx, _UpdateAnnouncer(ctx, []), hooked=False
    )
    reporter()
    reporter.skip_window()
    assert events == ["close", "clock", "announce"]
    assert ctx.committed_updates == 1 and reporter.skipped_windows == 1


def test_a_hooked_reporter_delivers_the_update_event_before_the_clock_steps():
    events = []

    class Hooked:
        def on_optimizer_update(self, ctx, event):
            events.append(("hook", event.update_idx, event.batch_idx, event.microbatches))

    ctx = SimpleNamespace(committed_updates=0, update_listeners=[], update_count=None)
    window = SimpleNamespace(close=lambda: None)
    reporter = _ReportUpdate(
        lambda *names: events.append("clock"), window, ctx, _UpdateAnnouncer(ctx, [Hooked()]), hooked=True
    )
    reporter.at(0, 0)
    reporter.skip_window()
    reporter.at(0, 1)
    reporter.at(0, 2)
    reporter()
    assert events == [("hook", 1, 2, 2), "clock"] and ctx.update_count == 1 and ctx.committed_updates == 1


@pytest.mark.parametrize(("is_last_batch", "discard", "should_stop"), [(True, False, True), (False, True, False)])
def test_a_stop_at_an_update_commits_on_the_last_batch_and_discards_before_it(is_last_batch, discard, should_stop):
    ctx = SimpleNamespace(stop_at_update=True, should_stop=False)
    announcer = _UpdateAnnouncer(ctx, [])
    assert _stop_at_update(ctx, None, announcer, idx_epoch=0, is_last_batch=is_last_batch) is discard
    assert ctx.should_stop is should_stop


def test_train_impl_defines_no_class_or_announcer_per_call():
    import ast
    import inspect
    import textwrap

    tree = ast.parse(textwrap.dedent(inspect.getsource(NNModel._train_impl)))
    nested = [node.name for node in ast.walk(tree) if isinstance(node, (ast.ClassDef, ast.FunctionDef))][1:]
    assert nested == ["_plan_clock"]
