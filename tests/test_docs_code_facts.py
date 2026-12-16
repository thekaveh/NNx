"""FIX-202: the pages that list Callback hooks and objective factories agree
with the code, and the docs build refuses a page that drifts."""

from __future__ import annotations

import pytest

from tests._repo_files import repo_file

# Repository-only: the sdist ships tests/ but not scripts/ or docs/.
repo_file("scripts", "docs", "check_code_facts.py")

import scripts.docs.build_docs as build_docs  # noqa: E402
import scripts.docs.check_code_facts as code_facts  # noqa: E402


def test_the_pages_name_every_callback_hook_and_objective_factory():
    assert code_facts.problems() == []


def test_the_callback_has_the_six_hooks_the_pages_name():
    assert code_facts.callback_hooks() == [
        "on_train_begin",
        "on_epoch_begin",
        "on_epoch_end",
        "on_batch_end",
        "on_train_end",
        "on_optimizer_update",
    ]


def test_brace_groups_expand_to_every_hook_they_name():
    text = "`Callback.on_{train,epoch}_{begin,end}`, `on_batch_end` and `on_optimizer_update`; Lightning's `on_*`"
    assert code_facts.hooks_named(text) == {
        "on_train_begin",
        "on_train_end",
        "on_epoch_begin",
        "on_epoch_end",
        "on_batch_end",
        "on_optimizer_update",
    }


def test_a_new_hook_is_reported_on_every_page_that_lists_them(monkeypatch):
    hooks = [*code_facts.callback_hooks(), "on_validation_end"]
    monkeypatch.setattr(code_facts, "callback_hooks", lambda: hooks)
    found = code_facts.problems()
    assert any(p.startswith("docs/comparison.md 'Callback bus' row names") for p in found)
    assert "docs/comparison.md 'Callback bus' row does not state '— 7 hooks'" in found
    assert any(p.startswith("docs/capabilities.md '- **Callbacks.**' names") for p in found)
    assert any(p.startswith("docs/concepts.md '6. **Callback bus**' names") for p in found)
    assert any(p.startswith("docs/architecture.html 'Callback Bus  •' names") for p in found)
    assert len(found) == 5


def test_a_new_objective_factory_is_reported(monkeypatch):
    factories = [*code_facts.objective_factories(), "new_objective"]
    monkeypatch.setattr(code_facts, "objective_factories", lambda: factories)
    (found,) = code_facts.problems()
    assert found.startswith("docs/capabilities.md '- **Objectives.**' names")
    assert "new_objective" in found


def test_the_docs_build_refuses_a_stale_page_before_rendering(monkeypatch):
    monkeypatch.setattr(code_facts, "problems", lambda: ["docs/comparison.md 'Callback bus' row is stale"])

    def unreachable(*, check: bool = False) -> None:
        raise AssertionError("the code-facts check runs first")

    monkeypatch.setattr(build_docs, "build_api_reference", unreachable)
    with pytest.raises(SystemExit, match="'Callback bus' row is stale"):
        build_docs.build(check=True)
