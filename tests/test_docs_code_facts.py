"""FIX-202: the pages that list Callback hooks and objective factories agree
with the code, and the docs build refuses a page that drifts. FIX-236 adds the
precisions ``train(compile=...)`` accepts and the abstention policy kinds."""

from __future__ import annotations

import re
import tomllib

import pytest

from tests._repo_files import repo_file

# Repository-only: the sdist ships tests/ but not scripts/ or docs/.
repo_file("scripts", "docs", "check_code_facts.py")

import nnx  # noqa: E402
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
    assert any(p.startswith("README.md '4. The **Callback bus**' names") for p in found)
    assert any(p.startswith("docs/architecture.html 'Callback Bus  •' names") for p in found)
    assert len(found) == 6


def test_a_new_objective_factory_is_reported(monkeypatch):
    factories = [*code_facts.objective_factories(), "new_objective"]
    monkeypatch.setattr(code_facts, "objective_factories", lambda: factories)
    (found,) = code_facts.problems()
    assert found.startswith("docs/capabilities.md '- **Objectives.**' names")
    assert "new_objective" in found


def test_every_extra_has_a_ledger_row():
    """FIX-239: docs/external-contracts.md records the packages of every optional extra. ``mlflow`` and
    ``flow-ot`` shipped without a row; this names any extra the ledger leaves out."""
    extras = tomllib.loads(repo_file("pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    ledger = repo_file("docs", "external-contracts.md").read_text(encoding="utf-8").replace("_", "-").lower()
    missing = []
    for extra, requirements in extras.items():
        if extra in ("domains", "docs"):  # the aggregate of three extras that have rows; the docs build's tooling
            continue
        names = [re.split(r"[^A-Za-z0-9._-]", requirement, maxsplit=1)[0] for requirement in requirements]
        if not any(f"`{name.replace('_', '-').lower()}" in ledger for name in names):
            missing.append(extra)
    assert missing == []


def test_the_ledger_and_concepts_name_the_interop_bridges():
    """The Hugging Face bridges and the ``llama`` GGUF label shipped without
    a ledger row or a word in Concepts §15 and §16."""
    ledger = repo_file("docs", "external-contracts.md").read_text(encoding="utf-8")
    for name in ("LlamaForCausalLM", "tests/test_interop_hf_llama.py", "from_hf_dataset", "tests/test_hf_datasets.py"):
        assert name in ledger, name
    concepts = repo_file("docs", "concepts.md").read_text(encoding="utf-8")
    language_models = concepts[concepts.index("\n## 15. ") : concepts.index("\n## 16. ")]
    assert 'architecture="llama"' in language_models and "write_hf_llama" in language_models
    catalog = concepts[concepts.index("\n## 16. ") : concepts.index("\n## 17. ")]
    for name in (name for name in nnx.interop.__all__ if name.islower()):
        assert f"`{name}`" in catalog, name


def test_the_concepts_paradigm_index_names_every_objective_and_step_factory():
    concepts = repo_file("docs", "concepts.md").read_text(encoding="utf-8")
    index = concepts[concepts.index("\n## 10. ") : concepts.index("\n## 11. ")]
    entries = [name for name in nnx.paradigms.__all__ if name.endswith(("_objective", "_train_step_factory"))]
    assert len(entries) > 10
    assert [name for name in entries if name not in index] == []


def test_the_docs_build_refuses_a_stale_page_before_rendering(monkeypatch):
    monkeypatch.setattr(code_facts, "problems", lambda: ["docs/comparison.md 'Callback bus' row is stale"])

    def unreachable(*, check: bool = False) -> None:
        raise AssertionError("the code-facts check runs first")

    monkeypatch.setattr(build_docs, "build_api_reference", unreachable)
    with pytest.raises(SystemExit, match="'Callback bus' row is stale"):
        build_docs.build(check=True)


def test_the_compile_docs_name_bf16_and_objectives():
    """FIX-236: train(compile=...) takes BF16 and objectives (FEAT-152); three texts still said it refused them."""
    import nnx.compilation
    from nnx import NNModel

    doc = NNModel.train.__doc__
    entry = doc[doc.index("compile: Optional") : doc.index("distributed: Optional")]
    assert "BF16" in entry
    assert "``objective``, a graph" not in entry
    assert "FP32 training forward" not in nnx.compilation.__doc__.splitlines()[0]
    assert "reduced precision or\ntopology" not in code_facts._page("docs/comparison.md")


def test_the_compile_precisions_are_the_ones_the_scope_check_accepts():
    assert code_facts.compile_precisions() == ["fp32", "bf16"]


def test_a_new_compile_precision_is_reported_in_every_passage_that_states_the_scope(monkeypatch):
    monkeypatch.setattr(code_facts, "compile_precisions", lambda: ["fp32", "bf16", "fp8"])
    found = code_facts.problems()
    assert found == [
        f"{where} does not name FP8, which train(compile=...) accepts"
        for where in (
            "docs/capabilities.md '- **Opt-in compilation.**'",
            "docs/comparison.md '| `torch.compile` |'",
            "docs/comparison.md '`torch.compile` is opt-in'",
            "docs/concepts.md '- **Scope.** Compilation requires'",
            "scripts/docs/api_reference_catalog.txt '`train(compile=...)` compiles'",
            "NNModel.train's docstring, the compile entry,",
            "nnx.compilation's docstring, the first line,",
        )
    ]


def test_a_compile_passage_that_refuses_reduced_precision_is_reported(monkeypatch):
    page = code_facts._page

    def stale(relative: str) -> str:
        return page(relative).replace("custom steps, FP16 or", "custom steps, reduced precision or")

    monkeypatch.setattr(code_facts, "_page", stale)
    assert code_facts.problems() == [
        "docs/comparison.md '`torch.compile` is opt-in' says 'reduced precision' is refused, "
        "but train(compile=...) accepts bf16"
    ]


def test_every_policy_kind_is_named_in_the_abstention_bullet():
    from nnx.abstention import POLICY_KINDS

    bullet = code_facts._bullet(code_facts._page("docs/capabilities.md"), "- **Abstention.**")
    assert bullet is not None
    said = " ".join(bullet.split())
    assert set(code_facts.POLICY_PHRASES) == set(POLICY_KINDS)
    assert [kind for kind in POLICY_KINDS if code_facts.POLICY_PHRASES[kind] not in said] == []


def test_a_new_policy_kind_is_reported(monkeypatch):
    monkeypatch.setattr(code_facts, "policy_kinds", lambda: ["max_probability", "margin", "set_size", "entropy"])
    assert code_facts.problems() == [
        "scripts/docs/check_code_facts.py POLICY_PHRASES has no phrase for the abstention policy kind 'entropy'"
    ]
