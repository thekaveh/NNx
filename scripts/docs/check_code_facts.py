"""Check the code facts that the long-form documentation pages state.

The projection checks compare README, the docs home and the PyPI page with
each other, not with the code, so a page that lists hooks or objectives
drifts when the code grows (FIX-202). This check reads both:

- every hook of ``nnx.Callback`` (a method whose name starts with ``on_``) is
  named in the "Callback bus" row of docs/comparison.md, the "Callbacks"
  bullet of docs/capabilities.md, the "Callback bus" lines of
  docs/concepts.md and README.md and the "Callback Bus" label of
  docs/architecture.html, and the comparison row states their number
  (``— 6 hooks``);
- every ``*_objective`` factory in ``nnx.__all__`` is named in the
  "Objectives" bullet of docs/capabilities.md, and that bullet names no other;
- every precision ``train(compile=...)`` accepts (``_COMPILE_PRECISIONS`` in
  ``nnx.nn.nn_model``, which ``_compile_session`` checks) is named, in upper
  case, in each passage that states compile='s scope: the "Opt-in
  compilation" bullet of docs/capabilities.md, the ``torch.compile`` row and
  paragraph of docs/comparison.md, the "Scope" bullet of docs/concepts.md
  §28, the line of scripts/docs/api_reference_catalog.txt, the ``compile``
  entry of ``NNModel.train``'s docstring and the first line of
  ``nnx.compilation``'s docstring; and none of them says "reduced precision"
  while a precision other than FP32 is accepted (FIX-236);
- every policy kind of ``nnx.abstention`` (``POLICY_KINDS``) is named, by its
  phrase in ``POLICY_PHRASES``, in the "Abstention" bullet of
  docs/capabilities.md (FIX-236).

``python -m scripts.docs.check_code_facts`` prints the facts the pages must
state; ``--check`` exits non-zero, naming each passage that disagrees.
"""

from __future__ import annotations

import argparse
import inspect
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_BRACES = re.compile(r"\{([^{}]*)\}")
_TOKEN = re.compile(r"[\w{},]+")
_HOOK = re.compile(r"\bon_[a-z_]+")
_OBJECTIVE = re.compile(r"`(\w+_objective)`")
POLICY_PHRASES = {"max_probability": "probability", "margin": "margin", "set_size": "conformal set"}
"""The words the "Abstention" bullet of docs/capabilities.md uses for each policy kind of ``nnx.abstention``."""


def callback_hooks() -> list[str]:
    """The hooks of ``nnx.Callback`` in definition order: its methods whose names start with ``on_``."""
    from nnx import Callback

    return [name for name, value in vars(Callback).items() if name.startswith("on_") and inspect.isfunction(value)]


def objective_factories() -> list[str]:
    """The ``*_objective`` factories ``nnx`` exports, in ``nnx.__all__`` order."""
    import nnx

    return [name for name in nnx.__all__ if name.endswith("_objective")]


def compile_precisions() -> list[str]:
    """The effective precisions a ``train(compile=...)`` fit accepts, as ``_compile_session`` checks them."""
    from nnx.nn.nn_model import _COMPILE_PRECISIONS

    return list(_COMPILE_PRECISIONS)


def policy_kinds() -> list[str]:
    """The abstention policy kinds, in ``nnx.abstention.POLICY_KINDS`` order."""
    from nnx.abstention import POLICY_KINDS

    return list(POLICY_KINDS)


def _expand_braces(token: str) -> list[str]:
    """``token`` with each ``{a,b}`` group expanded as a shell expands braces:
    ``on_{train,epoch}_{begin,end}`` gives four names."""
    match = _BRACES.search(token)
    if match is None:
        return [token]
    head, tail = token[: match.start()], token[match.end() :]
    return [name for option in match.group(1).split(",") for name in _expand_braces(head + option + tail)]


def hooks_named(text: str) -> set[str]:
    """The ``on_*`` names ``text`` mentions, brace groups expanded."""
    return {hook for token in _TOKEN.findall(text) for name in _expand_braces(token) for hook in _HOOK.findall(name)}


def _bullet(text: str, opening: str) -> str | None:
    """The top-level list item that starts with ``opening``, up to the next
    item or blank line; ``None`` when no line starts with it."""
    lines = text.splitlines()
    for start, line in enumerate(lines):
        if line.startswith(opening):
            end = start + 1
            while end < len(lines) and lines[end].strip() and not lines[end].startswith("- "):
                end += 1
            return "\n".join(lines[start:end])
    return None


def _line(text: str, opening: str) -> str | None:
    """The first line that starts with ``opening``; ``None`` when there is none."""
    return next((line for line in text.splitlines() if line.startswith(opening)), None)


def _label(text: str, marker: str) -> str | None:
    """The first line that contains ``marker``; ``None`` when there is none."""
    return next((line for line in text.splitlines() if marker in line), None)


def _page(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def _doc_entry(doc: str, name: str) -> str | None:
    """The ``name:`` entry of a docstring's ``Args:`` section, with its more deeply indented
    lines; ``None`` when there is none."""
    lines = doc.splitlines()
    for start, line in enumerate(lines):
        if line.strip().startswith(f"{name}: "):
            indent = len(line) - len(line.lstrip())
            end = start + 1
            while end < len(lines) and (not lines[end].strip() or len(lines[end]) - len(lines[end].lstrip()) > indent):
                end += 1
            return "\n".join(lines[start:end])
    return None


def _compile_passages() -> list[tuple[str, str | None]]:
    """Each text that states compile='s scope, as ``(where, passage)``; the passage is ``None`` when it is missing."""
    import nnx.compilation
    from nnx import NNModel

    passages: list[tuple[str, str | None]] = [
        (f"{relative} {opening!r}", find(_page(relative), opening))
        for relative, opening, find in (
            ("docs/capabilities.md", "- **Opt-in compilation.**", _bullet),
            ("docs/comparison.md", "| `torch.compile` |", _line),
            ("docs/comparison.md", "`torch.compile` is opt-in", _bullet),
            ("docs/concepts.md", "- **Scope.** Compilation requires", _bullet),
            ("scripts/docs/api_reference_catalog.txt", "`train(compile=...)` compiles", _line),
        )
    ]
    passages.append(
        ("NNModel.train's docstring, the compile entry,", _doc_entry(NNModel.train.__doc__ or "", "compile"))
    )
    passages.append(
        ("nnx.compilation's docstring, the first line,", next(iter((nnx.compilation.__doc__ or "").splitlines()), None))
    )
    return passages


def problems() -> list[str]:
    """Every passage whose hooks, objectives, compile precisions or abstention policy kinds
    disagree with the code, one message each."""
    hooks = callback_hooks()
    expected = set(hooks)
    listed = ", ".join(hooks)
    found: list[str] = []

    row = _line(_page("docs/comparison.md"), "| Callback bus |")
    if row is None:
        found.append("docs/comparison.md has no '| Callback bus |' row")
    else:
        nnx_cell = row.split("|")[2]
        if hooks_named(nnx_cell) != expected:
            found.append(f"docs/comparison.md 'Callback bus' row names {sorted(hooks_named(nnx_cell))}, not {listed}")
        if f"— {len(hooks)} hooks" not in nnx_cell:
            found.append(f"docs/comparison.md 'Callback bus' row does not state '— {len(hooks)} hooks'")

    for relative, opening, find in (
        ("docs/capabilities.md", "- **Callbacks.**", _bullet),
        ("docs/concepts.md", "6. **Callback bus**", _line),
        ("README.md", "4. The **Callback bus**", _line),
        ("docs/architecture.html", "Callback Bus  •", _label),
    ):
        passage = find(_page(relative), opening)
        if passage is None:
            found.append(f"{relative} has no passage with {opening!r}")
        elif hooks_named(passage) != expected:
            found.append(f"{relative} {opening!r} names {sorted(hooks_named(passage))}, not {listed}")

    factories = objective_factories()
    bullet = _bullet(_page("docs/capabilities.md"), "- **Objectives.**")
    if bullet is None:
        found.append("docs/capabilities.md has no passage starting '- **Objectives.**'")
    elif set(_OBJECTIVE.findall(bullet)) != set(factories):
        found.append(
            f"docs/capabilities.md '- **Objectives.**' names {sorted(set(_OBJECTIVE.findall(bullet)))}, "
            f"not nnx.__all__'s {', '.join(factories)}"
        )

    precisions = compile_precisions()
    reduced = [precision for precision in precisions if precision != "fp32"]
    for where, passage in _compile_passages():
        if passage is None:
            found.append(f"{where} is missing")
            continue
        said = " ".join(passage.split())
        missing = [precision.upper() for precision in precisions if precision.upper() not in said]
        if missing:
            found.append(f"{where} does not name {', '.join(missing)}, which train(compile=...) accepts")
        if reduced and "reduced precision" in said:
            found.append(
                f"{where} says 'reduced precision' is refused, but train(compile=...) accepts {', '.join(reduced)}"
            )

    bullet = _bullet(_page("docs/capabilities.md"), "- **Abstention.**")
    if bullet is None:
        found.append("docs/capabilities.md has no passage starting '- **Abstention.**'")
    else:
        said = " ".join(bullet.split())
        for kind in policy_kinds():
            phrase = POLICY_PHRASES.get(kind)
            if phrase is None:
                found.append(
                    f"scripts/docs/check_code_facts.py POLICY_PHRASES has no phrase for the abstention policy kind {kind!r}"
                )
            elif phrase not in said:
                found.append(f"docs/capabilities.md '- **Abstention.**' does not say {phrase!r} (policy kind {kind!r})")
    return found


def check() -> None:
    """Exit non-zero when a page disagrees with the code."""
    found = problems()
    if found:
        raise SystemExit(
            "documentation states stale code facts; run python -m scripts.docs.check_code_facts to print them:\n- "
            + "\n- ".join(found)
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check()
        return
    hooks = callback_hooks()
    factories = objective_factories()
    print(f"nnx.Callback hooks ({len(hooks)}): {', '.join(hooks)}")
    print(f"objective factories in nnx.__all__ ({len(factories)}): {', '.join(factories)}")
    precisions = compile_precisions()
    kinds = policy_kinds()
    print(f"train(compile=...) precisions ({len(precisions)}): {', '.join(precisions)}")
    print(f"abstention policy kinds ({len(kinds)}): {', '.join(kinds)}")


if __name__ == "__main__":
    main()
