"""NNx's warning helper (FEAT-082): warnings attributed to the first caller
outside nnx. Standard library only, so any module imports it at module top.
Internal; not part of the public API."""

from __future__ import annotations

import sys
import warnings


def _warn_at_user_frame(
    message: str,
    category: type[Warning] = RuntimeWarning,
    *,
    once_per_location: bool = False,
    skip: tuple[str, ...] = ("nnx",),
) -> None:
    """Emit a warning (``RuntimeWarning`` by default) attributed to the first
    caller outside nnx.

    ``warnings.warn(stacklevel=...)`` would point at a fixed line inside the
    training loop, and Python's default filter shows a given message from a
    given location only once per process — so a second ``train()`` call in
    the same notebook would be silent. A fresh registry per call keeps user
    filters (``ignore`` / ``error`` / ``once``) authoritative while callers
    bound the volume themselves (``EarlyStopping`` reports once per run).
    ``once_per_location`` uses that caller's registry instead, as
    ``warnings.warn`` does, so the default filter shows a warning once per
    user call site. ``skip`` names the top-level packages whose frames are
    passed over (``nnx`` by default); a warning raised under another
    library's entry point passes that library too, as ``("nnx",
    "huggingface_hub")`` for ``from_pretrained``.
    """
    frame = sys._getframe(1)
    while frame.f_back is not None and str(frame.f_globals.get("__name__", "")).split(".")[0] in skip:
        frame = frame.f_back
    filename, lineno = frame.f_code.co_filename, frame.f_lineno
    module = frame.f_globals.get("__name__")
    registry = frame.f_globals.setdefault("__warningregistry__", {}) if once_per_location else None
    # A script's __main__ has no __spec__: passing its globals would make
    # linecache warn (DeprecationWarning, an error under -W error) before ours.
    module_globals = frame.f_globals if frame.f_globals.get("__spec__") is not None else None
    try:
        warnings.warn_explicit(
            message, category, filename, lineno, module=module, registry=registry, module_globals=module_globals
        )
    except (ImportError, ValueError):
        # A REPL / ``-c`` / notebook ``__main__`` has no loader to read its
        # source from, and CPython raises while looking it up (before any
        # filter runs): warn without the source line rather than crash.
        warnings.warn_explicit(message, category, filename, lineno, module=module, registry=registry)


def _warn_while_failing(message: str, category: type[Warning] = RuntimeWarning) -> None:
    """Warn as :func:`_warn_at_user_frame` does while another error is already
    propagating. If a warnings filter turns the warning into an exception
    (``-W error``), that exception is dropped, so it never replaces the error
    being raised (#507)."""
    try:
        _warn_at_user_frame(message, category)
    except Exception:
        pass
