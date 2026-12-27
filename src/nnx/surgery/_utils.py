"""Internal helpers for module-path resolution.

The surgery primitives all need to look up a submodule by its dotted
name (as produced by :meth:`torch.nn.Module.named_modules`) and write
a replacement module back in the same slot. Names can contain mixed
attribute / index segments (e.g., ``"layers.0"``) because
:class:`nn.ModuleList` exposes integer-string keys.
"""

from __future__ import annotations

from typing import Any, cast

from torch import nn

from .._reparameterization import legacy_reparameterizations


def get_module(root: nn.Module, dotted: str) -> nn.Module:
    """Return the submodule of ``root`` named by ``dotted``.

    Raises:
        KeyError: if no submodule is named ``dotted``. The message
            matches the wording in the surgery primitives'
            user-facing errors.
    """
    # `get_submodule` walks the dotted path correctly across both
    # named-attribute children (``layers``) and indexed children
    # (``layers.0``), so we delegate to it for the lookup itself.
    try:
        return root.get_submodule(dotted)
    except AttributeError as e:
        # PyTorch raises AttributeError on miss; surface as KeyError
        # so callers can distinguish "not found" from real type errors.
        raise KeyError(f"no module named {dotted!r} in model") from e


def set_module(root: nn.Module, dotted: str, new_mod: nn.Module) -> None:
    """Place ``new_mod`` at the slot named by ``dotted`` under ``root``.

    Handles both attribute-named children and index-named children of
    :class:`nn.Sequential` / :class:`nn.ModuleList` / :class:`nn.ModuleDict`.
    """
    if not dotted:
        raise ValueError("set_module requires a non-empty dotted path")
    parts = dotted.split(".")
    parent: nn.Module = root
    for p in parts[:-1]:
        parent = _step_into(parent, p)
    last = parts[-1]
    _assign(parent, last, new_mod)


def _step_into(parent: nn.Module, key: str) -> nn.Module:
    """Index one step down a dotted module path.

    A registered key is addressed *exactly* (the same slot
    ``get_submodule`` resolves) — after a named insertion (FIX-018) a
    retained numeric key such as ``"1"`` may no longer sit at position
    1, so positional ``parent[int(key)]`` is only a fallback for a
    numeric key that is not a registered name.
    """
    registered = parent._modules.get(key)
    if registered is not None:
        return registered
    if key.isdigit() and isinstance(parent, (nn.Sequential, nn.ModuleList)):
        return parent[int(key)]
    return getattr(parent, key)


def _assign(parent: nn.Module, key: str, new_mod: nn.Module) -> None:
    """Write ``new_mod`` into ``parent`` at ``key`` — the registered slot
    when ``key`` is a registered name (``Module.__setattr__`` keeps the
    slot's position), else a positional index for a numeric key."""
    if key in parent._modules:
        setattr(parent, key, new_mod)
        return
    if key.isdigit() and isinstance(parent, (nn.Sequential, nn.ModuleList)):
        parent[int(key)] = new_mod
        return
    if isinstance(parent, nn.ModuleDict):
        parent[key] = new_mod
        return
    setattr(parent, key, new_mod)


def copy_param_roles(src: nn.Module, dst: nn.Module) -> None:
    """Give ``dst``'s parameters the ``requires_grad`` flags of ``src``'s
    same-named parameters and ``dst`` the train/eval mode of ``src``
    (FIX-016).

    Surgery rebuilds existing layers with freshly constructed modules
    whose parameters default to trainable and whose mode defaults to
    train — so a frozen layer silently became trainable after widening
    or factorization and an optimizer built afterwards updated it. Each
    replacement tensor inherits the flag of the *tensor it replaces*
    (weight and bias independently); parameters present on ``dst`` but
    absent on ``src`` (or vice versa) are left alone, so a factor
    without a bias, or a source without one, needs no special casing.
    Values are never touched: call this after copying the data.
    """
    src_flags = {name: p.requires_grad for name, p in src.named_parameters(recurse=False)}
    for name, p in dst.named_parameters(recurse=False):
        if name in src_flags:
            p.requires_grad_(src_flags[name])
    dst.train(src.training)


def stock_forward(module: nn.Module, *bases: type[nn.Module]) -> bool:
    """Whether ``module`` is one of ``bases`` and runs that base's own
    ``forward``: a rebuilt plain module would drop a subclass's forward
    (a fake-quantized Linear, a scaled Embedding) silently."""
    return any(isinstance(module, base) and type(module).forward is base.forward for base in bases)


def refuse_parametrized(module: nn.Module, what: str, by: str = "a surgery primitive") -> None:
    """A ``weight_norm`` / ``spectral_norm`` (the ``torch.nn.utils.parametrize``
    forms or the legacy hooks) or an unbaked prune mask would be dropped
    silently by a rebuilt plain module, its frozen flags with it. The hooks
    are recognized by type, never by parameter names. ``by`` names the caller
    in the message."""
    from torch.nn.utils import parametrize

    if parametrize.is_parametrized(module):
        raise ValueError(
            f"{what} carries a parametrization ({sorted(cast(Any, module).parametrizations)}); {by} "
            "would drop it silently. Remove it first (torch.nn.utils.parametrize.remove_parametrizations)"
        )
    masks, norms = legacy_reparameterizations(module)
    if norms:
        raise ValueError(
            f"{what} carries a legacy weight_norm / spectral_norm on {norms}; {by} would drop it "
            "silently. Remove it first (torch.nn.utils.remove_weight_norm / remove_spectral_norm)"
        )
    if masks:
        raise ValueError(
            f"{what} carries an unbaked prune mask on {masks}; {by} would read a stale weight and "
            "drop the mask. Bake it first (torch.nn.utils.prune.remove, or magnitude_prune(bake=True))"
        )


def registered_paths(model: nn.Module, target: nn.Module) -> list[str]:
    """Every qualified path under which ``target`` is registered
    (``named_modules`` deduplicates by default; an alias means the same
    module is used in more than one place)."""
    return [name for name, mod in model.named_modules(remove_duplicate=False) if mod is target]


def hook_kinds(module: nn.Module) -> list[str]:
    """The kinds of hook registered on ``module`` itself (global
    ``register_module_*`` hooks are not the module's own)."""
    kinds = {
        "forward hook": module._forward_hooks,
        "forward pre-hook": module._forward_pre_hooks,
        "backward hook": module._backward_hooks,
        "backward pre-hook": module._backward_pre_hooks,
    }
    return [kind for kind, hooks in kinds.items() if hooks]


def has_hooks(module: nn.Module) -> bool:
    return bool(hook_kinds(module))


def refuse_hooked(
    module: nn.Module, what: str, replacement: str = "the returned replacement", by: str = "a surgery primitive"
) -> None:
    """A hook stays on the discarded original when a primitive returns a
    rebuilt plain module, so its effect on the output (a clamp, a scale,
    injected noise) would vanish silently. Call after
    :func:`refuse_parametrized`: a legacy ``weight_norm`` /
    ``spectral_norm`` or a prune mask is a forward pre-hook too, and its
    own message is the more useful one."""
    kinds = hook_kinds(module)
    if kinds:
        hooks, handles, it = ("hooks", "handles'", "they") if len(kinds) > 1 else ("hook", "handle's", "it")
        raise ValueError(
            f"{what} has a {' and a '.join(kinds)}, which {by} would drop silently with the module "
            f"it replaces. Remove the {hooks} first (the {handles} .remove()) and, if {it} should still apply, "
            f"re-register {'them' if len(kinds) > 1 else 'it'} on {replacement}"
        )
