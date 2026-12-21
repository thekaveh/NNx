"""Hugging Face Hub save and load for NNModel: the file names, the safetensors shape preflight, the Hub manifest, and the bodies of save_pretrained / _save_pretrained / _from_pretrained. Moved from nn_model (FEAT-076). Internal."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import torch

from .. import _atomic_io
from .._artifacts import file_digest, parse_json
from .._json_depth import MAX_JSON_DEPTH
from .._optional import require
from .._validation import is_sha256_hex
from .._warnings import _warn_at_user_frame
from ..models import (
    MissingModelFactoryError,
    ModelSpec,
    RuntimeModule,
    check_state_schema,
    resolve_model_factory,
)
from ..precision import PrecisionPolicy
from ..seeding import (  # the loop's checkpointed RNG streams
    _global_rng_kept,
)
from ..transforms import (
    _canonical_transforms,
    _refuse_unrecorded_recipe_state,
    _replay_transforms,
    _replay_transforms_on,
)
from ._resume import _attached_submodules_error, _excluded_names, _without_submodules
from .enum.devices import Devices
from .enum.nets import Nets
from .params.nn_checkpoint import (
    NNCheckpointTransform,
    _tensor_state_dict,
)
from .params.nn_model_params import NNModelParams
from .params.nn_params import NNParams

if TYPE_CHECKING:
    from .nn_model import NNModel


# Name of the safetensors file inside a save_pretrained directory. Matches
# the constant huggingface_hub publishes (SAFETENSORS_SINGLE_FILE) — kept
# duplicated here so the no-hub stub doesn't reach into hf_hub internals.
_HUB_MODEL_FILENAME = "model.safetensors"
_HUB_CONFIG_FILENAME = "config.json"
# The tokenizer an NNx save writes beside the weights (GenerativeNNModel), and the manifest that lists the
# files of a save with their SHA-256 and size: a load refuses a listed file that changed after the save.
_HUB_TOKENIZER_FILENAME = "tokenizer.json"
_HUB_MANIFEST_FILENAME = "nnx_hub_manifest.json"
_HUB_MANIFEST_FORMAT = "nnx-hub-manifest"
_HUB_MANIFEST_VERSION = 1
_HUB_MOVE_ORDER = {_HUB_CONFIG_FILENAME: 1, _HUB_MANIFEST_FILENAME: 2}  # the last two moved into place


_SAFETENSORS_MAX_HEADER_BYTES = 100 * 1024 * 1024  # the limit safetensors itself enforces on its header


def _safetensors_shapes(path: str) -> dict[str, tuple[int, ...]]:
    """``{name: shape}`` of a safetensors file, read from its JSON header
    alone: no tensor's bytes are read, so an untrusted artifact's declared
    shapes are known before any network is built from its config."""
    with open(path, "rb") as handle:
        prefix = handle.read(8)
        size = int.from_bytes(prefix, "little") if len(prefix) == 8 else 0
        if not 0 < size <= _SAFETENSORS_MAX_HEADER_BYTES:
            raise ValueError(f"{path!r} is not a safetensors file: its header length is invalid")
        raw = handle.read(size)
    if len(raw) != size:
        raise ValueError(f"{path!r} is not a safetensors file: its header is truncated")
    try:
        header = parse_json(raw.decode("utf-8"), "safetensors header", ValueError, max_depth=MAX_JSON_DEPTH)
    except UnicodeDecodeError as error:
        raise ValueError(f"{path!r} is not a safetensors file: its header is not UTF-8") from error
    if not isinstance(header, Mapping):
        raise ValueError(f"{path!r} is not a safetensors file: its header is not an object")
    shapes: dict[str, tuple[int, ...]] = {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        shape = entry.get("shape") if isinstance(entry, Mapping) else None
        if not isinstance(shape, list) or not all(type(dim) is int and dim >= 0 for dim in shape):
            raise ValueError(f"{path!r} is not a safetensors file: tensor {name!r} has no valid shape")
        shapes[name] = tuple(shape)
    return shapes


def _declared_module(
    net_params: Optional[NNParams], params: NNModelParams, transforms: Sequence[Any]
) -> Optional[torch.nn.Module]:
    """The module a built-in net's config declares, built on the meta device
    so no tensor is allocated, with the recorded topology transforms replayed
    on it as a load replays them. ``None`` for a registered factory
    (``ModelSpec``), which is never run twice, and when the constructor or a
    transform cannot run on meta: the load then builds the network once and
    checks it after the build, before any weight loads."""
    if isinstance(params.net, Nets) and net_params is not None:

        def build() -> torch.nn.Module:
            return params.net(params=net_params)  # type: ignore[union-attr]

    else:
        # A registered factory (ModelSpec) is user code that may download, torch.load or log: it runs once, in the
        # load's real build, which checks its module against the weights before any weight loads.
        return None
    try:
        with torch.device("meta"), _global_rng_kept():
            module = build()
            _replay_transforms_on(module, transforms)
    except Exception:  # the constructor cannot run on meta: the real build raises any real error
        return None
    return module


def _load_hub_state(
    module: torch.nn.Module,
    state: Mapping[str, Any],
    *,
    net_params: Optional[NNParams],
    params: NNModelParams,
    transforms: Sequence[Any],
    excluded: Any,
    strict: bool,
    call: str,
    before_build: bool,
) -> None:
    """Load a Hub artifact's ``state`` into ``module`` as ``from_pretrained``
    does: a transformed topology with no recorded recipe is refused first
    (strict loads only), a registered module's state is checked against its
    schema, then the state loads. A strict refusal that top-level submodules
    or tensors explain gets the ``exclude_submodules`` hint (``call``: the
    entry point, formatted with ``names``). ``before_build`` (the preflight,
    on the meta module) prefixes the strict load's refusals with "refused
    before the network was built: "; the recipe refusal is never prefixed."""
    if not transforms and strict:
        _refuse_unrecorded_recipe_state(state, module.state_dict())
    try:
        if net_params is None and strict:
            check_state_schema(module, state, what=f"Hub artifact of {params.net}")
        module.load_state_dict(state, strict=strict)
    except (RuntimeError, ValueError) as error:
        explained = _attached_submodules_error(error, module, state, call, excluded) if strict else None
        if before_build:
            refusal = explained if explained is not None else error
            raise type(refusal)(f"refused before the network was built: {refusal}") from error
        if explained is not None:
            raise explained from error
        raise


def _refuse_shapes_before_build(
    weights_path: str,
    net_params: Optional[NNParams],
    params: NNModelParams,
    transforms: Sequence[Any],
    excluded: Any,
    strict: bool,
    call: str,
) -> None:
    """Refuse a Hub artifact whose weights do not hold the tensors its config
    declares, before the network is allocated: the module is built on meta and
    compared with the safetensors header. The messages keep the strict load's
    (``RuntimeError`` naming the missing, unexpected or resized keys, and the
    ``exclude_submodules`` hint for attached ones)."""
    module = _declared_module(net_params, params, transforms)
    if module is None:
        return
    # The header's tensors as meta tensors: the strict load's own checks (the same ones, with the same messages and
    # exception types, as the load runs after building the network) run on the declared module, and nothing is allocated.
    state = {
        name: torch.empty(shape, device="meta")
        for name, shape in _without_submodules(_safetensors_shapes(weights_path), excluded).items()
    }
    _load_hub_state(
        module,
        state,
        net_params=net_params,
        params=params,
        transforms=transforms,
        excluded=excluded,
        strict=strict,
        call=call,
        before_build=True,
    )


# FEAT-086: the shared digest; the old name stays for the Hub manifest code.
_file_digest = file_digest


def _manifest_files(raw: str, *, source: str) -> dict[str, tuple[str, int]]:
    """``{name: (sha256, size)}`` an NNx hub manifest lists; ``ValueError`` when
    the text is not one. Each name must be a plain file name of the artifact."""
    manifest = parse_json(raw, _HUB_MANIFEST_FILENAME, ValueError, max_depth=MAX_JSON_DEPTH)
    if not (
        isinstance(manifest, Mapping)
        and manifest.get("format") == _HUB_MANIFEST_FORMAT
        and type(manifest.get("version")) is int
        and manifest["version"] == _HUB_MANIFEST_VERSION
        and isinstance(manifest.get("files"), Mapping)
    ):
        raise ValueError(f"{source}: {_HUB_MANIFEST_FILENAME} is not an NNx hub manifest of version 1")
    listed: dict[str, tuple[str, int]] = {}
    for name, entry in manifest["files"].items():
        if Path(name).name != name or name in ("", ".", "..", _HUB_MANIFEST_FILENAME) or "\\" in name:
            raise ValueError(f"{source}: {_HUB_MANIFEST_FILENAME} lists {name!r}, which is not a file of the artifact")
        digest = entry.get("sha256") if isinstance(entry, Mapping) else None
        size = entry.get("size") if isinstance(entry, Mapping) else None
        if not is_sha256_hex(digest) or type(size) is not int or size < 0:
            raise ValueError(f"{source}: {_HUB_MANIFEST_FILENAME} has no valid sha256 and size for {name!r}")
        listed[name] = (digest, size)
    return listed


def _previous_hub_files(target: Path) -> Optional[dict[str, tuple[str, int]]]:
    """The files the artifact at ``target`` was last saved with, or ``None`` when
    it holds no readable manifest: then nothing in it is known to be NNx's."""
    try:
        with open(target / _HUB_MANIFEST_FILENAME, encoding="utf-8") as handle:
            return _manifest_files(handle.read(), source=str(target))
    except (OSError, ValueError):
        return None


def _remove_if_unchanged(path: Path, listed: tuple[str, int]) -> None:
    """Remove the file at ``path`` if it is still the one a previous NNx save
    wrote: a regular file, not a symlink, with the SHA-256 and size ``listed``
    (the previous manifest's entry). A file the user wrote or changed after
    that save stays. Best effort: the new save no longer lists the file, so it
    is complete without the removal."""
    with contextlib.suppress(OSError):
        if path.is_file() and not path.is_symlink() and _file_digest(str(path)) == listed:
            os.remove(path)


def _write_hub_manifest(save_dir: Path) -> None:
    """Write the manifest that lists the files this save produced (the weights,
    the config, and the tokenizer when one was written) with their SHA-256 and
    size. The README is not listed: the Hub model card is edited by hand."""
    files: dict[str, dict[str, Any]] = {}
    for name in (_HUB_MODEL_FILENAME, _HUB_CONFIG_FILENAME, _HUB_TOKENIZER_FILENAME):
        if (save_dir / name).is_file():
            digest, size = _file_digest(str(save_dir / name))
            files[name] = {"sha256": digest, "size": size}
    manifest = {"files": files, "format": _HUB_MANIFEST_FORMAT, "version": _HUB_MANIFEST_VERSION}
    _atomic_io.atomic_write_text(
        str(save_dir / _HUB_MANIFEST_FILENAME),
        json.dumps(manifest, sort_keys=True, indent=2),
        plain_mode=True,
        full_flush=True,
    )


def _verify_hub_manifest(directory: str, model_id: str) -> Optional[dict[str, tuple[str, int]]]:
    """Verify every file the manifest in ``directory`` lists against its digest
    and size before anything is built from them. A missing or changed file is
    refused. An artifact with no manifest (saved before manifests existed) loads
    with a warning, and ``None`` is returned."""
    manifest_path = os.path.join(directory, _HUB_MANIFEST_FILENAME)
    if not os.path.isfile(manifest_path):
        # The load runs under huggingface_hub's from_pretrained: its frames are passed too, so the warning names the
        # caller's line (and the default filter shows it once per caller line).
        _warn_at_user_frame(
            f"{model_id!r} has no {_HUB_MANIFEST_FILENAME}, so its files load without digest verification; "
            "save it again with this NNx to add one",
            UserWarning,
            once_per_location=True,
            skip=("nnx", "huggingface_hub"),
        )
        return None
    with open(manifest_path, encoding="utf-8") as handle:
        listed = _manifest_files(handle.read(), source=repr(model_id))
    for required in (_HUB_CONFIG_FILENAME, _HUB_MODEL_FILENAME):
        if required not in listed:
            raise ValueError(f"{model_id!r}: {_HUB_MANIFEST_FILENAME} does not list {required}; refusing to load it")
    for name, (digest, size) in listed.items():
        path = os.path.join(directory, name)
        if not os.path.isfile(path):
            raise ValueError(
                f"{model_id!r}: {name} is listed in {_HUB_MANIFEST_FILENAME} but is missing; refusing to load it"
            )
        if os.path.getsize(path) != size or _file_digest(path)[0] != digest:
            raise ValueError(
                f"{model_id!r}: {name} does not match its digest in {_HUB_MANIFEST_FILENAME} (it changed or was "
                "corrupted after it was saved); refusing to load it"
            )
    return listed


def save_pretrained(
    model: NNModel, base_save_pretrained: Callable[..., Any], save_directory: Any, *args: Any, **kwargs: Any
) -> Any:
    """``NNModel.save_pretrained``: stage the save beside the target and move it into place."""
    model._refuse_unloadable_hub_artifact("save_pretrained refused before writing anything")
    target = Path(save_directory)
    if kwargs.get("push_to_hub") and kwargs.get("repo_id") is None:
        # huggingface_hub names the repository after the directory it saves into: the staging one is not that.
        kwargs["repo_id"] = target.name
    created = not target.exists()
    target.mkdir(parents=True, exist_ok=True)
    # Every file below is staged in, and moved into, the directory the path resolves to: a symlink to a
    # directory on another filesystem is followed first (FIX-213).
    final = target.resolve()
    # The whole save is staged inside the target and moved in only once it has succeeded: huggingface_hub
    # unlinks config.json before it writes the files, so a save refused or failed in place would leave the
    # previous artifact without its config. Staged inside, not beside: every move stays on one filesystem (the
    # target can be a mount point) and only the target needs to be writable (FIX-213).
    staging = tempfile.mkdtemp(prefix=".nnx-hub-", dir=str(final))
    complete = False
    try:
        result = base_save_pretrained(staging, *args, **kwargs)
        produced = os.listdir(staging)
        for name in produced:  # every destination before the first move, and before the manifest is read (FIX-225)
            if name != "README.md":  # an existing model card is kept, whatever it is
                _atomic_io.refuse_non_regular(final / name)
        # A tokenizer.json an earlier NNx save wrote goes when this save writes none, but only once the new manifest
        # is in place (removed earlier, a failed move would leave the previous artifact without a file its manifest
        # lists), and only while the file still has the digest that manifest lists: otherwise it is the user's.
        previous = _previous_hub_files(final)
        stale_tokenizer = (
            previous.get(_HUB_TOKENIZER_FILENAME)
            if previous is not None and _HUB_TOKENIZER_FILENAME not in produced
            else None
        )
        # config.json, then the manifest, move last: an interrupted move leaves the previous manifest beside files
        # it no longer matches, which a load refuses rather than reading a mix of two saves. Each file is flushed
        # and keeps the bits of the file it replaces; the directory is flushed after the last move (FIX-226).
        # huggingface_hub does not overwrite an existing model card.
        kept = {"README.md"} if (final / "README.md").exists() else set()
        _atomic_io.publish_staged(staging, str(final), order=_HUB_MOVE_ORDER, skip=kept)
        if stale_tokenizer is not None:
            _remove_if_unchanged(final / _HUB_TOKENIZER_FILENAME, stale_tokenizer)
        complete = True
        return result
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        if created and not complete:
            # A failed first save leaves no directory behind. rmdir removes only an empty one, so files that
            # had already moved in stay.
            with contextlib.suppress(OSError):
                final.rmdir()


def write_pretrained(model: NNModel, save_directory: Any) -> None:
    """``NNModel._save_pretrained``: write the weights, the config and the manifest of a Hub save."""
    # Repeated from save_pretrained on purpose: huggingface_hub calls this hook, and a caller can call it
    # directly, without save_pretrained's refusals.
    model._require_portable("save_pretrained")
    save_file = require("safetensors.torch", "save_pretrained").save_file

    save_dir = Path(save_directory)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Detach + contiguous + clone matches the hygiene NNCheckpoint
    # applies on its safetensors path: drop autograd hooks, ensure
    # C-contiguous storage, and BREAK STORAGE SHARING — safetensors
    # rejects tied tensors (tok_embed/lm_head share storage on every
    # default TransformerNN), and .contiguous() is a no-op on an
    # already-contiguous shared view. load_state_dict reassembles the
    # tie on reload by copying both identical keys into the shared
    # parameter.
    tensors = _tensor_state_dict(model.net.state_dict(), operation="Hugging Face Hub export")
    # The weights are written to a partial file and renamed into place, so an
    # interrupted export never leaves a truncated weights file under the final name.
    weights_path = save_dir / _HUB_MODEL_FILENAME
    with _atomic_io.partial_file(weights_path) as partial:
        # safetensors renames its own 0600 temporary file over the partial: the weights get the partial's mode
        # back, the one config.json and the manifest get (FIX-182)
        _atomic_io.save_safetensors(save_file, tensors, partial)

    config: dict[str, Any] = {
        "params": model.params.state(),
        "transforms": [transform.state() for transform in model._topology_transforms],
    }
    if model.merge_record is not None:
        config["merge"] = model.merge_record.state()
    if model.net_params is not None:
        # A registered ModelSpec is fully described by `params.net`.
        config["net_params"] = model.net_params.state()
    config.update(model._hub_reconstruction_config(save_dir))
    # Explicit utf-8 — Hub config files round-trip through HuggingFace's
    # repo download path and can be read on any platform; relying on
    # the host locale's default encoding could mis-encode unicode
    # paths or non-ASCII tokenizer names round-tripped via
    # `params.state()`.
    _atomic_io.atomic_write_text(
        str(save_dir / _HUB_CONFIG_FILENAME),
        json.dumps(config, sort_keys=True, indent=2),
        plain_mode=True,  # the mode a plain write gives
        full_flush=True,
    )
    # Last: the files it lists (weights, config, tokenizer) are all written.
    _write_hub_manifest(save_dir)


def from_pretrained(
    cls: type[NNModel],
    *,
    model_id: str,
    revision=None,
    cache_dir=None,
    force_download: bool = False,
    local_files_only: bool = False,
    token=None,
    map_location: str = "cpu",
    strict: bool = True,
    precision: Optional[PrecisionPolicy] = None,
    exclude_submodules: Sequence[str] = (),
    **model_kwargs,
) -> NNModel:
    """``NNModel._from_pretrained``: rebuild a model from a Hub save and load its verified weights."""
    # The mixin inspects NNModel.__init__'s signature and auto-injects
    # matching config.json entries ("net_params"/"params") as kwargs.
    # Both are rebuilt from config.json below via from_state — the
    # raw dicts are dropped knowingly. Anything else is a caller
    # error (a typo'd knob would otherwise vanish silently).
    # The mixin injects only absent keys, so another value came from the
    # caller and would be dropped silently: refuse it (here by type, and
    # once config.json is read, by value).
    passed: dict[str, Any] = {}
    for key, injected in (
        ("net_params", Mapping),
        ("params", Mapping),
        ("tokenizer", Mapping),
        ("transforms", list),
    ):
        value = model_kwargs.pop(key, None)
        if value is not None:
            passed[key] = value
        if value is not None and not isinstance(value, injected):
            raise TypeError(
                f"from_pretrained got {key}={type(value).__name__}: the model is rebuilt from the repo's "
                "config.json, so it cannot be overridden here"
            )
    # FEAT-006: a runtime-only adapter for a registered module's batches.
    batch_adapter = model_kwargs.pop("batch_adapter", None)
    if (
        os.path.isdir(model_id)
        and not os.path.exists(os.path.join(model_id, _HUB_CONFIG_FILENAME))
        and os.path.exists(os.path.join(model_id, "bundle.json"))
    ):
        raise ValueError(
            f"{model_id!r} is an NNx run bundle, not a Hugging Face Hub distribution; rebuild it with "
            "nnx.bundles.reconstruct_bundle"
        )
    if model_kwargs:
        raise TypeError(
            f"from_pretrained got unexpected model kwargs {sorted(model_kwargs)!r} — "
            "NNModel reconstructs entirely from the repo's config.json."
        )
    load_file = require("safetensors.torch", "from_pretrained").load_file

    if os.path.isdir(model_id):
        config_path = os.path.join(model_id, _HUB_CONFIG_FILENAME)
        weights_path = os.path.join(model_id, _HUB_MODEL_FILENAME)
    else:
        from huggingface_hub import snapshot_download

        snapshot_path = snapshot_download(
            repo_id=model_id,
            revision=revision,
            cache_dir=cache_dir,
            force_download=force_download,
            token=token,
            local_files_only=local_files_only,
        )
        config_path = os.path.join(snapshot_path, _HUB_CONFIG_FILENAME)
        weights_path = os.path.join(snapshot_path, _HUB_MODEL_FILENAME)

    # Every file the manifest lists is verified before anything is read from it or built.
    listed = _verify_hub_manifest(os.path.dirname(config_path), model_id)
    with open(config_path, encoding="utf-8") as f:
        # The strict parse: a duplicate key or NaN would otherwise load silently (last key wins).
        config = parse_json(f.read(), "config.json", ValueError, max_depth=MAX_JSON_DEPTH)
    overridden = sorted(key for key, value in passed.items() if value != config.get(key))
    if overridden:
        raise TypeError(
            f"from_pretrained got {', '.join(overridden)} that differ from the repo's config.json: the model is "
            "rebuilt from config.json, so they cannot be overridden here"
        )
    if listed is not None:
        declared = config.get("tokenizer")
        tokenizer_name = declared.get("filename") if isinstance(declared, Mapping) else None
        if isinstance(tokenizer_name, str) and tokenizer_name not in listed:
            raise ValueError(
                f"{model_id!r}: the config declares the tokenizer {tokenizer_name!r}, which "
                f"{_HUB_MANIFEST_FILENAME} does not list; refusing to load it"
            )
    # We accept either form for back-compat with any future config
    # writer: nested under {"net_params": ..., "params": ...} (what
    # _save_pretrained writes today) or flat at the top level. The
    # nested form takes precedence.
    net_params_state = config.get("net_params", config)
    model_params_state = config.get("params", config)

    params = NNModelParams.from_state(model_params_state)
    net_params: Optional[NNParams] = None
    if isinstance(params.net, RuntimeModule):
        raise MissingModelFactoryError(
            f"{model_id!r} describes the runtime-only module {params.net} (reconstructible=False); it cannot be rebuilt"
        )
    if isinstance(params.net, ModelSpec):
        # Fail before anything is built when the factory is unknown.
        resolve_model_factory(params.net)
    else:
        # resolve_from_state dispatches transformer configs to
        # NNTransformerParams so LM models round-trip through the Hub.
        net_params = NNParams.resolve_from_state(net_params_state)
    try:
        torch_load_device = torch.device(map_location)
        load_device = Devices(torch_load_device.type)
    except (TypeError, ValueError) as e:
        raise ValueError(f"unsupported Hub map_location {map_location!r}") from e
    if torch_load_device.index is not None:
        raise ValueError(f"indexed Hub map_location is unsupported: {map_location!r}")
    params = replace(params, device=load_device)
    if precision is not None:
        params = replace(params, precision=precision, mixed_precision=False)

    transforms = tuple(NNCheckpointTransform.from_state(item) for item in config.get("transforms", []))
    # FEAT-200: a merged model's record, checked before anything is built.
    merge_record = None
    if config.get("merge") is not None:
        from ..merge import MergeRecord

        merge_record = MergeRecord.from_state(config["merge"])
    excluded = _excluded_names(exclude_submodules)
    call = "NNModel.from_pretrained(model_id, exclude_submodules={names!r})"
    # The declared shapes are checked against the weights' header before the network is allocated.
    _refuse_shapes_before_build(weights_path, net_params, params, transforms, excluded, strict, call)
    reconstruction_kwargs = cls._hub_reconstruction_kwargs(config, os.path.dirname(config_path))
    if batch_adapter is not None:
        reconstruction_kwargs["batch_adapter"] = batch_adapter
    model = cls(net_params=net_params, params=params, **reconstruction_kwargs)
    _replay_transforms(model, transforms)
    model._topology_transforms = _canonical_transforms(transforms)
    model.merge_record = merge_record
    state_dict = _without_submodules(load_file(weights_path, device=str(torch_load_device)), excluded)
    _load_hub_state(
        model.net,
        state_dict,
        net_params=net_params,
        params=params,
        transforms=transforms,
        excluded=excluded,
        strict=strict,
        call=call,
        before_build=False,
    )
    return model
