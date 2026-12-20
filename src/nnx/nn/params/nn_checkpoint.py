from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import os
import re
import signal
import tempfile
import threading
import uuid
from collections import OrderedDict
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Any, BinaryIO, Literal, Optional, cast

import numpy as np
import torch
from filelock import FileLock

from ... import _atomic_io
from ..._artifacts import file_sha256
from ..._optional import require
from ..._tensors import not_dense_reason
from ...monitors import MonitorRecord
from ..enum.checkpoints import Checkpoints
from ..params.nn_evaluation_data_point import NNEvaluationDataPoint
from ..params.nn_iteration_data_point import NNIterationDataPoint
from ..params.nn_model_params import NNModelParams
from ..params.nn_params import NNParams

# Bumped only when the safetensors metadata layout changes in a way that
# breaks older readers. Newer readers stay backwards-compatible by sniffing
# this version off the metadata dict.
_SAFETENSORS_FORMAT_VERSION = "1"
_TRAINING_STATE_FORMAT_VERSION = 4
# Filename-safe slug a ModelCheckpoint tag must match; its files are
# "<tag>_e<epoch>.pt", and a resume accepts that stem (FEAT-005).
_MODEL_CHECKPOINT_TAG = r"[A-Za-z0-9][A-Za-z0-9._-]*"


def _metadata_scalar(value: Any) -> Any:
    """``json.dumps`` hook for the safetensors metadata: a NumPy bool, integer
    or float scalar (a custom step's record, say) becomes the Python number it
    holds. Anything else — a tensor, 0-d included, a ``timedelta64`` (an
    ``np.integer`` whose unit ``.item()`` drops), a ``longdouble`` (whose
    ``.item()`` is a ``longdouble`` again) or an arbitrary object — is refused
    naming its type, before any file is written."""
    if isinstance(value, (np.bool_, np.integer, np.floating)) and not isinstance(value, np.timedelta64):
        item = value.item()
        if isinstance(item, (bool, int, float)):
            return item
    raise TypeError(f"a safetensors checkpoint cannot store a {type(value).__name__} in its JSON metadata")


def _metadata_json(value: Any) -> str:
    return json.dumps(value, default=_metadata_scalar)


@dataclass(frozen=True, kw_only=True, slots=True)
class NNCheckpointTransform:
    """A versioned recipe for rebuilding a checkpoint's module topology."""

    name: str
    version: int = 1
    options: dict[str, Any] = field(default_factory=dict)

    def state(self) -> dict[str, Any]:
        return {"name": self.name, "version": self.version, "options": self.options}

    @staticmethod
    def from_state(state: dict[str, Any]) -> NNCheckpointTransform:
        return NNCheckpointTransform(
            name=state["name"],
            version=state.get("version", 1),
            options=state.get("options", {}),
        )


def _validate_checkpoint_args(run: str, type: Checkpoints, *, new: bool = False) -> None:
    """Refuse a ``run`` that is not a safe run id (path traversal; see
    :func:`nnx.nn.params.nn_run._validate_run_id`) and a ``type`` that is
    neither a ``Checkpoints`` member nor a filename-safe tag. ``new=True``
    (a save) also refuses a run id Windows would read as another directory's
    name (:func:`nnx.nn.params.nn_run._validate_new_run_id`)."""
    # Local import — _validate_run_id lives in the sibling module and
    # this module can't import it at module load time (nn_run imports
    # nn_checkpoint, so the reverse direction is a cycle). The function
    # call is one-shot per checkpoint save / load — overhead is negligible.
    from .nn_run import _validate_new_run_id, _validate_run_id

    # A save writes the run, so its id must read as itself on every platform; a read opens what exists.
    (_validate_new_run_id if new else _validate_run_id)(run)
    # ``type`` names the file; like ``run`` it can arrive from the public
    # API, so a string must be a filename-safe tag (no separators).
    if not isinstance(type, Checkpoints) and not (
        isinstance(type, str) and re.fullmatch(_MODEL_CHECKPOINT_TAG, type) is not None
    ):
        raise ValueError(
            f"checkpoint type must be a Checkpoints member or a filename-safe tag "
            f"(letters, digits, '.', '_' or '-'), got {type!r}"
        )


def _checkpoint_path(run: str, type: Checkpoints, root: Optional[str] = None, *, new: bool = False) -> str:
    """Resolve the on-disk path for a checkpoint. Defaults to cwd-relative
    so existing notebook code stays untouched.

    Validates ``run`` to reject path-traversal identifiers — see
    :func:`nnx.nn.params.nn_run._validate_run_id` for the threat model.
    Internal callers pass the md5 hex of ``NNRun.state()`` (always safe),
    but ``NNCheckpoint.load`` / ``load_optimizer_state`` accept ``run``
    from the public API surface, so we validate here at the single
    path-construction site that every caller funnels through.
    ``new=True`` (``NNCheckpoint.save``) also refuses, on every platform, a
    run id Windows would read as another directory's name
    (:func:`nnx.nn.params.nn_run._validate_new_run_id`).
    """
    _validate_checkpoint_args(run, type, new=new)
    base = root if root is not None else "."
    return os.path.join(base, "runs", run, "checkpoints", str(type) + ".pt")


def _read_checkpoint_path(run: str, type: Checkpoints, root: Optional[str] = None) -> Optional[tuple[str, str]]:
    """The run and checkpoint path a reader opens: ``_checkpoint_path``
    (``run`` and ``type`` validated first, by :func:`_validate_checkpoint_args`)
    with the ``runs/best`` pointer
    resolved once (``nn_run._resolve_run_id``), or ``None`` when no run
    holds it, which each reader answers as for an absent run. Saves use
    ``_checkpoint_path``, which never resolves."""
    from .nn_run import _resolve_run_id

    _validate_checkpoint_args(run, type)
    resolved = _resolve_run_id(run, root)
    return None if resolved is None else (resolved, _checkpoint_path(resolved, type, root=root))


def _run_directory_exists(checkpoint_path: str) -> bool:
    """Absence fast path for the training-state readers (FIX-007).

    ``checkpoint_path`` is ``<root>/runs/<id>/checkpoints/<type>.pt``; the
    run directory is two levels up. Readers used to take the in-tree
    ``FileLock`` before checking anything, and the lock implementation
    creates ``runs/<id>/checkpoints/`` as a side effect — so merely
    *probing* a prospective run ID reserved it and the first ``train()``
    then refused to start. Probing is observational: an absent run tree
    returns the absent result without touching the filesystem. A probe
    may race a concurrent first creation and legitimately observe
    absence; callers may retry. Existing run directories keep the
    original lock and generation validation (a missing or malformed
    sidecar inside an existing run is still an integrity error).
    """
    return os.path.isdir(os.path.dirname(os.path.dirname(checkpoint_path)))


def _existing_checkpoint(run: str, type: Checkpoints, root: Optional[str] = None) -> Optional[tuple[str, str]]:
    """:func:`_read_checkpoint_path`, or ``None`` also when the run directory
    does not exist (FIX-007): the training-state readers then return their
    absent result before the lock, whose implementation would create
    ``runs/<id>/checkpoints/`` and reserve the run."""
    target = _read_checkpoint_path(run, type, root=root)
    return None if target is None or not _run_directory_exists(target[1]) else target


@contextlib.contextmanager
def _reader_lock(path: str) -> Iterator[None]:
    """Hold the checkpoint lock file ``path`` while the block reads. When this
    process cannot create or open the lock file (a run directory it can read
    but not write: a read-only mount, an archived run, another user's files),
    the block runs without the lock (FIX-212): a process that cannot write
    the directory cannot race a writer through it. Any other error from
    taking the lock is raised."""
    lock = FileLock(path)
    try:
        lock.acquire()
    except OSError as error:  # PermissionError is EACCES and EPERM
        if not isinstance(error, PermissionError) and error.errno != errno.EROFS:
            raise
        held = False
    else:
        held = True
    try:
        yield
    finally:
        if held:
            lock.release()


def _generation_sidecar_path(checkpoint_path: str, generation: str) -> str:
    return f"{checkpoint_path}.opt.{generation}.pt"


def _generation_sidecar_paths(checkpoint_path: str) -> list[str]:
    """Enumerate generation sidecars without interpreting path metacharacters."""
    directory = os.path.dirname(checkpoint_path)
    prefix = f"{os.path.basename(checkpoint_path)}.opt."
    if not os.path.isdir(directory):
        return []
    paths = []
    for entry in os.scandir(directory):
        remainder = entry.name[len(prefix) :] if entry.name.startswith(prefix) else ""
        # Only the generation format (32 hex digits): a ModelCheckpoint tag
        # such as "last.pt.opt.keep" names a user file, never a sidecar.
        if entry.is_file() and re.fullmatch(r"[0-9a-f]{32}\.pt", remainder):
            paths.append(entry.path)
    return paths


def _is_bundle_payload(path: str) -> bool:
    """Whether the safetensors file at ``path`` is a run-bundle payload
    (``nnx.bundles``), judged from its JSON header's metadata alone."""
    try:
        with open(path, "rb") as handle:
            length = int.from_bytes(handle.read(8), "little")
            if not 0 < length <= 100 * 1024 * 1024:
                return False
            header = json.loads(handle.read(length))
    except (OSError, ValueError):
        return False  # not ours to judge: the safetensors reader reports it
    metadata = header.get("__metadata__") if isinstance(header, dict) else None
    return isinstance(metadata, dict) and "nnx.bundle" in metadata


def _snapshot_state_dict(state: Any) -> Any:
    """Copy tensor and extra state while preserving OrderedDict metadata."""
    return deepcopy(state)


def _refuse_non_dense_state(state: Any, *, operation: str) -> None:
    """Raise ``TypeError`` naming every tensor in ``state`` that is not dense
    (sparse, quantized, meta or nested), which a safetensors file cannot hold
    (FIX-223). A non-tensor entry is skipped: :func:`_refuse_non_tensor_state`
    names those. Copies nothing and reads no tensor's shape."""
    not_dense = sorted(
        f"{key} ({reason})"
        for key, value in state.items()
        if isinstance(value, torch.Tensor) and (reason := not_dense_reason(value)) is not None
    )
    if not_dense:
        raise TypeError(
            f"{operation} writes dense tensors only; these state entries are sparse, quantized, meta or nested: "
            f"{', '.join(not_dense)}"
        )


def _refuse_non_tensor_state(state: Any, *, operation: str) -> None:
    """Raise ``TypeError`` if ``state`` holds a non-tensor entry (module extra
    state) or a tensor that is not dense (:func:`_refuse_non_dense_state`),
    neither of which a tensor-only export can store. Copies nothing."""
    non_tensor_keys = [key for key, value in state.items() if not isinstance(value, torch.Tensor)]
    if non_tensor_keys:
        raise TypeError(
            f"{operation} does not support non-tensor state_dict entries {non_tensor_keys}; "
            "use NNCheckpoint pickle format to preserve module extra state"
        )
    _refuse_non_dense_state(state, operation=operation)


def _tensor_state_dict(state: Any, *, operation: str) -> dict[str, torch.Tensor]:
    """Clone a tensor-only state dict or explain the export limitation."""
    _refuse_non_tensor_state(state, operation=operation)
    return {key: value.detach().contiguous().clone() for key, value in state.items()}


# Moved to nnx._atomic_io (FEAT-071). The old names stay importable and forward through the module
# attribute, so patching nnx._atomic_io.full_fsync intercepts every caller.
_UNSUPPORTED_FLUSH = _atomic_io.UNSUPPORTED_FLUSH


def _full_fsync(fd: int) -> None:
    _atomic_io.full_fsync(fd)


def _fsync_directory(path: str) -> None:
    _atomic_io.fsync_directory(path)


class _HashingWriter:
    """A binary file that SHA-256s every byte as it is written (FEAT-045):
    a resume point's digests come from the write itself, never from reading
    the file back. A chunk of ``_OVERLAP_BYTES`` or more is hashed on a helper
    thread while it is written (``hashlib`` and the write both release the
    GIL), so it costs about the larger of the two rather than their sum.

    torch's zip writer calls :meth:`write` from C++ and turns anything raised
    there into a ``RuntimeError``; the first exception is kept in ``error``
    for :func:`_atomic_torch_save` to re-raise as itself (a Ctrl-C stays a
    ``KeyboardInterrupt``, a full disk an ``OSError``)."""

    _OVERLAP_BYTES = 1 << 20  # smaller chunks are hashed inline

    def __init__(self, handle: Any, pool: ThreadPoolExecutor) -> None:
        self._handle = handle
        self._pool = pool
        self._digest = hashlib.sha256()
        self.error: Optional[BaseException] = None

    def write(self, data: Any) -> int:
        if self.error is not None:
            raise self.error
        try:
            view = memoryview(data).cast("B")
            if view.nbytes < self._OVERLAP_BYTES:
                self._digest.update(view)
                self._handle.write(view)  # a buffered file writes it all, or raises
                return view.nbytes
            hashed = self._pool.submit(self._digest.update, view)
            try:
                self._handle.write(view)
            finally:
                hashed.result()  # in order, and before torch may reuse the buffer
            return view.nbytes
        except BaseException as error:
            self.error = error
            raise

    def flush(self) -> None:
        self._handle.flush()

    def hexdigest(self) -> str:
        return self._digest.hexdigest()


def _atomic_torch_save(obj, path: str, *, durable: bool = True) -> str:
    """torch.save(obj, path) wrapped with tmp + fsync + rename so a
    KeyboardInterrupt (or a crash) during the pickle never leaves a
    half-written .pt file at the destination. Returns the SHA-256 of the
    bytes written, hashed as they are written (FEAT-045). ``durable=False``
    skips the flush to stable storage (a compatibility copy nothing resumes
    from)."""
    fd, tmp = tempfile.mkstemp(prefix=f".{os.path.basename(path)}.", dir=os.path.dirname(os.path.abspath(path)))
    try:
        with os.fdopen(fd, "wb", buffering=1 << 20) as handle, ThreadPoolExecutor(max_workers=1) as pool:
            writer = _HashingWriter(handle, pool)
            try:
                # torch.save calls write() and flush() on it; the writer has no
                # fileno(), which would let a legacy-format save bypass write().
                torch.save(obj, cast(BinaryIO, writer))
            except BaseException:
                if writer.error is not None:
                    raise writer.error from None  # as raised, not as torch's RuntimeError
                raise
            handle.flush()
            if durable:
                _atomic_io.full_fsync(handle.fileno())
        os.replace(tmp, path)
        return writer.hexdigest()
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _publish_alias(source: str, path: str, obj) -> None:
    """Publish ``path`` as a hard link to the file ``source`` (FIX-165), so
    the bytes are written once; where the filesystem refuses hard links,
    write ``obj`` to ``path`` again without flushing it (a compatibility
    copy nothing resumes from). Either way ``path`` is replaced atomically."""
    fd, tmp = tempfile.mkstemp(prefix=f".{os.path.basename(path)}.", dir=os.path.dirname(os.path.abspath(path)))
    os.close(fd)
    os.remove(tmp)
    try:
        os.link(source, tmp)
    except OSError:
        _atomic_torch_save(obj, path, durable=False)
        return
    try:
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


# --- resume points (#394) ------------------------------------------------------------------------

_RESUME_POINT_FORMAT = "nnx.resume-point/1"


class ResumePointError(ValueError):
    """A resume point that cannot be trusted: torn (its manifest names
    another checkpoint), mixed (files from different generations) or
    corrupted (a file's digest differs). Raised before anything is
    restored; the message says which and why."""


def _manifest_path(checkpoint_path: str) -> str:
    return f"{checkpoint_path}.manifest.json"


def _staged_manifest_path(checkpoint_path: str) -> str:
    """The next generation's manifest, written before its checkpoint is
    published: a crash between publishing and the live manifest leaves it for
    :meth:`NNCheckpoint.verify` to read once its digests check out (the next
    save makes it live)."""
    return f"{checkpoint_path}.manifest.staged.json"


def _read_manifest(checkpoint_path: str) -> Optional[dict[str, Any]]:
    path = _manifest_path(checkpoint_path)
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, ValueError) as error:
        raise ResumePointError(f"unreadable resume-point manifest {os.path.basename(path)}: {error}") from error
    if not isinstance(manifest, dict) or manifest.get("format") != _RESUME_POINT_FORMAT:
        raise ResumePointError(f"{os.path.basename(path)} is not an NNx resume-point manifest")
    return manifest


def _write_manifest(checkpoint_path: str, manifest: dict[str, Any], *, staged: bool = False) -> None:
    path = _staged_manifest_path(checkpoint_path) if staged else _manifest_path(checkpoint_path)
    _atomic_io.atomic_write_text(path, json.dumps(manifest, sort_keys=True, indent=1), full_flush=True)


@contextlib.contextmanager
def _deferred_interrupt():
    """Hold a Ctrl-C (SIGINT) until the block ends, so it cannot land between
    the paired replaces of one resume point; raise it right after. Only the
    main thread can install handlers; elsewhere the block runs as is."""
    if threading.current_thread() is not threading.main_thread() or signal.getsignal(signal.SIGINT) in (
        signal.SIG_IGN,
        None,
    ):
        yield
        return
    received: list[Any] = []

    def hold(signum: int, frame: Any) -> None:
        received.append((signum, frame))
        if len(received) > 1:  # insisting: stop now
            raise KeyboardInterrupt

    previous = signal.signal(signal.SIGINT, hold)
    body_error: Optional[BaseException] = None
    try:
        yield
    except BaseException as error:
        body_error = error
        raise
    finally:
        signal.signal(signal.SIGINT, previous)
        # A body that raised must not swallow the held Ctrl-C: it is raised over that exception.
        if received and body_error is not None:
            raise KeyboardInterrupt from body_error
    if received:
        if previous is signal.default_int_handler or not callable(previous):
            raise KeyboardInterrupt
        previous(*received[0])  # the caller's own handler, as if the signal had just arrived


def _publish(checkpoint_path: str, written: str, manifest: dict[str, Any]) -> None:
    """Publish one resume point (#394): stage its manifest, rename the written
    checkpoint into place, then write the live manifest — the window a Ctrl-C
    is held for. A crash inside it leaves the staged manifest, which
    :meth:`NNCheckpoint.verify` reads once every listed digest matches (the
    next save makes it live)."""
    _write_manifest(checkpoint_path, manifest, staged=True)
    with _deferred_interrupt():
        os.replace(written, checkpoint_path)
        _write_manifest(checkpoint_path, manifest)
        with contextlib.suppress(FileNotFoundError):
            os.remove(_staged_manifest_path(checkpoint_path))
    _atomic_io.fsync_directory(os.path.dirname(checkpoint_path))


def _manifest_problem(directory: str, checkpoint_name: str, manifest: Mapping[str, Any]) -> Optional[str]:
    """Why a manifest does not describe the files on disk, or ``None``."""
    files = manifest.get("files")
    if not isinstance(files, dict) or checkpoint_name not in files:
        return f"the manifest does not list {checkpoint_name}"
    for name in files:
        if os.path.basename(name) != name:
            return f"the manifest lists a path, not a file name: {name!r}"
        if not os.path.exists(os.path.join(directory, name)):
            return f"torn resume point — {name} (generation {manifest.get('generation')}) is missing"
    checkpoint_id = manifest.get("checkpoint_id")
    if checkpoint_id is not None:
        sidecar = f"{checkpoint_name}.opt.{checkpoint_id}.pt"
        if sidecar not in files:
            return (
                f"torn resume point — the manifest names checkpoint {checkpoint_id}, whose training state "
                f"{sidecar} it does not list"
            )
    mismatched = sorted(name for name, digest in files.items() if file_sha256(os.path.join(directory, name)) != digest)
    if mismatched:
        return f"digest mismatch in {', '.join(mismatched)} — the file changed after it was written"
    return None


def _read_staged_manifest(checkpoint_path: str) -> Optional[dict[str, Any]]:
    """A staged manifest left by an interrupted publish, or ``None``."""
    try:
        with open(_staged_manifest_path(checkpoint_path), encoding="utf-8") as handle:
            staged = json.load(handle)
    except (OSError, ValueError):
        return None
    return staged if isinstance(staged, dict) and staged.get("format") == _RESUME_POINT_FORMAT else None


def _next_generation(checkpoint_path: str) -> int:
    """The tag's next generation ordinal: one more than the larger of its live
    manifest's and a staged one's (an interrupted publish), 1 for a first
    save or after an unreadable manifest."""
    try:
        live = _read_manifest(checkpoint_path)
    except ResumePointError:
        live = None
    ordinals = [
        value
        for value in (m.get("generation") for m in (live, _read_staged_manifest(checkpoint_path)) if m is not None)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0
    ]
    return max(ordinals) + 1 if ordinals else 1


def _manifest(
    ordinal: int,
    checkpoint_id: Optional[str],
    completed_epoch: Any,
    counters: Optional[dict[str, Any]],
    files: dict[str, str],
) -> dict[str, Any]:
    counters = counters or {}
    return {
        "format": _RESUME_POINT_FORMAT,
        "generation": ordinal,
        "checkpoint_id": checkpoint_id,
        "completed_epoch": completed_epoch,
        "global_step": counters.get("global_step"),
        "committed_updates": counters.get("committed_updates"),
        "planned_n_epochs": counters.get("planned_n_epochs"),
        "files": files,
    }


def _net_params_from_json(raw: str) -> Optional[NNParams]:
    """The metadata's built-in net params; ``null`` for a registered module
    (FEAT-006). ``resolve_from_state``: transformer checkpoints round-trip as
    NNTransformerParams instead of degrading to base NNParams."""
    state = json.loads(raw)
    return None if state is None else NNParams.resolve_from_state(state)


def _idp_from_nested_state(state: dict) -> NNIterationDataPoint:
    """Reconstruct an NNIterationDataPoint from the nested form produced
    by :meth:`NNIterationDataPoint.state`.

    The public ``NNIterationDataPoint.from_state`` expects the *flattened*
    CSV-column form (``train_edp.loss`` etc.) that ``pd.json_normalize``
    emits during ``NNRun.save``. The safetensors metadata path stores the
    nested form directly via JSON, so we need a parallel reconstructor
    here. Keeping it local to this module avoids polluting the public
    NNIterationDataPoint surface with a second from_state variant.
    """
    train_edp = NNEvaluationDataPoint.from_state(state["train_edp"])
    val_edp_state = state.get("val_edp")
    val_edp = NNEvaluationDataPoint.from_state(val_edp_state) if val_edp_state is not None else None
    summary_state = state.get("train_summary")
    selection_state = state.get("selection")
    return NNIterationDataPoint(
        lr=state["lr"],
        iter_idx=state["iter_idx"],
        epoch_idx=state["epoch_idx"],
        batch_idx=state["batch_idx"],
        train_edp=train_edp,
        val_edp=val_edp,
        train_summary=NNEvaluationDataPoint.from_state(summary_state) if summary_state is not None else None,
        selection=MonitorRecord.from_state(selection_state) if selection_state is not None else None,
        update_count=state.get("update_count"),
    )


@dataclass(frozen=True)
class _TrainingStateParts:
    """A fit's optimizers and schedulers for one checkpoint, keyed by optimizer
    name: ``""`` for NNModel.train's one optimizer, a Trainer's names
    otherwise (SMELL-10). :meth:`save_keywords` gives the
    :meth:`NNCheckpoint.save` keywords of the on-disk sidecar format."""

    optimizers: Mapping[str, Any]
    schedulers: Mapping[str, Any]
    optimizer_types: Mapping[str, Any]
    scheduler_types: Mapping[str, Any]
    topologies: Mapping[str, Any]
    factories: Mapping[str, Any]
    optimizer_configs: Optional[Mapping[str, Any]] = None
    scheduler_configs: Optional[Mapping[str, Any]] = None

    @property
    def single(self) -> bool:
        """NNModel.train's one unnamed optimizer (key ``""``)."""
        return set(self.optimizers) == {""}

    def save_keywords(self) -> dict[str, Any]:
        """The singular ``optimizer_*`` / ``scheduler_*`` keywords for one
        unnamed optimizer, the name-keyed plural ones otherwise."""
        if self.single:
            optimizer_configs = self.optimizer_configs or {}
            scheduler_configs = self.scheduler_configs or {}
            return {
                "optimizer_state": self.optimizers[""],
                "scheduler_state": self.schedulers[""],
                "optimizer_type": self.optimizer_types[""],
                "scheduler_type": self.scheduler_types[""],
                "optimizer_topology": self.topologies[""],
                "optimizer_factory": self.factories[""],
                "optimizer_config": optimizer_configs.get(""),
                "scheduler_config": scheduler_configs.get(""),
            }
        return {
            "optimizers_state": dict(self.optimizers),
            "optimizer_types": dict(self.optimizer_types),
            "optimizer_topologies": dict(self.topologies),
            "optimizer_factories": dict(self.factories),
            "optimizer_configs": None if self.optimizer_configs is None else dict(self.optimizer_configs),
            "scheduler_configs": None if self.scheduler_configs is None else dict(self.scheduler_configs),
            "schedulers_state": dict(self.schedulers),
            "scheduler_types": dict(self.scheduler_types),
        }


@dataclass(frozen=True, kw_only=True, slots=True)
class NNCheckpoint:
    """Model state plus the recipes needed to rebuild its module topology.

    ``transforms`` is empty for ordinary and legacy checkpoints. Training
    callbacks that replace modules at ``on_train_end`` can persist ordered,
    versioned recipes here; :meth:`NNModel.from_checkpoint` replays recognized
    recipes before loading ``net_state``.
    """

    # Built-in nets only; ``None`` for a registered or runtime module
    # (FEAT-006), whose descriptor is ``model_params.net``.
    net_params: Optional[NNParams]
    net_state: dict[str, Any]
    model_params: NNModelParams
    idp: NNIterationDataPoint
    transforms: tuple[NNCheckpointTransform, ...] = ()
    training_state_id: Optional[str] = None
    training_state_present: Optional[bool] = None

    @property
    def reconstructible(self) -> bool:
        """Whether a model can be rebuilt from this checkpoint alone:
        ``False`` for a runtime-only module, whose weights need
        the module again (``NNModel.from_checkpoint(ckpt, module=...)``)."""
        return bool(getattr(self.model_params.net, "reconstructible", True))

    def to_file(self, path: str, format: Literal["pickle", "safetensors"] = "pickle") -> None:
        """Atomically write this NNCheckpoint to ``path``.

        Args:
            path: destination path. Parent directory is created if missing.
            format: one of:

                - ``"pickle"`` (default): a ``torch.save`` of the whole
                  NNCheckpoint dataclass. Bit-exact round-trip including
                  the OrderedDict state and the dataclass identity. The
                  on-disk format NNx has always written; back-compat
                  default for existing callers.
                - ``"safetensors"``: a ``.safetensors`` file with the
                  net's tensors as the data section and
                  NNParams + NNModelParams + NNIterationDataPoint + transform
                  recipes
                  JSON-serialized into the metadata dict (str→str only,
                  per the safetensors spec). A NumPy bool, integer or
                  float scalar in a record (a custom step's ``loss`` or
                  ``extra``, say) is stored as the Python number it holds;
                  a value JSON cannot hold (a tensor, a NumPy
                  ``longdouble`` or ``timedelta64``, an arbitrary object)
                  raises ``TypeError`` naming its type before any file is
                  written. Safe to mmap, readable by
                  any safetensors reader, and proof against
                  arbitrary-code-execution on load. Requires the
                  ``thekaveh-nnx[hub]`` extra. Portable, so a runtime-only
                  module (``reconstructible=False``) is rejected
                  with ``MissingModelFactoryError`` before anything is
                  written. Likewise a recorded transform NNx cannot replay
                  from data, such as a callback's own train-end transform, is
                  rejected with ``ValueError`` naming it, as
                  ``NNModel.save_pretrained`` refuses it; such a checkpoint
                  is written with ``format="pickle"``.

        Both formats write to a hidden temporary file beside ``path``
        (``.<name>.<random>``), flush it to disk and rename it into place,
        so an interrupted save can never leave a half-written checkpoint at
        the destination — matching the atomicity guarantee NNRun.save
        offers for YAML/CSV. A symlink at ``path`` is replaced, never
        written through; any other non-regular file there (a directory,
        FIFO, socket or device, or a symlink to one) is refused with
        ``OSError`` before anything is written.
        """
        if format not in ("pickle", "safetensors"):  # before any directory is created
            raise ValueError(f"unknown checkpoint format: {format!r} (expected 'pickle' or 'safetensors')")
        _atomic_io.refuse_non_regular(path)  # FIX-225: a FIFO or device node at path is never renamed over
        metadata: dict[str, str] = {}
        if format == "safetensors":
            self._require_portable()  # before any directory or file is created
            self._require_replayable()
            # A record value JSON cannot hold raises TypeError here, before any directory exists.
            metadata = self._safetensors_metadata()
        dir_path = os.path.dirname(path)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)  # a concurrent writer may create it first

        if format == "pickle":
            _atomic_torch_save(self, path)
            return
        self._to_safetensors_file(path, metadata)

    def _require_portable(self) -> None:
        if not self.reconstructible:
            from ...models import MissingModelFactoryError

            raise MissingModelFactoryError(
                f"a safetensors checkpoint is portable, but {self.model_params.net} is a runtime-only module "
                "(reconstructible=False) with no model factory to rebuild it; register one "
                "(nnx.models.register_model_factory) and train from a ModelSpec, or keep format='pickle'"
            )

    def _require_replayable(self) -> None:
        """Refuse a recorded transform NNx cannot replay from data, before
        anything is written (the same condition ``save_pretrained`` applies)."""
        from ...transforms import _unportable_transform

        unportable = _unportable_transform(self.transforms)
        if unportable is not None:
            raise ValueError(
                f'to_file(format="safetensors") refused before writing anything: {unportable}; '
                "NNModel.from_checkpoint replays only operations NNx rebuilds from data (nnx.transforms recipe "
                'operations, a torchao QAT conversion); write this checkpoint with format="pickle" instead, '
                "which save_pretrained and export_bundle also refuse"
            )

    def _safetensors_metadata(self) -> dict[str, str]:
        """The safetensors metadata of this checkpoint. A record value JSON
        cannot hold raises ``TypeError`` naming its type, so ``to_file``
        encodes it before it creates any directory or file."""
        # safetensors metadata is str→str only — every value must be a
        # string. We JSON-encode each subsection so the reader can parse
        # them back without ambiguity; NumPy scalars in a custom step's
        # records are stored as the Python numbers they hold.
        return {
            "nnx_format_version": _SAFETENSORS_FORMAT_VERSION,
            "model_params": _metadata_json(self.model_params.state()),
            "net_params": _metadata_json(self.net_params.state() if self.net_params is not None else None),
            "idp": _metadata_json(self.idp.state()),
            "transforms": _metadata_json([transform.state() for transform in self.transforms]),
            "training_state_id": self.training_state_id or "",
            "training_state_present": _metadata_json(self.training_state_present),
        }

    def _to_safetensors_file(self, path: str, metadata: dict[str, str]) -> None:
        """Atomic safetensors write of the tensors with ``metadata`` (from
        :meth:`_safetensors_metadata`). Requires the ``thekaveh-nnx[hub]`` extra.
        Reached only through :meth:`to_file`, which refuses a runtime-only
        module first."""
        save_file = require("safetensors.torch", 'NNCheckpoint.to_file(format="safetensors")').save_file

        # safetensors save_file doesn't accept OrderedDict (only dict). The
        # iteration order is preserved either way in Python 3.7+, so coerce.
        # Detach drops any autograd graph attached to live params; clone
        # breaks storage sharing — safetensors rejects tied tensors
        # (TransformerNN's tok_embed/lm_head share storage by default,
        # and .contiguous() is a no-op on already-contiguous views).
        # On reload, load_state_dict assigns both identical copies back
        # into the tied parameter, so the tie survives the round-trip.
        tensors = _tensor_state_dict(self.net_state, operation="safetensors checkpoint export")

        fd, tmp = tempfile.mkstemp(prefix=f".{os.path.basename(path)}.", dir=os.path.dirname(os.path.abspath(path)))
        os.close(fd)
        try:
            save_file(tensors, tmp, metadata=metadata)
            with open(tmp, "rb+") as handle:  # durable before the rename, like the pickle path
                _atomic_io.full_fsync(handle.fileno())
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)

    def save(
        self,
        run: str,
        type: Checkpoints,
        root: Optional[str] = None,
        optimizer_state: Optional[dict[str, Any]] = None,
        scheduler_state: Optional[dict[str, Any]] = None,
        scaler_state: Optional[dict[str, Any]] = None,
        rng_state: Optional[dict[str, Any]] = None,
        completed_epoch: Optional[int] = None,
        resume_net_state: Optional[dict[str, Any]] = None,
        optimizer_type: Optional[str] = None,
        scheduler_type: Optional[str] = None,
        optimizer_topology: Optional[list[list[dict[str, Any]]]] = None,
        optimizer_factory: Optional[dict[str, Any]] = None,
        components: Optional[dict[str, Any]] = None,
        optimizers_state: Optional[dict[str, Any]] = None,
        schedulers_state: Optional[dict[str, Any]] = None,
        optimizer_types: Optional[dict[str, str]] = None,
        scheduler_types: Optional[dict[str, str]] = None,
        optimizer_topologies: Optional[dict[str, list[list[dict[str, Any]]]]] = None,
        optimizer_factories: Optional[dict[str, Optional[dict[str, Any]]]] = None,
        precision: Optional[dict[str, Any]] = None,
        compile: Optional[dict[str, Any]] = None,
        distributed: Optional[dict[str, Any]] = None,
        counters: Optional[dict[str, Any]] = None,
        optimizer_config: Optional[dict[str, Any]] = None,
        scheduler_config: Optional[dict[str, Any]] = None,
        optimizer_configs: Optional[dict[str, dict[str, Any]]] = None,
        scheduler_configs: Optional[dict[str, Optional[dict[str, Any]]]] = None,
    ) -> None:
        """Save the checkpoint to disk atomically.

        Every save is a resume point: a manifest
        (``<tag>.pt.manifest.json``, written last) stamps it with the tag's
        generation ordinal, the checkpoint id and the SHA-256 of each file it
        consists of, so a resume refuses a torn, mixed or corrupted point
        (:meth:`verify`). Files are flushed to stable storage
        (``F_FULLFSYNC`` on macOS, ``fsync`` elsewhere) before they are
        renamed into place, and a Ctrl-C arriving meanwhile is held until the point is
        complete. ``counters`` (the run's logical position: ``global_step``,
        ``committed_updates``, ``planned_n_epochs``) rides in the training
        state. A ``run`` that ends in a space or a dot, or is empty or ``..``
        once stripped, is refused with ``ValueError`` before anything is
        written: Windows would read it as another directory's name.

        ``components`` is the ``ComponentRegistry.collect()``
        mapping of every registered component's versioned state; it lives
        in the same generation sidecar as the optimizer state, so a model
        and component state from different generations are never paired.
        ``optimizers_state`` / ``schedulers_state`` (with their
        ``*_types``, ``optimizer_topologies`` and ``optimizer_factories``)
        carry a multi-optimizer ``Trainer``'s name-keyed states; either
        ``optimizer_state`` or ``optimizers_state`` makes the checkpoint
        stateful. ``optimizer_config`` / ``scheduler_config`` (name-keyed:
        ``optimizer_configs`` / ``scheduler_configs``) record the configured
        hyperparameters the restored states replace, which a stateful
        resume compares with its own; ``None`` (and a sidecar
        written before them) leaves the comparison to the source
        ``run.yaml``.

        When `optimizer_state` is supplied, a generation-addressed sibling
        file holds the training state, plus a fixed-name compatibility alias (a hard link to it; a copy where the filesystem refuses hard links).
        This sidecar is used by NNModel.train when NNTrainParams'
        resume_from_run_id / resume_from_checkpoint name this checkpoint, to
        warm-resume with the prior optimizer momentum / Adam state.

        The immutable generation sidecar is committed first and the checkpoint
        second. The checkpoint names the sidecar it owns, so interruption
        between replacements leaves the previous generation resumable.
        """
        ckpt_path = _checkpoint_path(run, type, root=root, new=True)
        checkpoints_dir = os.path.dirname(ckpt_path)
        if not os.path.isdir(checkpoints_dir):
            os.makedirs(checkpoints_dir, exist_ok=True)
            # The new checkpoints/ entry is durable before the first point is
            # published there: the run's first LAST stays reachable (#552).
            _atomic_io.fsync_directory(os.path.dirname(checkpoints_dir))
        sidecar_path = ckpt_path + ".opt.pt"
        with FileLock(ckpt_path + ".lock"):
            ordinal = _next_generation(ckpt_path)
            completed = self.idp.epoch_idx if completed_epoch is None else completed_epoch
            if optimizer_state is None and optimizers_state is None:
                fd, weights_tmp = tempfile.mkstemp(
                    prefix=f".{os.path.basename(ckpt_path)}.", dir=os.path.dirname(ckpt_path)
                )
                os.close(fd)  # the save replaces it: nothing is removed before the point is published
                try:
                    weights_only = replace(self, training_state_id=None, training_state_present=False)
                    digest = _atomic_torch_save(weights_only, weights_tmp)  # to_file's pickle, hashed as written
                    manifest = _manifest(ordinal, None, completed, counters, {os.path.basename(ckpt_path): digest})
                    _publish(ckpt_path, weights_tmp, manifest)
                finally:
                    if os.path.exists(weights_tmp):
                        os.remove(weights_tmp)
                if os.path.exists(sidecar_path):
                    os.remove(sidecar_path)
                for generation_sidecar in _generation_sidecar_paths(ckpt_path):
                    os.remove(generation_sidecar)
                return

            generation = uuid.uuid4().hex
            stamped = replace(self, training_state_id=generation, training_state_present=True)
            training_state = {
                "nnx_training_state_version": _TRAINING_STATE_FORMAT_VERSION,
                "checkpoint_id": generation,
                "optimizer": optimizer_state,
                "optimizer_type": optimizer_type,
                "optimizer_topology": optimizer_topology,
                # Registered-factory identity ({id, version, config}); absent
                # (None) for built-in optimizers and older sidecars.
                "optimizer_factory": optimizer_factory,
                # #502: the configured optimizer / scheduler hyperparameters
                # the states below replace on a stateful resume (None when
                # unrecorded; older sidecars lack the keys).
                "optimizer_config": optimizer_config,
                "scheduler_config": scheduler_config,
                "scheduler": scheduler_state,
                "scheduler_type": scheduler_type,
                "scaler": scaler_state,
                "rng": rng_state,
                "completed_epoch": completed,
                # #394: the resume point's generation ordinal and the run's
                # logical position (None when the caller keeps none).
                "generation": ordinal,
                "counters": counters,
                "model": resume_net_state,
                # FEAT-005: checkpointable components and Trainer's named
                # optimizers / schedulers (None when absent).
                "components": components,
                "optimizers": optimizers_state,
                "optimizer_types": optimizer_types,
                "optimizer_topologies": optimizer_topologies,
                "optimizer_factories": optimizer_factories,
                "optimizer_configs": optimizer_configs,
                "scheduler_configs": scheduler_configs,
                "schedulers": schedulers_state,
                "scheduler_types": scheduler_types,
                # FEAT-028: the run's resolved precision record (None when
                # absent; older sidecars lack the key).
                "precision": precision,
                # FEAT-029: the fit's compile record (None for an eager run;
                # older sidecars lack the key). Weights are always the eager
                # module's: no wrapper prefix ever reaches net_state.
                "compile": compile,
                # FEAT-030: a DDP run's world size, partitions and every
                # rank's RNG streams (None for a single-process run).
                "distributed": distributed,
            }
            fd, checkpoint_tmp = tempfile.mkstemp(
                prefix=f".{os.path.basename(ckpt_path)}.", dir=os.path.dirname(ckpt_path)
            )
            os.close(fd)
            os.remove(checkpoint_tmp)
            generation_sidecar_path = _generation_sidecar_path(ckpt_path, generation)
            try:
                # to_file's pickle and the sidecar, each hashed as it is written (FEAT-045)
                files = {
                    os.path.basename(ckpt_path): _atomic_torch_save(stamped, checkpoint_tmp),
                    os.path.basename(generation_sidecar_path): _atomic_torch_save(
                        training_state, generation_sidecar_path
                    ),
                }
                _publish(ckpt_path, checkpoint_tmp, _manifest(ordinal, generation, completed, counters, files))
                # the legacy alias: a hard link to the generation sidecar, so its bytes are written once (FIX-165);
                # a resume reads the generation sidecar, so the alias is never flushed (FIX-030)
                _publish_alias(generation_sidecar_path, sidecar_path, training_state)
                for old_sidecar in _generation_sidecar_paths(ckpt_path):
                    if old_sidecar != generation_sidecar_path:
                        os.remove(old_sidecar)
            finally:
                if os.path.exists(checkpoint_tmp):
                    os.remove(checkpoint_tmp)

    @staticmethod
    def resume_point(run: str, type: Checkpoints, root: Optional[str] = None) -> Optional[dict[str, Any]]:
        """The manifest stamping this checkpoint's resume point —
        ``generation``, ``checkpoint_id``, ``completed_epoch``,
        ``global_step``, ``committed_updates``, ``planned_n_epochs`` and the
        ``files`` with their SHA-256 — or ``None`` for a checkpoint without
        a manifest. Read as is: after an interrupted publish
        the live manifest may name the previous checkpoint while a staged one
        describes the published files — :meth:`verify` checks both and
        returns the one that matches. ``run="best"`` reads the run the
        ``runs/best`` pointer names (``None`` when no run holds it), as
        :meth:`load` does."""
        target = _read_checkpoint_path(run, type, root=root)
        return None if target is None else _read_manifest(target[1])

    @staticmethod
    def verify(run: str, type: Checkpoints, root: Optional[str] = None) -> Optional[dict[str, Any]]:
        """Check a resume point before anything is restored from it and
        return its manifest (``None`` for a checkpoint without one, which
        loads as before). Raises :class:`ResumePointError` naming the reason:
        a listed file missing or a manifest naming another checkpoint
        (*torn*), files of different generations (*mixed*), or a file whose
        SHA-256 differs (*digest mismatch*). Every listed file is hashed; only
        the matching training-state sidecar is deserialized, with
        ``torch.load(weights_only=True)``, to compare its generation; no
        checkpoint data is written (only the checkpoint's lock file
        is taken, created when missing): a point whose writer stopped between
        publishing the checkpoint and its live manifest is recognized by its
        staged manifest — every digest matching — and that manifest is
        returned (the writer's next save makes it live). In a run directory
        this process can read but not write (a read-only mount, an archived
        run), the lock file cannot be created or opened: the check then runs
        without the lock, and so do :meth:`load_training_state` and
        :meth:`load_with_training_state`. ``run="best"`` checks the run the
        ``runs/best`` pointer names (``None`` when no run holds it), as
        :meth:`load` does."""
        target = _existing_checkpoint(run, type, root=root)
        if target is None:
            return None
        run, ckpt_path = target
        label = f"{run}/{type}"
        directory = os.path.dirname(ckpt_path)
        name = os.path.basename(ckpt_path)
        if not os.path.isdir(directory):
            return None
        with _reader_lock(ckpt_path + ".lock"):  # one consistent view against a concurrent writer
            manifest = _read_manifest(ckpt_path)
            problem = None if manifest is None else _manifest_problem(directory, name, manifest)
            if manifest is None or problem is not None:
                staged = _read_staged_manifest(ckpt_path)
                if staged is not None and _manifest_problem(directory, name, staged) is None:
                    manifest, problem = staged, None
            if manifest is None:
                return None
            if problem is not None:
                raise ResumePointError(f"{label}: {problem}")
            checkpoint_id = manifest.get("checkpoint_id")
            if checkpoint_id is not None:
                sidecar = os.path.join(directory, f"{name}.opt.{checkpoint_id}.pt")
                try:
                    state = torch.load(sidecar, map_location="cpu", weights_only=True, mmap=True)
                except FileNotFoundError as error:
                    raise ResumePointError(
                        f"{label}: torn resume point — {os.path.basename(sidecar)} is missing"
                    ) from error
                if (
                    isinstance(state, dict)
                    and "generation" in state
                    and state["generation"] != manifest.get("generation")
                ):
                    raise ResumePointError(
                        f"{label}: mixed resume point — the manifest is generation {manifest.get('generation')}, "
                        f"the training state generation {state['generation']}"
                    )
        return manifest

    @staticmethod
    def load_training_state(
        run: str,
        type: Checkpoints,
        root: Optional[str] = None,
        map_location: Any = "cpu",
    ) -> Optional[dict[str, Any]]:
        """Load and validate the resumable optimizer/scheduler/scaler bundle.

        Legacy optimizer-only sidecars are normalized into the new mapping so
        checkpoints written by older NNx versions remain resumable.

        Returns ``None`` — without creating ``runs/<run>/`` — when the run
        directory does not exist; the run ID is still validated first.
        ``run="best"`` reads the run the ``runs/best`` pointer names
        (``None`` when no run holds it), as :meth:`load` does.
        """
        target = _existing_checkpoint(run, type, root=root)
        if target is None:
            return None
        checkpoint_path = target[1]
        with _reader_lock(checkpoint_path + ".lock"):
            checkpoint = NNCheckpoint.from_file(checkpoint_path, map_location=map_location)
            return NNCheckpoint._load_training_state_unlocked(checkpoint_path, checkpoint, map_location)

    @staticmethod
    def load_with_training_state(
        run: str,
        type: Checkpoints,
        root: Optional[str] = None,
        map_location: Any = "cpu",
    ) -> tuple[Optional[NNCheckpoint], Optional[dict[str, Any]]]:
        """Atomically load a checkpoint and its matching training-state bundle.

        Returns ``(None, None)`` — without creating ``runs/<run>/`` — when
        the run directory does not exist; the run ID is still validated.
        ``run="best"`` reads the run the ``runs/best`` pointer names
        (``(None, None)`` when no run holds it), as :meth:`load` does.
        """
        target = _existing_checkpoint(run, type, root=root)
        if target is None:
            return None, None
        checkpoint_path = target[1]
        with _reader_lock(checkpoint_path + ".lock"):
            checkpoint = NNCheckpoint.from_file(checkpoint_path, map_location=map_location)
            state = NNCheckpoint._load_training_state_unlocked(checkpoint_path, checkpoint, map_location)
            return checkpoint, state

    @staticmethod
    def _load_resume_point(
        run: str,
        type: Checkpoints,
        verified: Mapping[str, Any],
        root: Optional[str] = None,
        map_location: Any = "cpu",
    ) -> tuple[Optional[NNCheckpoint], Optional[dict[str, Any]]]:
        """:meth:`load_with_training_state` of the resume point
        :meth:`verify` returned (#537). In the same lock hold, it refuses
        with :class:`ResumePointError` a tag published again since: its
        manifests (the live one, or a staged one :meth:`verify` may have
        read) no longer name the verified generation, or the loaded
        checkpoint is not the verified checkpoint id. Nothing is hashed
        again — the point was verified once — except a weights-only
        checkpoint (no id to compare) whose manifests disagree: a republish
        that stopped between publishing its checkpoint and its live manifest
        leaves the verified generation live over the next one's file, which
        only its digest tells apart."""
        target = _existing_checkpoint(run, type, root=root)
        if target is None:
            return None, None
        run, checkpoint_path = target
        label = f"{run}/{type}"
        changed = f"{label}: the resume point changed while it was being read"
        retry = "— retry once its writer has finished"
        with _reader_lock(checkpoint_path + ".lock"):
            generation = verified.get("generation")
            published = [m for m in (_read_manifest(checkpoint_path), _read_staged_manifest(checkpoint_path)) if m]
            generations = [manifest.get("generation") for manifest in published]
            if generation not in generations:
                now = generations[0] if generations else None
                raise ResumePointError(
                    f"{changed} (generation {generation} was verified, generation {now} is published) {retry}"
                )
            if verified.get("checkpoint_id") is None and set(generations) != {generation}:
                name = os.path.basename(checkpoint_path)
                if file_sha256(checkpoint_path) != verified.get("files", {}).get(name):
                    now = next(value for value in generations if value != generation)
                    raise ResumePointError(
                        f"{changed} (generation {generation} was verified, {name} is generation {now}'s) {retry}"
                    )
            checkpoint = NNCheckpoint.from_file(checkpoint_path, map_location=map_location)
            loaded_id = getattr(checkpoint, "training_state_id", None)
            if checkpoint is not None and loaded_id != verified.get("checkpoint_id"):
                raise ResumePointError(
                    f"{changed} (checkpoint {verified.get('checkpoint_id')} was verified, {loaded_id} is "
                    f"published) {retry}"
                )
            state = NNCheckpoint._load_training_state_unlocked(checkpoint_path, checkpoint, map_location)
            return checkpoint, state

    @staticmethod
    def _load_training_state_unlocked(
        checkpoint_path: str,
        checkpoint: Optional[NNCheckpoint],
        map_location: Any = "cpu",
    ) -> Optional[dict[str, Any]]:
        sidecar_path = checkpoint_path + ".opt.pt"
        if checkpoint is not None and getattr(checkpoint, "training_state_present", None) is False:
            return None
        checkpoint_id = getattr(checkpoint, "training_state_id", None) if checkpoint is not None else None
        if checkpoint_id is not None:
            generation_path = _generation_sidecar_path(checkpoint_path, checkpoint_id)
            if os.path.exists(generation_path):
                sidecar_path = generation_path
        if not os.path.exists(sidecar_path):
            if checkpoint_id is not None:
                raise ValueError(
                    "checkpoint references a missing training-state sidecar; "
                    "resume from another checkpoint or restore the owned sidecar"
                )
            return None
        state = torch.load(sidecar_path, weights_only=True, map_location=map_location)
        if not isinstance(state, dict):
            raise ValueError(f"malformed training-state sidecar: expected a mapping, got {type(state).__name__}")
        if "nnx_training_state_version" not in state:
            if checkpoint_id is not None:
                raise ValueError(
                    "versioned checkpoint cannot use a legacy optimizer-only sidecar; "
                    "restore its matching generation-addressed training state"
                )
            return {
                "nnx_training_state_version": 0,
                "checkpoint_id": None,
                "optimizer": state,
                "optimizer_type": None,
                "optimizer_topology": None,
                "scheduler": None,
                "scheduler_type": None,
                "scaler": None,
                "rng": None,
                "completed_epoch": checkpoint.idp.epoch_idx if checkpoint is not None else None,
            }
        if checkpoint_id is None:
            # Cleanup can be interrupted after an optimizerless checkpoint
            # commits. Any remaining versioned sidecars are stale and unowned.
            return None
        version = state["nnx_training_state_version"]
        if type(version) is not int or not 1 <= version <= _TRAINING_STATE_FORMAT_VERSION:
            raise ValueError(
                f"unsupported training-state sidecar version {version!r}; "
                f"this NNx version supports 1..{_TRAINING_STATE_FORMAT_VERSION}"
            )
        if checkpoint_id != state.get("checkpoint_id"):
            raise ValueError(
                "checkpoint and training-state sidecar do not match; "
                "the previous save was interrupted, so resume from another checkpoint"
            )
        return state

    @staticmethod
    def load_optimizer_state(
        run: str,
        type: Checkpoints,
        root: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        """Load the optimizer state sidecar for a checkpoint. Returns None
        when no sidecar exists (e.g., checkpoints written without resume
        support), or when ``run="best"`` and no run holds the ``runs/best``
        pointer.

        The sidecar itself is read with ``weights_only=True``. Locating it
        reads the checkpoint through :meth:`load_training_state`, which
        loads a pickle-format checkpoint with ``NNCheckpoint.from_file``:
        trust the run directory as you would for ``from_file``."""
        state = NNCheckpoint.load_training_state(run, type, root=root)
        return None if state is None else state["optimizer"]

    @staticmethod
    def from_file(path: str, map_location: Any = "cpu") -> Optional[NNCheckpoint]:
        """Load an NNCheckpoint from disk, auto-detecting pickle vs safetensors.

        Returns ``None`` if the path doesn't exist or the loaded pickle
        object isn't an NNCheckpoint instance.

        Dispatch is by magic bytes:

        - ``torch.save`` writes a ZIP archive in modern PyTorch
          (``_use_new_zipfile_serialization=True`` is the default since
          PyTorch 1.6), so the file starts with ``b"PK\\x03\\x04"``.
        - Legacy ``torch.save`` (with the zipfile serialization disabled)
          and bare pickle files begin with ``\\x80`` (the pickle PROTO
          opcode for protocol >= 2).
        - safetensors files begin with a little-endian u64 header length
          followed by a JSON object — byte 8 is always ``{``. The u64's
          LOW byte can legitimately be ``0x80`` (any header length
          ≡ 128 mod 256), which would collide with the pickle PROTO
          opcode — so safetensors is positively identified by byte 8
          BEFORE the ``\\x80`` pickle check. The ZIP magic is checked
          first of all (a ZIP's byte 8 is the compression method, never
          ``{``; a torch-LEGACY pickle has the fixed magic byte ``0xf9``
          at offset 8, and a protocol ≥ 4 bare pickle has a frame-length
          byte there, ``0x00`` for any file under a terabyte. A
          protocol-2/3 *bare* pickle's byte 8 is content-dependent, but
          NNx never produces bare pickles and such a file failed under
          the old routing too).

        Anything matching none of the positive sniffs falls through to
        the safetensors loader, whose error on a genuinely corrupt file
        is clearer than a misleading unpickle attempt.

        SECURITY: the pickle branch calls ``torch.load(weights_only=False)``,
        which unpickles arbitrary Python objects. NEVER call this on a
        checkpoint file from an untrusted source — a malicious .pt file
        can execute arbitrary code at load time. The default
        ``./runs/<id>/checkpoints/`` layout assumes the files were
        produced locally by NNCheckpoint.save. For untrusted sources,
        use the safetensors path on save and load: safetensors has no
        arbitrary-code path.
        """
        if not os.path.exists(path):
            return None
        if os.path.isdir(path) and os.path.exists(os.path.join(path, "bundle.json")):
            raise ValueError(
                f"{path!r} is an NNx run bundle, not a checkpoint file; read it with nnx.bundles "
                "(inspect_bundle / validate_bundle / reconstruct_bundle), which never unpickles"
            )
        parent = os.path.dirname(os.path.abspath(path))
        grandparent = os.path.dirname(parent)
        if os.path.isfile(os.path.join(parent, "bundle.json")) or (
            os.path.basename(parent).startswith("g-") and os.path.isfile(os.path.join(grandparent, "bundle.json"))
        ):
            raise ValueError(
                f"{path!r} is a file of an NNx run bundle, not a checkpoint; read the bundle directory with "
                "nnx.bundles.reconstruct_bundle"
            )

        with open(path, "rb") as f:
            head = f.read(9)
        if not head:
            return None

        # Modern torch-save ZIP container.
        if head[:4] == b"PK\x03\x04":
            return NNCheckpoint._from_pickle_file(path, map_location=map_location)
        # safetensors: byte 8 is the opening brace of the JSON header.
        # Checked BEFORE the \x80 pickle sniff — see the docstring.
        if len(head) == 9 and head[8:9] == b"{":
            return NNCheckpoint._from_safetensors_file(path, map_location=map_location)
        # Legacy / bare-pickle protocol prefix.
        if head[:1] == b"\x80":
            return NNCheckpoint._from_pickle_file(path, map_location=map_location)
        return NNCheckpoint._from_safetensors_file(path, map_location=map_location)

    @staticmethod
    def _from_pickle_file(path: str, map_location: Any = "cpu") -> Optional[NNCheckpoint]:
        """Load the legacy pickle format (a torch.save'd NNCheckpoint)."""
        # NNCheckpoint files are pickled Python objects (not bare state dicts),
        # so the weights_only=True default introduced in torch>=2.6 would raise
        # UnpicklingError. See the security note in `from_file` before
        # widening this to externally-sourced files.
        ret = torch.load(path, weights_only=False, map_location=map_location)

        if not isinstance(ret, NNCheckpoint):
            return None

        # Checkpoints pickled before transform metadata was introduced have
        # no value for the new slot. Normalize them to the empty legacy form.
        if not hasattr(ret, "transforms"):
            object.__setattr__(ret, "transforms", ())
        if not hasattr(ret, "training_state_id"):
            object.__setattr__(ret, "training_state_id", None)
        if not hasattr(ret, "training_state_present"):
            object.__setattr__(ret, "training_state_present", None)

        return ret

    @staticmethod
    def _from_safetensors_file(path: str, map_location: Any = "cpu") -> NNCheckpoint:
        """Load a safetensors-format NNCheckpoint. Requires `thekaveh-nnx[hub]`."""
        if _is_bundle_payload(path):  # from the header alone, before any tensor or optional import
            raise ValueError(
                f"{path!r} is a payload of an NNx run bundle, not a checkpoint; read the bundle directory "
                "with nnx.bundles.reconstruct_bundle"
            )
        safe_open = require("safetensors", "NNCheckpoint.from_file of a safetensors file").safe_open

        net_state: OrderedDict[str, torch.Tensor] = OrderedDict()
        if not isinstance(map_location, (str, torch.device)):
            raise TypeError(
                "safetensors checkpoint map_location must be a device string or torch.device; "
                f"got {type(map_location).__name__}"
            )
        device = str(map_location)
        with safe_open(path, framework="pt", device=device) as f:
            meta = f.metadata() or {}
            # Preserve key order — safetensors guarantees insertion-order on
            # iteration in v0.5+; we rebuild the OrderedDict for parity with
            # the pickle path.
            for k in f.keys():
                net_state[k] = f.get_tensor(k)

        version = meta.get("nnx_format_version")
        if version != _SAFETENSORS_FORMAT_VERSION:
            raise ValueError(
                f"unsupported safetensors checkpoint format version {version!r}; "
                f"expected {_SAFETENSORS_FORMAT_VERSION!r}"
            )
        # The id names the generation sidecar a resume reads, so it is a path component: only the
        # uuid4 hex form the writer records is accepted (never a separator or a ".." segment).
        training_state_id = meta.get("training_state_id") or None
        if training_state_id is not None and not re.fullmatch(r"[0-9a-f]{32}", training_state_id):
            raise ValueError(
                f"malformed training-state id {training_state_id!r} in {path!r}: expected the 32-character "
                "lowercase hex id the writer records"
            )
        return NNCheckpoint(
            idp=_idp_from_nested_state(json.loads(meta["idp"])),
            model_params=NNModelParams.from_state(json.loads(meta["model_params"])),
            net_params=_net_params_from_json(meta["net_params"]),
            net_state=net_state,
            transforms=tuple(
                NNCheckpointTransform.from_state(state) for state in json.loads(meta.get("transforms", "[]"))
            ),
            training_state_id=training_state_id,
            training_state_present=json.loads(meta.get("training_state_present", "null")),
        )

    @staticmethod
    def load(
        run: str,
        type: Checkpoints,
        root: Optional[str] = None,
        map_location: Any = "cpu",
    ) -> Optional[NNCheckpoint]:
        """Load run ``run``'s ``type`` checkpoint, or ``None`` when it is
        absent. ``run="best"`` (or a case variant the filesystem opens as
        ``runs/best``) reads the run `NNRun.best_id` names, in the symlink
        and the ``best/POINTER.txt`` layout alike, and returns ``None`` when
        no run holds the pointer."""
        target = _read_checkpoint_path(run, type, root=root)
        return None if target is None else NNCheckpoint.from_file(path=target[1], map_location=map_location)
