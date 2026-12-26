"""Opt-in ``torch.compile`` for the built-in step's or an objective's FP32/BF16 training forward.

``model.train(params, compile=CompileSpec())`` compiles the forward pass the
built-in step or an objective runs (and validation inside the fit), and nothing else:

- **The canonical module stays canonical.** The compiled wrapper is a
  per-run object beside ``model.net``, never assigned to it: optimizers,
  ``summary``, checkpoints (``net_state`` keys stay free of ``_orig_mod.``),
  Hub and ONNX export and weight tying all read the eager module. Every
  ``train()`` call (a resume included) builds a fresh wrapper, and the
  wrapper is dropped when the fit ends — prediction, evaluation and
  generation after training are eager (a ``predict`` / ``evaluate`` a
  callback runs *during* the fit goes through the wrapper).
- **Scope.** Built-in nets (not graph nets or custom modules), FP32 or BF16 (FP16 is refused), the default train step or an objective (no ``train_step_fn``; an objective calls the net through ``ObjectiveContext.forward``), and no topology-changing callback
  (``QATLifecycleCallback`` and anything else declaring
  ``checkpoint_transforms``), and no ``eager``, ``eager_debug`` or
  ``eager_noexcept`` backend for a net with ``activation_checkpointing`` and
  dropout (they redraw the masks in backward, which gives wrong gradients):
  each is refused before any run is reserved. Distributed (DDP) and
  quantized training are not covered, and **no speedup is guaranteed** —
  measure with :mod:`nnx.benchmarking`.
- **Failure policy.** ``on_failure="error"`` (default) raises
  :class:`CompileFailed` when a compiled forward fails to compile;
  ``on_failure="eager"`` re-runs *that forward* eagerly — from the RNG
  state and buffers it started with — and trains the rest of the run
  eager, recording the restart. A failure that the eager re-run also hits
  is the forward's own error: it propagates and the record is unchanged.
  Hitting dynamo's recompile limit is a failure too (where torch can
  report it), never a silent eager fallback; the limit is per code object
  and process-wide, so each fit gets it afresh on top of the entries
  earlier fits of the net class hold (``torch._dynamo.reset()`` clears
  them). Only the forward is retried:
  a failure after it — a backward that fails to compile (recorded
  ``failed``, stage ``backward``), clipping, the optimizer step —
  propagates unchanged, so a partly applied update is never replayed.
- **Recorded.** :class:`CompileRecord` holds what was requested (backend,
  options, policy, torch version) and what took effect (``pending`` until
  the first compiled forward, then ``compiled`` with full or partial graph
  capture, ``eager`` after a restart, ``failed`` when compilation failed
  under the ``error`` policy). The same record is on ``NNRun.compile``, in
  ``runs/<id>/metadata.yaml``, in every stateful checkpoint's training
  state (``"compile"``) and, with a provenance manifest, in
  ``attempt.json``; it is never part of the run id. The run and its
  checkpoints carry the record as of their last commit; ``attempt.json``
  as of the attempt's end, so a failure after the last commit shows there
  only. ``graph_breaks`` counts the breaks of the first compiled call when
  it compiled; a frame served from dynamo's cache (the same model, or
  class, compiled earlier in the process) leaves it ``None`` — capture
  unknown — and torch then reuses the cached graphs even under
  ``fullgraph=True``.

``fullgraph=False`` allows graph breaks (partial capture, counted in
``CompileRecord.graph_breaks``); ``fullgraph=True`` rejects them, which the
failure policy then handles.

The forward benchmarks of :mod:`nnx.benchmarking` compile through the same
recompile allowance, failure policy and compiled-nothing check, without
gradients, and carry a :class:`CompileRecord` on their reports.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Optional

import torch

__all__ = [
    "COMPILE_FAILURE_POLICIES",
    "COMPILE_MODES",
    "CompileFailed",
    "CompileRecord",
    "CompileSpec",
]

COMPILE_MODES: tuple[str, ...] = ("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs")
"""``torch.compile`` modes a :class:`CompileSpec` accepts (``None`` is torch's default)."""

COMPILE_FAILURE_POLICIES: tuple[str, ...] = ("error", "eager")
"""What a compile failure does: raise, or restart the forward eagerly."""

REDRAWING_BACKENDS: tuple[str, ...] = ("eager", "eager_debug", "eager_noexcept")
"""torch's debug backends that run dynamo's graph without AOTAutograd: a checkpointed region
is recomputed with new dropout masks, so its gradients are wrong."""

COMPILE_STATES: tuple[str, ...] = ("pending", "compiled", "eager", "failed")


class CompileFailed(RuntimeError):
    """A compiled forward failed to compile under ``on_failure="error"``;
    ``__cause__`` is torch's error and ``record`` the run's
    :class:`CompileRecord` (effective state ``failed``)."""

    def __init__(self, message: str, record: CompileRecord) -> None:
        super().__init__(message)
        self.record = record


@dataclass(frozen=True, kw_only=True, slots=True)
class CompileSpec:
    """What to compile with: a ``torch.compile`` ``backend`` (default
    ``"inductor"``), its ``mode`` (one of :data:`COMPILE_MODES`, or ``None``),
    ``fullgraph`` (reject graph breaks), ``dynamic`` (``None`` lets torch
    decide) and ``on_failure`` (``"error"`` or ``"eager"``), which applies
    to a fit's forward and to :mod:`nnx.benchmarking`'s compiled forwards."""

    backend: str = "inductor"
    mode: Optional[str] = None
    fullgraph: bool = False
    dynamic: Optional[bool] = None
    on_failure: str = "error"

    def __post_init__(self) -> None:
        if not isinstance(self.backend, str) or not self.backend:
            raise ValueError(f"CompileSpec.backend must be a non-empty backend name, got {self.backend!r}")
        if self.mode is not None and self.mode not in COMPILE_MODES:
            raise ValueError(f"CompileSpec.mode must be one of {COMPILE_MODES} or None, got {self.mode!r}")
        if not isinstance(self.fullgraph, bool):
            raise TypeError(f"CompileSpec.fullgraph must be a bool, got {self.fullgraph!r}")
        if self.dynamic is not None and not isinstance(self.dynamic, bool):
            raise TypeError(f"CompileSpec.dynamic must be a bool or None, got {self.dynamic!r}")
        if self.mode is not None and self.backend != "inductor":
            raise ValueError(f"CompileSpec.mode applies to the inductor backend only, not {self.backend!r}")
        if self.on_failure not in COMPILE_FAILURE_POLICIES:
            raise ValueError(
                f"CompileSpec.on_failure must be one of {COMPILE_FAILURE_POLICIES}, got {self.on_failure!r}"
            )

    def options(self) -> dict[str, Any]:
        """The keyword options passed to ``torch.compile``."""
        return {"mode": self.mode, "fullgraph": self.fullgraph, "dynamic": self.dynamic}

    def state(self) -> dict[str, Any]:
        """Fields that differ from their defaults (``{}`` for the defaults)."""
        state: dict[str, Any] = {}
        if self.backend != "inductor":
            state["backend"] = self.backend
        if self.mode is not None:
            state["mode"] = self.mode
        if self.fullgraph:
            state["fullgraph"] = True
        if self.dynamic is not None:
            state["dynamic"] = self.dynamic
        if self.on_failure != "error":
            state["on_failure"] = self.on_failure
        return state

    @staticmethod
    def from_state(state: Mapping[str, Any]) -> CompileSpec:
        unknown = set(state) - {"backend", "mode", "fullgraph", "dynamic", "on_failure"}
        if unknown:
            raise ValueError(f"unknown CompileSpec state keys {sorted(unknown)}")
        return CompileSpec(**dict(state))


@dataclass(frozen=True, kw_only=True, slots=True)
class CompileRecord:
    """What a run asked to compile and what took effect.

    ``backend`` / ``options`` / ``on_failure`` are the request and
    ``torch_version`` the framework that served it. ``effective`` is
    ``pending`` (no compiled forward has run yet), ``compiled``, ``eager``
    (restarted eager under ``on_failure="eager"``) or ``failed``.
    ``graph_breaks`` counts the breaks of the first compiled forward
    (``capture`` is ``"full"`` or ``"partial"``); ``restart`` holds where
    and why an eager restart (or a failure) happened."""

    backend: str
    options: Mapping[str, Any] = field(hash=False)
    on_failure: str
    torch_version: str
    effective: str = "pending"
    graph_breaks: Optional[int] = None
    restart: Optional[Mapping[str, Any]] = field(default=None, hash=False)

    def __post_init__(self) -> None:
        if self.effective not in COMPILE_STATES:
            raise ValueError(f"CompileRecord.effective must be one of {COMPILE_STATES}, got {self.effective!r}")

    @property
    def requested(self) -> bool:
        """Always ``True``: a record exists only when compilation was requested."""
        return True

    @property
    def capture(self) -> Optional[str]:
        """``"full"`` / ``"partial"`` once a compiled forward ran, else ``None``."""
        if self.graph_breaks is None:
            return None
        return "full" if self.graph_breaks == 0 else "partial"

    def record(self) -> dict[str, Any]:
        """The plain mapping stored in metadata, checkpoints and attempts."""
        return {
            "requested": True,
            "backend": self.backend,
            "options": dict(self.options),
            "on_failure": self.on_failure,
            "torch_version": self.torch_version,
            "effective": self.effective,
            "graph_breaks": self.graph_breaks,
            "capture": self.capture,
            "restart": None if self.restart is None else dict(self.restart),
        }

    @staticmethod
    def from_record(record: Mapping[str, Any]) -> CompileRecord:
        return CompileRecord(
            backend=record["backend"],
            options=dict(record["options"]),
            on_failure=record["on_failure"],
            torch_version=record["torch_version"],
            effective=record["effective"],
            graph_breaks=record.get("graph_breaks"),
            restart=None if record.get("restart") is None else dict(record["restart"]),
        )


def _known_backends() -> list[str]:
    from torch._dynamo import list_backends

    return list_backends(exclude_tags=())


def _is_compile_failure(error: BaseException) -> bool:
    import torch._dynamo.exc as dynamo_errors

    kinds: tuple[type[BaseException], ...] = (dynamo_errors.TorchDynamoException,)
    limit_hit = getattr(dynamo_errors, "FailOnRecompileLimitHit", None)  # torch >= 2.6
    if isinstance(limit_hit, type):
        kinds = (*kinds, limit_hit)
    return isinstance(error, kinds)


def _counter(group: str) -> int:
    from torch._dynamo.utils import counters

    return sum(counters[group].values())


def _unique_graphs() -> int:
    from torch._dynamo.utils import counters

    return int(counters["stats"]["unique_graphs"])


def _message(error: BaseException) -> str:
    text = str(error).strip()
    return (text.splitlines()[0] if text else type(error).__name__)[:500]


_LIMIT_NAMES = ("recompile_limit", "cache_size_limit")  # torch >= 2.6 / older


def _cached_entries(net: torch.nn.Module) -> int:
    """Dynamo cache entries already held for the net class's forward (other
    fits of the same class, earlier in this process)."""
    try:
        from torch._dynamo.eval_frame import _debug_get_cache_entry_list

        return len(_debug_get_cache_entry_list(type(net).forward.__code__))
    except Exception:  # a private helper: absent or changed in this torch
        return 0


def _most_cached_entries() -> int:
    """The most dynamo cache entries any code object traced in this process
    holds: a benchmark's own graphs may be cached on any of them (a helper
    function, another method, a resume function after a graph break)."""
    try:
        from torch._dynamo.convert_frame import input_codes
        from torch._dynamo.eval_frame import _debug_get_cache_entry_list

        codes = [code for code in (ref() for ref in list(input_codes.seen)) if code is not None]
        return max((len(_debug_get_cache_entry_list(code)) for code in codes), default=0)
    except Exception:  # private helpers: absent or changed in this torch
        return 0


def _strict_recompiles(allowance: int) -> Any:
    """Make dynamo's recompile limit an error, not a silent eager fallback
    (where torch supports it), so the failure policy decides. The limit is
    per code object and process-wide, so each fit gets it afresh: the
    configured limit plus the entries other fits of the class already hold."""
    import torch._dynamo.config as config

    if not hasattr(config, "fail_on_recompile_limit_hit"):
        return contextlib.nullcontext()
    changes: dict[str, Any] = {"fail_on_recompile_limit_hit": True}
    name = next((name for name in _LIMIT_NAMES if hasattr(config, name)), None)
    if name is not None and allowance:
        changes[name] = int(getattr(config, name)) + allowance
    return config.patch(**changes)


#: One fit's buffer clones: ``id(buffer)`` → the buffer, the state it had
#: when cloned (:func:`_buffer_state`), and the clone.
_BufferClones = dict[int, tuple[torch.Tensor, Optional[tuple[int, int, torch.Size]], torch.Tensor]]


def _compiled_writes_bump_versions() -> bool:
    """Whether a compiled call's writes to a buffer bump its ``_version``,
    so an unchanged version proves an unchanged buffer. From torch 2.5,
    AOTAutograd bumps every input a graph mutates; torch 2.4's inductor
    writes buffers in its kernels without a bump."""
    return torch.__version__ >= "2.5"


def _buffer_state(buffer: torch.Tensor) -> Optional[tuple[int, int, torch.Size]]:
    """What changes when a buffer is written: its ``_version`` (bumped by
    every in-place write autograd sees), and its storage and shape (moved
    by a ``.data`` reassignment). ``None`` for a tensor without a version
    or a storage (an inference tensor, a sparse one): always cloned."""
    try:
        return buffer._version, buffer.data_ptr(), buffer.shape
    except RuntimeError:
        return None


class _Snapshot:
    """The global RNG streams and the module's buffers before a compiled
    call, restored before an eager re-run so the retry draws and mutates
    exactly what an eager call would have.

    With ``clones`` (one fit's cache, #576; torch >= 2.5) a buffer
    unchanged since the previous compiled call — the same tensor, with the
    same ``_version`` and storage — keeps the clone taken then, so a
    read-only buffer (a ``TransformerNN`` layer's RoPE tables) is cloned
    once per fit, and a buffer the forward mutates (BatchNorm statistics)
    on every call. A write autograd does not see (through ``.data``)
    leaves ``_version`` unchanged, so it would not be noticed."""

    def __init__(self, net: torch.nn.Module, clones: Optional[_BufferClones] = None) -> None:
        self.cpu = torch.get_rng_state()
        self.cuda = (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() and torch.cuda.is_initialized() else None
        )
        # MPS draws (dropout on an MPS net) come from their own generator.
        self.mps = torch.mps.get_rng_state() if torch.backends.mps.is_available() else None
        if clones is None:
            self.buffers = [(buffer, buffer.detach().clone()) for buffer in net.buffers()]
            return
        self.buffers = []
        current: _BufferClones = {}
        for buffer in net.buffers():
            state = _buffer_state(buffer)
            cached = clones.get(id(buffer))
            if cached is not None and cached[0] is buffer and state is not None and cached[1] == state:
                saved = cached[2]
            else:
                saved = buffer.detach().clone()
            current[id(buffer)] = (buffer, state, saved)
            self.buffers.append((buffer, saved))
        # Only the net's current buffers stay cached (a replaced one is dropped).
        clones.clear()
        clones.update(current)

    def restore(self) -> None:
        torch.set_rng_state(self.cpu)
        if self.cuda is not None:
            torch.cuda.set_rng_state_all(self.cuda)
        if self.mps is not None:
            torch.mps.set_rng_state(self.mps)
        with torch.no_grad():
            for buffer, saved in self.buffers:
                buffer.copy_(saved)


class _CompileSession:
    """One fit's compiled forward: the wrapper (built around, never assigned
    to, the canonical module) and its record. Not thread-safe; one per
    ``train()`` call."""

    def __init__(self, net: torch.nn.Module, spec: CompileSpec) -> None:
        if spec.backend not in _known_backends():
            raise ValueError(
                f"CompileSpec.backend {spec.backend!r} is not a torch.compile backend here; "
                f"available: {sorted(_known_backends())}"
            )
        self.spec = spec
        self.record = CompileRecord(
            backend=spec.backend,
            options=spec.options(),
            on_failure=spec.on_failure,
            torch_version=str(torch.__version__),
        )
        self._net = net
        self._compiled: Optional[Callable[..., Any]] = self._compile(net, spec)
        # The snapshots' buffer clones, kept while unchanged; on older torch
        # every compiled call clones every buffer.
        self._clones: Optional[_BufferClones] = {} if _compiled_writes_bump_versions() else None
        self._backward_proven = False
        self._allowance = self._held_entries(net)
        self.where: Mapping[str, Any] = {}

    def _compile(self, net: torch.nn.Module, spec: CompileSpec) -> Callable[..., Any]:
        return torch.compile(net, backend=spec.backend, **spec.options())

    def _held_entries(self, net: torch.nn.Module) -> int:
        """The cache entries the recompile allowance adds to the limit."""
        return _cached_entries(net)

    def _fail(self, error: BaseException, **stage: Any) -> dict[str, Any]:
        restart = {**self.where, **stage, "error": type(error).__name__, "message": _message(error)}
        self._compiled = None
        if self._clones is not None:
            self._clones.clear()  # eager from here: no further snapshots
        return restart

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        compiled = self._compiled
        if compiled is None:  # restarted eager (or failed)
            return self._net(*args, **kwargs)
        snapshot = _Snapshot(self._net, self._clones)
        first = self.record.effective == "pending"
        graphs_before, breaks_before = _unique_graphs(), _counter("graph_break")
        try:
            with _strict_recompiles(self._allowance):
                output = compiled(*args, **kwargs)
        except Exception as error:
            if not _is_compile_failure(error):
                raise
            return self._restart(error, snapshot, args, kwargs)
        compiled_now = _unique_graphs() > graphs_before
        if first and not compiled_now and _cached_entries(self._net) == 0:
            self._skipped(snapshot)
            return output
        if compiled_now and torch.is_grad_enabled():
            # A new training graph compiles its backward lazily, on its first backward.
            self._backward_proven = False
        if first:
            self._compiled_first(graphs_before, breaks_before, compiled_now)
        return output

    def _restart(self, error: BaseException, snapshot: Optional[_Snapshot], args: Any, kwargs: Any) -> Any:
        """A forward failed to compile: raise :class:`CompileFailed` under
        the ``error`` policy, else record the eager restart and return the
        eager re-run's output."""
        # A real error in the user's forward also surfaces through
        # dynamo: an eager re-run (from the same RNG and buffers) tells
        # the two apart, and its own error is the one that propagates.
        if snapshot is not None:
            snapshot.restore()
        try:
            eager_output = self._net(*args, **kwargs)
        except BaseException:
            if snapshot is not None:
                snapshot.restore()  # the user's own error: leave the model as the call found it
            raise
        restart = self._fail(error, stage="forward")
        if self.spec.on_failure == "error":
            if snapshot is not None:
                snapshot.restore()  # leave the model as the failed call found it
            self.record = replace(self.record, effective="failed", restart=restart)
            raise CompileFailed(
                f"torch.compile (backend {self.spec.backend!r}) failed: {restart['message']}; "
                "pass CompileSpec(on_failure='eager') to restart this forward eagerly instead",
                self.record,
            ) from error
        # Only the forward is re-run (nothing the optimizer owns has
        # changed), from the RNG and buffers it started with.
        self.record = replace(self.record, effective="eager", restart=restart)
        return eager_output

    def _skipped(self, snapshot: _Snapshot) -> None:
        """Dynamo skipped the whole first forward (it compiled nothing and
        ran no graph for it): never recorded as compiled."""
        skipped = RuntimeError(
            "torch.compile compiled nothing: dynamo skipped the forward frame (see TORCH_LOGS=+dynamo)"
        )
        restart = self._fail(skipped, stage="forward")
        if self.spec.on_failure == "error":
            snapshot.restore()  # as the other failure path: the model as the failed call found it
            self.record = replace(self.record, effective="failed", restart=restart)
            raise CompileFailed(
                f"torch.compile (backend {self.spec.backend!r}) failed: {restart['message']}", self.record
            )
        self.record = replace(self.record, effective="eager", restart=restart)

    def _compiled_first(self, graphs_before: int, breaks_before: int, compiled_now: bool) -> None:
        # Breaks are counted only when this call compiled: a frame served
        # from dynamo's cache compiles nothing, so its capture is unknown.
        # A break shows as a counted break or as a further graph for the
        # frame. Once the net class has compiled earlier in this process
        # the counters are no longer reliable (torch may count a repeated
        # break reason once), so the capture is then unknown.
        graphs = _unique_graphs() - graphs_before
        breaks = (
            max(_counter("graph_break") - breaks_before, graphs - 1) if compiled_now and self._allowance == 0 else None
        )
        self.record = replace(self.record, effective="compiled", graph_breaks=breaks)

    @contextlib.contextmanager
    def backward(self) -> Iterator[None]:
        """Around the step's backward: AOTAutograd compiles a backward graph
        on its first use, so a failure there is a compile failure too. It is
        never retried (gradients may be partly accumulated) — the record
        says ``failed`` (stage ``backward``) and the error propagates
        unchanged. Conservatively, any error in the first backward after a
        new graph compiled counts (a backend's error need not be a dynamo
        exception), as does a dynamo error in any backward."""
        if self._compiled is None or self.record.effective != "compiled":
            yield
            return
        try:
            yield
        except Exception as error:
            if _is_compile_failure(error) or not self._backward_proven:
                self.record = replace(self.record, effective="failed", restart=self._fail(error, stage="backward"))
            raise
        self._backward_proven = True


class _CountedBackend:
    """The counting backend of one compile spec: the spec's backend,
    resolved as ``torch.compile`` resolves it (``mode`` included), with
    every graph it compiles counting its calls on :attr:`calls`. Dynamo
    guards each cache entry on the backend that compiled it, so a later
    benchmark with the spec is served the graphs cached for it. Only those
    graphs count: a graph cached for another spec or a fit never counts
    under this spec, even when dynamo runs it at the recompile limit."""

    def __init__(self, spec: CompileSpec) -> None:
        if spec.backend == "inductor":
            self._real: Any = torch._TorchCompileInductorWrapper(spec.mode, None, spec.dynamic)
        else:
            self._real = torch._TorchCompileWrapper(spec.backend, spec.mode, None, spec.dynamic)
        self.__name__ = spec.backend  # torch's name for the backend in its messages
        self.calls = 0

    def __call__(self, gm: torch.fx.GraphModule, example_inputs: Any) -> Callable[..., Any]:
        graph = self._real(gm, example_inputs)

        def run(*args: Any, **kwargs: Any) -> Any:
            self.calls += 1
            return graph(*args, **kwargs)

        return run

    def reset(self) -> None:
        if hasattr(self._real, "reset"):
            self._real.reset()


_COUNTED_BACKENDS: dict[tuple[Any, ...], _CountedBackend] = {}


def _counted_backend(spec: CompileSpec) -> _CountedBackend:
    """The one counting backend of ``spec``'s backend and options (not its
    failure policy, which changes nothing compiled): reused, so a model
    benchmarked again with the spec runs its cached graphs and adds no
    cache entry."""
    key = (spec.backend, tuple(sorted(spec.options().items())))
    backend = _COUNTED_BACKENDS.get(key)
    if backend is None:
        backend = _COUNTED_BACKENDS[key] = _CountedBackend(spec)
    return backend


class _InferenceSession(_CompileSession):
    """A compiled no-grad forward for measurement (:mod:`nnx.benchmarking`),
    under a fit's recompile allowance, failure policy and compiled-nothing
    check. It compiles with the spec's :class:`_CountedBackend`: the run is
    compiled only when a graph compiled for the spec (now, or for an
    earlier benchmark) ran in the first call.
    The caller holds :meth:`strict` around all of its calls, once: patching
    dynamo's config costs more than a small forward. After the first call
    a timed call runs the compiled module with only the backend's one
    counter increment per graph call around it (no snapshot or dynamo
    counters); a compile failure there is still handled by the policy,
    retried eagerly without a snapshot."""

    _backend: _CountedBackend

    def _compile(self, net: torch.nn.Module, spec: CompileSpec) -> Callable[..., Any]:
        self._backend = _counted_backend(spec)
        return torch.compile(net, backend=self._backend, fullgraph=spec.fullgraph, dynamic=spec.dynamic)

    def _held_entries(self, net: torch.nn.Module) -> int:
        # A benchmark may add entries to every code object it traces, so it
        # gets the configured limit on top of the most any of them holds.
        return _most_cached_entries()

    def strict(self) -> Any:
        """The recompile allowance, around every call of :meth:`forward`."""
        return _strict_recompiles(self._allowance)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        compiled = self._compiled
        if compiled is None:  # restarted eager
            return self._net(*args, **kwargs)
        if self.record.effective != "pending":
            try:
                return compiled(*args, **kwargs)
            except Exception as error:
                if not _is_compile_failure(error):
                    raise
                return self._restart(error, None, args, kwargs)
        snapshot = _Snapshot(self._net)
        graphs_before, breaks_before = _unique_graphs(), _counter("graph_break")
        calls_before = self._backend.calls
        try:
            output = compiled(*args, **kwargs)
        except Exception as error:
            if not _is_compile_failure(error):
                raise
            return self._restart(error, snapshot, args, kwargs)
        if self._backend.calls == calls_before:
            # No graph compiled for this spec ran: dynamo skipped the frame
            # (a ``torch.compiler.disable`` forward, one it cannot trace, or
            # one at the recompile limit) and ran it eagerly, or ran graphs
            # another spec or a fit compiled.
            self._skipped(snapshot)
            return output
        self._compiled_first(graphs_before, breaks_before, _unique_graphs() > graphs_before)
        return output


@dataclass
class _CompileHolder:
    """The current fit's session, read by the attempt recorder whatever
    the fit's outcome."""

    session: Optional[_CompileSession] = field(default=None)

    def record(self) -> Optional[dict[str, Any]]:
        return None if self.session is None else self.session.record.record()
