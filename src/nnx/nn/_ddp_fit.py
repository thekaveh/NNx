"""DDP fit helpers for NNModel.train(distributed=...) (FEAT-030): the scope preflight, the collective session build, the step routing and the DDP training state. Moved from nn_model (FEAT-077). Internal."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator
from typing import Any, Optional

import torch

from ..distributed import DDP, ShardedLoader, _DDPSession, _send, _world, agree, classify_callbacks, collectively
from ..precision import ResolvedPrecision
from .callbacks import _changes_topology, _WriterOwned
from .enum.nets import Nets

_GRAPH_NETS = frozenset({Nets.GRAPH_ATT, Nets.GRAPH_CONV, Nets.GRAPH_SAGE})


def _collectively(what: str) -> Any:
    """``nnx.distributed.collectively`` (FEAT-030). Rule: never nest one in
    another, and keep any collective inside such a block reached by every
    rank alike — a rank failing before it would skip that gather and leave
    the ranks one collective apart."""
    return collectively(what)


def _writer_owned_callbacks(callbacks: Optional[list[Any]]) -> Optional[list[Any]]:
    """Without DDP, ``nnx.distributed.writer_only`` callbacks are simply built."""
    if not callbacks:
        return callbacks
    return [callback.build() if isinstance(callback, _WriterOwned) else callback for callback in callbacks]


def _distributed_scope(
    model: Any,
    params: Any,
    callbacks: Optional[list[Any]],
    *,
    train_step_fn: Any,
    eval_step_fn: Any,
    objective: Any,
    precision: ResolvedPrecision,
    history: Any,
    compile: Any,
    writer: bool,
) -> list[Any]:
    """What DDP covers (FEAT-030), checked on each rank: the callbacks this
    rank runs, or a ValueError."""
    from .nn_model import default_train_step  # nn_model imports this module at top

    if objective is not None or train_step_fn not in (None, default_train_step) or eval_step_fn is not None:
        raise ValueError(
            "distributed= covers the default train and validation steps only (no custom steps or objective)"
        )
    if compile is not None:
        raise ValueError("distributed= and compile= cannot be combined")
    if history is not None:
        raise ValueError("distributed= keeps the eager history; a HistoryJournal is not supported")
    if precision.effective != "fp32":
        raise ValueError(
            f"distributed= trains in full precision (fp32) only; this run resolves to {precision.effective}"
        )
    batch_norms = [
        type(m).__name__ for m in model.net.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)
    ]
    if batch_norms:
        raise ValueError(
            f"distributed= does not cover batch normalization ({sorted(set(batch_norms))}): its running statistics "
            "would differ per rank, so no update would equal the union batch's"
        )
    if model.device.type == "cuda":
        local = int(os.environ.get("LOCAL_RANK", "0"))
        index = model.device.index if model.device.index is not None else torch.cuda.current_device()
        if index != local:
            backend = torch.distributed.get_backend()
            # #540: init_process_group() selects cuda:LOCAL_RANK under nccl only.
            advice = (
                "build the model after nnx.distributed.init_process_group(), which selects cuda:LOCAL_RANK under nccl"
                if backend == "nccl"
                else f"init_process_group() selects no device under {backend}: call torch.cuda.set_device({local}) "
                "(this rank's LOCAL_RANK) before building the model"
            )
            raise ValueError(f"this rank (LOCAL_RANK={local}) holds its model on cuda:{index}: {advice}")
    if isinstance(model.params.net, Nets) and model.params.net in _GRAPH_NETS:
        raise ValueError("distributed= does not cover graph nets (graph neighbour sampling is out of scope)")
    train_loader = params.train_loader
    if not isinstance(train_loader, ShardedLoader) or train_loader.partition.kind != "train":
        raise ValueError(
            "distributed= needs params.train_loader = nnx.distributed.train_loader(dataset, batch_size, ...) — "
            "a partition that declares its padding/drop policy and epoch seeding"
        )
    if params.val_loader is not None and (
        not isinstance(params.val_loader, ShardedLoader) or params.val_loader.partition.kind != "validation"
    ):
        raise ValueError(
            "distributed= needs params.val_loader = nnx.distributed.validation_loader(dataset, batch_size) — an "
            "unpadded shard that scores every row exactly once"
        )
    changing = [type(cb).__name__ for cb in callbacks or () if _changes_topology(cb)]
    if changing:
        raise ValueError(f"callbacks {changing} change model.net's topology, which distributed= does not cover")
    return classify_callbacks(model._normalize_callbacks(callbacks), writer=writer)


def _distributed_session(
    model: Any,
    spec: Any,
    *,
    params: Any,
    callbacks: Optional[list[Any]],
    train_step_fn: Any,
    eval_step_fn: Any,
    objective: Any,
    precision: ResolvedPrecision,
    history: Any,
    compile: Any,
) -> tuple[Optional[Any], Optional[list[Any]]]:
    """``(session, this rank's callbacks)`` for ``distributed=`` (FEAT-030),
    decided collectively: every rank checks the scope and the partitions
    agree, then every rank builds the DDP wrapper (itself a collective)."""
    if spec is None:
        return None, callbacks  # writer_only(...) wrappers were built at the top of train()
    if not isinstance(spec, DDP):
        raise TypeError(f"distributed must be an nnx.distributed.DDP or None, got {type(spec).__name__}")
    rank, world_size = _world()
    error: Optional[BaseException] = None
    kept: list[Any] = []
    descriptors: Any = None
    try:
        if spec.writer_rank >= world_size:
            raise ValueError(f"writer_rank {spec.writer_rank} is outside a world of {world_size}")
        kept = _distributed_scope(
            model,
            params,
            callbacks,
            train_step_fn=train_step_fn,
            eval_step_fn=eval_step_fn,
            objective=objective,
            precision=precision,
            history=history,
            compile=compile,
            writer=rank == spec.writer_rank,
        )
        partition = params.train_loader.partition
        if (partition.rank, partition.world_size) != (rank, world_size):
            raise ValueError(
                f"the train partition was built for rank {partition.rank} of {partition.world_size}, "
                f"this process is rank {rank} of {world_size}"
            )
        descriptors = (
            params.train_loader.descriptor(),
            None if params.val_loader is None else params.val_loader.descriptor(),
        )
    except Exception as caught:
        error = caught
    agree(error, "the distributed preflight")
    if len({repr(item) for item in _send(descriptors)}) != 1:
        raise ValueError("the ranks' train / validation partitions differ (dataset size, policy, seed or batch size)")
    error = None
    session = None
    try:
        session = _DDPSession(model.net, spec, model.device)
    except Exception as caught:
        error = caught
    try:
        agree(error, "building the DDP wrapper")
    except BaseException:
        if session is not None:
            session.release()  # a peer's build failed: this rank's wrapper goes too (#539)
        raise
    return session, kept


@contextlib.contextmanager
def _distributing(model: Any, session: Optional[Any]) -> Iterator[None]:
    """Route the train step through ``session``'s DDP wrapper for one fit."""
    previous = model._ddp_session
    model._ddp_session = session
    try:
        yield
    finally:
        model._ddp_session = previous


def _distributed_state(ddp: Any, train_loader: Any, val_loader: Any, rank_rng: list[Any]) -> dict[str, Any]:
    return {
        "world_size": ddp.world_size,
        "writer_rank": ddp.spec.writer_rank,
        "train": train_loader.descriptor(),
        "validation": None if val_loader is None else val_loader.descriptor(),
        "rng_by_rank": rank_rng,
    }
