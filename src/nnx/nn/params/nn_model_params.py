from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional, Union

from ...precision import PrecisionPolicy
from ..enum.devices import Devices
from ..enum.losses import Losses
from ..enum.nets import Nets
from ._pickling import pickle_with_trailing_defaults

if TYPE_CHECKING:
    from ...models import ModelSpec, RuntimeModule
    from ...tasks import TaskSpec


@dataclass(frozen=True, kw_only=True, slots=True)
class NNModelParams:
    """How an `NNModel` is built and run: the network (a `Nets` member, a
    registered `ModelSpec` or a runtime module), the device, the loss and
    the task."""

    # What builds the network (FEAT-006): a built-in ``Nets`` member (with
    # ``NNParams``), a registered ``nnx.models.ModelSpec``, or — filled in by
    # ``NNModel(module=...)`` when left ``None`` — the ``RuntimeModule``
    # descriptor of a caller-owned module.
    net: Optional[Union[Nets, ModelSpec, RuntimeModule]] = None
    device: Devices = Devices.CPU
    loss: Losses = Losses.CROSS_ENTROPY

    # Legacy opt-in fp16 autocast + GradScaler in train(). Only effective on
    # CUDA; silently bypassed on CPU/MPS. `precision` (FEAT-028) supersedes
    # it; the flag keeps its meaning and run id.
    mixed_precision: bool = False

    # Opt-in task declaration (FEAT-002): categorical / multilabel /
    # regression adapters own validation, masking, loss units, decoding and
    # metrics. None keeps the legacy classification path and serialization.
    task: Optional[TaskSpec] = None

    # Explicit execution precision (FEAT-028): FP32, FP16 (CUDA) or BF16,
    # resolved against the device before a run is reserved. None keeps the
    # legacy behaviour (mixed_precision) and serialization. Last, so older
    # positional pickles still restore every earlier field (__setstate__).
    precision: Optional[PrecisionPolicy] = None

    def __post_init__(self) -> None:
        if self.net is not None and not isinstance(self.net, Nets):
            from ...models import ModelSpec, RuntimeModule

            if not isinstance(self.net, (ModelSpec, RuntimeModule)):
                raise TypeError(
                    "NNModelParams.net must be a Nets member, an nnx.models.ModelSpec or a RuntimeModule, "
                    f"got {type(self.net).__name__}"
                )
        # As NNParams.activation: a plain string would enter state() and the
        # run id, then fail as "'str' object is not callable"; a loss class
        # would train a run whose run.yaml no reader accepts.
        if not isinstance(self.device, Devices):
            raise TypeError(f"NNModelParams.device must be a Devices member, got {self.device!r}")
        if not isinstance(self.loss, Losses):
            raise TypeError(f"NNModelParams.loss must be a Losses member, got {self.loss!r}")
        if self.task is not None:
            from ...tasks import TaskSpec

            if not isinstance(self.task, TaskSpec):
                raise TypeError(f"NNModelParams.task must be a TaskSpec or None, got {type(self.task).__name__}")
        # A real bool, like the sibling flags (#545): the string "false" is
        # truthy, so it selected FP16 + GradScaler on CUDA while state() and
        # the run id recorded True.
        if not isinstance(self.mixed_precision, bool):
            raise ValueError(f"NNModelParams.mixed_precision must be a bool, got {self.mixed_precision!r}")
        if self.precision is not None:
            if not isinstance(self.precision, PrecisionPolicy):
                raise TypeError(
                    f"NNModelParams.precision must be a PrecisionPolicy or None, got {type(self.precision).__name__}"
                )
            if self.mixed_precision and self.precision.mode != "fp16":
                raise ValueError(
                    f"NNModelParams(mixed_precision=True) means fp16, which contradicts "
                    f"precision={self.precision.mode!r}; set precision alone"
                )
            if self.mixed_precision:
                # The policy says fp16 already: the legacy flag adds nothing, so
                # it is normalized away and the policy's run id is kept.
                object.__setattr__(self, "mixed_precision", False)
            if self.precision.mode == "fp32":
                # An explicit fp32 policy is the default (nothing to fall back
                # from): normalized away, so it keeps the default's run id.
                object.__setattr__(self, "precision", None)

    def __str__(self) -> str:
        task = f", task={self.task}" if self.task is not None else ""
        precision = f", precision={self.precision.mode}" if self.precision is not None else ""
        return (
            f"[net={self.net}, device={self.device}, loss={self.loss}, mixed_precision={self.mixed_precision}"
            f"{task}{precision}]"
        )

    def is_valid(self) -> bool:
        return self.net is not None and self.device is not None and self.loss is not None

    @property
    def builtin(self) -> bool:
        """Whether the net is a built-in ``Nets`` member."""
        return isinstance(self.net, Nets)

    def state(self) -> dict:
        if self.net is None:
            raise ValueError("NNModelParams.net is unset; NNModel(module=...) fills it in for a wrapped module")
        # Built-in nets keep their plain string (run ids unchanged); a
        # registered or runtime descriptor is a mapping tagged by `kind`.
        net: Any = str(self.net) if isinstance(self.net, Nets) else self.net.state()
        d: dict[str, object] = dict(
            net=net,
            loss=str(self.loss),
            device=str(self.device),
        )
        # `mixed_precision` is omitted from state() when False so a
        # NNModelParams without AMP enabled hashes to the same run.id
        # as before this field existed. Same omit-when-default invariant
        # as NNTrainParams.seed / NNOptimParams.param_groups.
        if self.mixed_precision:
            d["mixed_precision"] = True
        # `task` (FEAT-002) follows the same rule: absent for legacy models, so
        # their state() and run.id are unchanged; a versioned mapping when set.
        if self.task is not None:
            d["task"] = self.task.state()
        # `precision` (FEAT-028) too: absent when unset.
        if self.precision is not None:
            d["precision"] = self.precision.state()
        return d

    @staticmethod
    def from_state(state: dict) -> NNModelParams:
        task_state = state.get("task")
        task = None
        if task_state is not None:
            from ...tasks import TaskSpec

            task = TaskSpec.from_state(task_state)
        raw_net = state["net"]
        if isinstance(raw_net, str):
            net: Union[Nets, ModelSpec, RuntimeModule] = Nets(raw_net)
        else:
            from ...models import descriptor_from_state

            net = descriptor_from_state(raw_net)
        return NNModelParams(
            net=net,
            loss=Losses(state["loss"]),
            device=Devices(state["device"]),
            mixed_precision=state.get("mixed_precision", False),
            task=task,
            precision=PrecisionPolicy.from_state(state["precision"]) if state.get("precision") is not None else None,
        )


# A pickle written before a trailing field existed (task, precision)
# restores the fields it has and leaves the rest at their defaults.
pickle_with_trailing_defaults(NNModelParams)
