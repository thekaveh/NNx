"""The ``nnx`` command: validate, fit, resume and export one experiment.

The configuration file is a run's ``run.yaml`` plus a ``data`` section, so a
finished run's ``runs/<id>/run.yaml`` is a valid starting point::

    model: {net: feed_fwd, loss: cross_entropy, device: cpu}
    net: {input_dim: 8, output_dim: 3, hidden_dims: '[16]', dropout_prob: 0.1, activation: relu}
    train: {n_epochs: 2, seed: 0}
    data: {train: "my_data:train_loader", val: "my_data:val_loader", identity: toy-v1}

A ``run.yaml``'s own top-level ``id`` and ``salt`` are ignored, so the file
works as written: the fit computes a new id, and ``--attempt`` names the
attempt. A resumed run's file also holds ``train.parent_run_id`` and
``train.parent_checkpoint``, the source that run started from. ``resume``
ignores them, because it records its own source. ``fit`` starts fresh and
keeps them as declared lineage; ``--set train.parent_run_id=null`` removes it.

``validate`` does not check that this host has ``model.device``, so a file can
be checked here for a run elsewhere. ``fit`` and ``resume`` refuse a missing
device before a data factory runs. ``export --format onnx`` of a run from a
missing device rebuilds the network on the CPU in fp32.

The network is a built-in one (``model.net`` names an ``nnx.Nets`` value).
``model``, ``net`` and ``train`` hold what ``NNModelParams.state()``,
``NNParams.state()`` and ``NNTrainParams.state()`` write, so a sequence is
its Python literal in quotes, as ``run.yaml`` stores it. A key inside them,
at any depth, that the parameters do not read is refused, not dropped. A missing
``train.optim`` or ``train.scheduler`` is taken whole from ``NNTrainParams``'
defaults. ``data.train`` and ``data.val`` name zero-argument factories as
``module:attribute``, imported with the working directory on ``sys.path`` and
called once per fit; the optional ``data.identity`` becomes the run's
``data_id``. A configuration names code to import: run only files you trust.

``resume`` and ``export`` unpickle the run's checkpoint, which can run code
too: use only run directories you trust.

Exit status: 0 on success, 1 when ``validate`` finds problems, 2 when the
input cannot be used (one ``nnx <command>: <reason>`` line on stderr). An
error raised by a data factory or during training keeps its traceback.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import importlib
import os
import pickle
import sys
import zipfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from itertools import zip_longest
from pathlib import Path
from typing import Any, Optional

import torch
import yaml

from ._onnx import example_inputs
from .bundles import _missing_device
from .components import ComponentRestoreError
from .nn.enum.checkpoints import Checkpoints
from .nn.enum.devices import Devices
from .nn.net.graph_nn_base import GraphNNBase
from .nn.net.transformer_nn import TransformerNN
from .nn.nn_model import NNModel
from .nn.params.nn_checkpoint import NNCheckpoint, ResumePointError, _existing_checkpoint
from .nn.params.nn_model_params import NNModelParams
from .nn.params.nn_params import NNParams
from .nn.params.nn_run import RunExistsError
from .nn.params.nn_train_params import NNTrainParams
from .plans import ExperimentPlan, PlanError
from .precision import PrecisionPolicy

_SECTIONS = ("model", "net", "train", "data")
# What a run.yaml records about its own fit, which a new fit does not take from the file: the run id, which
# the fit computes, and the attempt salt, which comes from --attempt (FIX-232).
_IGNORED = frozenset({"id", "salt"})
_DATA_KEYS = frozenset({"train", "val", "identity"})


class ConfigError(ValueError):
    """A configuration file, an override or an argument the command cannot use."""


def _sections(value: Any) -> Any:
    """``value`` with every mapping in it, also inside lists, as a :class:`_Section`."""
    if isinstance(value, dict):
        return _Section(value)
    return [_sections(item) for item in value] if isinstance(value, list) else value


class _Section(dict):
    """A ``model``, ``net`` or ``train`` section, or a mapping nested in one,
    that records which keys ``from_state`` asks for (FIX-232). ``from_state``
    ignores a key it does not ask for, so a mistyped optional key would train
    without it."""

    def __init__(self, values: Mapping[Any, Any]) -> None:
        super().__init__({key: _sections(value) for key, value in values.items()})
        self.read: set[Any] = set()

    def __getitem__(self, key: Any) -> Any:
        self.read.add(key)
        return super().__getitem__(key)

    def get(self, key: Any, default: Any = None) -> Any:
        self.read.add(key)
        return super().get(key, default)

    def __contains__(self, key: object) -> bool:
        self.read.add(key)
        return super().__contains__(key)

    def unknown(self, written: Any, path: str) -> list[tuple[str, list[Any]]]:
        """The keys that ``from_state`` did not ask for and that ``state()``,
        whose result is ``written``, does not hold: one ``(path, keys)`` for
        this section and for each mapping nested in it that has some."""
        written = written if isinstance(written, Mapping) else {}
        keys = sorted(set(self) - self.read - set(written), key=repr)
        found = [(path, keys)] if keys else []
        for key, value in self.items():
            if key in keys:
                continue
            stored = written.get(key)
            if isinstance(value, _Section):
                found += value.unknown(stored, f"{path}.{key}")
            elif isinstance(value, list):
                stored = stored if isinstance(stored, (list, tuple)) else ()
                for index, (item, item_stored) in enumerate(zip_longest(value, stored)):
                    if isinstance(item, _Section):
                        found += item.unknown(item_stored, f"{path}.{key}[{index}]")
        return found


# What yaml.safe_load raises for text it cannot use. PyYAML builds a scalar with int(), float() and datetime(),
# whose own errors are no YAMLError: an impossible date, 0x_, or a value that does not match its !!tag.
_YAML_ERRORS = (yaml.YAMLError, ValueError, LookupError, AttributeError, OverflowError)


def _yaml_problem(error: Exception) -> str:
    """One line for one of ``_YAML_ERRORS``: what is wrong and, when the error says so, where (FIX-193)."""
    if isinstance(error, (LookupError, AttributeError)):  # their text names PyYAML's internals
        return "a value does not match its YAML type tag"
    if isinstance(error, yaml.MarkedYAMLError) and error.problem is not None:
        mark = error.problem_mark
        where = "" if mark is None else f" at line {mark.line + 1}, column {mark.column + 1}"
        return f"{error.problem}{where}"
    return " ".join(str(error).split())


def _first_line(error: BaseException) -> str:
    """The first non-blank line of ``error``'s message, or its type name when
    the message is empty: torch's errors can run to a C++ stack trace."""
    return next((line.strip() for line in str(error).splitlines() if line.strip()), type(error).__name__)


def load_config(path: str, overrides: Sequence[str] = ()) -> dict[str, Any]:
    """Read the YAML file ``path`` and apply ``key.path=value`` overrides.
    A file that cannot be read, is not UTF-8, is not YAML or nests too
    deeply to parse, and an override value that is not YAML, raise
    :class:`ConfigError`. So does a top-level key other than ``model``,
    ``net``, ``train`` and ``data``, except the ``id`` and ``salt`` a run's
    ``run.yaml`` records, which are ignored."""
    return _with_overrides(_read_config(path), overrides)


def _read_config(path: str) -> dict[str, Any]:
    """The file's part of :func:`load_config`."""
    try:
        doc = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except OSError as error:
        raise ConfigError(f"cannot read {path}: {error.strerror}") from error
    except UnicodeDecodeError as error:
        raise ConfigError(f"{path}: not UTF-8 text: {error.reason} at byte {error.start}") from error
    except _YAML_ERRORS as error:
        raise ConfigError(f"{path}: not valid YAML: {_yaml_problem(error)}") from error
    except RecursionError as error:  # PyYAML recurses once per nesting level; not a YAMLError (FIX-231)
        raise ConfigError(f"{path}: not valid YAML: nested too deeply") from error
    if not isinstance(doc, dict):
        raise ConfigError(f"{path}: the top level must be a mapping with model, net, train and data")
    unknown = sorted(set(doc) - set(_SECTIONS) - _IGNORED, key=repr)  # YAML keys can be of any type (FIX-231)
    if unknown:
        raise ConfigError(f"{path}: unknown top-level keys {unknown}; expected model, net, train and data")
    return doc


def _with_overrides(doc: dict[str, Any], overrides: Sequence[str]) -> dict[str, Any]:
    """``doc`` with :func:`load_config`'s ``key.path=value`` overrides applied to it."""
    for item in overrides:
        key, sep, raw = item.partition("=")
        parts = key.split(".")
        if not sep or not all(parts):
            raise ConfigError(f"--set {item!r}: expected key.path=value")
        if parts[0] not in _SECTIONS:
            raise ConfigError(f"--set {item!r}: {parts[0]!r} is not one of model, net, train, data")
        try:
            value = yaml.safe_load(raw)
        except _YAML_ERRORS as error:
            raise ConfigError(f"--set {item!r}: not valid YAML: {_yaml_problem(error)}") from error
        except RecursionError as error:
            raise ConfigError(f"--set {key}: not valid YAML: nested too deeply") from error
        if isinstance(value, (list, dict)):
            value = raw  # state() stores a sequence as its Python literal string
        node = doc
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ConfigError(f"--set {item!r}: {part!r} is not a mapping")
        node[parts[-1]] = value
    return doc


@contextlib.contextmanager
def _working_directory_importable(cwd: Optional[str] = None) -> Iterator[None]:
    """Put ``cwd`` (default: the working directory) first on ``sys.path`` for
    the block (a console script does not), and take it off again afterwards
    (FIX-193). A ``sys.path`` that already holds it is left as it is."""
    cwd = os.getcwd() if cwd is None else cwd
    if cwd in sys.path:
        yield
        return
    sys.path.insert(0, cwd)
    try:
        yield
    finally:
        with contextlib.suppress(ValueError):  # the block removed it itself
            sys.path.remove(cwd)


def _factory(spec: Any, where: str) -> Callable[..., Any]:
    """The data factory ``spec`` names, imported with the working directory
    importable. The callable returned calls it the same way (FIX-234): a
    factory may import modules of that directory only when it runs."""
    if not isinstance(spec, str) or spec.count(":") != 1:
        raise ConfigError(f"{where}: expected 'module:attribute', got {spec!r}")
    module_name, attribute = spec.split(":")
    cwd = os.getcwd()  # the directory the plan is built in, also when the fit runs somewhere else
    try:
        with _working_directory_importable(cwd):
            target = getattr(importlib.import_module(module_name), attribute)
    except (ImportError, AttributeError) as error:
        raise ConfigError(f"{where}: cannot import {spec!r}: {error}") from error
    if not callable(target):
        raise ConfigError(f"{where}: {spec!r} is not callable")

    def factory(*args: Any, **kwargs: Any) -> Any:
        with _working_directory_importable(cwd):
            return target(*args, **kwargs)

    # The plan reads the factory's signature (it must take no arguments) and shows its name in diagnostics:
    # __wrapped__ and the copied names make both the target's own. updated=() leaves the target's __dict__ alone.
    return functools.update_wrapper(factory, target, updated=())


def build_plan(doc: dict[str, Any]) -> ExperimentPlan:
    """The :class:`~nnx.plans.ExperimentPlan` a configuration describes.
    Raises :class:`ConfigError` for a section that is missing or not a
    mapping, a value the parameters cannot take, a data factory that cannot
    be imported, and a key inside ``model``, ``net`` or ``train``, at any
    depth, that the parameters do not read.

    A data factory is imported, and later called, with the directory the plan
    was built in first on ``sys.path``; it is taken off again after each, so
    ``sys.path`` is left as it was. ``DataLoader`` worker processes start
    later, while ``fit()`` trains: if they import a module of that directory
    (a dataset class defined there, under the ``spawn`` start method), keep
    the directory on ``sys.path`` for the fit yourself, as :func:`main` does
    for the command."""
    for key in _SECTIONS:
        if not isinstance(doc.get(key), dict):
            raise ConfigError(f"{key}: a mapping is required")
    data = doc["data"]
    if "train" not in data or set(data) - _DATA_KEYS:
        raise ConfigError(f"data: expected train and optionally val and identity, got {sorted(data, key=repr)}")
    defaults = NNTrainParams(n_epochs=1).state()
    train_state = {"optim": defaults["optim"], "scheduler": defaults["scheduler"], **doc["train"]}
    for key in ("optim", "scheduler"):  # from_state reads them as mappings (FIX-231)
        if not isinstance(train_state[key], dict):
            raise ConfigError(f"train.{key}: a mapping is required")
    model_section, net_section, train_section = _Section(doc["model"]), _Section(doc["net"]), _Section(train_state)
    try:
        model = NNModelParams.from_state(model_section)
        net = NNParams.resolve_from_state(net_section) if model.builtin else None
        train = NNTrainParams.from_state(train_section)
    except KeyError as error:
        raise ConfigError(f"model / net / train: missing key {error}") from error
    except SyntaxError as error:  # ast.literal_eval of an unclosed sequence literal such as '[16' (FIX-231)
        raise ConfigError(f"model / net / train: {error.text!r} is not a Python literal: {error.msg}") from error
    except (TypeError, ValueError) as error:
        raise ConfigError(f"model / net / train: {error}") from error
    if net is None:
        raise ConfigError("model.net: the nnx command builds built-in networks only; build other modules in Python")
    unknown = [  # FIX-232: keys the parameters would drop without a word
        *model_section.unknown(model.state(), "model"),
        *net_section.unknown(net.state(), "net"),
        *train_section.unknown(train.state(), "train"),
    ]
    if unknown:
        raise ConfigError("; ".join(f"{path}: unknown keys {keys}" for path, keys in unknown))
    plan = ExperimentPlan().with_net(net).with_model(model).with_train(train)
    plan = plan.with_data(train=_factory(data["train"], "data.train"))
    if "val" in data:
        plan = plan.with_data(val=_factory(data["val"], "data.val"))
    if "identity" in data:
        plan = plan.with_data(identity=data["identity"])
    return plan


def _validate(args: argparse.Namespace) -> int:
    report = build_plan(_load_for_plan(args.config, args.set, resuming=False)).validate()
    for diagnostic in report.diagnostics:
        print(f"{diagnostic.path}: {diagnostic.message}", file=sys.stderr)
    if report.ok:
        print("ok")
    return 0 if report.ok else 1


def _check_run_checkpoint(run_id: str, checkpoint: str, root: Optional[str] = None) -> tuple[str, bool]:
    """Refuse the checkpoint ``resume`` and ``export`` read, before a data
    factory runs or anything is unpickled: a run id that would leave
    ``runs/``, a run without the ``checkpoint`` file (FIX-193), a checkpoint
    its manifest refuses as torn, mixed or corrupted, and one without a
    manifest that is not the zip archive ``torch.save`` writes (FIX-230).
    Returns the label the refusals name it by, ``<run id>/<checkpoint>``,
    with the run the ``runs/best`` pointer names when ``run_id`` is ``best``,
    and whether a manifest vouches for the file."""
    kind = Checkpoints(checkpoint)
    try:
        found = _existing_checkpoint(run_id, kind, root=root)
    except ValueError as error:
        raise ConfigError(str(error)) from error
    if found is None or not os.path.isfile(found[1]):
        raise ConfigError(f"run {run_id!r} has no {checkpoint!r} checkpoint")
    try:
        manifest = NNCheckpoint.verify(run_id, kind, root=root)
    except ValueError as error:  # a ResumePointError
        raise ConfigError(str(error)) from error
    except OSError as error:  # FIX-212: a checkpoint file or directory this process cannot read
        raise ConfigError(f"cannot read run {run_id!r}: {error.strerror or error}") from error
    label = f"{found[0]}/{checkpoint}"
    if manifest is None and not zipfile.is_zipfile(found[1]):
        # Checkpoints written before manifests (NNx < 0.4.0), or whose manifest is gone, have no digest to
        # check. torch.save has written a zip archive since torch 1.6, so anything else is not a checkpoint.
        raise ConfigError(f"{label}: cannot read {checkpoint}.pt: not the zip archive torch.save writes")
    return label, manifest is not None


def _load_run_checkpoint(run_id: str, checkpoint: str, label: str, root: Optional[str] = None) -> NNCheckpoint:
    """Load (unpickle) a checkpoint :func:`_check_run_checkpoint` accepted
    under ``label``. One that cannot be read raises :class:`ConfigError`."""
    try:
        loaded = NNCheckpoint.load(run_id, Checkpoints(checkpoint), root=root)
    except ValueError as error:  # a file NNCheckpoint.from_file refuses
        raise ConfigError(str(error)) from error
    except OSError as error:  # FIX-212: a checkpoint file this process cannot read
        raise ConfigError(f"cannot read run {run_id!r}: {error.strerror or error}") from error
    except (RuntimeError, EOFError, pickle.UnpicklingError) as error:  # FIX-230: an archive torch cannot read
        raise ConfigError(f"{label}: cannot read {checkpoint}.pt: {_first_line(error)}") from error
    if loaded is None:
        raise ConfigError(f"run {run_id!r} has no {checkpoint!r} checkpoint")
    return loaded


def _load_for_plan(path: str, overrides: Sequence[str], *, resuming: bool) -> dict[str, Any]:
    """:func:`load_config` without what a resumed run's ``run.yaml`` records
    about its own resume: how it counted epochs and, when this command
    resumes too, its parent, since a resume records its own source. The file
    as written says whether it is such a run's. A value set with ``--set``
    stays, for the plan to judge."""
    doc = _read_config(path)  # once: the path may be a pipe
    train = doc.get("train")
    resumed = isinstance(train, dict) and train.get("parent_run_id") is not None
    doc = _with_overrides(doc, overrides)
    train = doc.get("train")
    if not resumed or not isinstance(train, dict):
        return doc
    given = {item.partition("=")[0] for item in overrides}
    for key in ("resume_epochs", *(("parent_run_id", "parent_checkpoint") if resuming else ())):
        if f"train.{key}" not in given:
            train.pop(key, None)
    return doc


def _fit(args: argparse.Namespace) -> int:
    # FIX-233: stdout holds the run id and nothing else, so RUN_ID=$(nnx fit ...) works. What the data module
    # prints when it is imported or called, the run table and the "Run saved to" line go to stderr.
    with contextlib.redirect_stdout(sys.stderr):
        plan = build_plan(_load_for_plan(args.config, args.set, resuming=args.command == "resume"))
        if args.command == "resume":
            label, has_manifest = _check_run_checkpoint(args.run_id, args.checkpoint)
            if not has_manifest:  # only a load tells whether torch can read it: before a data factory runs
                _load_run_checkpoint(args.run_id, args.checkpoint, label)
            plan = plan.resuming(args.run_id, checkpoint=args.checkpoint, mode=args.mode, epochs=args.epochs)
        try:
            result = plan.fit(attempt=args.attempt)
        except RunExistsError as error:  # its message names overwrite_existing, which a plan never sets
            if args.attempt is None:
                raise ConfigError("a run for this configuration already exists") from error
            raise ConfigError(f"attempt {args.attempt!r} already has a run for this configuration") from error
        except ComponentRestoreError as error:  # one line: the problems, not the error's bulleted list
            raise ConfigError(f"cannot restore component state: {'; '.join(error.problems)}") from error
        except ResumePointError as error:
            raise ConfigError(str(error)) from error
    print(result.run.id)
    return 0


def _onnx_example(model: NNModel, shape: tuple[int, ...]) -> torch.Tensor:
    """The all-zero example ``nnx export --format onnx`` traces, of shape
    ``shape``: int64 token ids for a ``TransformerNN``, which embeds them, and
    float features in the default dtype for every other net (FIX-176)."""
    dtype = torch.long if isinstance(model.net, TransformerNN) else torch.get_default_dtype()
    return torch.zeros(shape, dtype=dtype)


def _forward_problem(model: NNModel, example: torch.Tensor) -> Optional[str]:
    """The first line of the error the run's network raises on ``example``, or
    ``None`` when it runs (FIX-193): an input shape the network cannot take is
    reported before the ONNX exporter traces it."""
    try:
        with torch.no_grad():
            model.net.eval()(*example_inputs(example, net=model.net, device=model.device))
    except (RuntimeError, ValueError, IndexError) as error:
        return _first_line(error)
    return None


def _export(args: argparse.Namespace) -> int:
    # FIX-193, FIX-230: a missing, torn, corrupted or non-archive checkpoint is refused as a resume refuses it
    label, _ = _check_run_checkpoint(args.run_id, args.checkpoint, root=args.root)
    checkpoint = _load_run_checkpoint(args.run_id, args.checkpoint, label, root=args.root)
    if args.format == "safetensors":
        try:
            checkpoint.to_file(args.out, format="safetensors")
        except ImportError as error:  # safetensors (the hub extra) is not installed
            raise ConfigError(str(error)) from error
        except OSError as error:
            raise ConfigError(f"cannot write {args.out}: {error.strerror or error}") from error
    else:
        if not args.example_shape:
            raise ConfigError("--format onnx needs --example-shape, for example --example-shape 1,8")
        try:
            shape = tuple(int(size) for size in args.example_shape.split(","))
        except ValueError:
            shape = ()
        if not shape or min(shape) < 1:
            raise ConfigError(f"--example-shape {args.example_shape!r}: expected positive integers such as 1,8")
        try:
            if _missing_device(checkpoint.model_params.device) is None:
                model = NNModel.from_checkpoint(checkpoint)
            else:  # the traced graph names no device and holds fp32 weights, so the CPU gives the same file
                model = NNModel.from_checkpoint(checkpoint, Devices.CPU, precision=PrecisionPolicy("fp32"))
        except (ImportError, NotImplementedError, ValueError) as error:
            raise ConfigError(str(error)) from error
        if isinstance(model.net, GraphNNBase):  # FIX-230: forward(X, E) takes two inputs
            raise ConfigError(
                "--format onnx traces one input tensor, and a graph run's network takes node features and an edge "
                "index; export it from Python with NNModel.to_onnx(path, (x, edge_index), dynamic_batch=False)"
            )
        try:
            example = _onnx_example(model, shape)  # FIX-176 (#1427): int64 token ids for a TransformerNN
        except (RuntimeError, TypeError, OverflowError) as error:  # FIX-230: too large to allocate or to index
            raise ConfigError(
                f"--example-shape {args.example_shape!r}: cannot build an example of shape {shape}: "
                f"{_first_line(error)}"
            ) from error
        problem = _forward_problem(model, example)
        if problem is not None:
            raise ConfigError(
                f"--example-shape {args.example_shape!r}: the run's network cannot take an input of shape "
                f"{shape}: {problem}"
            )
        try:
            model.to_onnx(args.out, example)
        except (ImportError, NotImplementedError, ValueError) as error:
            raise ConfigError(str(error)) from error
        except OSError as error:
            raise ConfigError(f"cannot write {args.out}: {error.strerror or error}") from error
    print(args.out)
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nnx", description="Validate, fit, resume and export NNx experiments.")
    commands = parser.add_subparsers(dest="command", required=True)

    def with_config(sub: argparse.ArgumentParser) -> argparse.ArgumentParser:
        sub.add_argument("config", help="YAML file with model, net, train and data sections")
        sub.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a value")
        return sub

    with_config(commands.add_parser("validate", help="report configuration problems; train nothing"))
    fit = with_config(commands.add_parser("fit", help="train one attempt and print its run id"))
    fit.add_argument("--attempt", help="attempt id folded into the run id (default: a new one)")
    resume = with_config(
        commands.add_parser("resume", help="train on from a run's checkpoint (unpickled: trust the run directory)")
    )
    resume.add_argument("run_id", metavar="RUN_ID")
    resume.add_argument("--checkpoint", default="last", choices=[c.value for c in Checkpoints])
    resume.add_argument("--mode", choices=("auto", "stateful", "weights_only"))
    resume.add_argument("--epochs", choices=("additional", "planned"))
    resume.add_argument("--attempt", help="attempt id folded into the run id (default: a new one)")
    export = commands.add_parser(
        "export", help="write a run's checkpoint as ONNX or safetensors (unpickled: trust the run directory)"
    )
    export.add_argument("run_id", metavar="RUN_ID")
    export.add_argument("--format", choices=("onnx", "safetensors"), required=True)
    export.add_argument("--out", required=True, help="output file")
    export.add_argument("--checkpoint", default="best", choices=[c.value for c in Checkpoints])
    export.add_argument(
        "--example-shape",
        help="input shape for ONNX tracing, for example 1,8 (int64 token ids for a transformer run, float32 "
        "otherwise); a shape too large to build and a graph run are refused",
    )
    export.add_argument("--root", help="directory that holds runs/ (default: the working directory)")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    """Run the ``nnx`` command and return its exit status: 0 on success,
    1 when ``validate`` finds problems, 2 when the input cannot be used.
    The working directory is importable while the command runs, and
    ``sys.path`` is restored when it returns."""

    args = _parser().parse_args(argv)
    handler = {"validate": _validate, "fit": _fit, "resume": _fit, "export": _export}[args.command]
    try:
        with _working_directory_importable():  # data factories, their imports and loader workers (FIX-193)
            return handler(args)
    except PlanError as error:  # one line: the problems, not the error's header and bulleted list (FIX-231)
        problems = "; ".join(f"{d.path}: {d.message}" for d in error.diagnostics)
        print(f"nnx {args.command}: {problems}", file=sys.stderr)
        return 2
    except ConfigError as error:
        print(f"nnx {args.command}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
