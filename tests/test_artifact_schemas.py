"""FEAT-179: the JSON Schemas under ``schemas/`` and the golden vectors under ``tests/golden/``.

Every writer's output validates against its schema. Every golden vector loads and
reproduces its digests, probabilities and decisions. A malformed artifact is refused
by both the schema and the NNx reader, and each check the schema cannot express is
pinned: the schema accepts the artifact and the reader refuses it.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import pkgutil
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from nnx import (
    Activations,
    Devices,
    Losses,
    Nets,
    NNModel,
    NNModelParams,
    NNOptimParams,
    NNParams,
    NNTrainParams,
    TaskSpec,
)
from nnx.abstention import FORMAT as ABSTENTION_FORMAT
from nnx.abstention import INPUT_FIELDS, POLICY_KINDS, AbstentionError, AbstentionPolicy
from nnx.bundles import (
    BUNDLE_FORMAT,
    BUNDLE_VERSION,
    BundleIntegrityError,
    export_bundle,
    inspect_bundle,
    reconstruct_bundle,
    validate_bundle,
)
from nnx.calibration import FORMAT as CALIBRATION_FORMAT
from nnx.calibration import (
    SCALING_KINDS,
    CalibrationError,
    ScalingCalibrator,
    TemperatureCalibrator,
    fit_matrix_scaling,
    fit_temperature,
    fit_vector_scaling,
    model_fingerprint,
)
from nnx.conformal import FORMAT as CONFORMAL_FORMAT
from nnx.conformal import SCORES, ConformalError, ConformalSets, _candidate_scores, _uniforms, fit_conformal_sets
from nnx.decisions.benchmark import RECORD_FORMAT, STATUSES, BenchmarkError, Record, read_records, write_records
from nnx.nn.callbacks import ModelCheckpoint
from nnx.nn.params.nn_checkpoint import _TRAINING_STATE_FORMAT_VERSION
from tests._repo_files import repo_file

jsonschema = pytest.importorskip("jsonschema")

SCHEMAS = repo_file("schemas")
GOLDEN = Path(__file__).resolve().parent / "golden"
NAMES = (
    "run-bundle-manifest",
    "run-bundle-state",
    "calibration-temperature",
    "calibration-scaling",
    "conformal-sets",
    "abstention-policy",
    "decision-record",
)
LABELS = ("café", "日本", "plain")
_DROP = object()


def _schema(name: str) -> dict[str, Any]:
    return json.loads((SCHEMAS / f"{name}.v1.schema.json").read_text(encoding="utf-8"))


def _validator(name: str) -> Any:
    return jsonschema.Draft202012Validator(_schema(name))


def _golden(name: str) -> Any:
    return json.loads((GOLDEN / name).read_text(encoding="utf-8"))


def _sha256_id(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def _nested(levels: int) -> dict[str, Any]:
    """``levels`` JSON objects inside one another: ``{}`` is one level."""
    value: dict[str, Any] = {}
    for _ in range(levels - 1):
        value = {"x": value}
    return value


@pytest.fixture(autouse=True)
def _quiet(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")


# --- the schemas ---------------------------------------------------------------------------------


def test_every_public_name_a_schema_description_gives_exists():
    """The decision-record schema named `nnx.decisions.write_records`, which only `nnx.decisions.benchmark` has."""
    named = {
        found for name in NAMES for found in re.findall(r"\bnnx(?:\.[A-Za-z_]\w*){2,}", _schema(name)["description"])
    }
    assert {"nnx.decisions.benchmark.write_records", "nnx.bundles.export_bundle"} <= named
    for path in sorted(named):
        assert pkgutil.resolve_name(path) is not None, path


def test_every_schema_is_draft_2020_12_and_names_the_codes_constants():
    assert sorted(path.name for path in SCHEMAS.iterdir()) == sorted(f"{name}.v1.schema.json" for name in NAMES)
    for name in NAMES:
        schema = _schema(name)
        assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
        assert schema["$id"].endswith(f"/schemas/{name}.v1.schema.json")
        jsonschema.Draft202012Validator.check_schema(schema)
    for name in ("run-bundle-manifest", "run-bundle-state"):
        assert _schema(name)["properties"]["format"] == {"const": BUNDLE_FORMAT}
        assert _schema(name)["properties"]["version"] == {"const": BUNDLE_VERSION}
    assert _schema("calibration-temperature")["properties"]["format"] == {"const": CALIBRATION_FORMAT}
    scaling = _schema("calibration-scaling")["properties"]
    assert scaling["format"] == {"const": CALIBRATION_FORMAT}
    assert scaling["kind"] == {"enum": [f"{kind}_scaling" for kind in SCALING_KINDS]}
    conformal = _schema("conformal-sets")["properties"]
    assert conformal["format"] == {"const": CONFORMAL_FORMAT} and conformal["score"] == {"enum": list(SCORES)}
    assert conformal["input_field"] == {"enum": list(INPUT_FIELDS)} and conformal["seed"]["maximum"] == 2**64 - 1
    policy = _schema("abstention-policy")["properties"]
    assert policy["format"] == {"const": ABSTENTION_FORMAT}
    assert policy["kind"] == {"enum": list(POLICY_KINDS)} and policy["input_field"] == {"enum": list(INPUT_FIELDS)}
    record = _schema("decision-record")["properties"]
    assert record["format"] == {"const": RECORD_FORMAT} and record["status"] == {"enum": list(STATUSES)}
    training = _schema("run-bundle-state")["$defs"]["training_state"]["properties"]["$dict"]["properties"]
    assert training["nnx_training_state_version"]["maximum"] == _TRAINING_STATE_FORMAT_VERSION


# --- current writers ------------------------------------------------------------------------------


def _model_and_run() -> tuple[NNModel, Any]:
    generator = torch.Generator().manual_seed(3)
    X = torch.randn(12, 4, generator=generator)
    y = torch.randint(0, 3, (12,), generator=generator)
    torch.manual_seed(7)
    model = NNModel(
        net_params=NNParams(input_dim=4, output_dim=3, hidden_dims=[8], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(
            net=Nets.FEED_FWD,
            device=Devices.CPU,
            loss=Losses.CROSS_ENTROPY,
            task=TaskSpec.categorical(3, labels=LABELS),
        ),
    )
    params = NNTrainParams(
        n_epochs=1,
        data_id="schemas",
        train_loader=[(X[:6], y[:6]), (X[6:], y[6:])],
        optim=NNOptimParams.builder().adam(max_lr=0.01).build(),
        seed=0,
    )
    run = model.train(params=params, callbacks=[ModelCheckpoint(epochs=[0], tag="snap")])
    return model, run


def test_current_writers_output_validates_against_the_schemas(tmp_path):
    model, run = _model_and_run()
    logits = np.random.default_rng(0).normal(size=(32, 3))
    targets = np.random.default_rng(1).integers(0, 3, size=32)
    fit = fit_temperature(
        logits, targets, model_id=model_fingerprint(model), split_id="calibration", labels=LABELS, test_split_id="test"
    )
    calibrator = fit.require()
    calibrator.save(tmp_path / "calibrator.json")
    _validator("calibration-temperature").validate(
        json.loads((tmp_path / "calibrator.json").read_text(encoding="utf-8"))
    )

    for kind in POLICY_KINDS:
        for field in INPUT_FIELDS:
            policy = AbstentionPolicy(
                kind=kind,
                threshold=1 if kind == "set_size" else 0.5,  # a set_size threshold is a set size
                labels=LABELS,
                model_id="m",
                tuning_split_id="tuning",
                input_field=field,
                calibrator_id=calibrator.id if field == "calibrated_probabilities" else None,
                conformal_id="sha256:" + "a" * 64 if kind == "set_size" else None,
            )
            policy.save(tmp_path / "policy.json")
            _validator("abstention-policy").validate(json.loads((tmp_path / "policy.json").read_text(encoding="utf-8")))

    for fit_scaling in (fit_vector_scaling, fit_matrix_scaling):
        scaling = fit_scaling(
            logits, targets, model_id="m", split_id="calibration", test_split_id="test", labels=LABELS
        )
        scaling.require().save(tmp_path / "scaling.json")
        _validator("calibration-scaling").validate(json.loads((tmp_path / "scaling.json").read_text(encoding="utf-8")))

    calibrated = calibrator.transform(logits, model_id=calibrator.model_id, labels=LABELS).calibrated_probabilities
    for score, field, seed in (("lac", "probabilities", 0), ("aps", "calibrated_probabilities", 2**64 - 1)):
        sets = fit_conformal_sets(
            calibrated,
            targets,
            score=score,
            alpha=0.1,
            split_id="conformal",
            test_split_id="test",
            labels=LABELS,
            model_id=calibrator.model_id,
            sample_ids=np.arange(32),
            input_field=field,
            calibrator_id=calibrator.id if field == "calibrated_probabilities" else None,
            seed=seed,
        )
        sets.save(tmp_path / "sets.json")
        _validator("conformal-sets").validate(json.loads((tmp_path / "sets.json").read_text(encoding="utf-8")))
        AbstentionPolicy.from_conformal(sets, max_set_size=2).save(tmp_path / "policy.json")
        _validator("abstention-policy").validate(json.loads((tmp_path / "policy.json").read_text(encoding="utf-8")))

    records = read_records(GOLDEN / "decision-record.v1.jsonl")
    write_records(tmp_path / "records.jsonl", records)
    for line in (tmp_path / "records.jsonl").read_text(encoding="utf-8").splitlines():
        _validator("decision-record").validate(json.loads(line))
    boolean = next(record for record in records if record.p_true is not None)
    write_records(tmp_path / "p_false.jsonl", [dataclasses.replace(boolean, p_false=1 - boolean.p_true)])
    _validator("decision-record").validate(json.loads((tmp_path / "p_false.jsonl").read_text(encoding="utf-8")))

    resume = export_bundle(run.id, "resume", calibrators=[calibrator])
    inference = export_bundle(run.id, "inference", checkpoint="snap_e0", calibrators=[calibrator])
    assert (resume.capability, inference.capability) == ("resume", "inference")
    for info in (resume, inference):
        root = Path(info.path)
        _validator("run-bundle-manifest").validate(json.loads((root / "bundle.json").read_text(encoding="utf-8")))
        generation = root / f"g-{info.generation}"
        _validator("run-bundle-state").validate(json.loads((generation / "state.json").read_text(encoding="utf-8")))
        _validator("calibration-temperature").validate(
            json.loads((generation / "calibrator-0.json").read_text(encoding="utf-8"))
        )


# --- golden vectors -------------------------------------------------------------------------------


def test_the_golden_calibrator_reproduces_its_id_and_probabilities():
    vector = _golden("calibration-temperature.v1.json")
    _validator("calibration-temperature").validate(vector["calibrator"])
    calibrator = TemperatureCalibrator.from_state(vector["calibrator"])
    assert calibrator.state() == vector["calibrator"]
    assert calibrator.canonical_bytes().decode("utf-8") == vector["canonical_json"]
    assert calibrator.id == vector["id"] == _sha256_id(vector["canonical_json"])
    prediction = calibrator.transform(
        np.array(vector["logits"]), model_id=vector["calibrator"]["model_id"], labels=LABELS
    )
    np.testing.assert_allclose(
        prediction.calibrated_probabilities, vector["calibrated_probabilities"], rtol=1e-12, atol=1e-15
    )


def test_the_golden_scaling_calibrators_reproduce_their_ids_and_probabilities():
    vector = _golden("calibration-scaling.v1.json")
    assert [case["name"] for case in vector["cases"]] == ["vector", "matrix"]
    for case in vector["cases"]:
        _validator("calibration-scaling").validate(case["calibrator"])
        calibrator = ScalingCalibrator.from_state(case["calibrator"])
        assert calibrator.state() == case["calibrator"]
        assert calibrator.canonical_bytes().decode("utf-8") == case["canonical_json"]
        assert calibrator.id == case["id"] == _sha256_id(case["canonical_json"])
        prediction = calibrator.transform(
            np.array(vector["logits"]), model_id=case["calibrator"]["model_id"], labels=LABELS
        )
        np.testing.assert_allclose(
            prediction.calibrated_probabilities, case["calibrated_probabilities"], rtol=1e-12, atol=1e-15
        )
        assert prediction.calibrated_decoded.tolist() == case["calibrated_decoded"]


def test_the_golden_conformal_sets_reproduce_their_ids_draws_scores_and_sets():
    vector = _golden("conformal-sets.v1.json")
    rows, ids = np.array(vector["probabilities"]), np.array(vector["sample_ids"])
    assert [case["name"] for case in vector["cases"]] == ["lac", "aps"]
    assert vector["cases"][1]["sets"]["calibrator_id"] == _golden("calibration-temperature.v1.json")["id"]
    for case in vector["cases"]:
        _validator("conformal-sets").validate(case["sets"])
        sets = ConformalSets.from_state(case["sets"])
        assert sets.state() == case["sets"]
        assert sets.canonical_bytes().decode("utf-8") == case["canonical_json"]
        assert sets.id == case["id"] == _sha256_id(case["canonical_json"])
        uniforms = _uniforms(sets.seed, ids)
        if "uniforms" in case:  # only APS reads them
            assert uniforms.tolist() == case["uniforms"]  # SplitMix64 is integer arithmetic: exact
        scores = _candidate_scores(rows, sets.score, uniforms)
        np.testing.assert_allclose(scores, case["scores"], rtol=1e-12, atol=1e-15)
        predicted = sets.predict(
            rows,
            labels=LABELS,
            model_id=sets.model_id,
            sample_ids=ids,
            input_field=sets.input_field,
            calibrator_id=sets.calibrator_id,
        )
        assert predicted.sets.tolist() == case["prediction_sets"]  # rows 4 and 5 sit on qhat: in their sets
        assert predicted.sizes.tolist() == case["sizes"]


def test_the_golden_set_size_policy_reproduces_its_id_and_decisions():
    vector = _golden("conformal-sets.v1.json")
    case = vector["set_size_policy"]
    lac = ConformalSets.from_state(vector["cases"][0]["sets"])
    _validator("abstention-policy").validate(case["policy"])
    policy = AbstentionPolicy.from_state(case["policy"])
    assert policy.state() == case["policy"] == AbstentionPolicy.from_conformal(lac, max_set_size=1).state()
    assert policy.canonical_bytes().decode("utf-8") == case["canonical_json"]
    assert policy.id == case["id"] == _sha256_id(case["canonical_json"]) and policy.conformal_id == lac.id
    sets = lac.predict(
        np.array(vector["probabilities"]), labels=LABELS, model_id=lac.model_id, sample_ids=vector["sample_ids"]
    )
    result = policy.apply(sets)
    assert result.prediction.tolist() == case["prediction"]
    assert result.score.tolist() == case["score"]
    assert result.accepted.tolist() == case["accepted"]  # an empty set (row 1) is never accepted
    assert list(result.reasons) == case["reasons"]


def test_the_golden_policies_reproduce_their_ids_and_decisions():
    calibrator = _golden("calibration-temperature.v1.json")
    cases = _golden("abstention-policy.v1.json")["cases"]
    assert cases[0]["policy"]["calibrator_id"] == calibrator["id"]
    assert cases[0]["probabilities"] == calibrator["calibrated_probabilities"]
    for case in cases:
        _validator("abstention-policy").validate(case["policy"])
        policy = AbstentionPolicy.from_state(case["policy"])
        assert policy.state() == case["policy"]
        assert policy.canonical_bytes().decode("utf-8") == case["canonical_json"]
        assert policy.id == case["id"] == _sha256_id(case["canonical_json"])
        result = policy.apply(
            np.array(case["probabilities"]),
            labels=case["policy"]["labels"],
            model_id=case["policy"]["model_id"],
            input_field=case["policy"]["input_field"],
            calibrator_id=case["policy"]["calibrator_id"],
        )
        assert result.prediction.tolist() == case["prediction"]
        assert result.score.tolist() == case["score"]  # max and subtraction are exact in float64
        assert result.accepted.tolist() == case["accepted"]
        assert list(result.reasons) == case["reasons"]


def test_the_golden_records_round_trip_byte_for_byte(tmp_path):
    golden = GOLDEN / "decision-record.v1.jsonl"
    for line in golden.read_text(encoding="utf-8").splitlines():
        _validator("decision-record").validate(json.loads(line))
    records = read_records(golden)
    assert [record.status for record in records] == ["answered", "answered", "unsupported", "failed"]
    write_records(tmp_path / "records.jsonl", records)
    assert (tmp_path / "records.jsonl").read_bytes() == golden.read_bytes()


def _golden_bundle(tmp_path: Path) -> Path:
    target = tmp_path / "golden-bundle"
    shutil.copytree(GOLDEN / "run-bundle.v1", target)
    return target


def test_the_golden_bundle_still_validates_and_computes_its_logits(tmp_path):
    expected = _golden("run-bundle.v1.json")
    bundle = _golden_bundle(tmp_path)
    manifest = json.loads((bundle / "bundle.json").read_text(encoding="utf-8"))
    _validator("run-bundle-manifest").validate(manifest)
    generation = bundle / f"g-{manifest['generation']}"
    _validator("run-bundle-state").validate(json.loads((generation / "state.json").read_text(encoding="utf-8")))
    for name, entry in manifest["payloads"].items():
        data = (generation / name).read_bytes()
        assert (hashlib.sha256(data).hexdigest(), len(data)) == (entry["sha256"], entry["size"])
    info = validate_bundle(bundle)
    assert info.capability == expected["capability"]
    assert [calibrator["id"] for calibrator in inspect_bundle(bundle).calibrators] == [expected["calibrator_id"]]
    net = reconstruct_bundle(bundle).model.net.eval()
    with torch.no_grad():
        logits = net(torch.tensor(expected["inputs"], dtype=torch.float32))
    np.testing.assert_allclose(logits.numpy(), expected["logits"], rtol=1e-5, atol=1e-6)


# --- refusals --------------------------------------------------------------------------------------


def _changed(state: Any, path: tuple[str, ...], value: Any) -> Any:
    changed = copy.deepcopy(state)
    target = changed
    for key in path[:-1]:
        target = target[key]
    if value is _DROP:
        del target[path[-1]]
    else:
        target[path[-1]] = value
    return changed


def _base(name: str, tmp_path: Path) -> Any:
    if name == "calibration-temperature":
        return _golden("calibration-temperature.v1.json")["calibrator"]
    if name == "calibration-scaling":
        return _golden("calibration-scaling.v1.json")["cases"][1]["calibrator"]  # the matrix one
    if name == "conformal-sets":
        return _golden("conformal-sets.v1.json")["cases"][1]["sets"]  # APS on calibrated probabilities
    if name == "abstention-policy":
        return _golden("abstention-policy.v1.json")["cases"][0]["policy"]  # the calibrated one
    if name == "decision-record":
        return json.loads((GOLDEN / "decision-record.v1.jsonl").read_text(encoding="utf-8").splitlines()[0])
    bundle = _golden_bundle(tmp_path)
    manifest = json.loads((bundle / "bundle.json").read_text(encoding="utf-8"))
    if name == "run-bundle-manifest":
        return manifest
    return json.loads((bundle / f"g-{manifest['generation']}" / "state.json").read_text(encoding="utf-8"))


def _read(name: str, state: Any, tmp_path: Path) -> None:
    """Hand ``state`` to the NNx reader of its artifact. A changed state.json is written
    with its manifest entry updated, so only the change itself can be refused."""
    if name == "calibration-temperature":
        TemperatureCalibrator.from_state(state)
    elif name == "calibration-scaling":
        ScalingCalibrator.from_state(state)
    elif name == "conformal-sets":
        ConformalSets.from_state(state)
    elif name == "abstention-policy":
        AbstentionPolicy.from_state(state)
    elif name == "decision-record":
        Record.from_state(state)
    else:
        bundle = tmp_path / "golden-bundle"
        manifest_path = bundle / "bundle.json"
        if name == "run-bundle-manifest":
            manifest_path.write_text(json.dumps(state), encoding="utf-8")
        else:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            data = (json.dumps(state, ensure_ascii=False) + "\n").encode("utf-8")
            (bundle / f"g-{manifest['generation']}" / "state.json").write_bytes(data)
            manifest["payloads"]["state.json"] = {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        inspect_bundle(bundle)


_ERRORS = {
    "calibration-temperature": CalibrationError,
    "calibration-scaling": CalibrationError,
    "conformal-sets": ConformalError,
    "abstention-policy": AbstentionError,
    "decision-record": BenchmarkError,
    "run-bundle-manifest": BundleIntegrityError,
    "run-bundle-state": BundleIntegrityError,
}

REFUSED_BY_BOTH = [
    ("calibration-temperature", ("temperature",), 0.0),
    ("calibration-temperature", ("labels",), ["café", "café", "plain"]),
    ("calibration-temperature", ("labels",), ["café"]),
    ("calibration-temperature", ("kind",), "vector"),
    ("calibration-temperature", ("format",), "nnx.calibration/2"),
    ("calibration-temperature", ("split", "disjointness"), "verified"),
    ("calibration-temperature", ("model_id",), _DROP),
    ("calibration-temperature", ("seed",), 0),
    ("calibration-scaling", ("kind",), "temperature"),
    ("calibration-scaling", ("kind",), "vector_scaling"),  # with a matrix of weights
    ("calibration-scaling", ("kind",), ["vector_scaling"]),  # FIX-228: not a string, and not a TypeError
    ("calibration-scaling", ("format",), "nnx.calibration/2"),
    ("calibration-scaling", ("weights", 0, 1), "0.5"),  # numbers, never numeric strings or Booleans
    ("calibration-scaling", ("weights", 2, 2), True),
    ("calibration-scaling", ("bias", 0), False),
    ("calibration-scaling", ("bias",), [0.1]),
    ("calibration-scaling", ("fit", "config"), _DROP),
    ("calibration-scaling", ("temperature",), 1.0),
    ("conformal-sets", ("format",), "nnx.conformal/2"),
    ("conformal-sets", ("kind",), "regression_intervals"),
    ("conformal-sets", ("score",), "raps"),
    ("conformal-sets", ("alpha",), 1.0),
    ("conformal-sets", ("qhat",), "0.5"),
    ("conformal-sets", ("seed",), -1),
    ("conformal-sets", ("seed",), 2**64),
    ("conformal-sets", ("seed",), True),
    ("conformal-sets", ("fit", "rank"), 0),
    ("conformal-sets", ("fit", "n_calibration"), _DROP),
    ("conformal-sets", ("calibrator_id",), None),
    ("conformal-sets", ("input_field",), "probabilities"),  # raw probabilities name no calibrator
    ("conformal-sets", ("split", "test"), None),
    ("conformal-sets", ("split", "disjointness"), _DROP),
    ("conformal-sets", ("sample_ids",), [1, 2]),
    ("abstention-policy", ("threshold",), 1.5),
    ("abstention-policy", ("kind",), "entropy"),
    ("abstention-policy", ("artifact",), "coverage_report"),
    ("abstention-policy", ("calibrator_id",), None),
    ("abstention-policy", ("input_field",), "probabilities"),
    ("abstention-policy", ("calibrator_id",), _DROP),
    ("abstention-policy", ("conformal_id",), "sha256:" + "a" * 64),  # only a set_size policy names its sets
    ("abstention-policy", ("kind",), "set_size"),  # no conformal_id, and a fractional threshold
    ("decision-record", ("p_true",), 0.5),
    ("decision-record", ("reason",), "answered twice"),
    ("decision-record", ("sample_id",), "   "),
    ("decision-record", ("distribution",), [["café", 1.0]]),
    ("decision-record", ("status",), "skipped"),
    ("decision-record", ("seed",), 0),
    ("run-bundle-manifest", ("payloads", "model.safetensors"), _DROP),
    ("run-bundle-manifest", ("payloads", "../state.json"), {"sha256": "0" * 64, "size": 0}),
    ("run-bundle-manifest", ("version",), 2),
    ("run-bundle-manifest", ("generation",), "G" * 32),
    ("run-bundle-state", ("capability",), "resume"),
    ("run-bundle-state", ("checkpoint", "$dict", "idp"), {"lr": 0.01}),
    ("run-bundle-state", ("checkpoint", "$dict", "transforms"), [{"$tensor": "t0"}]),
    ("run-bundle-state", ("calibrators",), ["calibrator.json"]),
    ("run-bundle-state", ("source", "run_id"), "a" + chr(0) + "b"),  # NUL
    ("run-bundle-state", ("source", "run_id"), "a/b"),
    ("run-bundle-state", ("source", "run_id"), "a" + "\\" + "b"),  # one backslash
    ("run-bundle-state", ("source", "run_id"), ".."),
]


@pytest.mark.parametrize(("name", "path", "value"), REFUSED_BY_BOTH)
def test_a_malformed_artifact_is_refused_by_its_schema_and_its_reader(tmp_path, name, path, value):
    state = _changed(_base(name, tmp_path), path, value)
    assert not _validator(name).is_valid(state)
    with pytest.raises(_ERRORS[name]):
        _read(name, state, tmp_path)


# What a JSON Schema cannot express: each schema's description lists these, and the reader refuses them.
REFUSED_BY_THE_READER_ONLY = [
    ("calibration-temperature", ("split", "train"), "calibration"),
    ("calibration-temperature", ("fit", "result", "n_classes"), 4),
    ("calibration-temperature", ("temperature",), 200.0),
    ("calibration-temperature", ("fit", "config"), _nested(255)),  # FIX-227: the file would nest 257 levels
    ("calibration-scaling", ("weights",), [[1.0, 0.0], [0.0, 1.0]]),
    ("calibration-scaling", ("bias",), [0.1, 0.2]),
    ("calibration-scaling", ("split", "test"), "calibration"),
    ("calibration-scaling", ("fit", "result", "n_classes"), 4),
    ("calibration-scaling", ("fit", "config"), _nested(255)),  # FIX-227: the file would nest 257 levels
    ("calibration-scaling", ("fit", "result"), _nested(255)),
    ("conformal-sets", ("fit", "rank"), 17),  # ceil((19 + 1)(1 - 0.1)) = 18
    ("conformal-sets", ("fit",), {"n_calibration": 5, "rank": 6}),  # FIX-227: ceil((5 + 1)(1 - 0.1)) = 6 > 5 rows
    ("conformal-sets", ("fit", "rank"), 18.0),
    ("conformal-sets", ("fit", "n_calibration"), 19.0),
    ("conformal-sets", ("seed",), 5.0),
    ("conformal-sets", ("split", "train"), "conformal"),
    ("decision-record", ("distribution",), [["café", 0.7], ["thé", 0.2]]),
    ("decision-record", ("distribution",), [["café", 0.5], ["café", 0.5]]),
    ("run-bundle-manifest", ("version",), 1.0),
    ("run-bundle-state", ("generation",), "0" * 32),
    ("run-bundle-state", ("source", "run_id"), "a*b"),  # glob metacharacters are a reader-only rule
]


@pytest.mark.parametrize(("name", "path", "value"), REFUSED_BY_THE_READER_ONLY)
def test_checks_beyond_the_schema_are_left_to_the_reader(tmp_path, name, path, value):
    state = _changed(_base(name, tmp_path), path, value)
    assert _validator(name).is_valid(state)
    with pytest.raises(_ERRORS[name]):
        _read(name, state, tmp_path)


# --- the rest of the contract (FIX-227) --------------------------------------------------------------

_READERS: dict[str, Any] = {
    "calibration-temperature": TemperatureCalibrator,
    "calibration-scaling": ScalingCalibrator,
    "conformal-sets": ConformalSets,
    "abstention-policy": AbstentionPolicy,
}
_DEPTH_RULE = (
    "fit.config or fit.result nested deeper than NNx's JSON depth limit (the whole file nests at most 256 levels "
    "of objects and arrays, so each of the two at most 254"
)


def test_the_conformal_description_declares_rank_at_most_n_calibration():
    description = _schema("conformal-sets")["description"]
    assert "a rank above n_calibration (alpha needs at least ceil((1 - alpha)/alpha) calibration rows)" in description
    assert "a seed, n_calibration or rank written with a fraction part or an exponent (19.0, 1.9e1)" in description


def test_the_calibrator_descriptions_declare_the_depth_limit():
    in_a_bundle = "; 64 levels for calibrator-<n>.json in a run bundle)."
    assert _DEPTH_RULE + ")." in _schema("calibration-scaling")["description"]
    assert _DEPTH_RULE + in_a_bundle in _schema("calibration-temperature")["description"]


def test_the_seed_description_says_to_parse_it_exactly():
    description = _schema("conformal-sets")["properties"]["seed"]["description"]
    assert "Parse it as an exact integer (an unsigned 64-bit or big-integer type), never as a double" in description
    assert f"turns {2**64 - 1} into {2**64}" in description
    assert float(2**64 - 1) == float(2**64)  # why: both are one double, so a double cannot tell them apart


def test_the_conformal_description_gives_the_aps_recipe():
    description = _schema("conformal-sets")["description"]
    assert "aps scores it above + u * p" in description
    assert "c is the running sum of the ranked probabilities from the first through the label's own" in description
    assert "above is max(c - p, 0); the score is above plus the rounded product u * p" in description


# What each reader normalizes before it hashes, as its schema's description states it.
_ID_NORMALIZATION = {
    "calibration-temperature": (
        "NNx reads temperature as a float64 (a 2 in the file is hashed as 2.0), an absent split.train or split.test "
        'as null, an absent split.disjointness as "unverified", and fit as an object that always holds config and '
        "result (each {} when the file leaves it out)."
    ),
    "calibration-scaling": (
        "NNx reads every weight and bias as a float64 (a 1 in the file is hashed as 1.0), an absent split.train or "
        'split.test as null and an absent split.disjointness as "unverified".'
    ),
    "conformal-sets": (
        "NNx reads alpha and qhat as float64 values (a qhat written 1 is hashed as 1.0, and -0.0 as 0.0) and an "
        "absent split.train as null."
    ),
    "abstention-policy": "NNx reads threshold as a float64, a set_size threshold too: a 1 in the file is hashed as 1.0.",
}


@pytest.mark.parametrize("name", list(_ID_NORMALIZATION))
def test_every_id_description_says_what_nnx_hashes(name):
    description = _schema(name)["description"]
    assert "the SHA-256 of the canonical JSON of this object as NNx reads it back" in description
    assert _ID_NORMALIZATION[name] in description


def _documented_id(state: Any) -> str:
    """The id as the schema descriptions define it, written without NNx: SHA-256 of the canonical JSON."""
    return _sha256_id(json.dumps(state, sort_keys=True, separators=(",", ":"), ensure_ascii=False))


def _id_base(name: str) -> Any:
    if name == "set-size-policy":
        return _golden("conformal-sets.v1.json")["set_size_policy"]["policy"]
    if name == "abstention-policy":
        return _golden("abstention-policy.v1.json")["cases"][1]["policy"]  # the margin one
    if name == "calibration-scaling":
        return _golden("calibration-scaling.v1.json")["cases"][0]["calibrator"]  # the vector one
    if name == "conformal-sets":
        return _golden("conformal-sets.v1.json")["cases"][0]["sets"]  # LAC
    return _golden("calibration-temperature.v1.json")["calibrator"]


# (base, path, what a schema-valid file holds there, what NNx reads back there)
READ_BACK = [
    pytest.param("calibration-scaling", ("split", "train"), _DROP, None, id="scaling-without-split.train"),
    pytest.param("calibration-scaling", ("split", "test"), _DROP, None, id="scaling-without-split.test"),
    pytest.param(
        "calibration-scaling", ("split", "disjointness"), _DROP, "unverified", id="scaling-without-disjointness"
    ),
    pytest.param("calibration-scaling", ("bias",), [0, 0, 0], [0.0, 0.0, 0.0], id="scaling-integer-bias"),
    pytest.param("calibration-scaling", ("weights",), [1, 1, 1], [1.0, 1.0, 1.0], id="scaling-integer-weights"),
    pytest.param("conformal-sets", ("split", "train"), _DROP, None, id="conformal-without-split.train"),
    pytest.param("conformal-sets", ("qhat",), 1, 1.0, id="conformal-integer-qhat"),
    pytest.param("conformal-sets", ("qhat",), -0.0, 0.0, id="conformal-negative-zero-qhat"),
    pytest.param("set-size-policy", ("threshold",), 1, 1.0, id="set-size-integer-threshold"),
    pytest.param("abstention-policy", ("threshold",), 0, 0.0, id="margin-integer-threshold"),
    pytest.param("calibration-temperature", ("temperature",), 2, 2.0, id="temperature-integer"),
    pytest.param("calibration-temperature", ("split", "train"), _DROP, None, id="temperature-without-split.train"),
    pytest.param(
        "calibration-temperature", ("fit",), _DROP, {"config": {}, "result": {}}, id="temperature-without-fit"
    ),
    pytest.param("calibration-temperature", ("fit", "result"), _DROP, {}, id="temperature-without-fit.result"),
]


@pytest.mark.parametrize(("base", "path", "value", "read_back"), READ_BACK)
def test_an_id_is_computed_over_the_state_nnx_reads_back(base, path, value, read_back):
    """A schema-valid file is not always the object NNx hashes: the reader stores some numbers as floats and
    fills in keys a file may leave out. The id is the documented hash of what the reader gives back."""
    name = "abstention-policy" if base == "set-size-policy" else base
    state = _changed(_id_base(base), path, value)
    assert _validator(name).is_valid(state)
    artifact = _READERS[name].from_state(state)
    back = artifact.state()
    assert artifact.id == _documented_id(back)
    assert artifact.id != _documented_id(state)  # the hash of the file's own object is another id
    target = back
    for key in path[:-1]:
        target = target[key]
    assert json.dumps(target[path[-1]]) == json.dumps(read_back)  # 1.0, not 1; null and {} where a key was absent
    assert _READERS[name].from_state(back).state() == back  # what NNx reads back reads back as itself


def _aps_by_the_documented_recipe(row: list[float], u: float) -> list[float]:
    """One row's APS scores as the conformal-sets description gives them, in plain Python floats: each ``+``,
    ``-`` and ``*`` below is one rounded IEEE 754 float64 operation, as in any language without fused operations."""
    order = sorted(range(len(row)), key=lambda label: (-row[label], label))  # descending probability, ties by label
    scores, c = [0.0] * len(row), 0.0
    for label in order:
        c = c + row[label]  # the running sum through this label
        above = max(c - row[label], 0.0)
        product = u * row[label]
        scores[label] = above + product
    return scores


def test_aps_scores_follow_the_documented_recipe():
    """Pins the float recipe: a score that differs in its last bit changes a set whose label scores exactly qhat."""
    p = np.random.default_rng(0).dirichlet(np.ones(5), size=2000)
    p[:100, 1] = p[:100, 0]  # tied probabilities: the label order decides the rank
    u = _uniforms(7, np.arange(2000))
    documented = np.array(
        [_aps_by_the_documented_recipe(row, draw) for row, draw in zip(p.tolist(), u.tolist(), strict=True)]
    )
    assert np.array_equal(_candidate_scores(p, "aps", u), documented)  # bit for bit
    # Summing only the labels ranked above is another function of the same numbers: it differs in the last bit.
    ranked = -np.sort(-p, axis=1)
    through = np.maximum(np.cumsum(ranked, axis=1) - ranked, 0.0) + u[:, None] * ranked
    before = np.concatenate([np.zeros((2000, 1)), np.cumsum(ranked[:, :-1], axis=1)], axis=1) + u[:, None] * ranked
    assert (through != before).any()
    np.testing.assert_allclose(before, through, rtol=0, atol=1e-15)


@pytest.mark.parametrize(
    ("key", "digits", "written"),
    [("seed", str(2**64 - 1), "5e0"), ("rank", "18", "1.8e1"), ("n_calibration", "19", "1.9e1")],
)
def test_an_integer_written_with_an_exponent_is_refused_by_the_reader_only(key, digits, written):
    """JSON Schema's "integer" accepts 5e0 and 1.8e1. NNx reads an integer from digits only, so the change has to
    be made in the file's text: a parsed state cannot tell 5e0 from 5.0."""
    text = json.dumps(_golden("conformal-sets.v1.json")["cases"][1]["sets"])  # APS: seed 2**64 - 1, n 19, rank 18
    changed = text.replace(f'"{key}": {digits}', f'"{key}": {written}', 1)
    assert changed != text
    assert _validator("conformal-sets").is_valid(json.loads(changed))
    with pytest.raises(ConformalError, match=f"requires {key} to be an integer"):
        ConformalSets.from_json(changed)


@pytest.mark.parametrize("name", ["calibration-temperature", "calibration-scaling"])
@pytest.mark.parametrize("field", ["config", "result"])
def test_fit_config_and_fit_result_nest_254_levels_and_no_more(tmp_path, name, field):
    """A calibrator file nests at most 256 levels and wraps two around fit.config and fit.result."""
    state = _changed(_base(name, tmp_path), ("fit", field), _nested(254))
    assert _validator(name).is_valid(state)
    _read(name, state, tmp_path)
    _READERS[name].from_json(json.dumps(state))
    deeper = json.dumps(_changed(state, ("fit", field), _nested(255)))
    with pytest.raises(CalibrationError, match="the calibrator file nests more than 256 levels"):
        _READERS[name].from_json(deeper)


def test_a_bundle_calibrator_nests_64_levels_and_no_more(tmp_path):
    """A run bundle's JSON payloads keep the bundle's tighter limit, calibrator-<n>.json included."""
    bundle = _golden_bundle(tmp_path)
    manifest_path = bundle / "bundle.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload = bundle / f"g-{manifest['generation']}" / "calibrator-0.json"
    record = json.loads(payload.read_text(encoding="utf-8"))
    for levels, refused in ((62, False), (63, True)):  # the file wraps two levels around fit.config
        state = _changed(record, ("fit", "config"), _nested(levels))
        assert _validator("calibration-temperature").is_valid(state)
        data = (json.dumps(state, ensure_ascii=False) + "\n").encode("utf-8")
        payload.write_bytes(data)
        manifest["payloads"]["calibrator-0.json"] = {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        if refused:
            with pytest.raises(BundleIntegrityError, match="nests more than 64 levels"):
                inspect_bundle(bundle)
        else:
            inspect_bundle(bundle)


# --- p_false (FIX-187) ------------------------------------------------------------------------------


def _record(line: int, **changes: Any) -> dict[str, Any]:
    """Line ``line`` of the golden records (0 a distribution, 1 a Boolean, 2 unsupported, 3 failed), changed."""
    lines = (GOLDEN / "decision-record.v1.jsonl").read_text(encoding="utf-8").splitlines()
    return {**json.loads(lines[line]), **changes}


# write_records writes p_false only when the provider gave one, so neither side reads a null; only a Boolean answer
# carries it, and it is a probability.
P_FALSE_REFUSED_BY_BOTH = [
    pytest.param(1, {"p_true": 0.7, "p_false": None}, id="boolean-null"),
    pytest.param(0, {"p_false": None}, id="distribution-null"),
    pytest.param(3, {"p_false": None}, id="failed-null"),
    pytest.param(1, {"p_true": 0.7, "p_false": 1.5}, id="above-1"),
    pytest.param(1, {"p_true": 0.7, "p_false": -0.3}, id="below-0"),
    pytest.param(1, {"p_true": 0.7, "p_false": True}, id="boolean-value"),
    pytest.param(1, {"p_true": 0.7, "p_false": "0.3"}, id="string"),
    pytest.param(0, {"p_false": 0.3}, id="distribution"),
    pytest.param(2, {"p_false": 0.3}, id="unsupported"),
    pytest.param(3, {"p_false": 0.3}, id="failed"),
]


@pytest.mark.parametrize(("line", "changes"), P_FALSE_REFUSED_BY_BOTH)
def test_a_malformed_p_false_is_refused_by_the_schema_and_the_reader(tmp_path, line, changes):
    state = _record(line, **changes)
    assert not _validator("decision-record").is_valid(state)
    with pytest.raises(BenchmarkError):
        Record.from_state(state)
    path = tmp_path / "records.jsonl"
    path.write_text(json.dumps(state) + "\n", encoding="utf-8")
    with pytest.raises(BenchmarkError, match="records.jsonl:1: "):
        read_records(path)


def test_an_explicit_null_p_false_is_refused_with_its_reason():
    with pytest.raises(BenchmarkError, match=r"record 'q-2': p_false is written only when the provider gave one"):
        Record.from_state(_record(1, p_true=0.7, p_false=None))


def test_a_given_p_false_is_read_by_both_and_its_sum_is_checked_by_the_reader_only():
    for p_false in (0.3, 0.3000005):  # within PROBABILITY_TOLERANCE of 1 - p_true
        state = _record(1, p_true=0.7, p_false=p_false)
        assert _validator("decision-record").is_valid(state)
        assert Record.from_state(state).state() == state
    for p_true, p_false in ((0.7, 0.31), (0.5, 0.500001)):  # the schema's description lists this check
        state = _record(1, p_true=p_true, p_false=p_false)
        assert _validator("decision-record").is_valid(state)
        with pytest.raises(BenchmarkError, match="not 1"):
            Record.from_state(state)


# --- run ids (#1227) -------------------------------------------------------------------------------


def test_the_state_schema_run_id_pattern_excludes_slash_backslash_and_nul():
    pattern = _schema("run-bundle-state")["properties"]["source"]["properties"]["run_id"]["pattern"]
    # The regex escapes a backslash, then names NUL as an escape: three backslashes, then "u0000".
    assert pattern == "^[^/" + "\\" * 3 + "u0000]+$"
    assert chr(0) not in pattern and "^@" not in pattern


@pytest.mark.parametrize("run_id", ["exp@1", "a^b", "a@b^c", "0123abcd"])
def test_a_run_id_the_reader_accepts_is_valid_under_the_state_schema(tmp_path, run_id):
    state = _changed(_base("run-bundle-state", tmp_path), ("source", "run_id"), run_id)
    _validator("run-bundle-state").validate(state)
    _read("run-bundle-state", state, tmp_path)  # raises BundleIntegrityError on a refusal
