# 15. Export conformance

`NNModel.to_onnx` writes a graph; `onnx.checker` proves the file is well
formed. Neither says what a runtime computes from it. `nnx.export_conformance`
separates the two claims. A **profile** fixes everything a parity claim
depends on. It executes the export in ONNX Runtime and records every
stage's outcome on its own.

```text
dependencies ─► export ─► check ─► load ─► parity
  onnx,          to_onnx    onnx.checker   hashes verified,   every raw logit vs the native
  onnxruntime    (state,    (full_check),  then an ORT         model in eval mode, within
  [onnxscript]   grads and  SHA-256 of     InferenceSession    rtol / atol; a wrong feature
                 modes kept) every file    on the provider     width must be refused
```

## 1. Tested profiles

These are the only targets NNx claims **executed parity** for:

| Profile | Exporter | Model | Runtime | Cases | Tolerances |
|---|---|---|---|---|---|
| `feedfwd-fp32-torchscript` | legacy `torch.onnx.export` (`dynamo=False`), opset 17 | `FeedFwdNN` 4-8-2, ReLU, dropout 0, deterministic nontrivial FP32 weights (local generator, seed 0, `normal(0, 0.5)`) | ONNX Runtime, `CPUExecutionProvider`, one thread | exported at batch 2 with `dynamic_batch=True`; batches 1, 2, 3 and 7 must match; width 5 must be refused | `rtol=1e-4`, `atol=1e-5` |
| `feedfwd-fp32-dynamo` | `torch.export`-based (`dynamo=True`), opset 17 | same | same | same | same |
| `transformer-fp32-torchscript` | legacy `torch.onnx.export` (`dynamo=False`), opset 17 | `TransformerNN`: vocabulary 32, 2 layers, `d_model` 16, 2 heads, 8 positions, tied embeddings, deterministic nontrivial FP32 weights (local generator, seed 0, `normal(0, 0.5)`); int64 input `tokens` `[batch, 8]` | same | exported at batch 2 with `dynamic_batch=True`; batches 1, 2, 3 and 7 must match; 9 positions must be refused | same |
| `transformer-fp32-dynamo` | `torch.export`-based (`dynamo=True`), opset 18 | same as above | same | same as above | same |
| `conv-fp32-torchscript` | legacy `torch.onnx.export` (`dynamo=False`), opset 17 | `ConvNN`: 1 × 8 × 8 input flattened to 64 features, four 3 × 3 filters, 2 × 2 max pooling, an 8-unit ReLU hidden layer, 3 logits, dropout 0, same weights | same | exported at batch 2 with `dynamic_batch=True`; batches 1, 2, 3 and 7 must match; width 65 must be refused | same |
| `conv-fp32-dynamo` | `torch.export`-based (`dynamo=True`), opset 17 | same as above | same | same as above | same |

The transformer's dynamo profile requests opset 18: torch's dynamo exporter writes 18, and ONNX cannot convert that graph down to 17. Only the weights' seed and std of the transformer and conv profiles can change; any other change is refused, so the claim stays about these exact models.

Every other export stays at the level its evidence supports:

| Target | Evidence | Level |
|---|---|---|
| Any other `to_onnx` export (other configurations or architectures, registered modules) | `onnx.checker`; `examples/04_onnx_export.py` labels a run `executed` only when ONNX Runtime ran it | structural (checker-only) unless you execute it |
| Quantized INT8 export (`examples/12_quantize_int8.py`, Phase 5) | the file is written | structural — no parity claimed |
| `.pt2` package (`NNModel.to_pt2`, torch ≥ 2.6) | `tests/test_to_pt2.py` loads it with `torch._inductor.aoti_load_package` and compares every logit for the feed-forward, transformer and conv models above at batches 1, 2, 3 and 7 (`rtol=1e-4`, `atol=1e-5`) | executed by PyTorch's AOTInductor runtime (not ONNX; no conformance record) |
| Netron artifact (`nnx.viz.netron_export`) | the file is written for a viewer | structural |
| GGUF / Ollama ([Experimental GGUF export](gguf.md)) | NNx's own parser round trip; stock llama.cpp, Ollama and LM Studio do not implement `nnx_transformer` | container-only |
| FAISS index export ([Embeddings](embeddings.md)) | reloaded and searched by FAISS in `tests/test_embeddings_faiss_export.py` | executed by FAISS (not ONNX) |

A checker pass or a parser round trip never promotes a target to executed
parity. GGUF engines, format conversion, deployment benchmarks and any claim
beyond the six FP32 profiles above are out of scope.

## 2. Running the profiles

```bash
pip install "thekaveh-nnx[onnx-runtime,onnx-dynamo]"
python scripts/check_export_conformance.py --output conformance.json
#   --artifacts DIR        exported files (default: conformance-artifacts/ next to the JSON)
#   --profile NAME         one profile (repeatable)
#   --source-revision SHA  default: the git checkout NNx is imported from
#   --force                clear the profiles' earlier artifacts (else a non-empty folder is refused)
```

Every name and profile folder is checked before anything is written. The
script exits `2` (a usage error) when a profile folder already holds files.
`--force` clears those files instead.

The script exits `2` even with `--force` for a profile folder that is a
symlink or cannot be read. The link may point to an empty or a filled
folder, or be dangling. `--force` never touches a link or its target. Every
folder is checked before any is cleared.

The artifact root itself may be a symlink. The script exits `2` for a
profile folder that cannot be created. That happens when the artifact root
is a dangling symlink, or is not writable.

The script also exits `2` for an unusable `--output`. The output is checked
before `--force` clears anything. It is refused when it is a directory. It is also refused
when it is a profile folder or holds one. It is refused when it lies inside
a profile folder, or when its parent cannot be created.

A folder that `--force` cannot clear exits `2` too. One holding a read-only
subfolder is an example. Such a run may leave the folder partly cleared. Fix
its permissions and run again.

An `--output` folder that exists but cannot be written in is found only
after the profiles ran. The script then exits `2` and keeps the artifacts.
The next run needs `--force`.

Or from Python:

```python
from nnx.export_conformance import run_profile, execute, verify_artifacts

record = run_profile("feedfwd-fp32-dynamo", "artifacts/")   # a JSON-ready dict
assert record["level"] == "executed"
verify_artifacts(record, "artifacts/")   # refuses a changed, missing or extra file
again = execute(record, "artifacts/")    # re-runs load + parity; hashes checked first
```

`run_profiles(directory, names)` checks every name and every
`directory/<name>/` before the first profile runs. It raises
`ConformanceError` before anything is written for:

- an unknown name;
- a tested profile whose settings were changed in place;
- a profile folder that holds files, is a symlink (dangling or not) or
  cannot be read (or looked up, when its parent cannot be searched).

So a typo or a stale folder in a later entry leaves no earlier profile's
artifacts behind to block the retry. Every profile folder is then created
before the first profile runs, and one that cannot be created (the artifact
root a dangling symlink, or not writable) raises `ConformanceError`,
leaving at most empty folders. `run_profile` makes the same checks for its
one profile.

Nothing is downloaded. `import nnx` and `import nnx.export_conformance` need
neither `onnx` nor `onnxruntime`; a profile run without them is a
`missing-dependency` **failure**, never a skip.

## 3. Outcomes and failure classes

Each stage is `passed`, `failed` or `not_run`. A stage after a failed one
does not run. The record's `failure` is the first failing stage's class.
Its `level` is `executed` when parity passed, `structural` when only the
checker did, and `none` otherwise.

The script's exit status separates the
failure classes. `1` is an error and `2` a usage error. An artifact folder
that already holds a profile's files is refused unless `--force` clears it.
A profile folder that is a symlink is refused even with `--force` (§2):

| Exit | Failure | Stage | Meaning |
|---|---|---|---|
| 0 | — | — | every profile passed |
| 10 | `missing-dependency` | dependencies | `onnx`, `onnxruntime` (or `onnxscript` for dynamo) not importable |
| 11 | `export-error` | export | the exporter raised (a dynamo dispatch error included — it is never skipped) |
| 12 | `state-changed` | export | the model's parameters, gradients or mixed train / eval modes changed |
| 13 | `checker-error` | check | `onnx.checker.check_model(path, full_check=True)` refused the file |
| 14 | `hash-mismatch` | load | an artifact's SHA-256 or size differs from the record, a file is missing or unlisted, or an artifact or its folder became a symlink after the export; nothing is loaded |
| 15 | `load-error` | load | ONNX Runtime could not create a session on the declared provider |
| 16 | `mismatch` | parity | a raw logit is outside `atol + rtol * abs(native)` or not finite, or the output count, dtype or shape differs |
| 17 | `input-contract` | parity | a valid batch was refused as an invalid argument (e.g. a static batch dimension), or a wrong feature width was accepted |
| 18 | `runtime-error` | parity | the runtime failed on a case for any other reason |

## 4. The record

`nnx.export-conformance/1`. Each profile's record holds:

- `source` — `revision`, where it came from, whether the tree was `dirty`,
  and the NNx version. The origin is `given`, `git` when this checkout is
  the one imported, or `unknown` for an installed copy.
- `config` — the model (net, dims, activation, dropout, weight generator
  and seed) and `weights_sha256`.
- `exporter` — the exporter and its options (opset, dynamic batch, export
  batch, input / output names); the warnings it emitted are in
  `stages.export.detail`.
- `opset` — the requested opset and the model's actual `opset_import`.
- `artifacts` — the profile's directory and every file the exporter wrote,
  each with its role, size and SHA-256. The role is `model`,
  `external-data`, or `sidecar` for a file no tensor references. External
  tensors are included.
- `versions` — Python, platform, NNx, torch, numpy, onnx, onnxruntime and
  onnxscript.
- `runtime` — `onnxruntime`, its version, the provider and the session
  options.
- `dtype`, `input_cases` (name, shape, seed, expectation, outcome, max
  absolute and relative error, failure), `tolerances`.
- `model_state` — whether parameters, gradients and modes survived the
  export.
- `stages` — every stage's `status`, `failure` and `detail`.

Every record states a profile this module runs, exactly as `run_profile`
writes it. Its settings are rebuilt as a `Profile` within these limits:

- FP32 inputs in ONNX Runtime, with the recorded session options;
- a feed-forward model of at most 64 hidden layers, 65,536 units per layer
  and 2^24 weights;
- at most 64 batch sizes, none holding more than 2^24 values in any layer.

The rebuilt settings are compared as canonical text. The comparison is with
the tested profile of that name, whose name stands for its exact settings,
or with the rebuilt profile itself. So input cases, exporter options or an
artifact layout no profile produces are refused. The following are refused
before anything is written, by `run_profile` and, for every name before the
first profile runs, by `run_profiles` (which takes names only):

- an unknown name;
- a tested name whose settings were changed in place, or, for
  `run_profile`, a `Profile` reusing a tested name with other settings;
- a profile folder that is not new or empty, a symlinked, dangling or
  unreadable one included, or that cannot be created.

A symlinked artifact or artifact folder never verifies. A folder replaced
by a link after the export is a `hash-mismatch` when the record is
executed again.

`validate_record` names the problems it finds. It refuses:

- missing or unknown keys, in the record and in its `runtime`, `exporter`
  and `opset`;
- anything but strict JSON;
- unknown statuses;
- a failure class in the wrong stage (an input case's included);
- an input-case outcome no run gives;
- a stage that ran after a failure;
- contradictory `status` / `failure` / `level`;
- malformed hashes and non-finite tolerances.

## 5. CI evidence

The `export-conformance` job in `.github/workflows/ci.yml` (a CI lane, not a
required check; see CONTRIBUTING §6) runs in four steps:

1. It imports `nnx` in a core-only environment and checks that `onnx`,
   `onnxruntime` and `onnxscript` are absent.
2. It requires the script to fail there with exit code 10.
3. It installs only `onnx-runtime` and `onnx-dynamo` and runs all
   six profiles (so a broken extra fails), then adds `dev` and runs the
   conformance tests with `NNX_REQUIRE_ONNX_RUNTIME=1`. A
   missing runtime fails those tests rather than skipping them, and the job
   asserts that the JUnit report has zero skips.
4. It uploads `conformance/` — the JSON report, every ONNX and
   external-data file, and the test report — as the `export-conformance`
   artifact.

CI installs the frozen `uv.lock` with `--all-extras` (`lint-and-test`, `feature-composition`). The CPU profiles are not run on the
`floor-deps` lane (torch 2.4.1, core plus the `domains` extra).
