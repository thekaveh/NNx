---
id: FEAT-179
title: "[FEAT-179] Publish JSON Schemas and golden vectors for bundles, calibrators, abstention policies and decision records"
labels: ["enhancement", "area: interoperability", "area: persistence", "priority: P3", "roadmap: 2026-12-03"]
sources: ["ML phase 2", "R: Verdict by meaning"]
depends_on: ["FEAT-201"]
related_issues: [992, 995, 1138]
status: READY
---

**Category:** Interoperability · **Priority:** P3 · **Size:** M · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`

## Summary

FEAT-179: Four kinds of NNx artifact are plain JSON meant to be read outside NNx: run bundles (`bundle.json` and `state.json`), temperature calibrators, abstention policies and decision records. Their rules exist only as Python validation code, so a reader in another language has no contract to test against. This ticket publishes one Draft 2020-12 JSON Schema per file under `schemas/` (five files) and golden vectors under `tests/golden/`: ids, calibrated probabilities, abstention decisions, records and a small bundle. A new `tests/test_artifact_schemas.py` validates every writer's output against the schemas and reproduces the vectors. It also shows that each schema and its NNx reader refuse the same malformed files. `jsonschema` joins the `dev` extra; NNx itself never imports it.

## Context

**What happens today.** Five files, four formats, all at version 1 (`grep -rn "FORMAT\s*=" src/nnx` lists every format constant):

| File | Format (code) | Written by | Read by | Rules enforced in |
|---|---|---|---|---|
| `<bundle>/bundle.json` | `BUNDLE_FORMAT = "nnx.run-bundle"`, `BUNDLE_VERSION = 1` (`bundles.py` L102-L103) | `export_bundle` | `inspect_bundle`, `validate_bundle`, `reconstruct_bundle` | `_check_manifest` (`bundles.py` L509-L543) |
| `<bundle>/g-<generation>/state.json` | the same | `export_bundle` | the same | `_check_state` L791-L891, `_component_entry` L894-L902, tagged values `_tensor_refs` L338-L387 |
| calibrator file; `calibrator-<n>.json` in a bundle | `FORMAT = "nnx.calibration/1"`, `"kind": "temperature"` (`calibration.py` L91, L801-L811) | `TemperatureCalibrator.save` / `to_json` | `load` / `from_json` / `from_state` (L813-L867) | `__post_init__` L578-L601 |
| policy file | `FORMAT = "nnx.abstention/1"`, `"artifact": "policy"` (`abstention.py` L116, L597-L608) | `AbstentionPolicy.save` / `to_json` | `load` / `from_json` / `from_state` (L611-L640) | `__post_init__` L509-L516, `_calibrator` L191-L208 |
| one line of a records file | `RECORD_FORMAT = "nnx.decision-record/1"` (`decisions/benchmark.py` L119) | `write_records` (L571-L573) | `read_records` / `Record.from_state` (L546-L578) | `Record.__post_init__` L474-L528 |

The same two modules also write other kinds under these format strings: a calibration report (`"kind": "report"`), a coverage report and a threshold selection (`"artifact": "coverage_report"` / `"threshold_selection"`). They are out of scope.

Calibrators and policies are `JsonArtifact`s (`_artifacts.py` L172-L204). Their id is `"sha256:"` plus the SHA-256 of `_canonical_json(state())` (`_config.py` L110-L115: sorted keys, separators `,` and `:`, `ensure_ascii=False`, no NaN). The saved file (`to_json`) is indented and escapes non-ASCII as `\uXXXX`, so the file's bytes are not the hashed bytes. All readers parse with `parse_json` (`_artifacts.py` L88-L118), which refuses NaN, infinities and repeated keys.

**What the roadmap study says.** The roadmap study ([reports/NNx research and ecosystem roadmap.md](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md#L625)) recommends that other languages consume NNx's artifacts through "Versioned JSON Schemas with golden vectors for bundles, calibrators, abstention policies and decision records". Phase 2 of its plan ([L638](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md#L638)) does exactly that. Its language note ([multi_language_feasibility.md L309-L313](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/multi_language_feasibility.md#L309-L313)) asks for "inputs, expected probabilities, decisions and `sha256:` digests, including float-repr and Unicode edge cases".

**A correction to the study.** The study (same note, L288) lists the bundle's typed encodings as `$tuple`, `$intdict`, `$float` and `$tensor`, copying the `bundles.py` docstring (L44-L46) and Concepts §22 ("Format v1"). The code has a fifth tag: every string-keyed mapping is written as `{"$dict": {...}}` (`bundles.py` L114 `_TAGS`, L321-L324 in `_encode`). A plain JSON object never appears untagged inside `state.json`. The schema below includes `$dict`, and step 7 adds it to Concepts §22.

**What was tried for this ticket.** Everything below ran against `747ac31` (torch 2.15.0, jsonschema 4.26.0):
- The five schemas pass `Draft202012Validator.check_schema`.
- A resume bundle and an inference bundle, both from `export_bundle`, validate: manifest, `state.json` and calibrator files.
- The golden vectors were produced by the writers at `747ac31`.
- The test file of step 4 ran 41 passed in 5 s. Each of the 28 "refused by both" cases fails for the intended reason in both validators: for example, `capability: "resume"` with `training_state: null` is refused by the schema's `if`/`then` and by the reader's "a 'resume' bundle must hold training state". Without `jsonschema` the module is skipped.
- An sdist built with step 5's `MANIFEST.in` lines contains all 13 new data files.
- With step 7's Concepts edits, `build_docs --check` passes, and the docs projection, wiki projection and doc-snippet tests ran 396 passed, 2 skipped.

**Why it matters.** A port that reads a calibrator or applies a policy can only prove it matches NNx by reproducing NNx's ids and decisions. Floats and Unicode make that easy to get wrong: Python writes `100.0` and `1e-07` where JavaScript writes `100` and `1e-7`, so the same calibrator gets another id. The vectors pin these cases. The schemas also make the formats reviewable: today, a format change shows up only as a diff to validation code.

**History.**
- FEAT-015 (#237, closed) introduced run bundles with "schema-validated JSON", meaning the checks in `bundles.py`, not a published schema.
- DEC-016 (#992) chose option A on 2026-12-05 and lands before this ticket. A decision record gains an optional `p_false` key, written only when a provider gave its own false probability (a Boolean answer), and the record stays at version 1. Step 1's decision-record schema describes that key, and step 4's writers test validates a record that carries it.
- DEC-019 (#995) chose option A on 2026-12-05: `export_bundle` refuses a too-deep config up front and the 64-level nesting bound of `state.json` stays, so the state schema's "nesting at most 64 levels" stays as written.
- FIX-153 (#1138, open, P3) lands before this ticket. It moves the platform-independent run-id rules into `nn_run._validate_recorded_run_id`, which `bundles._check_state` then uses for `source.run_id`, so a bundle never applies the Windows-only rule. Step 1's state schema is written against that code: its description lists the glob-metacharacter rule, not a Windows rule.
- DEC-023 (#999, open, undecided) may move `dev` from an extra to a dependency group. Rebase note: if it does first, step 6 adds `jsonschema>=4.18` to `[dependency-groups] dev`, and this ticket's `uv sync --frozen --extra dev` commands become `uv sync --frozen --group dev`.

**Background for the worker.**
- **JSON Schema** (Draft 2020-12) describes valid JSON documents. The keywords used: `type`, `const`, `enum`, `required`, `additionalProperties: false` (no other keys), `propertyNames` (a pattern for every key), `prefixItems` (the type of each array position), `uniqueItems`, `minimum` / `exclusiveMinimum` / `maximum`, `minLength`, `pattern`, `if` / `then` / `else`, `anyOf` / `oneOf`, and `$defs` with `$ref`. `pattern` matches anywhere in the string, so every full-string pattern is written `^...$`.
- **Two gaps every schema shares.** JSON Schema's `integer` accepts `1.0`, and its `const: 1` equals `1.0`. NNx's readers want a literal integer. JSON Schema also cannot compare one field with another file, or sum an array. Each schema's `description` lists what the NNx reader checks beyond it, and the test pins each listed gap with a case that the schema accepts and the reader refuses.
- **`jsonschema`** (PyPI) is the Python implementation: `Draft202012Validator(schema).validate(doc)` raises `ValidationError`, `.is_valid(doc)` returns a bool, and `Draft202012Validator.check_schema(schema)` validates the schema itself. Only the new test imports it, through `pytest.importorskip`, so the core lanes (the `floor-deps` lane installs no dev extra) skip the module. It is not an NNx runtime dependency, so `nnx._optional` does not change.
- **Golden vector:** a committed input together with its exact expected output, produced once by the reference implementation. A port in another language must reproduce it, and NNx must keep reproducing it. A published vector never changes; a format change gets new files with a new version.
- **Run bundle layout** (Concepts §22): `<bundle>/bundle.json` lists every payload's SHA-256 and size; the payloads live in `<bundle>/g-<generation>/`. Validation refuses any file in the generation directory that the manifest does not list. `export_bundle` also leaves an empty `.bundle.lock` in the bundle root, which validation ignores; the golden copy omits it.

**Proposal.**

1. Create the five schemas. The files are complete as shown.

   `schemas/run-bundle-manifest.v1.schema.json`:

   ```json
   {
     "$schema": "https://json-schema.org/draft/2020-12/schema",
     "$id": "https://raw.githubusercontent.com/thekaveh/NNx/main/schemas/run-bundle-manifest.v1.schema.json",
     "title": "NNx run bundle manifest (<bundle>/bundle.json, nnx.run-bundle version 1)",
     "description": "Written by nnx.bundles.export_bundle. Read by inspect_bundle, validate_bundle and reconstruct_bundle. Each payload lives at <bundle>/g-<generation>/<name>. Readers also check what this schema cannot: each payload's byte size and SHA-256, no file in the generation directory beyond the payloads, state.json's own generation and calibrator list, a version written as the integer 1 (JSON Schema also accepts 1.0) and payload sizes written as integers.",
     "type": "object",
     "required": ["format", "version", "generation", "payloads"],
     "additionalProperties": false,
     "properties": {
       "format": {"const": "nnx.run-bundle"},
       "version": {"const": 1},
       "generation": {"type": "string", "pattern": "^[0-9a-f]{32}$", "minLength": 32, "maxLength": 32},
       "payloads": {
         "type": "object",
         "required": ["state.json", "model.safetensors"],
         "propertyNames": {"pattern": "^(state\\.json|model\\.safetensors|training\\.safetensors|calibrator-[0-9]+\\.json)$"},
         "additionalProperties": {
           "type": "object",
           "required": ["sha256", "size"],
           "additionalProperties": false,
           "properties": {
             "sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$", "minLength": 64, "maxLength": 64},
             "size": {"type": "integer", "minimum": 0}
           }
         }
       }
     }
   }
   ```

   `schemas/run-bundle-state.v1.schema.json`. `primitive` and `value` are the same tagged encoding; only `value` admits `$tensor`, because the checkpoint section holds no tensors (`_check_state` L845). The `run_id` pattern refuses `/`, the backslash and NUL, and `not` refuses `.` and `..` (`nn_run._validate_recorded_run_id`, which FIX-153 (#1138) splits out of `_validate_run_id` for the bundle check; its glob-metacharacter rule is listed in the description as a reader-only check). `nnx_training_state_version` runs 0 to `_TRAINING_STATE_FORMAT_VERSION` (4, `nn_checkpoint.py` L41); the test checks that the two agree:

   ```json
   {
     "$schema": "https://json-schema.org/draft/2020-12/schema",
     "$id": "https://raw.githubusercontent.com/thekaveh/NNx/main/schemas/run-bundle-state.v1.schema.json",
     "title": "NNx run bundle state (<bundle>/g-<generation>/state.json, nnx.run-bundle version 1)",
     "description": "Written by nnx.bundles.export_bundle. Read by inspect_bundle, validate_bundle and reconstruct_bundle. JSON cannot say tuple, integer key, NaN, infinity or tensor, so state values use one-key tagged objects: {\"$tuple\": [...]}, {\"$dict\": {...}}, {\"$intdict\": [[key, value], ...]}, {\"$float\": \"nan\" | \"inf\" | \"-inf\"} and {\"$tensor\": \"t<n>\"}, a reference into model.safetensors or training.safetensors. Readers also check what this schema cannot: generation equal to the manifest's, calibrators equal to the manifest's calibrator payloads, training.safetensors present exactly in a resume bundle, every tensor referenced once and matching its safetensors header, no repeated $intdict key, nesting at most 64 levels, pre-transform weights in training_state only with a recorded transform, integers written without a fractional part, the checkpoint section readable by this NNx's from_state readers, and a source run id with no glob metacharacters (*, ? or [).",
     "type": "object",
     "required": ["format", "version", "generation", "source", "capability", "checkpoint", "net_state", "training_state", "calibrators"],
     "additionalProperties": false,
     "properties": {
       "format": {"const": "nnx.run-bundle"},
       "version": {"const": 1},
       "generation": {"type": "string", "pattern": "^[0-9a-f]{32}$", "minLength": 32, "maxLength": 32},
       "source": {
         "type": "object",
         "required": ["run_id", "checkpoint"],
         "additionalProperties": false,
         "properties": {
           "run_id": {"type": "string", "pattern": "^[^/\\\\\\u0000]+$", "not": {"enum": [".", ".."]}},
           "checkpoint": {"type": "string", "minLength": 1}
         }
       },
       "capability": {"enum": ["inference", "resume"]},
       "checkpoint": {
         "type": "object",
         "required": ["$dict"],
         "additionalProperties": false,
         "properties": {
           "$dict": {
             "type": "object",
             "required": ["model_params", "net_params", "idp", "transforms"],
             "additionalProperties": false,
             "properties": {
               "model_params": {"$ref": "#/$defs/primitive"},
               "net_params": {"$ref": "#/$defs/primitive"},
               "idp": {"$ref": "#/$defs/primitive"},
               "transforms": {"$ref": "#/$defs/primitive"}
             }
           }
         }
       },
       "net_state": {
         "description": "The network's tensor names, in order; each is a tensor of model.safetensors.",
         "type": "array",
         "items": {"type": "string"},
         "uniqueItems": true
       },
       "training_state": {"oneOf": [{"type": "null"}, {"$ref": "#/$defs/training_state"}]},
       "calibrators": {
         "type": "array",
         "items": {"type": "string", "pattern": "^calibrator-[0-9]+\\.json$"},
         "uniqueItems": true
       }
     },
     "if": {"required": ["capability"], "properties": {"capability": {"const": "resume"}}},
     "then": {"properties": {"training_state": {"type": "object"}}},
     "else": {"properties": {"training_state": {"type": "null"}}},
     "$defs": {
       "primitive": {
         "description": "A tagged value with no tensor reference.",
         "anyOf": [
           {"type": ["null", "boolean", "number", "string"]},
           {"type": "array", "items": {"$ref": "#/$defs/primitive"}},
           {"$ref": "#/$defs/float"},
           {"type": "object", "required": ["$tuple"], "additionalProperties": false, "properties": {"$tuple": {"type": "array", "items": {"$ref": "#/$defs/primitive"}}}},
           {"type": "object", "required": ["$dict"], "additionalProperties": false, "properties": {"$dict": {"type": "object", "additionalProperties": {"$ref": "#/$defs/primitive"}}}},
           {"type": "object", "required": ["$intdict"], "additionalProperties": false, "properties": {"$intdict": {"type": "array", "items": {"type": "array", "prefixItems": [{"type": "integer"}, {"$ref": "#/$defs/primitive"}], "minItems": 2, "maxItems": 2}}}}
         ]
       },
       "value": {
         "description": "A tagged value that may reference tensors.",
         "anyOf": [
           {"type": ["null", "boolean", "number", "string"]},
           {"type": "array", "items": {"$ref": "#/$defs/value"}},
           {"$ref": "#/$defs/float"},
           {"type": "object", "required": ["$tensor"], "additionalProperties": false, "properties": {"$tensor": {"type": "string", "pattern": "^t[0-9]+$"}}},
           {"type": "object", "required": ["$tuple"], "additionalProperties": false, "properties": {"$tuple": {"type": "array", "items": {"$ref": "#/$defs/value"}}}},
           {"type": "object", "required": ["$dict"], "additionalProperties": false, "properties": {"$dict": {"type": "object", "additionalProperties": {"$ref": "#/$defs/value"}}}},
           {"type": "object", "required": ["$intdict"], "additionalProperties": false, "properties": {"$intdict": {"type": "array", "items": {"type": "array", "prefixItems": [{"type": "integer"}, {"$ref": "#/$defs/value"}], "minItems": 2, "maxItems": 2}}}}
         ]
       },
       "float": {"type": "object", "required": ["$float"], "additionalProperties": false, "properties": {"$float": {"enum": ["nan", "inf", "-inf"]}}},
       "training_state": {
         "type": "object",
         "required": ["$dict"],
         "additionalProperties": false,
         "properties": {
           "$dict": {
             "type": "object",
             "required": ["nnx_training_state_version"],
             "properties": {
               "nnx_training_state_version": {"type": "integer", "minimum": 0, "maximum": 4},
               "completed_epoch": {"oneOf": [{"type": "null"}, {"type": "integer", "minimum": 0}]},
               "components": {
                 "oneOf": [
                   {"type": "null"},
                   {"type": "object", "required": ["$dict"], "additionalProperties": false, "properties": {"$dict": {"type": "object", "additionalProperties": {"$ref": "#/$defs/component"}}}}
                 ]
               }
             },
             "additionalProperties": {"$ref": "#/$defs/value"},
             "anyOf": [
               {"required": ["optimizer"], "properties": {"optimizer": {"not": {"type": "null"}}}},
               {"required": ["optimizers"], "properties": {"optimizers": {"not": {"type": "null"}}}}
             ]
           }
         }
       },
       "component": {
         "type": "object",
         "required": ["$dict"],
         "additionalProperties": false,
         "properties": {
           "$dict": {
             "type": "object",
             "required": ["version", "required", "state"],
             "additionalProperties": false,
             "properties": {
               "version": {"type": "integer", "minimum": 1},
               "required": {"type": "boolean"},
               "state": {"$ref": "#/$defs/value"}
             }
           }
         }
       }
     }
   }
   ```

   `schemas/calibration-temperature.v1.schema.json`:

   ```json
   {
     "$schema": "https://json-schema.org/draft/2020-12/schema",
     "$id": "https://raw.githubusercontent.com/thekaveh/NNx/main/schemas/calibration-temperature.v1.schema.json",
     "title": "NNx temperature calibrator (nnx.calibration/1, kind temperature)",
     "description": "Written by nnx.calibration.TemperatureCalibrator.save and to_json, and as calibrator-<n>.json in a run bundle. Read by TemperatureCalibrator.load, from_json and from_state. The calibrator id is \"sha256:\" followed by the SHA-256 of the canonical JSON of this object: keys sorted, separators \",\" and \":\", non-ASCII characters as UTF-8, numbers as Python's repr. Readers also refuse what this schema cannot express: equal split ids (calibration, train, test); fit.result.n_classes other than the number of labels; fit.config.min_temperature and max_temperature that are not both positive numbers when one of them is set; a temperature outside them.",
     "type": "object",
     "required": ["format", "kind", "temperature", "labels", "model_id", "split"],
     "additionalProperties": false,
     "properties": {
       "format": {"const": "nnx.calibration/1"},
       "kind": {"const": "temperature"},
       "temperature": {"type": "number", "exclusiveMinimum": 0},
       "labels": {
         "description": "The ordered class names of the logits' columns.",
         "type": "array",
         "items": {"type": "string", "minLength": 1},
         "minItems": 2,
         "uniqueItems": true
       },
       "model_id": {"type": "string", "minLength": 1},
       "split": {
         "type": "object",
         "required": ["calibration"],
         "additionalProperties": false,
         "properties": {
           "calibration": {"type": "string", "minLength": 1},
           "train": {"type": ["string", "null"], "minLength": 1},
           "test": {"type": ["string", "null"], "minLength": 1},
           "disjointness": {"const": "unverified"}
         }
       },
       "fit": {
         "description": "How the temperature was fitted: plain JSON, recorded as given.",
         "type": "object",
         "additionalProperties": false,
         "properties": {
           "config": {"type": "object"},
           "result": {"type": "object"}
         }
       }
     }
   }
   ```

   `schemas/abstention-policy.v1.schema.json`:

   ```json
   {
     "$schema": "https://json-schema.org/draft/2020-12/schema",
     "$id": "https://raw.githubusercontent.com/thekaveh/NNx/main/schemas/abstention-policy.v1.schema.json",
     "title": "NNx abstention policy (nnx.abstention/1, artifact policy)",
     "description": "Written by nnx.abstention.AbstentionPolicy.save and to_json. Read by AbstentionPolicy.load, from_json and from_state. The policy id is \"sha256:\" followed by the SHA-256 of the canonical JSON of this object (keys sorted, separators \",\" and \":\", non-ASCII characters as UTF-8, numbers as Python's repr). A row is accepted when its float64 score is at or above threshold: the top probability (max_probability) or the gap between the top two (margin).",
     "type": "object",
     "required": ["format", "artifact", "kind", "threshold", "labels", "model_id", "tuning_split_id", "input_field", "calibrator_id"],
     "additionalProperties": false,
     "properties": {
       "format": {"const": "nnx.abstention/1"},
       "artifact": {"const": "policy"},
       "kind": {"enum": ["max_probability", "margin"]},
       "threshold": {"type": "number", "minimum": 0, "maximum": 1},
       "labels": {
         "type": "array",
         "items": {"type": "string", "minLength": 1},
         "minItems": 2,
         "uniqueItems": true
       },
       "model_id": {"type": "string", "minLength": 1},
       "tuning_split_id": {"type": "string", "minLength": 1},
       "input_field": {"enum": ["probabilities", "calibrated_probabilities"]},
       "calibrator_id": {"type": ["string", "null"], "minLength": 1}
     },
     "if": {"required": ["input_field"], "properties": {"input_field": {"const": "calibrated_probabilities"}}},
     "then": {"properties": {"calibrator_id": {"type": "string"}}},
     "else": {"properties": {"calibrator_id": {"type": "null"}}}
   }
   ```

   `schemas/decision-record.v1.schema.json`. `\S` is "one character that is not whitespace", matching `_text`'s `value.strip()` (`benchmark.py` L148-L153):

   ```json
   {
     "$schema": "https://json-schema.org/draft/2020-12/schema",
     "$id": "https://raw.githubusercontent.com/thekaveh/NNx/main/schemas/decision-record.v1.schema.json",
     "title": "NNx decision record (nnx.decision-record/1)",
     "description": "One line of a records file: nnx.decisions.write_records writes one object per line (strict JSON, sorted keys) and read_records reads them. Readers also refuse what this schema cannot express: repeated option ids in a distribution, probabilities that do not sum to 1 within 1e-6, a p_false whose sum with p_true is not 1 within 1e-6, and execution metadata nested deeper than NNx's JSON depth limit. A text field must hold a character other than whitespace, as Python's str.isspace defines it.",
     "type": "object",
     "required": ["format", "sample_id", "question_digest", "provider", "status"],
     "additionalProperties": false,
     "properties": {
       "format": {"const": "nnx.decision-record/1"},
       "sample_id": {"$ref": "#/$defs/text"},
       "question_digest": {"$ref": "#/$defs/text"},
       "provider": {"$ref": "#/$defs/text"},
       "status": {"enum": ["answered", "unsupported", "failed"]},
       "distribution": {"oneOf": [{"type": "null"}, {"$ref": "#/$defs/distribution"}]},
       "p_true": {"oneOf": [{"type": "null"}, {"$ref": "#/$defs/probability"}]},
       "p_false": {"description": "The provider's own false probability of a Boolean answer, written only when the provider gave one.", "$ref": "#/$defs/probability"},
       "reason": {"oneOf": [{"type": "null"}, {"$ref": "#/$defs/text"}]},
       "revision": {"oneOf": [{"type": "null"}, {"$ref": "#/$defs/text"}]},
       "prompt_identity": {"oneOf": [{"type": "null"}, {"$ref": "#/$defs/text"}]},
       "execution": {"description": "Free JSON metadata: batch, timing, budget.", "type": ["object", "null"]}
     },
     "if": {"required": ["status"], "properties": {"status": {"const": "answered"}}},
     "then": {
       "description": "An answer is a distribution (Choice, Score) or a p_true (Boolean), never both, and has no reason. Only a Boolean answer may carry p_false.",
       "properties": {"reason": {"type": "null"}},
       "oneOf": [
         {"required": ["distribution"], "properties": {"distribution": {"type": "array"}, "p_true": {"type": "null"}, "p_false": false}},
         {"required": ["p_true"], "properties": {"p_true": {"type": "number"}, "distribution": {"type": "null"}}}
       ]
     },
     "else": {
       "description": "An unsupported or failed record has a reason and no answer.",
       "required": ["reason"],
       "properties": {"reason": {"type": "string"}, "distribution": {"type": "null"}, "p_true": {"type": "null"}, "p_false": false}
     },
     "$defs": {
       "text": {"type": "string", "pattern": "\\S"},
       "probability": {"type": "number", "minimum": 0, "maximum": 1},
       "distribution": {
         "description": "[option id, probability] pairs.",
         "type": "array",
         "minItems": 2,
         "items": {
           "type": "array",
           "prefixItems": [{"type": "string", "minLength": 1}, {"$ref": "#/$defs/probability"}],
           "minItems": 2,
           "maxItems": 2
         }
       }
     }
   }
   ```

2. Create the golden JSON vectors in `tests/golden/`. These are what the writers at `747ac31` produce, formatted for reading (the test compares parsed values, never these files' bytes):

   `tests/golden/calibration-temperature.v1.json`:

   ```json
   {
     "about": "A TemperatureCalibrator: its file, canonical JSON, id, and the calibrated probabilities softmax(logits / temperature) in float64. Float-repr and Unicode cases: temperature 0.1 + 0.2, a bound written 1e-07, 100.0 keeping its .0, non-ASCII labels and model id.",
     "calibrator": {
       "format": "nnx.calibration/1",
       "kind": "temperature",
       "temperature": 0.30000000000000004,
       "labels": ["café", "日本", "plain"],
       "model_id": "model-α",
       "split": {
         "calibration": "calibration",
         "train": "train",
         "test": null,
         "disjointness": "unverified"
       },
       "fit": {
         "config": {
           "max_temperature": 100.0,
           "min_temperature": 1e-07
         },
         "result": {
           "n_classes": 3
         }
       }
     },
     "canonical_json": "{\"fit\":{\"config\":{\"max_temperature\":100.0,\"min_temperature\":1e-07},\"result\":{\"n_classes\":3}},\"format\":\"nnx.calibration/1\",\"kind\":\"temperature\",\"labels\":[\"café\",\"日本\",\"plain\"],\"model_id\":\"model-α\",\"split\":{\"calibration\":\"calibration\",\"disjointness\":\"unverified\",\"test\":null,\"train\":\"train\"},\"temperature\":0.30000000000000004}",
     "id": "sha256:1ddb624f21bf8245f38a2574931a5bd0409f4bff1bb8c69bb3cd80a2ccd99de1",
     "logits": [
       [2.0, 1.0, 0.1],
       [0.5, 0.5, 0.5],
       [-1.0, 3.0, 1e-07]
     ],
     "calibrated_probabilities": [
       [0.9639017847652195, 0.03438622585711916, 0.001711989377661204],
       [0.3333333333333333, 0.3333333333333333, 0.3333333333333333],
       [1.6195206431942155e-06, 0.9999529826690454, 4.539781031156285e-05]
     ]
   }
   ```

   `tests/golden/abstention-policy.v1.json`:

   ```json
   {
     "about": "AbstentionPolicy cases: each policy's file, canonical JSON and id, the probabilities it reads (the first case's are the calibrator vector's calibrated probabilities) and, per row, the prediction, float64 score, acceptance and reason. The margin case holds 0.7 - 0.2 = 0.49999999999999994 (abstains at threshold 0.5) and 0.75 - 0.25 = 0.5 (accepted: at or above).",
     "cases": [
       {
         "name": "calibrated max_probability",
         "policy": {
           "format": "nnx.abstention/1",
           "artifact": "policy",
           "kind": "max_probability",
           "threshold": 0.9,
           "labels": ["café", "日本", "plain"],
           "model_id": "model-α",
           "tuning_split_id": "tuning",
           "input_field": "calibrated_probabilities",
           "calibrator_id": "sha256:1ddb624f21bf8245f38a2574931a5bd0409f4bff1bb8c69bb3cd80a2ccd99de1"
         },
         "canonical_json": "{\"artifact\":\"policy\",\"calibrator_id\":\"sha256:1ddb624f21bf8245f38a2574931a5bd0409f4bff1bb8c69bb3cd80a2ccd99de1\",\"format\":\"nnx.abstention/1\",\"input_field\":\"calibrated_probabilities\",\"kind\":\"max_probability\",\"labels\":[\"café\",\"日本\",\"plain\"],\"model_id\":\"model-α\",\"threshold\":0.9,\"tuning_split_id\":\"tuning\"}",
         "id": "sha256:921887fa3238567bd829e002d07e8897e3a3f46c2554fee0435f3254f618b570",
         "probabilities": [
           [0.9639017847652195, 0.03438622585711916, 0.001711989377661204],
           [0.3333333333333333, 0.3333333333333333, 0.3333333333333333],
           [1.6195206431942155e-06, 0.9999529826690454, 4.539781031156285e-05]
         ],
         "prediction": [0, 0, 1],
         "score": [0.9639017847652195, 0.3333333333333333, 0.9999529826690454],
         "accepted": [true, false, true],
         "reasons": [null, "below_probability_threshold", null]
       },
       {
         "name": "raw margin at a float64 boundary",
         "policy": {
           "format": "nnx.abstention/1",
           "artifact": "policy",
           "kind": "margin",
           "threshold": 0.5,
           "labels": ["café", "日本", "plain"],
           "model_id": "model-α",
           "tuning_split_id": "tuning",
           "input_field": "probabilities",
           "calibrator_id": null
         },
         "canonical_json": "{\"artifact\":\"policy\",\"calibrator_id\":null,\"format\":\"nnx.abstention/1\",\"input_field\":\"probabilities\",\"kind\":\"margin\",\"labels\":[\"café\",\"日本\",\"plain\"],\"model_id\":\"model-α\",\"threshold\":0.5,\"tuning_split_id\":\"tuning\"}",
         "id": "sha256:ff3acdf787ff96b587b54961922bdc10477befe540faa8c0173ac3dd9ef664e8",
         "probabilities": [
           [0.7, 0.2, 0.1],
           [0.5, 0.5, 0.0],
           [0.1, 0.1, 0.8],
           [0.75, 0.25, 0.0]
         ],
         "prediction": [0, 0, 2, 0],
         "score": [0.49999999999999994, 0.0, 0.7000000000000001, 0.5],
         "accepted": [false, false, true, true],
         "reasons": ["small_margin", "small_margin", null, null]
       }
     ]
   }
   ```

   `tests/golden/decision-record.v1.jsonl`, four lines exactly as `write_records` writes them: sorted keys, `é` escapes, a final newline and no blank line. The test compares this file byte for byte:

   ```text
   {"distribution": [["caf\u00e9", 0.7], ["th\u00e9", 0.30000000000000004]], "execution": {"batch": 0, "seconds": 0.25}, "format": "nnx.decision-record/1", "p_true": null, "prompt_identity": "sha256:cf07194ee232eb531e15f690000d19846dea69cf05504782658afcfacb9228a2", "provider": "fixed-head", "question_digest": "sha256:8a3e90ba8a519e1e3e3da22b26bf3d8db2a56b4ae77f42e60b2eda9173930f92", "reason": null, "revision": "r1", "sample_id": "q-1", "status": "answered"}
   {"distribution": null, "execution": {}, "format": "nnx.decision-record/1", "p_true": 1e-07, "prompt_identity": null, "provider": "fixed-head", "question_digest": "sha256:550c8741449c03a7fa7b9016aea1fc994b6281d1b25cb6ebbdb5eaa51bd41169", "reason": null, "revision": null, "sample_id": "q-2", "status": "answered"}
   {"distribution": null, "execution": {}, "format": "nnx.decision-record/1", "p_true": null, "prompt_identity": null, "provider": "fixed-head", "question_digest": "sha256:1f16f2ae3c697e208d36d073c1e7220c60356260e696469c1a5ddae828c3cdcb", "reason": "score questions are not served", "revision": null, "sample_id": "q-3", "status": "unsupported"}
   {"distribution": null, "execution": {"attempts": 1, "budget_cut": false}, "format": "nnx.decision-record/1", "p_true": null, "prompt_identity": null, "provider": "fixed-head", "question_digest": "sha256:0e2a0c66c71a0892d98f1a4488bfa60c660bacf43d998d0f1b03d85dd889ca3d", "reason": "TimeoutError: no answer within 30 s", "revision": null, "sample_id": "q-4", "status": "failed"}
   ```

3. Produce the golden bundle once. It holds a binary `model.safetensors`, so it is generated, not typed in. From the repository root, after `uv sync --frozen --extra dev`:

   ```bash
   uv run python - tests/golden <<'EOF'
   import json
   import os
   import shutil
   import sys
   import tempfile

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
   from nnx.bundles import export_bundle, reconstruct_bundle, validate_bundle
   from nnx.calibration import TemperatureCalibrator, model_fingerprint
   from nnx.nn.callbacks import ModelCheckpoint

   out = os.path.abspath(sys.argv[1])
   os.environ["NNX_TQDM_DISABLE"] = "1"
   os.chdir(tempfile.mkdtemp())  # the run and the export stay out of the repository
   labels = ("café", "日本", "plain")
   generator = torch.Generator().manual_seed(3)
   X = torch.randn(12, 4, generator=generator)
   y = torch.randint(0, 3, (12,), generator=generator)
   torch.manual_seed(7)
   model = NNModel(
       net_params=NNParams(input_dim=4, output_dim=3, hidden_dims=[8], dropout_prob=0.0, activation=Activations.RELU),
       params=NNModelParams(
           net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY, task=TaskSpec.categorical(3, labels=labels)
       ),
   )
   params = NNTrainParams(
       n_epochs=1,
       data_id="golden",
       train_loader=[(X[:6], y[:6]), (X[6:], y[6:])],
       optim=NNOptimParams.builder().adam(max_lr=0.01).build(),
       seed=0,
   )
   run = model.train(params=params, callbacks=[ModelCheckpoint(epochs=[0], tag="golden")])
   calibrator = TemperatureCalibrator(
       temperature=1.5, labels=labels, model_id=model_fingerprint(model), split_id="calibration"
   )
   info = export_bundle(run.id, "bundle", checkpoint="golden_e0", calibrators=[calibrator])
   assert info.capability == "inference"
   os.remove(os.path.join("bundle", ".bundle.lock"))
   validate_bundle("bundle")
   inputs = [[0.5, -1.0, 2.0, 0.0], [1e-07, 0.30000000000000004, -0.75, 3.0]]
   with torch.no_grad():
       logits = reconstruct_bundle("bundle").model.net.eval()(torch.tensor(inputs)).tolist()
   shutil.copytree("bundle", os.path.join(out, "run-bundle.v1"))
   expected = {
       "about": (
           "The run bundle beside this file, exported once by export_bundle from a ModelCheckpoint snapshot "
           "(an inference bundle with one calibrator). Rebuilt, its network maps inputs to logits within "
           "float32 rounding."
       ),
       "inputs": inputs,
       "logits": logits,
       "calibrator_id": calibrator.id,
       "capability": info.capability,
   }
   with open(os.path.join(out, "run-bundle.v1.json"), "w", encoding="utf-8") as handle:
       handle.write(json.dumps(expected, indent=2) + "\n")
   print(json.dumps(expected, indent=2))
   EOF
   ```

   It writes `tests/golden/run-bundle.v1/` (`bundle.json` and `g-<32 hex>/` with `state.json`, `model.safetensors` and `calibrator-0.json`, about 3 KB in all) and `tests/golden/run-bundle.v1.json`. The generation id, run id and digests differ on every run, and the logits differ slightly between machines. That does not matter: the test checks the bundle against its own manifest and the logits within float32 rounding. Commit the output and never regenerate it: it stands for "a version 1 bundle written by an earlier NNx", which every later NNx must still read. At `747ac31`, `run-bundle.v1.json` looked like this:

   ```json
   {
     "about": "The run bundle beside this file, exported once by export_bundle from a ModelCheckpoint snapshot (an inference bundle with one calibrator). Rebuilt, its network maps inputs to logits within float32 rounding.",
     "inputs": [
       [
         0.5,
         -1.0,
         2.0,
         0.0
       ],
       [
         1e-07,
         0.30000000000000004,
         -0.75,
         3.0
       ]
     ],
     "logits": [
       [
         0.48497068881988525,
         0.4740631878376007,
         -0.4979705214500427
       ],
       [
         -0.20203116536140442,
         -0.21970230340957642,
         -0.2372153401374817
       ]
     ],
     "calibrator_id": "sha256:b34d41ced1d5f9fd79aaa4205e8554e001e540a1a38c714c5a3a60cd128c4919",
     "capability": "inference"
   }
   ```

4. Create `tests/test_artifact_schemas.py`:

   ```python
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
   from nnx.calibration import CalibrationError, TemperatureCalibrator, fit_temperature, model_fingerprint
   from nnx.decisions.benchmark import RECORD_FORMAT, STATUSES, BenchmarkError, Record, read_records, write_records
   from nnx.nn.callbacks import ModelCheckpoint
   from nnx.nn.params.nn_checkpoint import _TRAINING_STATE_FORMAT_VERSION
   from tests._repo_files import repo_file

   jsonschema = pytest.importorskip("jsonschema")

   SCHEMAS = repo_file("schemas")
   GOLDEN = Path(__file__).resolve().parent / "golden"
   NAMES = ("run-bundle-manifest", "run-bundle-state", "calibration-temperature", "abstention-policy", "decision-record")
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


   @pytest.fixture(autouse=True)
   def _quiet(tmp_path, monkeypatch):
       monkeypatch.chdir(tmp_path)
       monkeypatch.setenv("NNX_TQDM_DISABLE", "1")


   # --- the schemas ---------------------------------------------------------------------------------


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
                   threshold=0.5,
                   labels=LABELS,
                   model_id="m",
                   tuning_split_id="tuning",
                   input_field=field,
                   calibrator_id=calibrator.id if field == "calibrated_probabilities" else None,
               )
               policy.save(tmp_path / "policy.json")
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
       ("abstention-policy", ("threshold",), 1.5),
       ("abstention-policy", ("kind",), "entropy"),
       ("abstention-policy", ("artifact",), "coverage_report"),
       ("abstention-policy", ("calibrator_id",), None),
       ("abstention-policy", ("input_field",), "probabilities"),
       ("abstention-policy", ("calibrator_id",), _DROP),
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
       ("decision-record", ("distribution",), [["café", 0.7], ["thé", 0.2]]),
       ("decision-record", ("distribution",), [["café", 0.5], ["café", 0.5]]),
       ("run-bundle-manifest", ("version",), 1.0),
       ("run-bundle-state", ("generation",), "0" * 32),
   ]


   @pytest.mark.parametrize(("name", "path", "value"), REFUSED_BY_THE_READER_ONLY)
   def test_checks_beyond_the_schema_are_left_to_the_reader(tmp_path, name, path, value):
       state = _changed(_base(name, tmp_path), path, value)
       assert _validator(name).is_valid(state)
       with pytest.raises(_ERRORS[name]):
           _read(name, state, tmp_path)
   ```

5. Packaging and checkout:
   - `MANIFEST.in`: after `recursive-include tests/fixtures *.yaml *.csv *.md` (L8) add
     ```
     # The artifact schemas and the golden vectors their tests read.
     recursive-include schemas *.json
     recursive-include tests/golden *.json *.jsonl *.safetensors
     ```
     Without it the sdist ships the test but not its data, and `repo_file("schemas")` fails the module in a checkout that lacks the directory.
   - `.gitattributes`: append
     ```
     # Golden vectors are hashed and compared byte for byte: never convert
     # their line endings on checkout.
     tests/golden/** -text
     ```
     A Windows checkout with `core.autocrlf` would otherwise rewrite the JSON payloads, so the bundle's SHA-256s and the records' bytes no longer match.

6. `pyproject.toml`, the `dev` extra (L112-L129): after `"onnxruntime>=1.17",` add
   ```toml
       # Validates the published artifact schemas in tests/test_artifact_schemas.py.
       "jsonschema>=4.18",
   ```
   Then run `uv lock` with the pinned uv (`uv==0.13.9`, `requirements-tools.txt` L2; an older uv rewrites the lock header); it adds `jsonschema`, `jsonschema-specifications`, `referencing` and `rpds-py` (`attrs` is already locked). `>=4.18` is the first release built on the `referencing` library, which the current API uses.

7. Docs, `docs/concepts.md`:
   - L8 as FEAT-201 leaves it: replace `(§18–§30)` with `(§18–§31)`, and replace `budgeted search, and conformal prediction sets.` at the end of that line with `budgeted search, conformal prediction sets, and the published artifact schemas.`
   - §22 "Format v1" bullet, L3076-L3081: replace
     ```markdown
       typed encodings: `$tuple`, integer-keyed `$intdict` (optimizer state),
       non-finite `$float` (a plateau scheduler's `inf`) and `$tensor`
       references.
     ```
     with
     ```markdown
       typed encodings: string-keyed `$dict` (every mapping), `$tuple`,
       integer-keyed `$intdict` (optimizer state), non-finite `$float` (a plateau
       scheduler's `inf`) and `$tensor` references. `schemas/` publishes both
       JSON files' schemas (§31).
     ```
   - Append a new last section at the end of the file, after FEAT-201's §30 (`` ## 30. Conformal prediction sets (`nnx.conformal`) ``; at `a237f15` the file ends at L3886, after §29):
     ```markdown

     ## 31. Artifact schemas and golden vectors

     Five NNx files are plain JSON that a program in any language can read. The
     repository's `schemas/` directory holds one JSON Schema (Draft 2020-12) per
     file, and `tests/golden/` holds vectors that a reader in another language must
     reproduce.

     | Schema (`schemas/`) | File | Format | Written by |
     | --- | --- | --- | --- |
     | `run-bundle-manifest.v1.schema.json` | `<bundle>/bundle.json` | `nnx.run-bundle`, version 1 | `export_bundle` (§22) |
     | `run-bundle-state.v1.schema.json` | `<bundle>/g-<generation>/state.json` | `nnx.run-bundle`, version 1 | `export_bundle` (§22) |
     | `calibration-temperature.v1.schema.json` | a calibrator file; `calibrator-<n>.json` in a bundle | `nnx.calibration/1`, kind `temperature` | `TemperatureCalibrator.save` (§18) |
     | `abstention-policy.v1.schema.json` | a policy file | `nnx.abstention/1`, artifact `policy` | `AbstentionPolicy.save` (§19) |
     | `decision-record.v1.schema.json` | one line of a records file | `nnx.decision-record/1` | `write_records` (§17) |

     - **What a schema checks.** Keys, types, constants, ranges, and the rules
       between fields of one object (a calibrated policy names its calibrator; an
       answered record has a distribution or a `p_true`, never both). Each schema's
       `description` lists what the NNx reader checks beyond it, such as payload
       digests, split ids that must differ and a distribution that sums to 1. A
       file that passes its schema can still be refused by NNx.
     - **Ids.** A calibrator's or policy's id is `sha256:` and the SHA-256 of its
       canonical JSON: keys sorted, separators `,` and `:`, non-ASCII characters
       as UTF-8, and numbers as Python writes them (`100.0` keeps its `.0`, and
       `1e-07` its two-digit exponent). The saved file is indented and escapes
       non-ASCII characters, so hash the canonical form, never the file's bytes.
     - **Golden vectors.** Probabilities agree to `1e-12` relative and logits to
       float32 rounding; ids, predictions, scores and decisions are exact.
         - `calibration-temperature.v1.json`: a calibrator, its canonical JSON and
           id, and the calibrated probabilities of three logit rows.
         - `abstention-policy.v1.json`: two policies, their ids, and each row's
           prediction, score, acceptance and reason. The margin policy holds
           `0.7 - 0.2 = 0.49999999999999994`, which abstains at threshold 0.5.
         - `decision-record.v1.jsonl`: four records, one per status and answer
           shape. `write_records` reproduces the file byte for byte.
         - `run-bundle.v1/` and `run-bundle.v1.json`: an inference bundle with one
           calibrator, and the logits its network computes for two inputs.
     - **Versions.** A schema's file name carries its format version. A change
       that an existing reader refuses, or that changes an existing file's id, is
       a new format version with a new schema file and new vectors. The vectors of
       a published version never change. `tests/test_artifact_schemas.py`
       validates every writer's output, reproduces the vectors, and checks that
       each schema names the code's format constants.
     - **Not covered.** Calibration reports, coverage reports, threshold
       selections, benchmark reports and the other NNx JSON files have no schema.
     ```

8. `CHANGELOG.md`, `[Unreleased]` → `### Added` (L65):

   ```markdown
   - **Artifact schemas and golden vectors.** `schemas/` publishes JSON Schemas (Draft 2020-12) for run bundle manifests and state, temperature calibrators, abstention policies and decision records. `tests/golden/` holds vectors (ids, calibrated probabilities, abstention decisions, records and a bundle) that readers in other languages can test against. See Concepts §31.
   ```

**Worker setup.** Branch from `develop` after FIX-153 (#1138) and DEC-016 (#992) have merged. `uv sync --frozen --extra dev`. After step 6, `uv lock` and `uv sync --extra dev` install `jsonschema`. No GPU and no network beyond the package index.

## Acceptance criteria

- [ ] The five schemas are valid Draft 2020-12, their file names and `$id`s match, and their constants equal the code's (`BUNDLE_FORMAT`, `BUNDLE_VERSION`, `nnx.calibration.FORMAT`, `nnx.abstention.FORMAT`, `POLICY_KINDS`, `INPUT_FIELDS`, `RECORD_FORMAT`, `STATUSES`, `_TRAINING_STATE_FORMAT_VERSION`). Check: `uv run pytest tests/test_artifact_schemas.py -k codes_constants`
- [ ] A fitted calibrator, policies of every kind and field, written records (one of them a Boolean record with the provider's own `p_false`), and a resume and an inference bundle with a calibrator all validate against their schemas. Check: `uv run pytest tests/test_artifact_schemas.py -k current_writers`
- [ ] The golden calibrator reloads to the same state, canonical JSON and id; the id is the SHA-256 of `canonical_json`; its calibrated probabilities match within `rtol=1e-12`. Check: `uv run pytest tests/test_artifact_schemas.py -k golden_calibrator`
- [ ] Both golden policies reproduce their ids, and every row's prediction, score, acceptance and reason, exactly. The first policy reads the calibrator vector's probabilities and names its id. Check: `uv run pytest tests/test_artifact_schemas.py -k golden_policies`
- [ ] `write_records(read_records(golden))` reproduces `decision-record.v1.jsonl` byte for byte. Check: `uv run pytest tests/test_artifact_schemas.py -k golden_records`
- [ ] The committed golden bundle matches its manifest's sizes and SHA-256s, passes `validate_bundle`, names its calibrator id, and its rebuilt network computes the recorded logits within `rtol=1e-5`. Check: `uv run pytest tests/test_artifact_schemas.py -k golden_bundle`
- [ ] All 28 malformed artifacts are refused by both the schema and the NNx reader. Check: `uv run pytest tests/test_artifact_schemas.py -k refused_by_its_schema` reports 28 passed
- [ ] All 7 checks listed in the schemas' descriptions as beyond the schema are accepted by the schema and refused by the reader. Check: `uv run pytest tests/test_artifact_schemas.py -k beyond_the_schema` reports 7 passed
- [ ] The test module imports `jsonschema` only through `pytest.importorskip`, and no file under `src/` imports it. Check: `grep -rn "jsonschema" src/` returns nothing and `grep -c 'importorskip("jsonschema")' tests/test_artifact_schemas.py` returns 1
- [ ] `jsonschema>=4.18` is in the `dev` extra and the lock is current. Check: `grep -n '"jsonschema>=4.18"' pyproject.toml && uv lock --check`
- [ ] The sdist contains the 5 schema files and the 8 golden files. Check: `uv build --sdist -o dist && tar -tzf dist/*.tar.gz | grep -E "/(schemas|tests/golden)/.*[^/]$" | wc -l` prints 13
- [ ] Git never converts the golden files' line endings. Check: `git check-attr text tests/golden/decision-record.v1.jsonl` prints `tests/golden/decision-record.v1.jsonl: text: unset`
- [ ] The new module fails on `develop` before steps 1–3: with only the step 4 test file and the step 6 dependency in place, `repo_file("schemas")` fails its collection. Check: `uv run pytest tests/test_artifact_schemas.py` exits non-zero with 1 error
- [ ] The existing bundle, calibration, abstention and record tests still pass. Check: `uv run pytest tests/test_run_bundles.py tests/test_bundle_validation.py tests/test_calibration.py tests/test_abstention.py tests/test_decision_benchmark.py -q`
- [ ] Lint and format pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] Concepts §31 exists, §22 names `$dict`, and the docs build and projections pass. Check: `grep -c "^## 31. Artifact schemas and golden vectors$" docs/concepts.md` returns 1, then `uv run python -m scripts.docs.build_docs --check && uv run pytest tests/test_docs_projection.py tests/test_wiki_projection.py -q`
- [ ] The CHANGELOG bullet of step 8 is under `[Unreleased]` → `### Added`. Check: `grep -n "Artifact schemas and golden vectors" CHANGELOG.md`

## Evidence

| Location | What it shows |
|---|---|
| [bundles.py L1-L50](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/bundles.py#L1-L50) | Bundle layout; docstring lists four of the five tags |
| [bundles.py L102-L114](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/bundles.py#L102-L114) | Format, version, generation and payload patterns, `_MAX_DEPTH = 64`, `_TAGS` with `$dict` |
| [bundles.py L282-L387](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/bundles.py#L282-L387) | `_encode` (every str-keyed mapping is `$dict`) and `_tensor_refs` |
| [bundles.py L509-L543](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/bundles.py#L509-L543) | `_check_manifest` |
| [bundles.py L791-L902](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/bundles.py#L791-L902) | `_check_state` and `_component_entry` |
| [nn_checkpoint.py L41](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/params/nn_checkpoint.py#L41) | `_TRAINING_STATE_FORMAT_VERSION = 4` |
| [calibration.py L91](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/calibration.py#L91), [L578-L601](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/calibration.py#L578-L601), [L801-L867](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/calibration.py#L801-L867) | Calibrator format, validation, `state` / `from_state` |
| [abstention.py L116-L127](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/abstention.py#L116-L127), [L191-L208](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/abstention.py#L191-L208), [L483-L640](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/abstention.py#L483-L640) | Policy format, kinds, fields, the calibrator rule, `state` / `from_state` |
| [decisions/benchmark.py L118-L123](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/decisions/benchmark.py#L118-L123), [L148-L153](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/decisions/benchmark.py#L148-L153), [L450-L578](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/decisions/benchmark.py#L450-L578) | Record format, statuses, `_text`, `Record`, `write_records` / `read_records` |
| [_artifacts.py L88-L204](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/_artifacts.py#L88-L204) | Strict JSON parsing, JSONL writing, `JsonArtifact` ids and `to_json` |
| [_config.py L110-L115](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/_config.py#L110-L115) | Canonical JSON |
| [MANIFEST.in L1-L8](https://github.com/thekaveh/NNx/blob/747ac31/MANIFEST.in#L1-L8), [.gitattributes](https://github.com/thekaveh/NNx/blob/747ac31/.gitattributes) | Test data shipped in the sdist; no `-text` rule yet |
| [pyproject.toml L112-L129](https://github.com/thekaveh/NNx/blob/747ac31/pyproject.toml#L112-L129) | The `dev` extra; `uv.lock` has no `jsonschema` |
| [docs/concepts.md L8](https://github.com/thekaveh/NNx/blob/747ac31/docs/concepts.md#L8), [L3076-L3081](https://github.com/thekaveh/NNx/blob/a237f15/docs/concepts.md#L3076-L3081) | The section range and the "Format v1" bullet without `$dict` |
| [Roadmap report L625](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md#L625), [L638](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md#L638) | Schemas and golden vectors; phase 2 |
| [multi_language_feasibility.md L283-L313](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/multi_language_feasibility.md#L283-L313) | The four artifacts; float-repr and Unicode cases; the tag list without `$dict` (L288) |
| #992, #995, #1138 | Open changes to the record fields, the nesting bound and the run-id rule |

## Scope

**In:** the five schemas, the golden vectors and bundle, `tests/test_artifact_schemas.py`, the `dev` dependency and lock, the `MANIFEST.in` and `.gitattributes` lines, Concepts §31, the §22 and L8 edits, and the CHANGELOG bullet.

**Out:**
- Schemas for the other JSON files: calibration reports, coverage reports, threshold selections, benchmark reports (`nnx.decision-benchmark/1`), provenance, splits, comparisons, resume points, history journals and export-conformance records (which have `validate_record`).
- Readers in other languages (the study's phase 3, built on demand).
- Validating with `jsonschema` inside NNx: the Python readers stay the authority, and NNx gains no dependency.
- Shipping the schemas inside the wheel.
- A ledger row in `docs/external-contracts.md`: `jsonschema` is a test-only dependency, like `pytest`.

## Dependencies

**Blocked by:** FEAT-201 (docs order only: FEAT-201 adds Concepts §30, so this ticket's section is §31), FIX-153 (#1138) (the source run-id rule the state schema describes), DEC-016 (#992) (its option A, chosen on 2026-12-05, adds the `p_false` record key that step 1's schema describes).
**Blocks:** none.
**Related:** DEC-019 (#995) (option A chosen: the 64-level bound stays), DEC-023 (#999) (rebase note in History).
