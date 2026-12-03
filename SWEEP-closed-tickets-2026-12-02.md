# Closed-ticket sweep: do the merged fixes meet their tickets?

**Date:** 2026-12-02
**Code checked:** `origin/develop` at `87dda79b` (the merge of PR #1097)
**Tickets checked:** all 49 closed tickets labelled `review: 2026-11-27`

Two of them, #890 and #902, closed without a PR because PR #1004 superseded them. PR #1004 changed the DPO default and has no ticket of its own, so it was audited too.

**Who this is for:** a worker agent that will fix what this report finds. Each defect gives:
- the file and line;
- how to see the problem;
- the fix.

Line numbers are from `87dda79b`.

---

## 1. Result in one table

| Outcome | Count | Tickets |
|---|---|---|
| ✅ Meets every acceptance criterion (AC), no defect | 39 | the rest |
| ⚠️ Meets its ACs, but the change has a defect | 8 | #864, #866, #878, #884, #892, #905, #906, #918 |
| ❌ An AC is not met | 2 | #890 (real gap), #929 (the AC itself was unreachable; see §4) |
| Audited without a ticket | 1 PR | #1004 (two defects) |

**14 defects in total:**
- **3 Medium:** #890, #1004 (docs), #884.
- **11 Low:** #864, #866, #878 ×2, #892 ×2, #905, #906 ×2, #918, #1004 (CHANGELOG).

Nothing is High. The only behaviour regression is #864: a false warning on TorchScript ONNX exports.

**Full test suite at `87dda79b`:** 7,782 passed, 48 skipped, 0 failed (§6).

**How each ticket was checked.** Six reviewers each took a group of tickets. Each reviewer, for each ticket:
1. Ran the ticket's own "Check:" commands at develop head.
2. Ran the PR's new tests on the commit before the merge, to confirm that they fail there, then at head, to confirm that they pass.
3. Read the diff against the ticket's Summary, Proposal and Scope.
4. Looked for what the ticket asked for but the PR missed, for what the PR changed outside scope, and for new bugs.

Global checks at head:
- `ruff check` and `ruff format --check`: clean.
- `build_docs --check` and `build_api_reference --check`: exit 0.
- `pyright --warnings`: 0 errors. Its 4 warnings come from optional packages missing in the review environment (`typesafe_sdk` ×2, `wandb`, `netron`).

---

## 2. Defects, most severe first

### D1. Medium: #890 FIX-133 was closed as superseded, but half of it was never done

- **Ticket:** #890, "Document the test_split_id deprecation and the new threshold refusals". It was closed because PR #1004 made `test_split_id` required, so the deprecation wording no longer applies.
- **What is wrong:** the ticket had two independent halves. #1004 removed the need for the first half only, and wrote none of the second.
  - **§18 (calibration):** `docs/concepts.md:2526-2535` (the "Split separation" bullet) never says that `test_split_id` is now **required**. It only says that equal ids are rejected.
  - **§19 (abstention):** `docs/concepts.md:2693-2697` (the "Threshold selection" bullet) documents neither refusal that ships today:
    - `select_threshold` refuses a `CalibratedPrediction`'s own calibration split (`src/nnx/abstention.py:1381`, `_check_not_calibration_split` at L233);
    - `select_threshold` refuses zero tuning rows (`src/nnx/abstention.py:1394`).

    Both refusals are already in `CHANGELOG.md` (L19 and L41). Only the guide is behind.
- **How to see it:**
  ```bash
  sed -n 2526,2535p docs/concepts.md     # §18 Split separation: no "required"
  sed -n 2693,2697p docs/concepts.md     # §19 Threshold selection: neither refusal
  ```
- **Fix:**
  1. In §18, after the sentence "`fit_temperature` rejects a `split_id` equal to `train_split_id` or `test_split_id`.", add: "`test_split_id` is required on `fit_temperature` and `select_threshold`: omitting it raises `TypeError`, and `None` raises `CalibrationError` (`AbstentionError` for `select_threshold`)."
  2. In §19, extend the Threshold selection bullet with two sentences:
     - "A `CalibratedPrediction` records the split it was calibrated on, and `select_threshold` refuses to tune on that split."
     - "A source with no rows raises `AbstentionError`."
  3. Run `uv run python -m scripts.docs.build_docs` and then `--check`.
  4. Reopen #890, or file a follow-up that links it.

### D2. Medium: PR #1004, `docs/dpo.md` still says the DPO default is unchanged

- **What is wrong:** `docs/dpo.md:142` (the "Prompt padding" paragraph) says: "The default is unchanged, so existing results do not move. Use it for new runs." But:
  - `src/nnx/paradigms/dpo.py:53` has `prompt_packing: bool = True`;
  - `docs/dpo.md:123` says "prompt_packing is on by default";
  - `CHANGELOG.md:57` says "This changes DPO results for padded prompts".

  The paragraph contradicts the code and the rest of the page.
- **How to see it:** `grep -n "default is unchanged" docs/dpo.md` prints L142.
- **Fix:** replace those two sentences with: "Packing is the default. It changes results for padded prompts compared with NNx 0.5.0; `prompt_packing=False` restores the previous layout." Rebuild the docs (`build_docs`, then `--check`).
- **Related open ticket:** #888 (FIX-131, "Document DPO's refusal of responses with no valid token") was written when packing was opt-in. Its proposed text assumes opt-in, so update #888's text before anyone works on it.

### D3. Medium: #884 FIX-127, the `_optional` docstring claims a registry that is not complete

- **What is wrong:** `src/nnx/_optional.py:3-4` says "Every optional package NNx imports on use is registered in `DOMAIN_EXTRAS`". That is not true:
  - `tensorboard` and `wandb` are imported on use in `src/nnx/nn/callbacks.py:652` and `:699`, through hand-rolled `try/except ImportError` guards. They are not registered.
  - The packages behind the `lm` (tokenizers), `onnx-runtime` and `notebook` extras are not registered either.
  - The open tickets #885 (FIX-128) and #886 (FIX-129) route other imports through the registry. Neither covers `tensorboard` or `wandb`, so no ticket would ever make the docstring true.
  - The guard test `test_the_registry_covers_every_optional_package_nnx_imports_on_use` checks a hard-coded set of names. It cannot notice a new import that skips the registry.
- **How to see it:**
  ```bash
  grep -n "tensorboard\|wandb" src/nnx/_optional.py        # prints nothing
  sed -n 650,702p src/nnx/nn/callbacks.py                  # the two hand-rolled guards
  ```
- **Fix:** choose one.
  - **(a) Preferred:** register `tensorboard` and `wandb` (and the `lm`, `onnx-runtime` and `notebook` packages) in `DOMAIN_EXTRAS`, route the two callbacks through `require()`, and make the test scan `src/` for imports inside functions instead of using a fixed list.
  - **(b)** Narrow the docstring to the packages actually registered.
- **Also:** #885 and #886 now cite stale lines. FIX-121 removed the `atomic_torch_save` import, FIX-149 created the `semi_structured` import block, and the `nn_model` import is at L34, not L35. Refresh those references before a worker picks them up.

### D4. Low (regression): #864 FIX-107, false "never reads" warning for a TorchScript network

- **What is wrong:** `to_onnx()` now runs one forward pass under a `TorchFunctionMode` (`src/nnx/nn/nn_model.py:2668-2690`) to find state the forward never reads. A `torch.jit.ScriptModule`'s forward runs in TorchScript and bypasses Python function modes. Every parameter of a scripted net therefore reads as unused.
- **Effect:**
  - The export succeeds and the ONNX file holds the weights, but a `UserWarning` (message at `nn_model.py:4471`) says that `0.weight` and `0.bias` are never read.
  - Under `-W error` the call raises, although the file has already been written.
  - Before FIX-107 there was no warning.
- **How to see it:**
  ```python
  import os, tempfile, warnings, torch
  from torch import nn
  from nnx.nn.nn_model import NNModel
  from nnx.nn.params.nn_model_params import NNModelParams
  from nnx.nn.enum.devices import Devices
  from nnx.nn.enum.losses import Losses

  net = torch.jit.script(nn.Sequential(nn.Linear(4, 2)))
  m = NNModel(module=net, params=NNModelParams(device=Devices.CPU, loss=Losses.CROSS_ENTROPY))
  with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("always")
      m.to_onnx(os.path.join(tempfile.mkdtemp(), "m.onnx"), torch.randn(2, 4), dynamic_batch=False)
  print([str(w.message)[:120] for w in caught if "to_onnx()" in str(w.message)])
  # prints a warning naming 0.weight and 0.bias, although the ONNX file holds both as initializers
  ```
  The reviewers' probe also tried LSTM, GRU, tied weights, TransformerEncoder, weight norm, BatchNorm and ViT. None of them gave a false warning.
- **Fix:** in the read-check helper, if `any(isinstance(m, torch.jit.ScriptModule) for m in net.modules())`, skip the check (treat all state as read). Add a test: export a scripted `nn.Sequential(nn.Linear(4, 2))` under `warnings.simplefilter("error")`; it must not raise.

### D5. Low: #866 FIX-109, a bundle exported on Linux from a legacy run fails validation on Windows

- **What is wrong:** FIX-109 lets Linux and macOS keep reading run ids that end in a dot or a space (for example `legacy.`). `export_bundle` therefore now succeeds for such a run and records `source.run_id = "legacy."` in `state.json`.
  - Validating a bundle calls `_validate_run_id` on that recorded id (`src/nnx/bundles.py:830-835`).
  - On Windows, `_validate_run_id` refuses the alias (`src/nnx/nn/params/nn_run.py:207-208`).
  - So the bundle reads as tampered on Windows: `BundleIntegrityError: state.json has a malformed source run id`. Bundles are meant to be portable.
- **How to see it:** export a bundle from a run saved as `runs/legacy.` (copy the setup from the `legacy_run` tests), then set `nnx.nn.params.nn_run._ON_WINDOWS = True` and validate the bundle. This is simulated; it was not run on real Windows.
- **Fix:** choose one.
  - **(a) Preferred:** validate a bundle's recorded source id with the platform-independent rules only, and apply the Windows rule only when a resume actually opens `runs/<id>`.
  - **(b)** Refuse a non-portable source id at export, with a message telling the user to re-save under a portable id.

  Either way, add a test that runs with `_ON_WINDOWS` patched to `True`.

### D6. Low: #878 FIX-121, sparse and meta tensors escape as raw torch errors

- **What is wrong:** the ticket asked `export_to_safetensors` to refuse what it cannot write with a `TypeError` that names the key. `src/nnx/embeddings/faiss_export.py:198-207` checks for non-tensors and unsupported dtypes only.
  - A sparse tensor raises `RuntimeError: unsupported memory format option Contiguous`.
  - A meta tensor raises `NotImplementedError`.

  Nothing is written in either case, so no data is lost, but the message does not name the entry. `src/nnx/bundles.py:309` already refuses non-strided and quantized tensors with a clear message.
- **Fix:** add a third pre-write check after the dtype check:
  ```python
  bad_layout = sorted(str(k) for k, v in sd.items() if v.layout is not torch.strided or v.is_quantized or v.is_meta)
  if bad_layout:
      raise TypeError(f"export_to_safetensors writes dense tensors only; these entries are sparse, quantized or meta: {', '.join(bad_layout)}")
  ```
  Add the case to the docstring's Raises section, plus a test for sparse and one for meta.

### D7. Low: #878 FIX-121, the test module docstring is stale

- `tests/test_embeddings_faiss_export.py:7-9` still says that the safetensors tests skip without the `safetensors` package. After FIX-121, `export_to_safetensors` writes with NNx's own writer, and only the read-back comparison needs the package.
- **Fix:** reword the docstring to say exactly what still skips without the package.

### D8. Low: #892 FIX-135, `_from_pretrained` docstring contradicts FIX-112

- `src/nnx/nn/nn_model.py:4892` says that shapes are checked on the meta device "(when the net can be built there)". After FIX-112 (#869), a registered `ModelSpec` factory is never built on meta; only a built-in net is.
- **Fix:** change the parenthesis to "(for a built-in net whose constructor runs there)".

### D9. Low: #892 FIX-135, `docs/hub.md` says "before anything is written", but a directory is created

- `docs/hub.md:77-80` says that a record value JSON cannot hold (`TypeError`) is refused "before anything is written". However, `NNCheckpoint.to_file` creates the target directory (`os.makedirs`, `src/nnx/nn/params/nn_checkpoint.py:612`) before it encodes the metadata (`_metadata_json`, L659-661). After the refusal an empty directory is left behind.
- **Fix:** choose one.
  - **(a) Better:** encode the three `_metadata_json` values before `os.makedirs`.
  - **(b)** Reword the doc to "before any file is written".

### D10. Low: #905 FIX-148, `docs/index.md` lacks the GGUF caveat the README now has

- `README.md:56` now says that the GGUF file uses NNx's own `nnx_transformer` architecture, which stock llama.cpp, Ollama and LM Studio cannot load. `docs/index.md:58` repeats the same "Networks and export" bullet without that sentence, so the two pages disagree.
- **Fix:** copy the README sentence into `docs/index.md:58`, and the "GGUF / Ollama-bundle" wording too. Check whether `build_docs` projects this page; if it does, edit the source it projects from.

### D11. Low: #906 FIX-149, the `prune` package docstring still describes the old matching

- `src/nnx/prune/__init__.py:18-21` says that patterns match "fnmatch globs against dotted submodule names from `module.named_modules()`". FIX-149 changed the matching. `_matched_linears` (`src/nnx/prune/_select.py:24-37`) now walks every registration path, so a shared Linear matches under any of its names. The package docstring still describes the old rule.
- **Fix:** say that patterns are fnmatch globs matched against every dotted path an `nn.Linear` is registered under, so a shared Linear matches by any of its names and is pruned once.

### D12. Low: #906 FIX-149, "prune a shared Linear once" is not tested for `semi_structured_24`

- **What is wrong:** replacing `pending.discard(id(mod))` with `pass` (`src/nnx/prune/semi_structured.py:110`) still passes both new tests. The `_filter` callback exists so that torchao's `sparsify_` swaps a shared Linear once, whichever path reaches it. The test stub for `sparsify_` walks `named_modules()`, which de-duplicates shared modules, so the stub never offers the second path and `_filter` is never put to the test.
- **Fix:** make the stub recurse through `named_children()` (without de-duplication), so it offers a shared Linear under both paths. Assert that `_filter` returns `True` exactly once for it. Confirm that the test then fails with the `pass` mutation.

### D13. Low: #918 FEAT-069, the README banner's dark areas are posterized

- **What is wrong:** the banner fits under 500 KB, but quantization flattened the dark areas. For example, the bottom-left corner has 16 colours and 47.9 % pure black, against 1,746 colours in the resized original. The ticket's Proposal step 3 says "dark fabric texture must stay visible".
- **AC3 is only partly met:** the PR body does not embed the image for a visual check.
- **Fix:** re-quantize with a gamma boost before palette reduction and undo it after. The reviewer got 484,360 bytes, PSNR 39.13 dB, with the texture back. Commit the new PNG and compare crops of the bottom-left corner before and after.

### D14. Low: PR #1004, the CHANGELOG under-describes the DPO default change

- **What is wrong:** with packing on by default, a batch row whose prompt is all pad tokens is now **refused** at the first step (`src/nnx/paradigms/dpo.py:152-153`, then `_require_prompt_tokens` at L266-282). With `prompt_packing=False` the same row trains, as in 0.5.0. `NNPreferenceDataset` pads an empty prompt without refusing it (`nn_preference_dataset.py:65, 76-80`), so users can hit this.
  - The CHANGELOG bullet (`CHANGELOG.md:57`) does not mention the refusal.
  - The bullet is filed under `### Added` (L55), although it changes default behaviour.
- **Fix:** move the bullet to `### Changed` (L9), and add: "A prompt row with no valid token is now refused at the first step; pass `prompt_packing=False` to keep training on it."

---

## 3. Every ticket, one line each

✅ = meets its ACs, no defect. ⚠️ = meets its ACs, with a defect (§2). ❌ = an AC is not met.

| Ticket | PR | Verdict | Defects | Note |
|---|---|---|---|---|
| #861 FIX-104 | #1005 | ✅ | – | 6 new tests fail before; 64 pass at head |
| #864 FIX-107 | #1007 | ⚠️ | D4 | All ACs met; TorchScript false warning |
| #866 FIX-109 | #1009 | ⚠️ | D5 | All ACs met; legacy bundle on Windows |
| #867 FIX-110 | #1011 | ✅ | – | `docs/hub.md:167` still states the old rule; left to open FIX-111 (#868) |
| #869 FIX-112 | #1017 | ✅ | – | Wording nit: hub.md:182 says shapes are checked "before any weight loads", but `load_state_dict(strict=True)` copies matching tensors before it raises (the module is discarded, so no effect) |
| #870 FIX-113 | #1027 | ✅ | – | |
| #871 FIX-114 | #1013 | ✅ | – | No regression under a restrictive umask |
| #876 FIX-119 | #1029 | ✅ | – | 212 PEFT tests pass |
| #877 FIX-120 | #1019 | ✅ | – | `nn_model.py:1878-1881` (all-masked microbatch) still writes `0.0`; out of scope per ticket |
| #878 FIX-121 | #1021 | ⚠️ | D6, D7 | |
| #879 FIX-122 | #1031 | ✅ | – | In practice only the messages change: `1e999` was already refused downstream |
| #880 FIX-123 | #1033 | ✅ | – | The AC's check command deselects one test (see §4) |
| #881 FIX-124 | #1035 | ✅ | – | |
| #882 FIX-125 | #1037 | ✅ | – | |
| #883 FIX-126 | #1039 | ✅ | – | FP32 digests unchanged |
| #884 FIX-127 | #1023 | ⚠️ | D3 | Part 1 complete; the docstring overclaims. PR body says the tests "fail on develop", but 4 of 11 passed there |
| #887 FIX-130 | #1015 | ✅ | – | The GitHub-side AC cannot be verified until the next Dependabot PR. `tests/test_ci_runner_image.py:72` checks a substring only, so a clause joined with `\|\|` would still pass |
| #889 FIX-132 | #1025 | ✅ | – | Declared wording deviation is sound |
| #890 FIX-133 | none (#1004) | ❌ | D1 | |
| #891 FIX-134 | #1041 | ✅ | – | AC grep shows 0 for concepts.md only because the phrase wraps (§4) |
| #892 FIX-135 | #1043 | ⚠️ | D8, D9 | |
| #893 FIX-136 | #1045 | ✅ | – | |
| #894 FIX-137 | #1047 | ✅ | – | |
| #895 FIX-138 | #1049 | ✅ | – | |
| #896 FIX-139 | #1051 | ✅ | – | |
| #897 FIX-140 | #1053 | ✅ | – | |
| #898 FIX-141 | #1055 | ✅ | – | Nit: `_dedupe_generated` works per `###` subsection while the test checks per `##` section |
| #899 FIX-142 | #1057 | ✅ | – | |
| #900 FIX-143 | #1059 | ✅ | – | |
| #902 FIX-145 | none (#1004) | ✅ | – | AST scan: every `select_threshold` / `fit_temperature` call passes `test_split_id` |
| #903 FIX-146 | #1061 | ✅ | – | The macOS abort itself is not verifiable on Linux |
| #904 FIX-147 | #1063 | ✅ | – | Closing comment slip: only one of the three tests uses a module-level import |
| #905 FIX-148 | #1065 | ⚠️ | D10 | |
| #906 FIX-149 | #1067 | ⚠️ | D11, D12 | |
| #908 FEAT-059 | #1069 | ✅ | – | CHANGELOG says "about 6,200 lines"; the count is 6,330 |
| #910 FEAT-061 | #1071 | ✅ | – | Old and new `validate_record` agree on 20,000 mutated records |
| #911 FEAT-062 | #1073 | ✅ | – | |
| #912 FEAT-063 | #1075 | ✅ | – | |
| #913 FEAT-064 | #1077 | ✅ | – | AC grep prints a kept test name (§4) |
| #914 FEAT-065 | #1079 | ✅ | – | |
| #915 FEAT-066 | #1081 | ✅ | – | `floor-deps` (torch 2.4.1) CI lane passed |
| #916 FEAT-067 | #1083 | ✅ | – | Out of scope: `tests/ddp_scenarios.py` still has 20 `BLE001` markers and example 11 has 1 |
| #918 FEAT-069 | #1085 | ⚠️ | D13 | |
| #919 FEAT-070 | #1087 | ✅ | – | Closing comment slip: the `qat…moe` keyword block no longer names its modules |
| #929 FEAT-080 | #1089 | ❌ (AC unreachable) | – | 117 lines, not ≤ 110; the ticket's own proposal gives 117. The move is faithful |
| #930 FEAT-081 | #1091 | ✅ | – | 855 loop tests pass |
| #935 FEAT-086 | #1093 | ✅ | – | |
| #936 FEAT-087 | #1095 | ✅ | – | |
| #937 FEAT-088 | #1097 | ✅ | – | Pin passes; swapping `"optimizer"` / `"optimizer_type"` fails both cases; no `src/` change. Note: the NNModel case also pins `NNOptimParams` / `NNSchedulerParams` defaults, so changing a default will fail this "format" test |
| (PR #1004) | #1004 | ⚠️ | D2, D14 | Code is correct |

---

## 4. Flaws in the tickets themselves (for whoever writes the next tickets)

These are not implementation defects. The ticket's own check could not give the stated result.

| Ticket | Flaw | Lesson |
|---|---|---|
| #880 | The check combined `-k top_p_filter` with a node id, so `-k` deselected `test_generate_refuses_a_bool_top_p` | Do not mix `-k` with explicit node ids |
| #891 | `grep -c "sum to 1 within the input dtype" docs/concepts.md` prints 0 because the ticket's own proposed text wraps that phrase across two lines | Grep for a phrase that fits on one line |
| #913 | The "no match" grep also matches a test name that the ticket's step 3 kept | Anchor the grep (`def _list_indent_after`) |
| #929 | "≤ 110 lines" is unreachable: 198 − 1 − 93 + 13 = 117 with the ticket's own proposal | Compute the bound from the proposal |
| #890 | Closed as superseded although only one of its two halves was superseded | When superseding, check every AC, not just the one the new PR touched |

---

## 5. Board follow-ups (applied on 2026-12-02)

The owner chose the recommended option everywhere. Every defect was first re-checked against develop `9dff2a3` (39 commits after `87dda79b`), and all of them still reproduce there. The tickets cite `9dff2a3`.

**Existing issues**

| Issue | Action | Covers |
|---|---|---|
| #890 FIX-133 | Reopened, retitled ("Document that `test_split_id` is required, and the new threshold refusals") and rewritten | D1 |
| #888 FIX-131 | Retitled ("Document DPO's no-valid-token refusals and the `prompt_packing` default") and rewritten. It now also fixes `docs/dpo.md` L142 and moves the CHANGELOG bullet to `### Changed`, so no second ticket edits the same text. | D2, D14 |
| #901 FIX-144 | Closed as not planned: #1004 removed the deprecation it guarded | — |
| #885 FIX-128, #886 FIX-129 | Line references refreshed. Each corrects one step: FIX-128 step 3's import placement, FIX-129 step 2's replace range | (D3 note) |

**New issues**

| Issue | Ticket | Covers | Note |
|---|---|---|---|
| #1136 | FIX-151, register every on-use optional package and derive the registry test from `src` | D3 | Also registers `onnx` and `onnxruntime` (used by `export_conformance`), which the sweep missed |
| #1137 | FIX-152, count a TorchScript module's tensors as read in `to_onnx`'s check | D4 | Narrower than skipping the whole net: an unused eager tensor beside a scripted submodule is still reported. `torch.jit.trace` output is covered |
| #1138 | FIX-153, validate a bundle's recorded source run id with platform-independent rules | D5 | Option (a) |
| #1139 | FIX-154, refuse sparse, quantized and meta tensors by key in `export_to_safetensors` | D6, D7 | |
| #1140 | FIX-155, encode checkpoint metadata before creating the directory, and fix the `_from_pretrained` docstring | D8, D9 | Option (a) |
| #1141 | FIX-156, GGUF caveat in `docs/index.md` | D10 | Adds a test that keeps the README and home-page capability lists identical |
| #1142 | FIX-157, describe every-path matching in `nnx.prune` and test the swap-once filter | D11, D12 | |
| #1143 | FIX-158, re-quantize the README banner | D13 | Measured on a 64×64 corner: 4 colours before, 23 after (289 in the original) |
| #1144 | FEAT-142, report an all-masked microbatch's metrics as unset | §3 note on #877 | Confirmed user-visible: the 0.0s reach per-step records, `idps.csv`, and TensorBoard/W&B |
| #1145 | FEAT-143, remove the 21 inert `noqa: BLE001` markers in `tests/` and example 11 | §3 note on #916 | |

**Still open, unchanged:** #868 FIX-111 owns the stale `docs/hub.md:167` sentence that #867 left.

**Noticed while writing the tickets (not ticketed):**
- **The default step and `supervised_objective()` disagree on loss.** The default step records `loss=0.0` for an all-masked microbatch that opens its accumulation window, while `supervised_objective()` records `None`. `SupervisedObjective`'s docstring says the two agree. This is listed in FEAT-142's Scope: Out.
- **A `@torch.jit.script` function** called from an eager forward still gets a false "never reads" warning. A fix would replace FIX-107's mechanism. This is listed in FIX-152's Scope: Out.

**Projects board:** this session can change only the Issues list. To bring a GitHub Projects board in step, run `python3 review-tickets/_meta/sync_project.py`, then `--yes`, with `gh` holding the `project` scope.

---

## 6. Full test suite at `87dda79b`

**7,782 passed, 48 skipped, 0 failed** in 8 min 40 s (`pytest tests -n 3 --dist loadgroup`, Linux, CPU only, Python 3.13, torch 2.15).

- The skips were not itemised. In the reviewers' targeted runs, skips came from:
  - CUDA-, MPS- or macOS-only tests;
  - tests that need a case-insensitive filesystem;
  - read-only-folder tests that cannot run as root;
  - the packages missing from this environment (`wandb`, `typesafe_sdk`, `netron`).
- An earlier run with 8 workers crashed. The kernel's out-of-memory killer stopped two workers while six reviewers were also running. It was not a test failure.
- The suite passing does not clear the defects in §2. Each defect is a gap the tests do not cover: no test exports a TorchScript net, simulates Windows on a bundle, feeds a sparse tensor, or offers a shared Linear twice.
