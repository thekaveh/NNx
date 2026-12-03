# Review tickets: develop f486c85..9ad461e

153 tickets for the thekaveh/NNx board, in the board's own format (Summary, Context, Acceptance criteria, Evidence, Scope, Dependencies), each detailed enough for a small worker agent to implement without guessing.

- **Written against:** develop `9ad461e`, then re-checked against develop `1402b49` (#859, merged 2026-11-28). Code that #859 changed is cited at `1402b49`.
- **Supersedes** the finding IDs in `../REVIEW-develop-2026-11-27.md`. Each ticket's `sources:` names the findings it covers.
- **Checked against all 196 existing board issues.** Each ticket's `related_issues:` lists the issues it builds on.

| | P1 | P2 | P3 | Total |
|---|---:|---:|---:|---:|
| FIX | 9 | 17 | 29 | 55 |
| FEAT | 0 | 3 | 82 | 85 |
| DEC | 0 | 1 | 12 | 13 |
| **All** | 9 | 21 | 123 | 153 |

- **READY:** start once the tickets in `Blocked by` have merged.
- **DECISION:** the owner records an option in a comment first; the worker steps for each option are in the ticket.
- **Order:** a work order that respects every dependency, highest priority first.
- **Labels:** every ticket also carries `review: 2026-11-27`.
- **Posted** on 2026-11-28 as issues #861–#1003 (see the Issue column). `_meta/posted.json` maps each ID to its issue number, so `_meta/post_tickets.py` will not post them again.
- **Follow-up batch** (2026-12-02): after checking every closed ticket against its acceptance criteria (`../SWEEP-closed-tickets-2026-12-02.md`), FIX-151…FIX-158, FEAT-142 and FEAT-143 were written against develop `9dff2a3` and posted as #1136–#1145. FIX-128, FIX-129, FIX-131 and FIX-133 were rewritten against `9dff2a3`; FIX-133 (#890) was reopened and FIX-144 (#901) closed as not planned.
- **Board:** these are issues in the repository's Issues list. To put every issue on a GitHub Projects board and keep its Status in step, run `python3 _meta/sync_project.py` (dry run), then `--yes`. It needs `gh` with the `project` scope.

| Order | ID | Issue | Title | Pri | Size | Status | Blocked by | Sources | Board history |
|---:|---|---|---|---|---|---|---|---|---|
| 1 | [FIX-104](FIX-104.md) | [#861](https://github.com/thekaveh/NNx/issues/861) | Score samples whose input has no stable digest instead of failing evaluate() | P1 | S | READY | — | BUG-01, DOC-03 | #557, #243 |
| 2 | [FIX-105](FIX-105.md) | [#862](https://github.com/thekaveh/NNx/issues/862) | Version benchmark reports so reports saved by 0.5.0 still compare | P1 | M | READY | FIX-104 | BUG-02, DOC-03 | #243, #762 |
| 10 | [FIX-106](FIX-106.md) | [#863](https://github.com/thekaveh/NNx/issues/863) | Let compare_reports compare reports of different revisions on request | P2 | S | READY | FIX-105 | BUG-14, DOC-26 | #243 |
| 3 | [FIX-107](FIX-107.md) | [#864](https://github.com/thekaveh/NNx/issues/864) | Report only state the forward pass never reads in to_onnx, and warn after the file is written | P1 | M | READY | — | BUG-04, BUG-05, BUG-06 | — |
| 4 | [FIX-108](FIX-108.md) | [#865](https://github.com/thekaveh/NNx/issues/865) | Write to_onnx's external data under the final file name | P1 | M | READY | FIX-107 | BUG-03, DOC-16 | #255, #570 |
| 5 | [FIX-109](FIX-109.md) | [#866](https://github.com/thekaveh/NNx/issues/866) | Keep reading run directories whose id ends in a dot or a space | P1 | M | READY | — | BUG-07 | #546, #522 |
| 6 | [FIX-110](FIX-110.md) | [#867](https://github.com/thekaveh/NNx/issues/867) | Remove a stale tokenizer.json only after the new Hub save is in place, and only if NNx wrote it | P1 | S | READY | — | BUG-08 | #260 |
| 11 | [FIX-111](FIX-111.md) | [#868](https://github.com/thekaveh/NNx/issues/868) | State what a failed save_pretrained leaves behind | P2 | S | READY | FIX-110 | BUG-09 | #260, #509, #859 |
| 12 | [FIX-112](FIX-112.md) | [#869](https://github.com/thekaveh/NNx/issues/869) | Build a registered model factory once per from_pretrained | P2 | S | READY | — | BUG-17, DOC-02 | #216 |
| 27 | [FIX-113](FIX-113.md) | [#870](https://github.com/thekaveh/NNx/issues/870) | Attribute the Hub "no manifest" warning to the caller's line | P3 | S | READY | — | BUG-18 | #522 |
| 7 | [FIX-114](FIX-114.md) | [#871](https://github.com/thekaveh/NNx/issues/871) | Flush committed export files through a writable descriptor | P1 | S | READY | — | BUG-10 | #552, #443 |
| 28 | [FIX-115](FIX-115.md) | [#872](https://github.com/thekaveh/NNx/issues/872) | Flush standalone artifact files with F_FULLFSYNC on macOS | P3 | S | READY | FIX-114, FIX-116 | BUG-11 | #552, #443 |
| 13 | [FIX-116](FIX-116.md) | [#873](https://github.com/thekaveh/NNx/issues/873) | Apply the current umask at write time and keep an existing file's mode | P2 | M | READY | FIX-110, FIX-114 | BUG-12, BUG-13 | #260 |
| 30 | [FIX-117](FIX-117.md) | [#874](https://github.com/thekaveh/NNx/issues/874) | Write the tokenizer file through a unique partial file | P3 | S | READY | FIX-116 | BUG-26 | #260, #522 |
| 14 | [FIX-118](FIX-118.md) | [#875](https://github.com/thekaveh/NNx/issues/875) | Refuse extra_metrics in task-less alpha=1 distillation and document the loss-only record | P2 | S | READY | — | BUG-15, DOC-06 | #513, #542 |
| 34 | [FIX-119](FIX-119.md) | [#876](https://github.com/thekaveh/NNx/issues/876) | Warn when save_lora_weights skips a DoRA magnitude | P3 | S | READY | — | BUG-19 | #201, #225 |
| 15 | [FIX-120](FIX-120.md) | [#877](https://github.com/thekaveh/NNx/issues/877) | Leave classification metrics unset in paradigm steps that do not compute them | P2 | S | READY | — | BUG-20, DOC-31 | #257, #82, #212, #251 |
| 16 | [FIX-121](FIX-121.md) | [#878](https://github.com/thekaveh/NNx/issues/878) | Write real safetensors from export_to_safetensors without the safetensors package | P2 | M | READY | — | BUG-21, DEAD-10 | #237, #859 |
| 35 | [FIX-122](FIX-122.md) | [#879](https://github.com/thekaveh/NNx/issues/879) | Parse bundle JSON with the shared strict parser | P3 | S | READY | — | BUG-22, SMELL-07 | #551, #218 |
| 36 | [FIX-123](FIX-123.md) | [#880](https://github.com/thekaveh/NNx/issues/880) | Validate top_p as a finite real number | P3 | S | READY | — | BUG-23 | #544, #254 |
| 37 | [FIX-124](FIX-124.md) | [#881](https://github.com/thekaveh/NNx/issues/881) | Validate train_contrastive's n_epochs and batch_size as counts | P3 | S | READY | — | BUG-24 | #542, #544, #231 |
| 38 | [FIX-125](FIX-125.md) | [#882](https://github.com/thekaveh/NNx/issues/882) | Freeze TeacherRecord's provenance mapping | P3 | S | READY | — | BUG-25 | #558, #244 |
| 39 | [FIX-126](FIX-126.md) | [#883](https://github.com/thekaveh/NNx/issues/883) | Hash bfloat16 weights in export-conformance digests | P3 | S | READY | — | BUG-27 | #255 |
| 17 | [FIX-127](FIX-127.md) | [#884](https://github.com/thekaveh/NNx/issues/884) | Register every optional extra in nnx._optional | P2 | S | READY | — | BUG-28 | #249, #220, #234 |
| 18 | [FIX-128](FIX-128.md) | [#885](https://github.com/thekaveh/NNx/issues/885) | Route quantize, prune, GGUF, Jev and search imports through nnx._optional.require | P2 | M | READY | FIX-127 | BUG-28 | #249, #220, #234 |
| 19 | [FIX-129](FIX-129.md) | [#886](https://github.com/thekaveh/NNx/issues/886) | Route embeddings, viz, onnxscript and Hub imports through nnx._optional.require | P2 | M | READY | FIX-127 | BUG-28 | #249, #234, #570 |
| 8 | [FIX-130](FIX-130.md) | [#887](https://github.com/thekaveh/NNx/issues/887) | Keep Dependabot pull requests off the self-hosted runners | P1 | S | READY | — | CI-01 | #572, #420, #757 |
| 9 | [FIX-131](FIX-131.md) | [#888](https://github.com/thekaveh/NNx/issues/888) | Document DPO's no-valid-token refusals and the prompt_packing default | P1 | S | READY | — | DOC-01, sweep D2, sweep D14 | #859, #1004 |
| 20 | [FIX-132](FIX-132.md) | [#889](https://github.com/thekaveh/NNx/issues/889) | Document GGUF export's refusal of state no tensor carries | P2 | S | READY | — | DOC-04 | #525 |
| 21 | [FIX-133](FIX-133.md) | [#890](https://github.com/thekaveh/NNx/issues/890) | Document that test_split_id is required, and the new threshold refusals | P2 | S | READY | — | DOC-05, sweep D1 | #217, #218, #1004 |
| 40 | [FIX-134](FIX-134.md) | [#891](https://github.com/thekaveh/NNx/issues/891) | Document StreamingMetrics' refusal of unnormalized probability rows | P3 | S | READY | — | DOC-11 | #518 |
| 41 | [FIX-135](FIX-135.md) | [#892](https://github.com/thekaveh/NNx/issues/892) | Bring the Hub guide and docstrings up to date with manifests and refusals | P3 | S | READY | — | DOC-12, DOC-13, DOC-21, DOC-22 | #767, #509 |
| 42 | [FIX-136](FIX-136.md) | [#893](https://github.com/thekaveh/NNx/issues/893) | Add the missing CHANGELOG entries and fix two train() shorthands | P3 | S | READY | — | DOC-14, DOC-20 | — |
| 43 | [FIX-137](FIX-137.md) | [#894](https://github.com/thekaveh/NNx/issues/894) | Document export_bundle's resume-point verification and "best" refusal | P3 | S | READY | — | DOC-15 | #537 |
| 44 | [FIX-138](FIX-138.md) | [#895](https://github.com/thekaveh/NNx/issues/895) | Re-sync the README with the quickstart split | P3 | S | READY | — | DOC-17, DOC-18, DOC-24 | #472, #262 |
| 45 | [FIX-139](FIX-139.md) | [#896](https://github.com/thekaveh/NNx/issues/896) | List SDK_RANGE and SUPPORTED_QUANTIZATIONS in the API reference | P3 | S | READY | — | DOC-19 | #220, #235 |
| 46 | [FIX-140](FIX-140.md) | [#897](https://github.com/thekaveh/NNx/issues/897) | Correct stale tooling comments and versions in config and contributor docs | P3 | S | READY | — | DOC-23, DOC-27, DOC-29, DOC-34 | #567, #757 |
| 47 | [FIX-141](FIX-141.md) | [#898](https://github.com/thekaveh/NNx/issues/898) | Deduplicate release-please's changelog list when nothing is curated | P3 | M | READY | — | DOC-25 | #418, #535 |
| 48 | [FIX-142](FIX-142.md) | [#899](https://github.com/thekaveh/NNx/issues/899) | Say what the embeddings extra installs and why | P3 | S | READY | — | DOC-28 | — |
| 49 | [FIX-143](FIX-143.md) | [#900](https://github.com/thekaveh/NNx/issues/900) | Correct stale code comments and docstrings | P3 | S | READY | — | DOC-30, DOC-31, DOC-32, DOC-33 | #472, #570, #759 |
| 22 | [FIX-144](FIX-144.md) | [#901](https://github.com/thekaveh/NNx/issues/901) | Fail the example tests when an example calls a deprecated split API | P2 | S | READY | — | SYNC-01, SYNC-02 | #571, #217, #859 |
| 23 | [FIX-145](FIX-145.md) | [#902](https://github.com/thekaveh/NNx/issues/902) | Pass test_split_id in the tests that still omit it | P2 | M | READY | FIX-144 | SYNC-03 | #217, #218 |
| 50 | [FIX-146](FIX-146.md) | [#903](https://github.com/thekaveh/NNx/issues/903) | List the import-only examples and add the OpenMP guard to example 13 | P3 | S | READY | — | SYNC-04, SYNC-05 | #572, #570 |
| 51 | [FIX-147](FIX-147.md) | [#904](https://github.com/thekaveh/NNx/issues/904) | Stop skipping tests for packages they do not use | P3 | S | READY | — | SYNC-06, SYNC-07 | #571 |
| 52 | [FIX-148](FIX-148.md) | [#905](https://github.com/thekaveh/NNx/issues/905) | Say in the README that GGUF and Ollama exports need a custom runtime | P3 | S | READY | — | SCOPE-04 | #255, #525, #517 |
| 53 | [FIX-149](FIX-149.md) | [#906](https://github.com/thekaveh/NNx/issues/906) | Match pruning layer patterns on every registration path and validate sparsity | P3 | M | READY | — | SMELL-57 | #224, #554 |
| 29 | [FIX-150](FIX-150.md) | [#907](https://github.com/thekaveh/NNx/issues/907) | Route _artifacts.atomic_torch_save through the shared flush and file-mode helpers | P2 | S | READY | FIX-115, FIX-116 | — | #552, #443, #260, #859 |
| 24 | [FIX-151](FIX-151.md) | [#1136](https://github.com/thekaveh/NNx/issues/1136) | Register every on-use optional package in nnx._optional and derive the registry test from src | P2 | M | READY | — | D3 | #884, #885, #886 |
| 25 | [FIX-152](FIX-152.md) | [#1137](https://github.com/thekaveh/NNx/issues/1137) | Count a TorchScript module's tensors as read in to_onnx's unread-state check | P2 | S | READY | — | D4 | #864 |
| 54 | [FIX-153](FIX-153.md) | [#1138](https://github.com/thekaveh/NNx/issues/1138) | Validate a bundle's recorded source run id with platform-independent rules | P3 | S | READY | — | D5 | #866 |
| 55 | [FIX-154](FIX-154.md) | [#1139](https://github.com/thekaveh/NNx/issues/1139) | Refuse sparse, quantized and meta tensors by key in export_to_safetensors | P3 | S | READY | — | D6, D7 | #878 |
| 56 | [FIX-155](FIX-155.md) | [#1140](https://github.com/thekaveh/NNx/issues/1140) | Encode safetensors checkpoint metadata before creating its directory, and correct the _from_pretrained docstring | P3 | S | READY | — | D8, D9 | #892, #869 |
| 57 | [FIX-156](FIX-156.md) | [#1141](https://github.com/thekaveh/NNx/issues/1141) | Add the GGUF runtime caveat to docs/index.md | P3 | S | READY | — | D10 | #905 |
| 58 | [FIX-157](FIX-157.md) | [#1142](https://github.com/thekaveh/NNx/issues/1142) | Describe every-path matching in nnx.prune and test semi_structured_24's swap-once filter | P3 | S | READY | — | D11, D12 | #906 |
| 59 | [FIX-158](FIX-158.md) | [#1143](https://github.com/thekaveh/NNx/issues/1143) | Re-quantize the README banner so its dark areas keep their texture | P3 | S | READY | — | D13 | #918 |
| 60 | [FEAT-059](FEAT-059.md) | [#908](https://github.com/thekaveh/NNx/issues/908) | Load nnx.decisions and nnx.export_conformance lazily on import nnx | P3 | M | READY | — | SCOPE-01, SCOPE-03 | #219, #220, #243, #245, #234, #263, #255, #249, #566 |
| 61 | [FEAT-060](FEAT-060.md) | [#909](https://github.com/thekaveh/NNx/issues/909) | Move abstention.decide into nnx.decisions and break the import cycle | P3 | M | READY | FEAT-059 | SCOPE-01, SMELL-42 | #219, #263, #245 |
| 62 | [FEAT-061](FEAT-061.md) | [#910](https://github.com/thekaveh/NNx/issues/910) | Split export_conformance.validate_record and share one SHA-256 check | P3 | M | READY | — | SCOPE-03 | #255, #566 |
| 63 | [FEAT-062](FEAT-062.md) | [#911](https://github.com/thekaveh/NNx/issues/911) | Drop the unused libcairo2 step from the hosted MPS gate | P3 | S | READY | — | CI-07 | #445, #572 |
| 64 | [FEAT-063](FEAT-063.md) | [#912](https://github.com/thekaveh/NNx/issues/912) | Remove dead code in nn_run, distributed, objectives, peft, benchmark and deepen | P3 | S | READY | — | DEAD-01, DEAD-02, DEAD-06, DEAD-07, DEAD-08, DEAD-09 | #570, #571 |
| 65 | [FEAT-064](FEAT-064.md) | [#913](https://github.com/thekaveh/NNx/issues/913) | Remove helpers that only tests use | P3 | S | READY | — | DEAD-03, DEAD-11, DEAD-12 | #568 |
| 66 | [FEAT-065](FEAT-065.md) | [#914](https://github.com/thekaveh/NNx/issues/914) | Remove the Python 3.8 version shim and its stale comment | P3 | S | READY | — | DEAD-04, DOC-35 | #418 |
| 67 | [FEAT-066](FEAT-066.md) | [#915](https://github.com/thekaveh/NNx/issues/915) | Remove torch-version guards below the torch 2.4 floor | P3 | S | READY | — | DEAD-05 | #210, #572 |
| 68 | [FEAT-067](FEAT-067.md) | [#916](https://github.com/thekaveh/NNx/issues/916) | Remove the inert noqa: BLE001 markers | P3 | S | READY | — | DEAD-14 | #507 |
| 69 | [FEAT-068](FEAT-068.md) | [#917](https://github.com/thekaveh/NNx/issues/917) | Rename the test_pass2_*_series modules after what they test | P3 | M | READY | FIX-109 | CLUT-02 | #206, #211, #755, #757 |
| 70 | [FEAT-069](FEAT-069.md) | [#918](https://github.com/thekaveh/NNx/issues/918) | Shrink the README banner under the 500 KB file limit | P3 | S | READY | — | CLUT-03 | — |
| 71 | [FEAT-070](FEAT-070.md) | [#919](https://github.com/thekaveh/NNx/issues/919) | Trim audit-history narration from the PyPI keyword comments | P3 | S | READY | — | CLUT-05 | #573, #575 |
| 31 | [FEAT-071](FEAT-071.md) | [#920](https://github.com/thekaveh/NNx/issues/920) | Add a shared atomic-I/O module (part 1 of 3) | P2 | M | READY | FIX-114, FIX-115, FIX-116, FIX-117, FIX-150 | SMELL-01 | #552, #443, #260 |
| 32 | [FEAT-072](FEAT-072.md) | [#921](https://github.com/thekaveh/NNx/issues/921) | Move the checkpoint, run, history and bundle writers onto nnx._atomic_io (part 2 of 3) | P2 | M | READY | FEAT-071 | SMELL-01 | #552, #443, #260 |
| 33 | [FEAT-073](FEAT-073.md) | [#922](https://github.com/thekaveh/NNx/issues/922) | Move the remaining atomic writers onto nnx._atomic_io and drop their local imports (part 3 of 3) | P2 | M | READY | FEAT-072 | SMELL-01 | #552, #260, #522 |
| 97 | [FEAT-074](FEAT-074.md) | [#923](https://github.com/thekaveh/NNx/issues/923) | Move the resume machinery out of nn_model.py (part 1 of 5) | P3 | L | READY | FEAT-079, FEAT-081, FEAT-088, FEAT-089, FEAT-090, FEAT-103 | SMELL-02 | #536, #507, #206 |
| 104 | [FEAT-075](FEAT-075.md) | [#924](https://github.com/thekaveh/NNx/issues/924) | Move the transform-replay helpers into nnx.transforms (part 2 of 5) | P3 | M | READY | FEAT-091, FEAT-108 | SMELL-02 | #509, #767 |
| 105 | [FEAT-076](FEAT-076.md) | [#925](https://github.com/thekaveh/NNx/issues/925) | Move the Hub I/O helpers into nnx/nn/_hub.py (part 3 of 5) | P3 | L | READY | FIX-110, FIX-112, FIX-113, FEAT-061, FEAT-073, FEAT-074, FEAT-075, FEAT-086, FEAT-092, FEAT-101, FEAT-102 | SMELL-02 | #509, #441, #260, #767 |
| 98 | [FEAT-077](FEAT-077.md) | [#926](https://github.com/thekaveh/NNx/issues/926) | Move the DDP fit helpers into nnx/nn/_ddp_fit.py (part 4 of 5) | P3 | L | READY | FEAT-074 | SMELL-02, SMELL-15 | #478, #539, #540 |
| 88 | [FEAT-078](FEAT-078.md) | [#927](https://github.com/thekaveh/NNx/issues/927) | Move the lazy-module descriptor into nnx.models (part 5 of 5) | P3 | M | READY | FEAT-093, FEAT-094 | SMELL-02 | #562, #764, #528 |
| 74 | [FEAT-079](FEAT-079.md) | [#928](https://github.com/thekaveh/NNx/issues/928) | Extract four helpers from NNModel._train_impl | P3 | M | READY | FEAT-081 | SMELL-03 | #536, #576, #765, #540, #768 |
| 72 | [FEAT-080](FEAT-080.md) | [#929](https://github.com/thekaveh/NNx/issues/929) | Extract the per-run body of observations_from_runs | P3 | S | READY | — | SMELL-03 | — |
| 73 | [FEAT-081](FEAT-081.md) | [#930](https://github.com/thekaveh/NNx/issues/930) | Share the remaining epoch-end blocks between NNModel and Trainer | P3 | M | READY | — | SMELL-06 | #536, #541 |
| 75 | [FEAT-082](FEAT-082.md) | [#931](https://github.com/thekaveh/NNx/issues/931) | Move _warn_at_user_frame to a standard-library-only module | P3 | S | READY | FIX-113 | SMELL-04 | #522 |
| 76 | [FEAT-083](FEAT-083.md) | [#932](https://github.com/thekaveh/NNx/issues/932) | Share one warn-while-failing helper | P3 | S | READY | FEAT-067, FEAT-082 | SMELL-05 | #507 |
| 77 | [FEAT-084](FEAT-084.md) | [#933](https://github.com/thekaveh/NNx/issues/933) | Replace two raw warnings.warn calls with _warn_at_user_frame | P3 | S | READY | FIX-107, FEAT-082 | SMELL-27 | #522 |
| 78 | [FEAT-085](FEAT-085.md) | [#934](https://github.com/thekaveh/NNx/issues/934) | Share the JSON parse wrappers of history and provenance | P3 | M | READY | FIX-122 | SMELL-07 | #551, #762, #521 |
| 79 | [FEAT-086](FEAT-086.md) | [#935](https://github.com/thekaveh/NNx/issues/935) | Share one file-digest helper | P3 | S | READY | — | SMELL-08 | #520 |
| 80 | [FEAT-087](FEAT-087.md) | [#936](https://github.com/thekaveh/NNx/issues/936) | Share validation and serialization between NNTrainParams and NNTrainerParams | P3 | M | READY | — | SMELL-09 | #515 |
| 81 | [FEAT-088](FEAT-088.md) | [#937](https://github.com/thekaveh/NNx/issues/937) | Pin the checkpoint sidecar bytes before refactoring NNCheckpoint.save (part 1 of 3) | P3 | S | READY | — | SMELL-10 | #536, #215, #206, #394 |
| 82 | [FEAT-089](FEAT-089.md) | [#938](https://github.com/thekaveh/NNx/issues/938) | Pass NNCheckpoint.save's training state as one value (part 2 of 3) | P3 | M | READY | FEAT-088 | SMELL-10 | #536, #215, #502 |
| 83 | [FEAT-090](FEAT-090.md) | [#939](https://github.com/thekaveh/NNx/issues/939) | Derive single vs named optimizers instead of passing trainer= and named= (part 3 of 3) | P3 | M | READY | FEAT-089 | SMELL-10 | #536, #215, #206, #502 |
| 84 | [FEAT-091](FEAT-091.md) | [#940](https://github.com/thekaveh/NNx/issues/940) | Move _unportable_transform into nnx.transforms and name the QAT transform once | P3 | S | READY | — | SMELL-11 | #509, #767 |
| 85 | [FEAT-092](FEAT-092.md) | [#941](https://github.com/thekaveh/NNx/issues/941) | Share the Hub strict-load sequence between the preflight and the load | P3 | M | READY | FIX-112 | SMELL-12 | #441, #509 |
| 86 | [FEAT-093](FEAT-093.md) | [#942](https://github.com/thekaveh/NNx/issues/942) | Bundle NNModel's lazy-module tracking into one object | P3 | M | READY | — | SMELL-13 | #562, #764 |
| 87 | [FEAT-094](FEAT-094.md) | [#943](https://github.com/thekaveh/NNx/issues/943) | Share the dry-run lazy-inference rules in nnx.models | P3 | S | READY | — | SMELL-14 | #562, #528 |
| 106 | [FEAT-095](FEAT-095.md) | [#944](https://github.com/thekaveh/NNx/issues/944) | Hoist nn_model.py's needless function-local imports | P3 | M | READY | FEAT-082, FEAT-091, FEAT-108 | SMELL-15 | — |
| 89 | [FEAT-096](FEAT-096.md) | [#945](https://github.com/thekaveh/NNx/issues/945) | Share one FrozenMapping class (part 1 of 2) | P3 | M | READY | — | SMELL-16 | #563, #558, #209, #551 |
| 90 | [FEAT-097](FEAT-097.md) | [#946](https://github.com/thekaveh/NNx/issues/946) | Share one thaw function for frozen JSON values (part 2 of 2) | P3 | M | READY | FEAT-096 | SMELL-16 | #551, #563 |
| 92 | [FEAT-098](FEAT-098.md) | [#947](https://github.com/thekaveh/NNx/issues/947) | Read run.yaml and idps.csv through one helper each | P3 | M | READY | FEAT-063, FEAT-099 | SMELL-17 | #522 |
| 91 | [FEAT-099](FEAT-099.md) | [#948](https://github.com/thekaveh/NNx/issues/948) | Share the metadata.yaml record reader | P3 | S | READY | FEAT-063 | SMELL-18 | — |
| 93 | [FEAT-100](FEAT-100.md) | [#949](https://github.com/thekaveh/NNx/issues/949) | Share the checkpoint-path guard of the training-state readers | P3 | S | READY | — | SMELL-19 | #206 |
| 94 | [FEAT-101](FEAT-101.md) | [#950](https://github.com/thekaveh/NNx/issues/950) | Build the state dict once per save_pretrained | P3 | S | READY | FIX-110 | SMELL-20 | #509, #767 |
| 95 | [FEAT-102](FEAT-102.md) | [#951](https://github.com/thekaveh/NNx/issues/951) | Name the tokenizer file once and annotate the Hub stub NoReturn | P3 | S | READY | FIX-110 | SMELL-21 | #260 |
| 96 | [FEAT-103](FEAT-103.md) | [#952](https://github.com/thekaveh/NNx/issues/952) | Remove small duplicates in nn_model and nn_run | P3 | S | READY | — | SMELL-22, SMELL-24, SMELL-28 | — |
| 99 | [FEAT-104](FEAT-104.md) | [#953](https://github.com/thekaveh/NNx/issues/953) | Remove small duplicates in probability, nets and evaluation records | P3 | S | READY | — | SMELL-26, SMELL-32, SMELL-33 | #532, #545, #544 |
| 100 | [FEAT-105](FEAT-105.md) | [#954](https://github.com/thekaveh/NNx/issues/954) | Share one supervised batch reader between nn_model and paradigm steps | P3 | M | READY | — | SMELL-23 | #564, #561 |
| 101 | [FEAT-106](FEAT-106.md) | [#955](https://github.com/thekaveh/NNx/issues/955) | Replace magic-index module state with named fields | P3 | S | READY | — | SMELL-25 | #562 |
| 102 | [FEAT-107](FEAT-107.md) | [#956](https://github.com/thekaveh/NNx/issues/956) | Build to_onnx's and netron_export's export arguments in one place | P3 | M | READY | FIX-108 | SMELL-29 | #556 |
| 103 | [FEAT-108](FEAT-108.md) | [#957](https://github.com/thekaveh/NNx/issues/957) | Replay transforms on a bare module in the Hub preflight | P3 | S | READY | FEAT-091 | SMELL-30 | — |
| 107 | [FEAT-109](FEAT-109.md) | [#958](https://github.com/thekaveh/NNx/issues/958) | Make SplitManifest and Standardizer subclass JsonArtifact | P3 | M | READY | — | SMELL-34 | #521 |
| 108 | [FEAT-110](FEAT-110.md) | [#959](https://github.com/thekaveh/NNx/issues/959) | Share the knowledge-distillation loss and move KDObjective beside it | P3 | M | READY | FIX-118, FEAT-105 | SMELL-35 | #214, #513, #542, #544 |
| 109 | [FEAT-111](FEAT-111.md) | [#960](https://github.com/thekaveh/NNx/issues/960) | Share forward noising between the diffusion step and objective | P3 | S | READY | FIX-120 | SMELL-36 | #257, #561 |
| 110 | [FEAT-112](FEAT-112.md) | [#961](https://github.com/thekaveh/NNx/issues/961) | Share one freeze helper for frozen modules | P3 | S | READY | — | SMELL-36 | #782, #531 |
| 111 | [FEAT-113](FEAT-113.md) | [#962](https://github.com/thekaveh/NNx/issues/962) | Reuse the shared NLL, Brier and macro-F1 in the decision benchmark | P3 | M | READY | — | SMELL-37 | #243, #518 |
| 112 | [FEAT-114](FEAT-114.md) | [#963](https://github.com/thekaveh/NNx/issues/963) | Validate decision counts with require_count (part 1 of 4) | P3 | M | READY | — | SMELL-38 | #544, #231 |
| 113 | [FEAT-115](FEAT-115.md) | [#964](https://github.com/thekaveh/NNx/issues/964) | Validate generation, diffusion and plan counts with require_count (part 2 of 4) | P3 | S | READY | — | SMELL-38 | #544, #231 |
| 114 | [FEAT-116](FEAT-116.md) | [#965](https://github.com/thekaveh/NNx/issues/965) | Validate viz counts with require_count (part 3 of 4) | P3 | S | READY | — | SMELL-38 | #544, #231 |
| 115 | [FEAT-117](FEAT-117.md) | [#966](https://github.com/thekaveh/NNx/issues/966) | Share one _count helper across task modules (part 4 of 4) | P3 | S | READY | — | SMELL-38 | #544, #231 |
| 116 | [FEAT-118](FEAT-118.md) | [#967](https://github.com/thekaveh/NNx/issues/967) | Share task-owned metric registration and the extra_metrics refusal | P3 | M | READY | — | SMELL-39 | #548 |
| 117 | [FEAT-119](FEAT-119.md) | [#968](https://github.com/thekaveh/NNx/issues/968) | Move the module-path walkers out of peft/_targets.py | P3 | M | READY | FIX-149 | SMELL-40 | #224, #523, #524, #526 |
| 118 | [FEAT-120](FEAT-120.md) | [#969](https://github.com/thekaveh/NNx/issues/969) | Split DecisionJob's _Runner.arun into launch, harvest and drain | P3 | M | READY | — | SMELL-41 | #245, #557 |
| 151 | [FEAT-121](FEAT-121.md) | [#970](https://github.com/thekaveh/NNx/issues/970) | Split decisions/benchmark.py by responsibility | P3 | L | READY | FIX-104, FIX-105, FIX-106, FEAT-060, FEAT-096, FEAT-113, FEAT-114, FEAT-126, FEAT-127, FEAT-128, FEAT-134, FEAT-136, FEAT-141, DEC-016, DEC-017, DEC-025 | SMELL-41 | #243, #558, #219 |
| 119 | [FEAT-122](FEAT-122.md) | [#971](https://github.com/thekaveh/NNx/issues/971) | Reuse the shared RNG snapshot in lr_finder and viz.summary | P3 | S | READY | — | SMELL-44 | #572, #555, #576 |
| 120 | [FEAT-123](FEAT-123.md) | [#972](https://github.com/thekaveh/NNx/issues/972) | Map GGUF quantization labels once and read the FFN width from the model | P3 | S | READY | — | SMELL-45, DOC-31 | #261, #525, #517, #472, #570, #575 |
| 121 | [FEAT-124](FEAT-124.md) | [#973](https://github.com/thekaveh/NNx/issues/973) | Share one reshaped-key check between PEFT and finetune loading | P3 | S | READY | — | SMELL-47 | #528 |
| 122 | [FEAT-125](FEAT-125.md) | [#974](https://github.com/thekaveh/NNx/issues/974) | Share save and load bodies across the four PEFT adapter families | P3 | M | READY | FIX-119, FEAT-124 | SMELL-48 | #201, #224 |
| 123 | [FEAT-126](FEAT-126.md) | [#975](https://github.com/thekaveh/NNx/issues/975) | Share JSONL record read and write and the key checks | P3 | M | READY | — | SMELL-49 | #521, #558, #243, #244 |
| 124 | [FEAT-127](FEAT-127.md) | [#976](https://github.com/thekaveh/NNx/issues/976) | Define the 1e-6 probability tolerance once | P3 | S | READY | — | SMELL-50 | #211, #219, #244 |
| 125 | [FEAT-128](FEAT-128.md) | [#977](https://github.com/thekaveh/NNx/issues/977) | Cross-reference duplicate digest forms and value types in docstrings | P3 | S | READY | — | SMELL-51, SMELL-59 | #557, #521 |
| 126 | [FEAT-129](FEAT-129.md) | [#978](https://github.com/thekaveh/NNx/issues/978) | Share the legacy reparameterization walk and record per-API error types | P3 | S | READY | — | SMELL-52 | #523, #524, #525, #554 |
| 127 | [FEAT-130](FEAT-130.md) | [#979](https://github.com/thekaveh/NNx/issues/979) | Share the NNModel unwrap in nnx.viz and hoist its imports | P3 | S | READY | FIX-129, FEAT-116, FEAT-122 | SMELL-54, DOC-31 | #249, #472, #570 |
| 128 | [FEAT-131](FEAT-131.md) | [#980](https://github.com/thekaveh/NNx/issues/980) | Share the post-mix step of Mixup and CutMix | P3 | S | READY | FIX-120 | SMELL-55 | #513, #542 |
| 129 | [FEAT-132](FEAT-132.md) | [#981](https://github.com/thekaveh/NNx/issues/981) | Share DPO's empty-row lookup | P3 | S | READY | FIX-131 | SMELL-56 | — |
| 130 | [FEAT-133](FEAT-133.md) | [#982](https://github.com/thekaveh/NNx/issues/982) | Share freeze and unfreeze's pattern loop | P3 | S | READY | — | SMELL-57 | #224, #554 |
| 131 | [FEAT-134](FEAT-134.md) | [#983](https://github.com/thekaveh/NNx/issues/983) | Share one non-empty-text validator | P3 | S | READY | FEAT-114 | SMELL-58 | #558 |
| 132 | [FEAT-135](FEAT-135.md) | [#984](https://github.com/thekaveh/NNx/issues/984) | Use full_precision for half-precision widening | P3 | S | READY | — | SMELL-60 | #516, #577, #766, #225 |
| 133 | [FEAT-136](FEAT-136.md) | [#985](https://github.com/thekaveh/NNx/issues/985) | Hoist needless function-local imports in nnx.decisions | P3 | S | READY | FIX-104, FEAT-060, FEAT-113, FEAT-126 | SMELL-61 | #249 |
| 134 | [FEAT-137](FEAT-137.md) | [#986](https://github.com/thekaveh/NNx/issues/986) | Hoist needless function-local imports in offline distillation | P3 | S | READY | FEAT-118, FEAT-126, FEAT-127, FEAT-134 | SMELL-61 | #249, #244 |
| 135 | [FEAT-138](FEAT-138.md) | [#987](https://github.com/thekaveh/NNx/issues/987) | Hoist needless function-local imports in nnx.plans | P3 | M | READY | — | SMELL-61 | #249 |
| 136 | [FEAT-139](FEAT-139.md) | [#988](https://github.com/thekaveh/NNx/issues/988) | Hoist needless function-local imports in nnx.transforms | P3 | M | READY | FEAT-075, FEAT-119 | SMELL-61 | #249, #509, #767 |
| 137 | [FEAT-140](FEAT-140.md) | [#989](https://github.com/thekaveh/NNx/issues/989) | Hoist needless function-local imports in bundles and export_conformance | P3 | M | READY | FIX-109, FIX-122, FEAT-061, FEAT-072, FEAT-091 | SMELL-61 | #249, #552, #255, #566 |
| 141 | [FEAT-141](FEAT-141.md) | [#990](https://github.com/thekaveh/NNx/issues/990) | Add docstrings to the nnx.decisions members api.md lists without one | P3 | M | READY | DEC-016 | DOC-09 | #219, #521, #243 |
| 138 | [FEAT-142](FEAT-142.md) | [#1144](https://github.com/thekaveh/NNx/issues/1144) | Report an all-masked classification microbatch's metrics as unset | P3 | S | READY | — | sweep note on FIX-120 | #877, #504 |
| 139 | [FEAT-143](FEAT-143.md) | [#1145](https://github.com/thekaveh/NNx/issues/1145) | Remove the inert noqa: BLE001 markers from tests/ddp_scenarios.py and example 11 | P3 | S | READY | — | sweep note on FEAT-067 | #916 |
| 26 | [DEC-015](DEC-015.md) | [#991](https://github.com/thekaveh/NNx/issues/991) | Decide whether the MPS workflow keeps its ComfyUI and Ollama GPU coordination | P2 | M | DECISION | FIX-130 | SCOPE-02, CI-02, CI-03, CI-04, CI-05, CI-06, DOC-07 | #572, #755 |
| 140 | [DEC-016](DEC-016.md) | [#992](https://github.com/thekaveh/NNx/issues/992) | Decide whether benchmark records keep a provider's own false probability | P3 | M | DECISION | — | BUG-16, DOC-08, DOC-09, DOC-10 | #219, #243 |
| 142 | [DEC-017](DEC-017.md) | [#993](https://github.com/thekaveh/NNx/issues/993) | Decide whether nnx.decisions moves to its own distribution | P3 | L | DECISION | FEAT-059, FEAT-060 | SCOPE-01 | #219, #220, #243, #245, #234, #263, #262 |
| 143 | [DEC-018](DEC-018.md) | [#994](https://github.com/thekaveh/NNx/issues/994) | Decide whether nnx.export_conformance moves out of the runtime package | P3 | S | DECISION | FEAT-059 | SCOPE-03 | #255, #566, #573, #756 |
| 144 | [DEC-019](DEC-019.md) | [#995](https://github.com/thekaveh/NNx/issues/995) | Decide how export_bundle treats run configs nested deeper than its 64-level bound | P3 | S | DECISION | FIX-122 | BUG-22 | #551, #218 |
| 145 | [DEC-020](DEC-020.md) | [#996](https://github.com/thekaveh/NNx/issues/996) | Decide whether NNx adds save and load helpers for DoRA adapters | P3 | S | DECISION | FIX-119 | BUG-19 | #201, #225 |
| 146 | [DEC-021](DEC-021.md) | [#997](https://github.com/thekaveh/NNx/issues/997) | Decide which permission bits NNx gives the files it writes | P3 | S | DECISION | FIX-116, FIX-150 | SMELL-31 | #260, #552 |
| 147 | [DEC-022](DEC-022.md) | [#998](https://github.com/thekaveh/NNx/issues/998) | Decide whether the .maintenance/ ledgers stay in the repository | P3 | S | DECISION | — | CLUT-01 | — |
| 148 | [DEC-023](DEC-023.md) | [#999](https://github.com/thekaveh/NNx/issues/999) | Decide whether dev and docs tooling leave the published PyPI extras | P3 | M | DECISION | FIX-140 | CLUT-04 | #220, #225 |
| 149 | [DEC-024](DEC-024.md) | [#1000](https://github.com/thekaveh/NNx/issues/1000) | Decide whether LogitsChain is deprecated in favour of OrderedLogitsPipeline | P3 | S | DECISION | — | SMELL-46 | #254, #578 |
| 150 | [DEC-025](DEC-025.md) | [#1001](https://github.com/thekaveh/NNx/issues/1001) | Decide which input-modality rule nnx.decisions shares | P3 | S | DECISION | — | SMELL-43 | #557, #763 |
| 152 | [DEC-026](DEC-026.md) | [#1002](https://github.com/thekaveh/NNx/issues/1002) | Decide one probability floor for link-task NLL | P3 | S | DECISION | FEAT-113 | SMELL-37 | #243, #518 |
| 153 | [DEC-027](DEC-027.md) | [#1003](https://github.com/thekaveh/NNx/issues/1003) | Decide whether train_contrastive becomes a thin wrapper over NNModel.train | P3 | M | DECISION | FIX-124 | SMELL-53 | #542, #544 |
