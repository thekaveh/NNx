# Multi-language support for NNx: plausibility and feasibility (Rust, C++, and other languages)

Scope: three distinct meanings of "support another language", each assessed separately:
(1) **native internals**: implement NNx hot paths in a compiled language (e.g. Rust via PyO3/maturin) behind the Python API;
(2) **artifact consumers**: let programs in other languages consume NNx artifacts (bundles, safetensors/ONNX/GGUF/.pt2 exports, calibrators, abstention/decision policies) through small runtimes or specs;
(3) **full ports** of NNx's user-facing API to another language.

Checkout examined: `nnx-develop` at develop `5235014f` (2026-12-02). All NNx `path:line` citations are relative to that checkout. All measurements were run by me in this container with `/tmp/claude-0/-home-user-NNx/11f05a29-8365-5138-9342-787fd28b7c18/scratchpad/venv/bin/python` (CPython 3.13.18, torch 2.15.0+cu132 run on CPU, numpy 2.5.5) and `PYTHONPATH=.../nnx-develop/src`. Scripts and the Rust prototype are in `/tmp/claude-0/-home-user-NNx/11f05a29-8365-5138-9342-787fd28b7c18/scratchpad/research/langs/` (`bench_nnx.py`, `bench_gen.py`, `bench_proto.py`, `bench_proto2.py`, `bench_proto3.py`, `bench_train.py`, `bench_misc.py`, `nnx_native_proto/`).

**Measurement caveat (applies to every number below).** The container has 4 vCPUs and was shared with other agents' benchmarks; `uptime` showed load averages of 9 to 18 during my runs. I report min-of-N (usually 3 to 7) and interleave compared variants where it mattered. Multi-threaded torch timings were pathological under this contention (OpenMP threads descheduled): GGUF export measured 1,844 ms with 4 torch threads versus 152 ms with 1 thread, and generation 71.8 ms/token versus 2.26 ms/token. So every torch number below uses `torch.set_num_threads(1)`. Read absolute times as noisy and ratios as the result.

---

## Q1. Where does NNx spend time in Python rather than in PyTorch, NumPy or C kernels, and which paths would a native rewrite speed up materially?

### Takeaway
Most I/O, hashing and numeric paths in NNx already run in C or Rust (hashlib/OpenSSL, numpy, torch, the Rust `tokenizers` crate) or in pure Python that matches the Rust library's speed. The largest Python-bound costs I measured were per-batch scikit-learn metrics in the default training step (about 89% of step time on a tiny MLP; a NumPy rewrite of that call is about 167x faster), an O(T²) causal-mask rebuild during cached decoding, and per-record validation objects in JSONL readers. All three are fixable in Python. The one path where a Rust parser alone helped (the JSONL parse, 2.6 to 3.1x) gave at most 1.38x end to end. Bolted on naively, it was 0.8x, because about 75% of the time is Python validation and the Python GC.

### Cited Findings
**NNx is pure Python today**
- NNx is built with `setuptools.build_meta` (`requires = ["setuptools==84.2.1"]`) and declares Python 3.11 to 3.14. It has no `setup.py`, no `ext_modules`, and no `.c`/`.cpp`/`.pyx`/`.rs`/`Cargo.toml` anywhere in the tree (`find` returned nothing), so it ships one universal wheel — `pyproject.toml:1-4`, `pyproject.toml:29`, `pyproject.toml:73-76`, `pyproject.toml:212-220`; [local check: `find . -name "*.c" -o -name "*.rs" ...`](file:///tmp/claude-0/-home-user-NNx/11f05a29-8365-5138-9342-787fd28b7c18/scratchpad/nnx-develop).
- Tokenization already goes through Hugging Face's Rust `tokenizers` package: `from tokenizers import Tokenizer` and `encode()` returns `list(enc.ids)` — `src/nnx/nn/params/nn_tokenizer_params.py:26-32`, `:114-116`.
- All digests use `hashlib.sha256` (OpenSSL). Examples: `file_digest` in `src/nnx/_artifacts.py:200-212`, `JsonArtifact._digest` at `src/nnx/_artifacts.py:181-182`, the bundle payload verification at `src/nnx/bundles.py:701-726`, and the model fingerprint at `src/nnx/calibration.py:1337-1377`.
- The GGUF writer wraps llama.cpp's `gguf` Python package (numpy) for F32/F16/BF16. K-quants are delegated to the C++ `llama-quantize` binary. It emits a custom `nnx_transformer` architecture that "Stock llama.cpp-derived runtimes do not implement" — `src/nnx/interop/gguf/writer.py:1-22`, `:108-134`.
- Bundles read and write safetensors with NNx's own pure-Python codec ("NNx writes and reads the safetensors payloads itself … so bundles need no optional dependency") — `src/nnx/bundles.py:45-50`, `:670-700`, `:754`.

**Measurements** (all commands run from `research/langs/work` with the `PYTHONPATH` above)

| Path (NNx code) | Size | Python/NNx time | Where the time goes | Command |
|---|---|---|---|---|
| `model_fingerprint` (`calibration.py:1299-1377`) | 269 MB fp32 weights | 180 ms (1.49 GB/s) | raw `hashlib.sha256` over the same bytes also took 180 ms, so Python overhead ≈ 0% | `python ../bench_nnx.py fingerprint` |
| bundle safetensors codec (`bundles.py:696`, `:754`) | 269 MB | save 289 ms, load 149 ms | Rust `safetensors.torch` 0.8.0: save 300 ms, load 149 ms, i.e. parity | same |
| `_verify_tensor_payload` (`bundles.py:701-726`) | 269 MB | 209 ms (1.29 GB/s) | streamed sha256 plus a bool-byte scan via `bytes.translate` (C) | same |
| `write_gguf` F16 (`interop/gguf/writer.py:296-309`) | 25.2M params, 50 MB | 152 ms (1 thread) | the cast and write of the same tensors with fsync take 105 ms; profile shows `Tensor.to` 51 ms and `tofile` 22 ms | `python ../bench_misc.py` |
| `fit_temperature` (`calibration.py:905`) | N=200k, C=10 | 513 to 666 ms | numpy `ufunc.reduce` 258 to 310 ms, `einsum` 93 ms; the rest is inline numpy arithmetic in `_softmax`/`_mean_nll` (`calibration.py:406-421`) | `python ../bench_misc.py` |
| `read_records` (decision JSONL, `decisions/benchmark.py:572-574` → `_artifacts.py:147-163`) | 50k records, 24.7 MB | 1.94 to 2.40 s (38.7 to 48 µs/record) | cProfile: `Record.__post_init__` cumulative 3.61 s of 5.52 s profiled (≈65%), `json` decode 1.36 s (≈25%). Baselines: plain `json.loads` per line 531 ms; orjson 3.13.0 369 ms | `python ../bench_nnx.py records` |
| `write_records` (`decisions/benchmark.py:567-569`) | 50k | 562 ms (11.2 µs/record) | `json.dumps(sort_keys=True)` plus atomic write | same |
| `Record(...)` construction and validation (`decisions/benchmark.py:470-520`) | 50k | 1,109 ms (22.2 µs/record) | includes a `json.loads(json.dumps(...))` round trip per record (`:514-516`) | same |
| history journal line encode plus chain (`history.py:206-212`) | 100k lines | 559 to 794 ms (5.6 to 7.9 µs/line) | `json.dumps` alone is 479 ms (≈86%) | `python ../bench_nnx.py history` |
| `GenerativeNNModel.generate` with KV cache (`nn/generative_nn_model.py:338-415`) | 128 tokens, d_model 256, 4 layers, 1 thread | 290 ms (2.26 ms/token) | a bare `forward_with_cache` loop takes 202 ms, so ≈30% is outside the forward (logits chain, `sample_next_token`, stop-string re-decode at `:384-388`). Within the forward, `aten::triu` (causal mask) is 12.9% of aten self-CPU | `python ../bench_gen.py` |
| default training step (`nn/nn_model.py:3205`, `_metrics.py:145-166`) | tiny MLP 32→64→4, 256 steps of batch 32, 1 thread | 7.18 ms/step vs raw PyTorch loop 0.64 ms/step (≈11x) | cProfile: `classification_edp` 4.64 s of `default_train_step` 5.20 s cumulative (≈89%), almost all of it in sklearn `accuracy/f1/recall/precision_score` with param validation and `check_array` (`nn/params/nn_evaluation_data_point.py:169-173`) | `python ../bench_train.py` |
| sklearn 4-metric call vs NumPy confusion matrix (same inputs, values asserted equal) | batch 32, 4 classes | sklearn 5,512 µs/batch | NumPy `bincount` confusion matrix 33 µs/batch (≈167x) | inline script, see `bench_train.py` session |

- Cause of the causal-mask cost: in cached decoding, each layer builds the full `kv_len × kv_len` additive mask (`torch.zeros`, `torch.triu`, `masked_fill`) and keeps only the trailing `t` rows. With `t = 1`, that is O(T²) work per token per layer for one row — `src/nnx/nn/net/transformer_layers.py:159-169`, `:305-309`.
- The history hash chain runs once per chunk index line and per epoch row, not once per iteration. Per-iteration records are encoded once and hashed as a joined chunk — `src/nnx/history.py:494-526`, `:528-545`.

### Inferences
- **Already native or I/O-bound (a native rewrite gains ≤1.1x):** weight fingerprinting, bundle payload hashing and verification, the bundle safetensors codec (which already matches Rust safetensors), GGUF F16 export (≈70% of its time is the unavoidable cast and write), and tokenization (already Rust).
- **NumPy-bound (a fused native kernel might gain 2 to 4x, but the absolute cost is too small to matter):** temperature calibration fitting runs once per calibrator. About 0.5 s for 200k×10 is not a bottleneck, and the reliability-bin and metric code is vectorized.
- **Genuinely Python-bound, best fixed in Python:**
  - The per-batch sklearn metrics: a NumPy/torch confusion-matrix accumulator would remove most of the 11x step overhead.
  - Mask construction in decode: skip the mask when `t == 1`, or cache it.
  - JSONL record validation: avoid the JSON round trip in `Record.__post_init__`, and stream instead of materializing.
  - None of these needs another language, and each beats what a Rust core could deliver for that path, because the remaining costs are torch dispatch, sklearn validation, or Python object construction that any binding still pays.
- **Generation's non-forward 30%** is torch-op dispatch on tiny tensors plus an O(T) re-decode of the continuation each step for `stop` strings. A Rust sampler would still have to cross the torch boundary each step. Incremental stop matching and fewer tiny ops (or `torch.compile`/CUDA graphs) are the proportionate fixes.

### Gaps
- No GPU measurements. On GPU the Python-overhead share of training and generation is typically larger, since kernels are faster and launch/dispatch costs dominate. That strengthens the case for `torch.compile`/CUDA graphs, not for a Rust core. Not measured here.
- No measurements of data loading and collation for vision or graph datasets. These are torchvision/PyG/DataLoader paths outside NNx's own code. NNx's custom collates (`paradigms/offline_distillation.py:389`, `embeddings/contrastive_trainer.py:91`) were not profiled.
- Contended-machine numbers. A quiet-machine rerun (`bench_*.py` are kept) would tighten the absolute figures.

---

## Q2. The Rust route: tooling (PyO3/maturin/abi3/CI), Rust ML crates, precedents, and the measured prototype

### Takeaway
The Rust/PyO3 toolchain is mature and the precedents are strong (pydantic-core, tokenizers, safetensors, polars, outlines-core, hf_xet). A working abi3 extension took me about 270 lines of Rust and a 58 s release build. On NNx's measured hot paths, though, it gave only 2.1 to 3.1x on the isolated kernels and ≤1.38x end to end. It also exposed byte-for-byte compatibility hazards for digest-bearing code: lone surrogates, big integers, and error types. Precedent projects won because the hot loop moved into Rust in its entirety (validation, parsing, an FSM index). NNx has no comparable loop.

### Cited Findings
**Toolchain in this container (verified)**
- `cargo 1.97.0` and `rustc 1.97.0` were preinstalled. crates.io and PyPI were reachable. `pip install maturin` installed maturin 1.16.0, and `cargo info pyo3` reported pyo3 0.30.1 (rust-version 1.85) — [local commands: `cargo --version; pip install maturin; cargo info pyo3`](file:///tmp/claude-0/-home-user-NNx/11f05a29-8365-5138-9342-787fd28b7c18/scratchpad/research/langs/nnx_native_proto/Cargo.toml).

**Prototype build**
- `maturin build --release -i venv/bin/python` printed "Found pyo3 bindings with abi3-py3.11 support … Finished `release` profile [optimized] target(s) in 58.47s … Built wheel for abi3 Python ≥ 3.11 … nnx_native_proto-0.1.0-cp311-abi3-manylinux_2_34_x86_64.whl". The wheel is 287,637 bytes and the `.so` 603,056 bytes. Configuration: `pyo3 0.30` with `abi3-py311`, `serde_json` with `float_roundtrip`, `sha2`, `ryu`, `lto = true` — [nnx_native_proto/Cargo.toml and src/lib.rs](file:///tmp/claude-0/-home-user-NNx/11f05a29-8365-5138-9342-787fd28b7c18/scratchpad/research/langs/nnx_native_proto/src/lib.rs).
- The `manylinux_2_34` tag came from building on the host's glibc. A release build would need a manylinux2014/_2_28 container or maturin's zig cross-compilation (see the maturin-action finding below).

**Prototype results** (`python ../bench_proto.py`, `../bench_proto2.py`, `../bench_proto3.py`)
- **CPython float `repr` reimplemented from `ryu` digits** (needed for byte-identical `json.dumps` output): 0 mismatches over 1,000,000 random and edge floats, including `1e16`, `1e-5`, `5e-324` and `-0.0`.
- **History journal `_json_line` plus `_chain`** (`history.py:206-212`), reimplemented as `json.dumps(sort_keys, separators=(",",":"), ensure_ascii=True, allow_nan=True)`-compatible output plus the SHA-256 chain:
  - The final digest over 100k rows was identical to Python's. Rows included non-ASCII text, emoji, NaN, `2**70`, `None` and nested lists.
  - Python 794 ms vs Rust 378 ms (2.1x). Rust's remaining cost is walking Python objects through the abi3 API.
- **Strict JSONL parse** (orjson-style: serde_json into Python objects, duplicate-key and NaN refusal): 1,183 to 1,327 ms in NNx's `parse_json` vs 426 to 457 ms in Rust (2.6 to 3.1x).
- **End-to-end `read_records`** (50k records), min of 5 to 7 interleaved runs:

  | Variant | GC on | GC off |
  |---|---|---|
  | Pure Python | 2,300 ms | 1,611 ms |
  | Rust bulk parse + Python `Record.from_state` | 2,916 to 3,008 ms (0.8x, slower) | 1,171 ms (1.38x) |
  | Python parse, bulk-materialized + `from_state` | 2,949 ms | 1,488 ms |

  - Disabling GC alone on the pure-Python path gave 1.43x (2,300 → 1,611 ms).
  - `Record.from_state` on pre-parsed dicts alone took 2,162 ms, so validation, not parsing, is the floor.
- **Semantic divergences the Rust parser introduced** (edge cases in `bench_proto.py`):
  - `{"a": "\ud800"}` (lone surrogate): Python accepts it, serde_json rejects it.
  - `{"a": 123456789012345678901234567890}`: Python returns an exact int; serde_json without `arbitrary_precision` returns the float `1.2345678901234568e+29`. This is a silent data change.
  - Error type: Python raises `BenchmarkError`, the extension raises `ValueError`. These would need explicit mapping.
  - NaN, `1e999`, duplicate keys and trailing garbage were refused by both.

**PyO3 / abi3 / free-threading**
- abi3 "allows their wheels to be used on multiple Python versions, reducing the number of wheels they need to compile, but restricts the functionality they can use". Without abi3, extensions "can only be imported by Python interpreters with the same major version" (ABI) — [PyO3 guide: building and distribution](https://docs.rs/crate/pyo3/0.29.2/source/guide/src/building-and-distribution.md); [PyO3 features](https://docs.rs/crate/pyo3/0.29.1/source/guide/src/features.md).
- "The free-threaded build of CPython cannot load `abi3` wheels but both builds can load `abi3t` wheels" — [PyO3 guide](https://docs.rs/crate/pyo3/0.29.2/source/guide/src/building-and-distribution.md). PEP 803 defines abi3t for CPython 3.15+. The PEP page snapshot says Draft while a forum post reports Steering Council approval, a conflict I could not resolve — [PEP 803](https://peps.python.org/pep-0803/); [discuss thread](https://discuss.python.org/t/pep-803-round-two-abi3t-stable-abi-for-free-threaded-builds/106181).
- The free-threaded build is officially supported (phase II, optional) in Python 3.14 under PEP 779, approved by the Steering Council in June 2025 — [PEP 779](https://peps.python.org/pep-0779/); [SC approval thread](https://discuss.python.org/t/pep-779-criteria-for-supported-status-for-free-threaded-python/84319). NNx's classifiers include 3.14 (`pyproject.toml:70-74`).
- PyO3's performance guide notes that Rust tuples can use `vectorcall` while `Bound<PyTuple>` uses `tp_call`. Call conventions matter for per-call overhead — [PyO3 performance guide](https://docs.rs/crate/pyo3/latest/source/guide/src/performance.md).
- maturin-action builds with "built-in cross-compilation support", handles manylinux via a `manylinux:` option, and `maturin generate-ci github` generates a workflow. cibuildwheel covers the same manylinux/musllinux/macOS/Windows matrix — [maturin-action](https://github.com/pyo3/maturin-action); [maturin distribution docs](https://maturin.rs/distribution); [cibuildwheel](https://github.com/pypa/cibuildwheel).

**Precedents: what they gained and what it cost**
- **Pydantic v2 (pydantic-core in Rust):**
  - The maintainers' benchmarks say v2 is "between 4x and 50x faster than pydantic V1.9.1", about 17x on a model with common fields — [Pydantic V2 plan](https://docs.pydantic.dev/2.0/blog/pydantic-v2).
  - The architecture splits the work: Python builds a core schema and Rust executes it — [Pydantic architecture](https://docs.pydantic.dev/dev/architecture).
  - Independent analysis cautions that the gains are "only realized if you use Pydantic in a way that actually leverages this highly optimized core" — [dev.to analysis](https://dev.to/donovandicks/investigating-pydantic-v2s-bold-performance-claims-4aph).
- **outlines-core (Rust):**
  - It cites "2x improvement in index compilation" over the previous Numba path, safety and reliability, and portability: bindings so TGI's Rust server can "avoid having to call Python code" — [HF blog: outlines-core 0.1.0](https://huggingface.co/blog/outlines-core); [dottxt announcement](https://dottxt.ai/announcements/hugging-face-outlines-outlines-core-0-1-0-structured-generation-in-rust-and-python).
  - vLLM caches `outlines_core.Index` objects with Rust serde serialization instead of pickle — [vLLM docs](https://docs.vllm.ai/en/latest/api/vllm/v1/structured_output/utils/).
- **safetensors (Rust):**
  - The format prevents code execution on load. A 2023 Trail of Bits audit was commissioned by HF, EleutherAI and Stability AI — [HF blog: safetensors audit](https://huggingface.co/blog/safetensors-security-audit); [Trail of Bits report](https://www.trailofbits.com/documents/2023-03-eleutherai-huggingface-safetensors-securityreview%20(2).pdf).
  - The README says "No format is really zero-copy in ML" — [safetensors README](https://raw.githubusercontent.com/huggingface/safetensors/main/README.md).
  - The audit found that readers could parse one crafted file as two different models, a cross-implementation divergence hazard — [Trail of Bits report](https://www.trailofbits.com/documents/2023-03-eleutherai-huggingface-safetensors-securityreview%20(2).pdf).
- **hf_transfer → hf_xet:** huggingface_hub v1.0 removed the optional Rust `hf_transfer`, and `HF_HUB_ENABLE_HF_TRANSFER` is now ignored. The Rust `hf_xet` is the default transfer package — [huggingface_hub migration guide](https://huggingface.co/docs/huggingface_hub/main/en/concepts/migration); [huggingface_hub v1.0 blog](https://huggingface.co/blog/huggingface-hub-v1). A GitHub issue reported that the deprecation warning was not emitted — [issue #4219](https://github.com/huggingface/huggingface_hub/issues/4219).
- **Polars:**
  - The Python bindings live in a separate `py-polars` crate. The README warns that the fastest binary build has "extreme compile times" — [Polars README](https://raw.githubusercontent.com/pola-rs/polars/main/README.md).
  - The `polars-runtime-64` macOS wheels are about 45 to 50 MiB — [CERN PyPI mirror listing](https://simple-repository.app.cern.ch/project/polars-runtime-64).
- **tokenizers bindings beyond Python:** third parties report HF's official Node bindings have "limited support for Node versions and architectures". HF now also ships a pure-JS `@huggingface/tokenizers` — [anush008/tokenizers fork listing](https://awesome.ecosyste.ms/projects/github.com%2Fanush008%2Ftokenizers); [huggingface/tokenizers.js](https://github.com/huggingface/tokenizers.js).
- **Rust's share of native code on PyPI:** a core developer at the 2025 Language Summit estimated that "between ¼ and ⅓ of all native code being uploaded to PyPI for new projects uses Rust" — [PSF blog: Language Summit 2025](https://pyfound.blogspot.com/2025/06/python-language-summit-2025-what-do-core-developers-want-from-rust.html). A survey figure puts Rust's share among binary-extension languages at 27% rising to 33% — [heise](https://heise.de/-10560471).

**Rust ML crates relevant to consuming NNx artifacts**
- Candle (HF): candle-core 0.10.2. It supports CUDA/Metal/WASM, loads safetensors, npz, ggml/GGUF and PyTorch files, and was built for lightweight serverless inference — [docs.rs candle-core](https://docs.rs/crate/candle-core); [The New Stack](https://thenewstack.io/candle-a-new-machine-learning-framework-for-rust/).
- Burn: 0.21.0 on 2026-05-07 ("up to 8× lower framework overhead", the burn-flex CPU backend for WASM and embedded). docs.rs for 0.22.1 says "the LibTorch backend is deprecated as of 0.22.0". I could not confirm the 0.22 release dates — [burn.dev blog](https://burn.dev/blog); [docs.rs burn 0.22.1](https://docs.rs/crate/burn/0.22.1).
- tch-rs: 0.26.0 requires libtorch v2.13.0, and torch-sys 0.26.0 is dated 2026-08-23. It tracks one libtorch version at a time — [docs.rs tch](https://docs.rs/crate/tch/latest); [docs.rs torch-sys 0.26.0](https://docs.rs/crate/torch-sys/0.26.0).
- ort (ONNX Runtime for Rust): still 2.0.0-rc.13/rc.14, with no stable 2.0. rc.13 wraps ONNX Runtime 1.28 — [docs.rs ort 2.0.0-rc.13](https://docs.rs/crate/ort/2.0.0-rc.13/source/README.md); [ort releases](https://github.com/pykeio/ort/releases).

### Inferences
- **Amdahl's law sets NNx's ceiling.** The prototype's 2 to 3x on the kernels it replaced becomes ≤1.4x on the user-visible operation. Matching the precedents' gains would require moving `Record` validation, frozen-mapping construction and error messages into Rust too, i.e. re-homing domain logic that changes often (NNx's contributor rules make every on-disk format and digest a compatibility contract: `CONTRIBUTING.md:67-70`, `:292-297`).
- **Fixing GC and validation in Python is cheaper and gives the same speedup.** `gc.disable`/`gc.freeze` around bulk loads, or streaming without materialization, equalled the Rust parser's end-to-end gain (1.43x vs 1.38x). Without GC handling, the naive Rust bolt-on made things slower.
- **Byte-exactness is the dominant risk.** Every NNx digest (`sha256:` artifact ids, provenance fingerprints, history chains) hashes CPython `json.dumps` output (`_config.py:110-115`, `history.py:206-212`). A Rust path must reproduce float `repr`, `ensure_ascii` escaping, key ordering and big ints exactly, forever, and must keep surrogate and big-int behaviour from drifting. The prototype shows this is achievable (0 mismatches on 1M floats). It also showed that convenient defaults (serde_json without `float_roundtrip`/`arbitrary_precision`) silently diverge. A native path therefore needs a pure-Python reference plus differential fuzzing in CI.
- **abi3 does not cover free-threaded 3.14t.** It keeps the wheel count low (one per platform) for CPython 3.11 to 3.14, but a compiled NNx would need extra per-version `cp314t` wheels until abi3t (3.15+) is usable.

### Gaps
- I could not reach github.com, docs.pytorch.org, huggingface.co or dev-discuss.pytorch.org with WebFetch (DNS refused in this session), so precedent "costs" rely on search snippets. I found no published post-mortem quantifying pydantic-core's or polars' contributor/CI burden. The FOSDEM 2023 talk on Pydantic's Rust disadvantages could not be read.
- No measured abi3 vs version-specific wheel overhead (the PyO3 docs give none). I did not build a non-abi3 variant.
- GGUF reading: NNx has no GGUF reader (`interop/gguf/` holds only a writer and name map), so there was nothing to benchmark there.

---

## Q3. The C++ route: LibTorch, TorchScript status, torch.export plus AOTInductor (.pt2), ExecuTorch, and pybind11/nanobind

### Takeaway
For C++ consumers, PyTorch itself now provides the runtime: `torch.export`, then AOTInductor `.pt2` packages loaded by `AOTIModelPackageLoader` on servers, and ExecuTorch (GA 1.0, October 2025) on mobile and edge. TorchScript is marked deprecated. NNx's job under meaning (2) is therefore to emit and conformance-test those artifacts, not to write C++. A C++ core for meaning (1) has the same Amdahl ceiling as Rust, with a weaker packaging and safety story.

### Cited Findings
- The PyTorch 2.9/2.10 TorchScript reference pages carry the warning "TorchScript is deprecated, please use torch.export instead". The tutorial says it is "no longer in active development". Maintainers on the forum say it "will be supported for the foreseeable future" without active development — [PyTorch 2.9 jit docs](https://docs.pytorch.org/docs/2.9/jit.html); [Intro to TorchScript tutorial](https://docs.pytorch.org/tutorials/_sources/beginner/Intro_to_TorchScript_tutorial.rst.txt); [forum: Future of TorchScript](https://discuss.pytorch.org/t/future-of-torchscript/173470).
- AOTInductor workflow: `torch.export`, then `aoti_compile_and_package` into a `.pt2`, loaded in C++ with `torch::inductor::AOTIModelPackageLoader loader("model.pt2")` — [PyTorch docs: AOTInductor (main)](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_aot_inductor.html). The 2.9 docs said AOTInductor was "in prototype status and are subject to backwards compatibility breaking changes" — [PyTorch 2.9 AOTI docs source](https://docs.pytorch.org/docs/2.9/_sources/torch.compiler_aot_inductor.md.txt). A 2.15 docs page exists ([2.15 AOTI](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_aot_inductor.html)), but I could not fetch it to check whether the prototype label is gone.
- A TorchSharp issue states that files from `torch.export.save()` "are Python-only and cannot be loaded in C++". That is consistent with AOTI `.pt2` packages, not plain ExportedProgram files, being the C++-loadable artifact — [TorchSharp #1498](https://github.com/dotnet/TorchSharp/issues/1498).
- ExecuTorch 1.0 reached GA on 2025-10-22 ("official transition out of beta"), with broader CPU/GPU/NPU support, a production-quality Arm Ethos-U backend and Qualcomm Hexagon NPU access. PyPI lists 1.0.1 — [PyTorch blog: Introducing ExecuTorch 1.0](https://pytorch.org/blog/introducing-executorch-1-0/); [Arm newsroom](https://newsroom.arm.com/news/executorch-1-0); [Qualcomm blog](https://www.qualcomm.com/developer/blog/2025/10/bringing-edge-ai-performance-to-pytorch-developers-with-executorch-1-0); [PyPI release mirror](https://newreleases.io/project/pypi/executorch/release/1.0.0).
- NNx's ONNX export supports both the legacy TorchScript exporter and the `torch.export`-based (dynamo) exporter (`src/nnx/nn/nn_model.py:4359-4510`). Its executed-parity conformance profiles cover only `FeedFwdNN` 4-8-2 on the ONNX Runtime CPU provider. "Everything else — other architectures, quantized exports, Netron files, GGUF / Ollama artifacts — stays structural or container-only" — `src/nnx/export_conformance.py:1-40`.
- NNx has no `.pt2`/AOTInductor or ExecuTorch export. `grep` for `aoti_compile`/`.pt2` in `src/nnx` found nothing; only `torch.onnx.export` paths exist — [local grep](file:///tmp/claude-0/-home-user-NNx/11f05a29-8365-5138-9342-787fd28b7c18/scratchpad/nnx-develop/src/nnx).

### Inferences
- The highest-leverage C++ move is a `to_pt2()`/AOTInductor export with an executed-parity conformance profile (loading the `.pt2` back through `torch._inductor.aoti_load_package` in Python as a proxy, plus optionally a tiny C++ smoke test), mirroring `export_conformance.py`.
- ExecuTorch export is a later, optional step for edge users. Both reuse PyTorch's runtimes, so NNx maintains no C++.
- pybind11/nanobind would only matter for meaning (1). Given Q1, there is no hot path that justifies them, and Rust/PyO3 has the stronger packaging story (maturin, abi3).

### Gaps
- Whether AOTInductor and `.pt2` package loading are still labelled prototype in PyTorch 2.14/2.15, and what cross-version compatibility guarantee `.pt2` carries, could not be verified (docs.pytorch.org unreachable).
- No current sources retrieved on nanobind vs pybind11 (status, stable-ABI support). Not needed for the verdict.

---

## Q4. Other languages: Mojo/MAX, Julia, JavaScript/TypeScript, Go, Swift, Java/Kotlin, C#. Who needs NNx-like functionality, and is there demand evidence?

### Takeaway
I found no evidence of demand for NNx's training/evaluation API outside Python. Python leads AI-assisted development, and the non-Python ML ecosystems are inference consumers that already standardize on ONNX Runtime, LibTorch/ExecuTorch, GGUF or their own native stacks (MLX Swift, Lux.jl, DJL, TorchSharp). The plausible non-Python users of NNx are consumers of its artifacts: TypeScript (browser/Node), Rust, C++, and C#/Java via ONNX Runtime.

### Cited Findings
- Stack Overflow 2026 survey (16th edition, run June to August 2026, about 30.9k responses, published 2026-10-06):
  - JavaScript was the most used language at 62%.
  - Among languages used with AI coding assistants/agents, Python led at 39%.
  - Rust rose to 12th most used.

  These figures come via secondary coverage — [Stack Overflow blog](https://stackoverflow.blog/2026/10/06/the-results-of-the-2026-developer-survey-are-here/); [TechRepublic](https://www.techrepublic.com/article/news-stack-overflow-2026-javascript-rust-python/).
- **Mojo:**
  - Reached 1.0 on 2026-08-11 (Modular 26.5) — [Modular: Mojo 1.0](https://modular.com/blog/modular-26-5-mojo-1-0-is-here).
  - Was made "fully open source under the Apache 2.0 license" on 2026-08-18 — [Modular: Mojo open source](https://modular.com/blog/mojo-open-source); [Simon Willison](https://simonwillison.net/2026/aug/18/mojo-is-now-open-source).
  - Reviews say it is "not a drop-in replacement for Python" — [InfoWorld: first look at Mojo 1.0](https://www.infoworld.com/article/4173158/first-look-at-mojo-1-0.html).
  - Python–Mojo interop was still listed as a priority area in June 2026 — [Modverse 55](https://modular.com/blog/modverse-55-mojo-1-0-beta-community-mojo-libraries-and-real-time-patient-conversations-powered-by-max).
  - Modular was acquired by Qualcomm in 2026. I did not verify the date against a primary source — [Phoronix](https://phoronix.com/news/Modular-Mojo-Open-Source).
- **JavaScript/TypeScript:**
  - Hugging Face's transformers.js v4 preview (2026-02-09) brought a C++ WebGPU runtime built with the ONNX Runtime team, and releases continued through 4.2 and 4.3 — [HF blog: Transformers.js v4](https://huggingface.co/blog/transformersjs-v4); [transformers.js releases](https://github.com/huggingface/transformers.js/releases).
  - It consumes ONNX models; it does not train them.
- **Swift:** Hugging Face's swift-transformers reached 1.0 — [HF blog](https://huggingface.co/blog/swift-transformers). MLX Swift tracks MLX core versions (mlx 0.32.x on PyPI) — [Swift Package Registry: mlx](https://swiftpackageregistry.com/ml-explore/mlx); [PyPI mlx](https://pypi.org/project/mlx); [swift.org: MLX Swift](https://swift.org/blog/mlx-swift/).
- **Java:** DJL's newest confirmed version is 0.35.0 (2025-10-21) — [Maven: ai.djl api 0.35.0](https://mvnrepository.com/artifact/ai.djl/api/0.35.0). Azul's 2026 survey (a single vendor) says 62% of respondents use Java for AI development, with DJL the second most used Java AI library — [InfoWorld on Azul report](https://www.infoworld.com/article/4130436/java-use-in-ai-development-continues-to-grow-azul-report.html).
- **C#:** TorchSharp 0.107.0 bundles LibTorch 2.10.0 (updated 2026-05-07) — [NuGet TorchSharp](https://packages.nuget.org/packages/TorchSharp). Its LibTorch packages list 2 maintainers — [ecosyste.ms nuget keyword](https://packages.ecosyste.ms/registries/nuget.org/keywords/torchsharp).
- **Julia:** Lux.jl takes a "Reactant-first approach" — [Lux docs](https://lux.csail.mit.edu/stable/introduction/overview). A 2026-10-22 forum post reports "Replacing PyTorch with Julia and Reactant: One Year In". This is forum evidence, not adoption data — [Julia Discourse](https://discourse.julialang.org/t/blog-replacing-pytorch-with-julia-and-reactant-one-year-in/140158).
- **ONNX Runtime** offers APIs for C, C++, C#, Python, Java and JavaScript. This is how scikit-learn models reach other languages (via sklearn-onnx) — [ONNX Runtime: traditional ML](https://onnxruntime.ai/docs/tutorials/traditional-ml.html); [sklearn-onnx](https://onnx.ai/sklearn-onnx).

### Inferences
- Go: I found no Go ML ecosystem evidence worth citing (no search hits for a Go library comparable to NNx). Go consumers would use ONNX Runtime C bindings or a GGUF runtime. Rank: lowest priority.
- Mojo: Mojo 1.0's open-sourcing (2026-08) is too recent, and its interop story too immature, to bet NNx internals on. Revisit in 2027 only if a measured NumPy-bound kernel matters.
- Language priority for meaning (2), by evidence of real consumers and runtime availability:
  - TypeScript (browser/Node; ONNX Runtime Web, transformers.js).
  - Rust (ort/candle/safetensors crates; Rust inference servers).
  - C++ (AOTInductor/ExecuTorch; no NNx code needed).
  - C#/Java via ONNX Runtime (spec only).
  - Swift via Core ML/MLX (out of scope unless requested).

### Gaps
- No NNx-specific demand evidence: no download-by-language statistics, and the issue tracker was not reachable (github.com blocked). The coordinator should check NNx issues/discussions for requests for non-Python use before committing.
- No hits for Go ML libraries or Kotlin-specific ML in 2025–2026. JetBrains ecosystem survey data on ML language use was not retrieved.

---

## Q5. What do comparable Python ML libraries do about other languages?

### Takeaway
The pattern among Python ML libraries is not to port the training API. Interoperability goes through exchange formats and runtimes (ONNX, safetensors, GGUF, torch.export), plus separately staffed inference-side ports where the organization is large enough (Hugging Face: transformers.js, swift-transformers, candle). The failed full-front-end attempt (Swift for TensorFlow) and the patchy Node bindings for `tokenizers` show the cost of maintaining a second front end.

### Cited Findings
- Swift for TensorFlow was archived in February 2021 ("now in archive mode and will not receive further updates"). Its differentiable-programming work continued in the Swift compiler — [tensorflow/swift](https://github.com/tensorflow/swift); [InfoWorld](https://www.infoworld.com/article/3608151/swift-for-tensorflow-project-shuts-down.html).
- scikit-learn's cross-language path is conversion to ONNX via sklearn-onnx, then ONNX Runtime in other languages. sklearn-onnx "only converts models from scikit-learn", and some pipelines don't convert — [sklearn-onnx](https://onnx.ai/sklearn-onnx); [ONNX Runtime: traditional ML](https://onnxruntime.ai/docs/tutorials/traditional-ml.html).
- Hugging Face keeps its JS port (transformers.js) and Swift library (swift-transformers 1.0) as separate projects with their own releases, and implements a Rust core (tokenizers, safetensors, candle, outlines-core, hf_xet) only where the logic is stable and performance- or safety-critical — [transformers.js v4](https://huggingface.co/blog/transformersjs-v4); [swift-transformers 1.0](https://huggingface.co/blog/swift-transformers); [outlines-core](https://huggingface.co/blog/outlines-core); [hf_xet in huggingface_hub v1.0](https://huggingface.co/blog/huggingface-hub-v1).
- Third parties describe HF's official Node bindings for tokenizers as having limited Node-version and architecture support, and community napi-rs forks fill the gap — [anush008/tokenizers](https://awesome.ecosyste.ms/projects/github.com%2Fanush008%2Ftokenizers).
- Pydantic moved its core to Rust but kept the user-facing API in Python. The Python layer builds schemas that Rust executes — [Pydantic architecture](https://docs.pydantic.dev/dev/architecture).

### Inferences
- PyTorch Lightning, Keras 3 and the JAX training libraries (Flax/Optax) appear to have no maintained non-Python front ends; their cross-language story is the underlying framework's export (TorchScript/torch.export, TF SavedModel/TF.js, StableHLO). I did not verify this with sources this session (see Gaps). If it is accurate, NNx would be an outlier if it attempted meaning (3).
- The HF pattern fits NNx's scale only in miniature: a stable, versioned artifact spec plus a tiny reader, not a second framework.

### Gaps
- No 2025–2026 sources retrieved on Lightning, Keras 3 or JAX non-Python front ends (or their absence). The TensorFlow Java and Keras.js status searches returned nothing usable.

---

## Q6. The cost model for NNx specifically: packaging, CI matrix, release process, contributor onboarding, and the supported-platform promise

### Takeaway
NNx today ships one reproducible pure-Python wheel from a Linux-only CI matrix (Python 3.11 to 3.14) plus a self-hosted macOS arm64 MPS lane, with no Windows lane. Any compiled component would multiply release artifacts by roughly 6 to 10x. It would force new platform lanes (Windows, aarch64, musl, free-threaded), complicate the reproducible-build check, add a Rust toolchain to contributor setup, and widen the supply chain. Meaning (2) adds none of this to the main package, because readers and specs live in separate packages or repos.

### Cited Findings
- Build: `setuptools==84.2.1` build backend, `[tool.setuptools.packages.find] where = ["src"]`, and only `py.typed` as package data — `pyproject.toml:1-4`, `:212-220`.
- CI: `lint-and-test` runs on `ubuntu-26.04` across Python `["3.11", "3.12", "3.13", "3.14"]` — `.github/workflows/ci.yml:24-35`. It is followed by feature-composition, ONNX export-conformance and installed-profile jobs, all on `ubuntu-26.04` (`ci.yml:118-119`, `:166-167`, `:259-260`). The MPS lanes run on `[self-hosted, macos, arm64]` (`.github/workflows/mps.yml:30`, `:99`). No workflow references Windows (`grep windows .github/workflows/*.yml` matched nothing beyond the macOS lines).
- Release: the job builds sdist and wheel twice (`uv build … --out-dir dist-a` / `dist-b`) to check reproducibility, runs `twine check`, then smoke-tests in clean environments — `.github/workflows/release.yml:122-125`, `:213-235`.
- Contributor setup is `pip install -r requirements-tools.txt` then `uv sync --all-extras --frozen` (plus Cairo for diagrams). The contract stresses fast CPU tests, strict back-compat of `runs/<id>/` artifacts and `run.id` hashes, and "Changes that break on-disk format compatibility without a versioned reader" are not merged — `CONTRIBUTING.md:5-30`, `:65-70`, `:292-297`.
- Core dependencies are kept minimal by rule ("Dependencies added to `[project.dependencies]` … when they could go under `[project.optional-dependencies]`" will not be merged) — `CONTRIBUTING.md:297`.
- Prototype build cost: 58.47 s release compile for about 270 lines of Rust with LTO, on 4 contended vCPUs — [local maturin output](file:///tmp/claude-0/-home-user-NNx/11f05a29-8365-5138-9342-787fd28b7c18/scratchpad/research/langs/nnx_native_proto/target/wheels/).
- Wheel and size scale in a mature Rust-core library: polars-runtime-64 macOS wheels are about 45 to 50 MiB — [CERN PyPI mirror](https://simple-repository.app.cern.ch/project/polars-runtime-64).

### Inferences
**Release artifacts with a compiled core (estimate)**
- abi3-py311 wheels for: manylinux x86_64 and aarch64, musllinux x86_64 (optional), macOS arm64 and x86_64 (or universal2), Windows x64 (plus arm64). That is about 6 to 7 wheels.
- Plus free-threaded `cp314t` wheels per platform (abi3 cannot load on free-threaded builds) until abi3t (3.15+).
- Plus an sdist that requires a Rust toolchain on unsupported platforms.
- So about 1 wheel becomes about 10 to 14 artifacts, each needing a smoke-test lane. The reproducible-build check (`release.yml:213-219`) would need per-platform reproducibility, which is much harder for native code.

**CI cost (estimate)**
- New Windows and aarch64 lanes, Rust caching, and `cargo clippy`/`cargo test`/`cargo deny` jobs.
- A differential-fuzz job comparing native and Python outputs byte for byte, because of the digest contracts.
- Plausibly CI wall time ×2 to ×3 and a materially longer release pipeline.

**Contributors (estimate)**
- A Rust toolchain plus `maturin develop` for every edit touching native code.
- Two languages to review, and a smaller reviewer pool.
- Since most NNx changes touch domain semantics (validation, formats), splitting that logic across languages raises the cost of every future format change.

**Platform promise**
- Today NNx can claim "wherever torch installs" because it is pure Python.
- A mandatory native core narrows that to the wheel matrix it builds.
- An optional accelerator (`thekaveh-nnx[native]` with a pure-Python fallback) avoids narrowing the promise, but doubles the code paths that must stay equivalent.

**Meaning (2) costs live outside the core package**
- JSON Schemas plus golden test vectors in the repo (pure data; cheap).
- Optional reader packages (an npm package, a crate) with their own small CI.
- New conformance profiles (ONNX for more architectures, `.pt2`) in the existing Python CI.

### Gaps
- No measured CI-minute numbers for NNx's current pipeline; GitHub Actions history was not reachable.
- I did not test cross-compiling the prototype to macOS or Windows targets.

---

## Q7. Verdict per meaning, recommended languages and order, and a phased plan

### Takeaway
- **(1) Native internals: not recommended now (low benefit, high fixed cost).** No measured NNx path is both Python-bound and unfixable in Python, and the Rust prototype's end-to-end gain (≤1.38x) equals a one-line GC change.
- **(2) Artifact consumers: recommended, as specs, conformance profiles and tiny readers, not ports.** Order: (a) PyTorch-native `.pt2`/AOTInductor plus broader ONNX executed parity, (b) a versioned JSON Schema with golden vectors for calibrators, abstention policies, decision records and bundle manifests, (c) on demand, a TypeScript and then a Rust reference reader/policy runtime.
- **(3) Full ports: not viable for a project of NNx's size**, and no demand evidence was found.

### Cited Findings
- NNx's portable artifacts are already language-neutral data:
  - Bundles are `bundle.json` plus `state.json` plus standard `model.safetensors`/`training.safetensors` plus `calibrator-<n>.json`, readable "without unpickling anything", with typed JSON encodings (`$tuple`, `$intdict`, `$float`, `$tensor`) — `src/nnx/bundles.py:1-50`.
  - Abstention policies are "pure functions over categorical probabilities" with precise semantics: float64 scoring from logits, tie-breaking by label order, and acceptance "at or above" the threshold — `src/nnx/abstention.py:1-30`.
  - Calibrators are `JsonArtifact`s with canonical-JSON `sha256:` digests — `src/nnx/_artifacts.py:165-195`, `src/nnx/calibration.py:555`.
- GGUF output uses a custom architecture that stock llama.cpp runtimes do not run (`src/nnx/interop/gguf/writer.py:4-6`), so GGUF is not a turnkey cross-language path for NNx transformers today.
- ONNX executed parity is claimed only for `FeedFwdNN` 4-8-2 on the ONNX Runtime CPU provider — `src/nnx/export_conformance.py:31-40`.
- PyTorch's supported non-Python deployment paths are AOTInductor `.pt2` (C++) and ExecuTorch 1.0 (edge). TorchScript is deprecated — [AOTInductor docs](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_aot_inductor.html); [ExecuTorch 1.0](https://pytorch.org/blog/introducing-executorch-1-0/); [TorchScript 2.9 docs](https://docs.pytorch.org/docs/2.9/jit.html).
- ONNX Runtime covers C, C++, C#, Python, Java and JavaScript consumers — [ONNX Runtime traditional ML](https://onnxruntime.ai/docs/tutorials/traditional-ml.html).
- Measured comparisons from Q1/Q2:
  - Pure-Python `gc.disable` gives 1.43x on `read_records`, against 1.38x for the Rust parser with GC off.
  - Replacing the per-batch sklearn metrics with NumPy gives about 167x on that call, and that call is about 89% of the tiny-model training step.
  - [local measurements: `bench_proto3.py`, `bench_train.py`](file:///tmp/claude-0/-home-user-NNx/11f05a29-8365-5138-9342-787fd28b7c18/scratchpad/research/langs/)

### Inferences
**Phased plan**
- **Phase 0 (now; Python only; 1 to 2 weeks).** Fix the measured hot spots, and add `pytest-benchmark`/`asv` microbenchmarks for these paths so any future native proposal has a baseline:
  - Per-batch metrics: replace sklearn with a NumPy/torch confusion-matrix accumulator, keeping sklearn as the reference in tests (`nn_evaluation_data_point.py:169-173`, `_metrics.py:145-166`).
  - Decoding: skip or cache the causal mask when decoding one token (`transformer_layers.py:305-309`), and make stop-string matching incremental (`generative_nn_model.py:384-388`, `:411-413`).
  - Records: stream records and drop the JSON round trip in `Record.__post_init__` (`decisions/benchmark.py:514-516`), and consider `gc.freeze()` around bulk loads.
- **Phase 1 (meaning 2, PyTorch-native targets; 2 to 4 weeks).**
  - Add `NNModel.to_pt2()` (`torch.export` then `aoti_compile_and_package`) and extend `export_conformance` profiles to executed parity for `TransformerNN`/`ConvNN` under ONNX and `.pt2`. Optionally add an ExecuTorch profile.
  - Document C++/C#/Java/JS consumption through ONNX Runtime and `AOTIModelPackageLoader`.
  - No new language code in the NNx repo.
- **Phase 2 (meaning 2, artifact spec; 2 to 3 weeks).**
  - Publish versioned JSON Schemas for the bundle manifest/`state.json` encodings, `TemperatureCalibrator`, `AbstentionPolicy` and decision records.
  - Ship golden test vectors: inputs, expected probabilities, decisions and `sha256:` digests, including float-repr and Unicode edge cases.
  - This is the language-neutral contract any port must pass.
- **Phase 3 (meaning 2, demand-gated; about 500 lines each).**
  - If users ask, add a TypeScript package (apply calibrator plus abstention to logits from ONNX Runtime Web or transformers.js; read bundle manifests), then a Rust crate (safetensors plus serde, ort for graphs).
  - Each lives in its own package with its own CI and is validated against the Phase 2 vectors.
- **Phase 4 (meaning 1, conditional).** Only if a profiled real workload shows a Python-bound NNx path above about 20% of wall time after Phase 0:
  - Build an optional `nnx-native` accelerator in Rust (PyO3 abi3-py311 plus `cp314t` wheels via maturin-action), with the pure-Python implementation as source of truth, automatic fallback, and byte-exact differential fuzzing in CI.
  - Prefer Rust over C++ (pybind11/nanobind), given PyO3/maturin maturity and the precedent of 25 to 33% of new native PyPI code being Rust.
  - Do not choose Mojo until its Python interop matures.
- **Never (meaning 3):** full ports of the training API. Revisit only with demonstrated demand and a dedicated maintainer, as HF does for transformers.js.

**Language recommendation**
- For meaning (2): TypeScript first, then Rust; C++/C#/Java via PyTorch/ONNX runtimes and specs only.
- For meaning (1): Rust, deferred.
- For meaning (3): none.

**Key risks if NNx went native anyway**
- Silent digest drift: the prototype showed big-int and lone-surrogate divergences under default serde settings.
- A narrower platform promise, a 10x or larger artifact count, and contributor attrition.
- Speedups that disappear end to end (shown by the measured 0.8x naive bolt-on).

### Gaps
- No user-demand data for non-Python consumption of NNx; the issue tracker and PyPI download data were unreachable. This is the deciding input for Phase 3.
- The effort estimates (weeks, ~500 lines) are my judgement from the prototype and the code size of the relevant modules (`abstention.py` 1,496 lines, `calibration.py` 1,377 lines, of which the apply-time math is a small fraction). They are not measured.
- AOTInductor stability and `.pt2` cross-version compatibility in torch 2.14/2.15 were unverified (docs unreachable). Phase 1 should start by confirming them.
