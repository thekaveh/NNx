# Specialized and infrastructure ML libraries (late 2026) compared with NNx

Scope: inference runtimes and export, quantization, tracking and reproducibility, HPO, domain libraries, evaluation, uncertainty and decisions, interpretability, data. NNx side read from a read-only checkout of `develop` at `5235014f` (version 0.5.0, `pyproject.toml:21`). NNx paths below are repository-relative (`src/nnx/...`, `docs/...`).

Method and evidence conventions:
- **PyPI facts** (latest version, upload dates, release counts, licence classifiers) come from the PyPI JSON API (`https://pypi.org/pypi/<name>/json`), fetched on 2026-12-03. They are cited as the project's PyPI page. "Releases 2025/2026" counts distinct versions whose first file was uploaded in that year. It includes pre-releases and nightlies, so it overstates cadence for `compressed-tensors`, `llmcompressor`, `huggingface-hub`, `sae-lens`, `aim` (dev builds) and `tensorrt-llm` (release candidates).
- **Source-verified facts** come from downloading the package (wheel or sdist) and reading it with `grep` or `unzip`, never importing it. They are cited by the artifact's files.pythonhosted.org URL plus the path inside the archive.
- **Web facts** come from WebSearch result pages. Third-party mirrors (newreleases.io, aggregators) are flagged as such.
- Blocked in this session: pypistats.org, packages.ecosyste.ms, docs.pytorch.org (WebFetch), preferred.jp, github.com, and the `bq`/`gcloud` CLIs (denied by the permission classifier). As a result, download and star counts are mostly missing (see Gaps).
- Scores: ✅ strong / ◐ partial / ✗ absent. Each one rates NNx's own coverage of the capability the library provides, on the named rubric dimension.

---

## 1. Library landscape: current version, cadence, adoption, licence and NNx-relevant features

### Takeaway
Most libraries in scope are healthy, with monthly-or-faster releases in 2026. Several have stalled or died and should be dropped from consideration: AutoGPTQ (last release March 2024, superseded by GPTQModel), DGL (no PyPI release since May 2024), torchdata (no release since February 2025; DataPipes removed), Mosaic `streaming` (no release since July 2025), WebDataset (no 2026 release), optimum-quanto (no release since March 2025), HQQ, TorchCP and Aim (no 2026 releases). The 2026 centre of gravity for serving is the **Hugging Face checkpoint layout** (`config.json` + safetensors), which vLLM 0.34, SGLang 1.0, TensorRT-LLM, MLX-LM, lm-eval and optimum-executorch all consume. NNx does not write that layout for its language model.

### Cited Findings

#### 1a. Inference runtimes and export

| Library | Latest (date) | Releases 2025 / 2026 | Licence | Relevant to NNx |
|---|---|---|---|---|
| ONNX Runtime | 1.32.0 (2026-11-13) | 7 / 14 | MIT | NNx's only executed-parity runtime |
| onnx | 1.23.2 (2026-10-06) | 7 / 14 | Apache-2.0 | export checker |
| TensorRT | 11.5.0.63 (2026-11-17) | 13 / 9 | Proprietary (PyPI classifier) | NVIDIA-only engine |
| TensorRT-LLM | 1.3.0 (2026-11-20); 1.4.0rc5 (2026-12-01) | 49 / 44 | "NVIDIA Software License Agreement, Apache…" (PyPI) | consumes HF checkpoints |
| ExecuTorch | 1.6.0 (2026-11-04) | 5 / 8 | BSD-3-Clause | edge `.pte` export |
| torch (export, AOTInductor) | 2.15.0 (2026-10-28) | 6 / 8 | PyPI `license_expression`: "Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib" (bundled components) | `torch.export`, `.pt2` |
| llama-cpp-python (llama.cpp) | 0.3.38 (2026-11-23) | 11 / 22 | MIT | GGUF runtime |
| gguf (Python writer) | 0.19.0 (2026-05-06) | 6 / 2 | MIT | NNx already depends on it |
| vLLM | 0.34.0 (2026-11-16) | 24 / 31 | Apache-2.0 | LLM serving |
| SGLang | 1.0.0 (2026-12-01) | 71 / 24 | Apache-2.0 | LLM serving |
| MLX / mlx-lm | 0.32.5 (2026-11-25) / 0.32.2 (2026-10-16) | 17 / 13 and 36 / 12 | MIT | Apple-silicon runtime |
| OpenVINO | 2026.5.0 (2026-11-30) | 6 / 9 | Apache-2.0 | Intel runtime (added) |
| coremltools | 9.0 (2025-11-10) | 4 / 1 | BSD | Apple Core ML (added) |
| optimum / optimum-executorch / optimum-onnx | 2.3.1 (2026-12-02) / 1.1.0 (2026-02-10) / 0.1.0 (2025-12-23) | — | Apache-2.0 | HF to ONNX and ExecuTorch bridges (added) |

Sources: PyPI pages for each project ([onnxruntime](https://pypi.org/project/onnxruntime/), [onnx](https://pypi.org/project/onnx/), [tensorrt](https://pypi.org/project/tensorrt/), [tensorrt-llm](https://pypi.org/project/tensorrt-llm/), [executorch](https://pypi.org/project/executorch/), [torch](https://pypi.org/project/torch/), [llama-cpp-python](https://pypi.org/project/llama-cpp-python/), [gguf](https://pypi.org/project/gguf/), [vllm](https://pypi.org/project/vllm/), [sglang](https://pypi.org/project/sglang/), [mlx](https://pypi.org/project/mlx/), [mlx-lm](https://pypi.org/project/mlx-lm/), [openvino](https://pypi.org/project/openvino/), [coremltools](https://pypi.org/project/coremltools/), [optimum](https://pypi.org/project/optimum/), [optimum-executorch](https://pypi.org/project/optimum-executorch/), [optimum-onnx](https://pypi.org/project/optimum-onnx/)).

- **PyTorch ONNX export.** PyTorch 2.9.0 made the dynamo (`torch.export`-based) exporter the default for `torch.onnx.export`; the release notes list this as backwards-incompatible, and `dynamo=False` restores the legacy TorchScript exporter. The same release removed `torch.onnx.dynamo_export` — [PyTorch 2.9.0 release notes, newreleases.io mirror](https://newreleases.io/project/pypi/torch/release/2.9.0); [PyTorch 2.9 blog](https://pytorch.org/blog/pytorch-2-9/). The PyTorch 2.5-era tutorial already called the TorchScript-based exporter "legacy" and "no longer recommended" — [PyTorch ONNX tutorial](https://docs.pytorch.org/tutorials//beginner/onnx/export_simple_model_to_onnx_tutorial.html).
- **AOTInductor.** The current workflow is `torch.export` → `torch._inductor.aoti_compile_and_package` → a single `.pt2` zip archive, loaded with `aoti_load_package` or the C++ `AOTIModelPackageLoader`. Inference inputs must match export-time size, dtype and stride. The 2.9 docs marked AOTInductor as "prototype … subject to backwards compatibility breaking changes" — [AOTInductor docs (main)](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_aot_inductor.html); [2.9 docs source](https://docs.pytorch.org/docs/2.9/_sources/torch.compiler_aot_inductor.md.txt).
- **ExecuTorch.** 1.0 reached GA on 2025-10-22 — [PyTorch blog](https://pytorch.org/blog/introducing-executorch-1-0/). The documented flow is `torch.export.export` → `to_edge_transform_and_lower(..., partitioner=[XnnpackPartitioner()])` → `to_executorch()` → `.pte` — [ExecuTorch 1.6 export docs](https://docs.pytorch.org/executorch/1.6/using-executorch-export.html). Source check on 1.6.0: `executorch/exir/__init__.py` exports `to_edge` and `to_edge_transform_and_lower`; `executorch/backends/xnnpack/partition/xnnpack_partitioner.py:30` defines `XnnpackPartitioner`; backends for Core ML, Qualcomm and others ship in the wheel. Its `METADATA` pins **`torch==2.15.0`** exactly and `torchao>=0.18.0` — [executorch-1.6.0 wheel](https://files.pythonhosted.org/packages/0d/47/55fe623e4adaa924e1de246cf239f97f6c59ab5fbc771c43abbda7610fab/executorch-1.6.0-cp313-cp313-manylinux_2_28_x86_64.whl).
- **llama.cpp RoPE layout (source-verified).** In the llama.cpp vendored by llama-cpp-python 0.3.38, `src/llama-model.cpp`'s `llama_model_rope_type()` maps `LLM_ARCH_LLAMA` (and Llama 4, DeepSeek, OLMo, Command-R and others) to `LLAMA_ROPE_TYPE_NORM`. The source comment reads "use what we call a normal RoPE, operating on pairs of consecutive head values". The NEOX type is commented "the pairs of head values are offset by n_rot/2" — [llama_cpp_python-0.3.38 sdist](https://files.pythonhosted.org/packages/6c/50/e3eba8a25c3927659da15d80bdc3f5ce8692f4f7cda16eeabde5185e1164/llama_cpp_python-0.3.38.tar.gz) (`vendor/llama.cpp/src/llama-model.cpp`, `vendor/llama.cpp/include/llama.h:86-87`).
- **vLLM (source-verified).** `vllm/model_executor/models/registry.py` maps `"LlamaForCausalLM": ("llama", "LlamaForCausalLM")` (line 155). It routes several architectures to `("transformers", "TransformersForCausalLM")`, the Transformers modeling backend (lines 784-788). `vllm/plugins/__init__.py:18` defines the `vllm.general_plugins` entry-point group — [vllm-0.34.0 sdist](https://files.pythonhosted.org/packages/92/21/6e0b077dc4a0b28f5a8ce8bb352a38d7196650d681fd4faa87f8dc622eff/vllm-0.34.0.tar.gz). `model_impl="transformers"` selects the HF implementation, and vLLM falls back to it when a model is not natively supported — [vLLM blog](https://vllm.ai/blog/transformers-backend/). Out-of-tree models register via a plugin whose `register()` calls `ModelRegistry.register_model` — [vLLM plugin docs](https://docs.vllm.ai/en/latest/design/plugin_system/). A forum thread reports that registering an `AutoConfig` in the main process does not carry over to V1 engine workers, so registration belongs in the plugin — [vLLM forum](https://discuss.vllm.ai/t/registering-with-transformers-auto-classes-for-out-of-tree-models/1229).
- **SGLang.** v1.0 was announced at the SGLang summit (recap dated 2026-11-17) — [LMSYS blog](https://www.lmsys.org/blog/2026-11-17-sglang-summit-recap). PyPI shows 1.0.0 uploaded 2026-12-01 — [PyPI](https://pypi.org/project/sglang/).
- **MLX.** `mlx_lm.convert` converts and optionally quantizes HF Hub models — [HF Hub MLX docs](https://huggingface.co/docs/hub/mlx). A CUDA backend for MLX was announced in July 2025 as a work in progress — [9to5Mac](https://9to5mac.com/2025/07/15/apples-machine-learning-framework-is-getting-support-for-nvidia-gpus/).

#### 1b. Quantization

| Library | Latest (date) | Releases 2025 / 2026 | Licence | Status |
|---|---|---|---|---|
| torchao | 0.18.0 (2026-08-03) | 9 / 3 | BSD-3 (no PyPI classifier; LICENSE file in wheel) | active; NNx's backend |
| bitsandbytes | 0.50.2 (2026-08-27) | 12 / 5 | MIT | active |
| HQQ | 0.2.8.post1 (2025-10-20) | 8 / 0 | Apache-2 | no 2026 release |
| GPTQModel | 7.14.0 (2026-12-02) | 26 / 25 | Apache-2.0 | active |
| AutoGPTQ | 0.7.1 (2024-03-01) | 0 / 0 | MIT | **dead**: replaced by GPTQModel |
| llm-compressor / compressed-tensors | 0.15.0 / 0.20.1 (nightlies to 2026-12-01) | 45 / 60 and 100 / 128 (incl. nightlies) | Apache-2.0 | active; vLLM-native format |
| optimum-quanto | 0.2.7 (2025-03-06) | 1 / 0 | Apache-2.0 | stale |
| NVIDIA ModelOpt | 0.48.0 (2026-11-02) | 15 / 19 | Apache-2.0 | active (added) |
| NNCF (OpenVINO) | 3.5.0 (2026-12-01) | 5 / 6 | Apache-2.0 | active (added) |

Sources: PyPI ([torchao](https://pypi.org/project/torchao/), [bitsandbytes](https://pypi.org/project/bitsandbytes/), [hqq](https://pypi.org/project/hqq/), [GPTQModel](https://pypi.org/project/GPTQModel/), [auto-gptq](https://pypi.org/project/auto-gptq/), [llmcompressor](https://pypi.org/project/llmcompressor/), [compressed-tensors](https://pypi.org/project/compressed-tensors/), [optimum-quanto](https://pypi.org/project/optimum-quanto/), [nvidia-modelopt](https://pypi.org/project/nvidia-modelopt/), [nncf](https://pypi.org/project/nncf/)).

- **torchao 0.18 (source-verified).** `torchao/quantization/__init__.py` exposes the configs `Int4WeightOnlyConfig`, `Int8WeightOnlyConfig`, `Int8DynamicActivationInt8WeightConfig`, `Int8DynamicActivationIntxWeightConfig`, `IntxWeightOnlyConfig`, `Float8WeightOnlyConfig`, `Float8DynamicActivationFloat8WeightConfig`, `Float8DynamicActivationInt4WeightConfig`, `Int8StaticActivationInt8WeightConfig`, `FqnToConfig` and `ModuleFqnToConfig`.
- **torchao QAT (source-verified).** QAT's recommended entry point is `QATConfig(base_config, step="prepare"|"convert")` (`torchao/quantization/qat/api.py:43`). Its docstring lists only `Int4WeightOnlyConfig` as a supported base config; the alternative passes fake-quantize configs directly. `Int8DynActInt4WeightQATQuantizer` still exists in 0.18. It subclasses `_LegacyQATQuantizer` (`qat/linear.py:184-201`), and its enable/disable helpers are marked "(deprecated)" (`qat/linear.py:350,359`). Both points — [torchao-0.18.0 wheel](https://files.pythonhosted.org/packages/c4/4d/485477bb8f05bd501016059c6d8abd742f830cb1b24ab7704e086c7cc35a/torchao-0.18.0-py3-none-any.whl).
- **GPTQ in Transformers.** Transformers v5.3 docs say "AutoGPTQ is no longer supported in Transformers. Install GPT-QModel instead", and later docs call GPT-QModel the actively maintained GPTQ backend — [Transformers GPTQ docs v5.3](https://huggingface.co/docs/transformers/v5.3.0/quantization/gptq).
- **llm-compressor.** It saves checkpoints in the compressed-tensors format that vLLM loads directly, using a `oneshot` API with schemes such as `FP8_BLOCK` and W4A16 — [llm-compressor README](https://github.com/vllm-project/llm-compressor); [PyPI](https://pypi.org/project/llmcompressor/).
- **optimum-quanto.** It is still documented in Transformers, which points to Quanto directly for activation quantization, calibration and QAT — [Transformers Quanto docs](https://huggingface.co/docs/transformers/main/en/quantization/quanto.md). I found no official deprecation notice; the stale status rests only on PyPI dates.

#### 1c. Tracking and reproducibility

| Library | Latest (date) | Releases 2025 / 2026 | Licence | Note |
|---|---|---|---|---|
| MLflow | 3.18.0 (2026-11-03) | 47 / 26 | Apache-2.0 (PyPI classifier) | ubiquitous; PyTorch flavor |
| Weights & Biases SDK | 0.31.3 (2026-12-03) | 30 / 21 | MIT (SDK) | SaaS server; CoreWeave-owned |
| TensorBoard | 2.22.0 (2026-12-03) | 2 / 2 | Apache-2.0 | slow cadence |
| Aim | 3.29.1 (last dev build 2025-06-11) | 64 (mostly dev) / 0 | Apache-2.0 | no 2026 release |
| DVC | 3.67.1 (2026-03-31) | 12 / 4 | Apache-2.0 | data and pipeline versioning |
| ClearML | 2.3.0 (2026-11-29) | 13 / 17 | Apache-2.0 (SDK) | active |
| Trackio (HF) | 0.46.0 (2026-12-01) | 52 / 59 | MIT | wandb-compatible, local-first (added) |

Sources: PyPI ([mlflow](https://pypi.org/project/mlflow/), [wandb](https://pypi.org/project/wandb/), [tensorboard](https://pypi.org/project/tensorboard/), [aim](https://pypi.org/project/aim/), [dvc](https://pypi.org/project/dvc/), [clearml](https://pypi.org/project/clearml/), [trackio](https://pypi.org/project/trackio/)).

- **MLflow 3.18 (source-verified).** `mlflow/pytorch/__init__.py` defines `log_model` (line 161), `save_model` (354), `load_model` (1017) and `autolog` (1313). `mlflow/tracking/fluent.py` defines `start_run`, `log_metrics`, `log_params`, `log_input`, `set_tags`, `log_artifact(s)`, `log_dict` and `log_table`. `mlflow` 3.18 depends on `mlflow-skinny==3.18.0` and `mlflow-tracing==3.18.0` — [mlflow-3.18.0 wheel](https://files.pythonhosted.org/packages/53/60/045f0678990b8ca6f7b30bc1cd77a6fad82f6af018a3832f0ef79c10512b/mlflow-3.18.0-py3-none-any.whl). (The wheel's `License:` metadata field reads "Copyright 2018 Databricks, Inc."; the PyPI classifier says Apache Software License.)
- **W&B ownership.** CoreWeave completed its acquisition of Weights & Biases on 2025-05-05 and said it is committed to the platform's interoperability — [CoreWeave](https://coreweave.com/blog/coreweave-completes-acquisition-of-weights-biases).
- **Trackio.** It is API-compatible with `wandb.init`, `wandb.log` and `wandb.finish` (`import trackio as wandb`). Logs go to local SQLite with a local dashboard, optionally synced to an HF Space or dataset; it launched on 2025-07-29 — [HF blog](https://huggingface.co/blog/trackio); [Trackio docs](https://huggingface.co/docs/trackio/en/index).
- **Aim.** The repo is not archived and was last pushed 2026-04-03, with 455 open issues (ecosyste.ms) — [awesome.ecosyste.ms record](https://awesome.ecosyste.ms/projects/github.com%2Faimhubio%2Faim). A third-party directory reports about 6.1k–6.3k stars — [Enterprise DNA](https://enterprisedna.co/directories/open-source/aim).

#### 1d. HPO

| Library | Latest (date) | Releases 2025 / 2026 | Licence |
|---|---|---|---|
| Optuna | 5.1.0 (2026-11-16); 5.0.0 (2026-09-07) | 9 / 6 | MIT |
| Ray (Tune, Train, Data) | 2.60.1 (2026-11-23) | 22 / 17 | Apache-2.0 |
| Ax / BoTorch | 1.3.1 (2026-06-09) / 0.18.1 (2026-06-08) | 6 / 4 and 6 / 5 | MIT |
| SMAC3 | 2.4.1 (2026-09-10) | 2 / 2 | BSD-3 |
| hyperopt | 0.3.0 (2026-07-24; first release since 2021) | 0 / 2 | BSD-3 |

Sources: PyPI ([optuna](https://pypi.org/project/optuna/), [ray](https://pypi.org/project/ray/), [ax-platform](https://pypi.org/project/ax-platform/), [botorch](https://pypi.org/project/botorch/), [smac](https://pypi.org/project/smac/), [hyperopt](https://pypi.org/project/hyperopt/)).

- **Optuna 5.0** (2026-09-07), per secondary sources:
  - It ships with **Rustuna 0.1**, a Rust implementation — [aicybr blog](https://aicybr.com/blog/optuna-5-rustuna-0-1-release-guide); PFN press release title "PFN Releases Fast, Memory-Efficient Rust Implementation of Optuna as 'Rustuna' alongside Optuna v5.0" ([preferred.jp](https://www.preferred.jp/en/news/pr20260907), not fetchable here).
  - It is the first change to default sampler settings since v1.5, moves constrained optimization into the core Trial API, makes `PedAnovaImportanceEvaluator` the default and promotes `GPSampler` to stable. Removed deprecated APIs are not enumerated in what I found.
  - PFN reports monthly downloads above 18.3M, a 6.1× rise since v4.0 (secondary).
- **Optuna 5.1 integrations (source-verified).** The wheel still ships `optuna/integration/{botorch,mlflow,pytorch_distributed,...}.py` stubs — [optuna-5.1.0 wheel](https://files.pythonhosted.org/packages/fb/4d/2f5ceae39b004f14d84f6f6f9dec2d17f194074c10ccc82a64bb6162a64e/optuna-5.1.0-py3-none-any.whl).
- **Ray Tune.** `OptunaSearch` plugs Optuna into Tune, and the FAQ recommends Optuna or BOHB plus the ASHA scheduler — [Ray Tune FAQ](https://docs.ray.io/en/master/tune/faq.html); [Optuna example](https://docs.ray.io/en/master/tune/examples/optuna_example.html). Ray Train V2 is the default from Ray 2.51, and the older `Tuner(trainer)` API is deprecated — [Ray Train + Tune guide](https://docs.ray.io/en/master/train/user-guides/hyperparameter-optimization.html).

#### 1e. Domain libraries

| Library | Latest (date) | Releases 2025 / 2026 | Licence | Note |
|---|---|---|---|---|
| PyTorch Geometric | 2.8.1 (2026-10-12) | 1 / 3 | MIT | NNx's `graph` extra |
| DGL | 2.2.1 on PyPI (2024-05-13) | 0 / 0 | Apache-2.0 | stalled upstream |
| timm | 1.0.31 (2026-11-03) | 10 / 9 | Apache-2.0 | vision backbones |
| diffusers | 0.43.0 (2026-11-12) | 8 / 9 | Apache-2.0 | diffusion pipelines |
| sentence-transformers | 6.3.0 (2026-11-11) | 11 / 16 | Apache-2.0 | NNx's `embeddings` extra |
| torchvision | 0.29.2 (2026-10-28) | 6 / 8 | BSD | NNx's `vision` extra |
| huggingface_hub | 2.5.0 (2026-11-26) | 93 / 110 (incl. rc) | Apache-2.0 | NNx's `hub` extra |
| safetensors | 0.8.0 (2026-06-09); 0.9.0rc1 | 14 / 6 | Apache-2.0 | NNx checkpoint format |

Sources: PyPI ([torch-geometric](https://pypi.org/project/torch-geometric/), [dgl](https://pypi.org/project/dgl/), [timm](https://pypi.org/project/timm/), [diffusers](https://pypi.org/project/diffusers/), [sentence-transformers](https://pypi.org/project/sentence-transformers/), [torchvision](https://pypi.org/project/torchvision/), [huggingface-hub](https://pypi.org/project/huggingface-hub/), [safetensors](https://pypi.org/project/safetensors/)).

- **PyG 2.8.** It supports PyTorch 2.9–2.12 and Python 3.10–3.14, and drops torch 2.8. torch-cluster and torch-spline-conv are deprecated, with their operators moving to pyg-lib 0.7.0. New items include `GraphLandDataset`, a RelBench example and `segment_logsumexp` — [PyG 2.8.0 release notes, newreleases.io mirror](https://newreleases.io/project/github/pyg-team/pytorch_geometric/release/2.8.0).
- **DGL.** A GitHub issue (#7904) asks whether development has slowed or stopped — [issue mirror](https://github-users.yhajoa.workers.dev/dmlc/dgl/issues/7904). NVIDIA still packages DGL in containers (release-notes page updated 2026-03-05) — [NVIDIA DGL release notes](https://docs.nvidia.com/deeplearning/frameworks/dgl-release-notes/).
- **sentence-transformers 6.0.** Low-confidence sources (social posts and an aggregator) say 6.0 adds a `MultiVectorEncoder` (ColBERT-style late interaction) and moves to transformers v5 — [Digg summary](https://digg.com/ai/ma7uvcbv).
- **huggingface_hub 2.0.** It moves the HTTP stack to "httpx2" and removes all APIs deprecated in 1.x, e.g. `upload_large_folder` and `duplicate_space` — [2.0.0 release notes, newreleases.io mirror](https://newreleases.io/project/pypi/huggingface-hub/release/2.0.0).

#### 1f. Evaluation, uncertainty and decisions

| Library | Latest (date) | Releases 2025 / 2026 | Licence | Note |
|---|---|---|---|---|
| MAPIE | 1.6.0 (2026-10-19) | 6 / 6 | BSD-3-Clause | sklearn-API conformal and risk control |
| TorchCP | 1.2.1 (2025-10-14) | 5 / 0 | **LGPL-3.0** | PyTorch conformal |
| crepes | 0.9.1 (2026-06-12) | 2 / 1 | BSD | conformal predictive systems |
| netcal | 1.4.0 (2026-04-16; previous 2024-08) | 0 / 1 | Apache-2.0 | calibration |
| torch-uncertainty | 0.13.0 (2026-07-22) | 12 / 14 | Apache-2.0 | UQ (Lightning-based) |
| lm-evaluation-harness | 0.4.13 (2026-08-31); 0.5.0.dev1 | 4 / 6 | MIT | LLM benchmarks |
| torchmetrics | 1.9.0 (2026-03-09) | 10 / 1 | Apache-2.0 | metrics |
| inspect-ai | 0.3.294 (2026-12-01) | 101 / 115 | MIT | LLM evals (added) |
| lighteval / evaluate | 0.13.0 (2025-11-24) / 0.4.6 (2025-09-18) | 0 releases in 2026 | MIT / Apache-2.0 | stalling (added) |

Sources: PyPI ([MAPIE](https://pypi.org/project/MAPIE/), [torchcp](https://pypi.org/project/torchcp/), [crepes](https://pypi.org/project/crepes/), [netcal](https://pypi.org/project/netcal/), [torch-uncertainty](https://pypi.org/project/torch-uncertainty/), [lm-eval](https://pypi.org/project/lm-eval/), [torchmetrics](https://pypi.org/project/torchmetrics/), [inspect-ai](https://pypi.org/project/inspect-ai/), [lighteval](https://pypi.org/project/lighteval/), [evaluate](https://pypi.org/project/evaluate/)).

- **MAPIE 1.6 (source-verified)** — [mapie-1.6.0 wheel](https://files.pythonhosted.org/packages/67/d2/c2a652d10310b8e10731bcff875d0dd1b2fe1e682e73579ef33f428ad6ba/mapie-1.6.0-py3-none-any.whl):
  - `SplitConformalClassifier(estimator=LogisticRegression(), confidence_level=0.9, conformity_score="lac", prefit=True, ...)` with `conformalize()` and `predict_set()` (`mapie/classification.py:49,122-131,190,238`).
  - `CrossConformalClassifier`, `SplitConformalRegressor`, `CrossConformalRegressor`, `JackknifeAfterBootstrapRegressor` and `ConformalizedQuantileRegressor`.
  - Classification scores LAC, APS, RAPS, TopK and Naive (`mapie/conformity_scores/sets/*`).
  - `TopLabelCalibrator` and `VennAbersCalibrator` (`mapie/calibration.py:30,636`).
  - Risk control: `BinaryClassificationController` (LTT) and `ConditionalExpectedRiskController`.
  - An `exchangeability_testing` package.
  - The API is scikit-learn estimator-centric (`ClassifierMixin`).
- **TorchCP licence.** TorchCP is LGPL-3.0 and covers classification, regression, GNN and LLM settings with GPU and mini-batch support — [arXiv 2402.12683v5](https://arxiv.org/html/2402.12683v5).
- **torch-uncertainty 0.13 (source-verified).** The wheel ships `post_processing/{conformal/{aps,raps,thr,cqr}.py, calibration, laplace.py, mc_batch_norm.py, abnn.py, deup.py}`, `ood_criteria.py`, `routines` and `datamodules` — [torch_uncertainty-0.13.0 wheel](https://files.pythonhosted.org/packages/37/9d/eaab456ef6d7f334a43e7c080989d4b0f4c39d6d68f31e60a6c158efa551/torch_uncertainty-0.13.0-py3-none-any.whl).
- **lm-eval 0.4.13 (source-verified).** A custom backend subclasses `lm_eval.api.model.LM` (`model.py:25`) and implements `loglikelihood`, `loglikelihood_rolling` and `generate_until` (lines 40, 58, 100). It is registered with `@register_model(*names)` (`registry.py:465`). `transformers` and `torch` are optional (`hf` extra) — [lm_eval-0.4.13 wheel](https://files.pythonhosted.org/packages/7d/e8/e90272ef920d5a77c91bf0473e325113950f37bfeaca2fa3b98e16142961/lm_eval-0.4.13-py3-none-any.whl).

#### 1g. Interpretability

| Library | Latest (date) | Releases 2025 / 2026 | Licence |
|---|---|---|---|
| Captum | 0.9.0 (2026-04-17) | 1 / 1 | BSD-3-Clause |
| TransformerLens | 4.4.1 (2026-11-25) | 12 / 29 | MIT |
| nnsight | 0.8.4 (2026-11-23) | 45 / 14 | MIT |
| SAELens | 6.56.6 (2026-12-02) | 86 / 101 | MIT |

Sources: PyPI ([captum](https://pypi.org/project/captum/), [transformer-lens](https://pypi.org/project/transformer-lens/), [nnsight](https://pypi.org/project/nnsight/), [sae-lens](https://pypi.org/project/sae-lens/)).

- **Captum.** `LLMAttribution` wraps perturbation methods (FeatureAblation, ShapleyValueSampling, Lime, KernelShap) and arrived in 0.7. 0.8 added gradient-based LLM attribution and KV caching for perturbation attribution — [Captum LLM attribution API](https://captum.ai/api/llm_attr.html); [Captum releases](https://github.com/pytorch/captum/releases). I found no release notes for 0.9.0.
- **nnsight 0.8.4 (source-verified)** — [nnsight-0.8.4 sdist](https://files.pythonhosted.org/packages/81/38/cae5e5b4dae82888b88ff9bfe7a7aa7e0f8024f1060532ac759ae00fe49d/nnsight-0.8.4.tar.gz):
  - `class NNsight(Envoy)` wraps a generic `torch.nn.Module` (`src/nnsight/modeling/base.py:6`).
  - `Envoy` provides `trace()`, `edit()` and `session()` (`intervention/envoy.py:396,455,498`).
  - `LanguageModel` wraps HF models, and there is a vLLM integration (`modeling/vllm/...`).
  - `PKG-INFO` lists `torch` **and `transformers`** as hard requirements.
- **TransformerLens 4.4.1 (source-verified).** It ships `model_bridge/transformer_bridge.py:141` (`class TransformerBridge(BridgeCore, HookIntrospectionMixin, nn.Module)`, which wraps HF models), plus `HookedRootModule.py` and `hook_points.py` — [transformer_lens-4.4.1 wheel](https://files.pythonhosted.org/packages/79/3c/e273983accdd66e768a6ad3d6128106e126c684dd09f2e65bae5d3defb17/transformer_lens-4.4.1-py3-none-any.whl).

#### 1h. Data

| Library | Latest (date) | Releases 2025 / 2026 | Licence | Note |
|---|---|---|---|---|
| HF datasets | 5.2.0 (2026-11-09); 5.0.0 (2026-06-05) | 16 / 14 | Apache-2.0 | NNx's `lm` extra (`datasets>=2.20`) |
| WebDataset | 1.0.2 (2025-06-19) | 4 / 0 | BSD-3-Clause | no 2026 release |
| Mosaic streaming | 0.13.0 (2025-07-15) | 3 / 0 | (no PyPI classifier) | stale |
| torchdata | 0.11.0 (2025-02-20) | 1 / 0 | BSD | DataPipes removed |
| Lance (`pylance`) | 15.0.0 (2026-11-30) | 37 / 37 | Apache-2.0 | columnar multimodal format |
| Ray Data | ray 2.60.1 | see Ray | Apache-2.0 | distributed data |
| LitData | 0.2.77 (2026-12-02) | 25 / 16 | Apache-2.0 | Lightning streaming (added) |

Sources: PyPI ([datasets](https://pypi.org/project/datasets/), [webdataset](https://pypi.org/project/webdataset/), [mosaicml-streaming](https://pypi.org/project/mosaicml-streaming/), [torchdata](https://pypi.org/project/torchdata/), [pylance](https://pypi.org/project/pylance/), [litdata](https://pypi.org/project/litdata/)).

- **torchdata.** DataPipes and DataLoader V2 were deprecated in 0.8 and later removed. `torchdata.nodes` (beta) is the successor, and `StatefulDataLoader` remains — [torchdata status update](https://pytorch.org/data/beta/what_is_torchdata_nodes.html); [PyPI README](https://pypi.org/project/torchdata).

### Inferences
- **Drop as integration targets:** AutoGPTQ (dead), DGL (upstream stalled; NNx already uses PyG), torchdata DataPipes (removed), Mosaic streaming and WebDataset (stale, and NNx is single-node), optimum-quanto and HQQ (stale; torchao covers the same ground in a dependency NNx already has), lighteval and HF `evaluate` (no 2026 releases).
- **The "HF checkpoint" is the common interchange format for LLM serving.** vLLM (`LlamaForCausalLM` registry key), SGLang, TensorRT-LLM, MLX-LM (`mlx_lm.convert`), lm-eval (`hf` backend), nnsight `LanguageModel`, TransformerLens `TransformerBridge`, optimum-executorch and llama.cpp's converter all start from it. One NNx exporter to that format therefore buys about eight runtimes and tools without per-runtime adapters.
- **ExecuTorch's exact `torch==2.15.0` pin** means an ExecuTorch adapter in NNx needs its own CI lane and an extra, not a core dependency (NNx's floor is `torch>=2.4`, `pyproject.toml:88`).
- **TorchCP's LGPL-3.0 licence** makes vendoring or copying its code into Apache-2.0 NNx unattractive. Native re-implementation from papers (or an optional adapter) is the clean route.

### Gaps
- **Downloads and stars** for most libraries could not be retrieved: pypistats.org and ecosyste.ms were blocked, and BigQuery was denied. The only adoption figures found are Optuna's >18.3M monthly downloads (secondary source) and Aim's ~6.1–6.3k stars (third-party directory). The report writer should treat the "Releases 2025/2026" column as the activity proxy and state that adoption numbers are missing.
- **Release notes I could not open:** Captum 0.9, torchmetrics 1.9, datasets 5.0, TensorRT-LLM 1.3 and vLLM 0.30–0.34.
- **Licences not confirmed from a LICENSE file:** the ClearML server and W&B server terms (only the SDK licences are known).
- **SGLang 1.0** content beyond "announced at the summit, on PyPI 2026-12-01" is unverified.
- **AOTInductor:** whether it is still labelled "prototype" in torch 2.15 docs is unverified (docs.pytorch.org was unreachable via WebFetch).

---

## 2. What NNx already has, and how it scores against each library (feature matrix)

### Takeaway
NNx is strong on local reproducibility and provenance: content-addressed runs, SHA-256 manifests, verified bundles, a bounded history journal, and refusal-before-write discipline. It is also unusually rigorous on calibration and abstention. In infrastructure terms it is mostly partial:
- ONNX has executed parity for one tiny FeedFwd profile only.
- GGUF is explicitly not runnable in stock runtimes.
- The Hub layout is NNx-specific, so vLLM and SGLang cannot load it.
- Quantization is INT8 weight-only PTQ plus 8da4w QAT on a legacy torchao API.
- Trackers are per-epoch scalar loggers for TensorBoard and W&B only.
- HPO is sequential, single-process Optuna.
- There is no conformal prediction and no LLM benchmark harness.

### Cited Findings

NNx facts (path:line, develop `5235014f`):

- **ONNX export.**
  - `NNModel.to_onnx(path, example_input, ..., opset_version=17, dynamo=False)` defaults to the legacy TorchScript exporter (`src/nnx/nn/nn_model.py:4336-4344`); `dynamo=True` uses `torch.export` (`nn_model.py:4361`).
  - Executed parity is claimed only for `FeedFwdNN` 4-8-2 on ORT CPU, under both exporters. Other architectures, quantized exports and GGUF/Ollama artifacts stay "structural or container-only" (`src/nnx/export_conformance.py:32-41`; profile runner `run_profile` at `:918`, `PROFILES` at `:393`).
  - Extras: `onnx-runtime = onnx>=1.15, onnxruntime>=1.18` (`pyproject.toml:144-146`).
- **GGUF.**
  - `nnx.interop.write_gguf(net, tokenizer, path)` (`src/nnx/interop/gguf/writer.py:137`) defaults to `architecture="nnx_transformer"` (`:142`).
  - It writes llama.cpp keys (`head_count_kv = n_heads`, `layer_norm_rms_eps = 1e-6` hard-coded, `rope_freq_base`, `rope_dimension_count`), tokenizer model `"gpt2"` and pre-tokenizer `"default"` (`writer.py:269-286`).
  - Q, K and V are split from the fused `w_qkv` **without any permutation** (`src/nnx/interop/gguf/tensor_name_map.py:257-262`).
  - Docs say stock llama.cpp, Ollama and LM Studio do not implement the architecture (`docs/gguf.md:9-12`) and warn against relabeling to `llama` because of RoPE layout (`docs/gguf.md:154-161`).
  - F32/F16/BF16 only; k-quants require an external `llama-quantize` (`docs/gguf.md:131-152`). No GGUF import (`docs/gguf.md:221-223`). Ollama Modelfile helper at `src/nnx/interop/ollama.py:79`.
- **TransformerNN architecture.**
  - RMSNorm with default eps 1e-6 (`src/nnx/nn/net/transformer_layers.py:52`).
  - RoPE on **consecutive pairs** `(x[2k], x[2k+1])` (`transformer_layers.py:116-137`).
  - SwiGLU with no bias (`:148-153`), fused QKV with no bias, multi-head attention (no GQA) (`:257-259`).
- **Hub.**
  - `save_pretrained` / `push_to_hub` (`nn_model.py:4715, 4766`) write `model.safetensors` + `config.json` = `{"net_params": <state>, "params": <state>}` + `nnx_hub_manifest.json` + README (`docs/hub.md:137-160`).
  - The doc claims safetensors are "readable by ComfyUI / vLLM / AutoGPTQ / `transformers` tools" (`docs/hub.md:5-7, 36-37`; same claim in `src/nnx/nn/params/nn_checkpoint.py:607`).
  - "Discoverable NNx-tagged model zoo: Not shipped" (`docs/comparison.md:143`).
  - Extra: `huggingface_hub>=1.4.0` with no ceiling (`pyproject.toml:162-164`).
- **Bundles and provenance.**
  - `export_bundle` / `validate_bundle` / `reconstruct_bundle` (`src/nnx/bundles.py:1144, 1063, 1406`); trust-boundary table at `docs/hub.md:256-291`.
  - `ExperimentManifest` (`src/nnx/provenance.py:297`), `IdentityRef` (`:138`), `hash_file` (`:206`).
  - Content-addressed run ids (`docs/capabilities.md:70-72`). `HistoryJournal` (`src/nnx/history.py:110`), `export_history_csv` (`:1385`).
- **Quantization and pruning.**
  - `quantize_int8` uses torchao `Int8WeightOnlyConfig(version=2, set_inductor_config=False)` (`src/nnx/quantize/ptq.py:44,108`).
  - QAT supports only `"8da4w"` (`src/nnx/quantize/qat.py:60`) through `torchao.quantization.qat.Int8DynActInt4WeightQATQuantizer` (`qat.py:95`), with `QATLifecycleCallback` (`qat.py:250`).
  - "INT4 weight-only and per-tensor activation quantization land here as future PRs" (`src/nnx/quantize/__init__.py:15-16`). Extra: `torchao>=0.17` (`pyproject.toml:157`).
  - `magnitude_prune` uses `torch.nn.utils.prune` (`src/nnx/prune/magnitude.py:31,39`); `semi_structured_24` uses `torchao.sparsity.sparsify_` and needs CUDA sm_80+ (`src/nnx/prune/semi_structured.py:1-21,33,86`).
- **Trackers.**
  - `TensorBoardCallback` and `WandbCallback` log per-epoch train/val/monitor scalars plus LR only (`src/nnx/nn/callbacks.py:635-679, 682-725`). Both declare `distributed = "unsupported"` (`callbacks.py:648, 689`).
  - The callback base has 5 hooks (`callbacks.py:34-66`).
  - "MLflow / Comet / Neptune / Aim: Not shipped"; "Custom Logger API: Partial (Callback subclass)" (`docs/comparison.md:128-135`).
- **HPO.**
  - `nnx.search.search(plan, space, *, apply, monitor, budget, study_name, storage=None, sampler=None, pruner=None, clock=...)` (`src/nnx/search.py:546-558`).
  - It refuses multiple ranks (`search.py:561-562`). It is a sequential, budgeted study with validation-before-trial, a per-trial `_TrialControl` callback and pruning on epoch-level validation (`search.py:1-60, 346`).
  - Extra: `optuna>=4.0,<6` (`pyproject.toml:195`).
- **Calibration and abstention.**
  - `fit_temperature(logits, targets, *, model_id, split_id, ..., test_split_id)` (`src/nnx/calibration.py:905-918`), `TemperatureCalibrator` (`:555`), `reliability_bins` (`:331`), `expected_calibration_error` (`:376`).
  - Scope: "Categorical temperature scaling only. Conformal guarantees, vector / matrix scaling … out of scope" (`docs/concepts.md:2597-2599`).
  - `AbstentionPolicy` (`src/nnx/abstention.py:483`), `risk_coverage_curve` (`:1141`), `select_threshold` (`:1340`), `decide` (`:1451`).
- **Decisions and metrics.**
  - `DecisionProvider` protocol (`src/nnx/decisions/providers.py:173`); provider benchmarking with NLL, Brier, ECE and selective risk (`docs/comparison.md:175-188`).
  - `StreamingMetrics` (`src/nnx/streaming.py:338`).
- **Graph tasks.**
  - `GraphCollection` (`src/nnx/graph_tasks.py:106`), `GraphClassifier` (`:335`), `split_links` (`src/nnx/link_tasks.py:491`), `link_metrics` (`:603`).
  - Extra: `torch_geometric>=2.4` (`pyproject.toml:109`). HGT, GraphTransformer and RGCN are not shipped (`docs/comparison.md:108`).
- **Embeddings.** `train_contrastive` (`src/nnx/embeddings/contrastive_trainer.py:324`); `export_to_faiss` with IndexFlatIP / IndexFlatL2 / IndexHNSWFlat (`src/nnx/embeddings/faiss_export.py:54,85`); `export_to_safetensors` (`:171`). Extra: `sentence-transformers>=2.7` (`pyproject.toml:166-172`).
- **Interpretability.** `nnx.viz` provides `summary`, `weight_histogram`, `activation_map`, `attribute` (Captum), `gradient_flow` and `netron_export` (`docs/capabilities.md:267-269`). Extra: `captum>=0.7.0` (`pyproject.toml:155`).
- **Data.** `NNDataset` (torchvision), `NNGraphDataset` (PyG), `NNTabularDataset` (pandas) and `NNPreferenceDataset` (`docs/capabilities.md:214-216`); `plan_split` → `SplitManifest` (`docs/capabilities.md:217-219`). The `lm` extra pulls `datasets>=2.20` for examples only (`pyproject.toml:177-179`).
- **Scale.** Single-node DDP only; no FSDP or DeepSpeed (`docs/comparison.md:55-64`). Development status: Alpha (`pyproject.toml:69`).

#### Feature matrix (library × primary rubric dimension → NNx score and decision)

| Library | Rubric dimension | NNx today | NNx score | Decision |
|---|---|---|---|---|
| ONNX Runtime | export & inference runtime | `to_onnx` + executed-parity profiles (FeedFwd only) | ◐ | **Integrate (extend)**: more profiles; flip/warn on `dynamo=False` default |
| TensorRT | export & inference runtime | none | ✗ | **Ignore** (reach via ONNX/ORT TensorRT EP; proprietary, NVIDIA-only) |
| TensorRT-LLM | export & inference runtime | none | ✗ | **Integrate indirectly** via HF-Llama export (opp. #1); no direct adapter |
| ExecuTorch | export & inference runtime | none (but `torch.export` path exists for ONNX) | ✗ | **Integrate (adapter)**: `to_executorch`, extra + own CI lane |
| torch.export / AOTInductor | export & inference runtime | `torch.export` used only inside dynamo ONNX | ◐ | **Integrate (thin)**: `.pt2` export; AOTI flagged prototype |
| llama.cpp (GGUF) | export & inference runtime | `write_gguf` (NNx arch, not runnable in stock runtimes) | ◐ | **Integrate (fix)**: stock `llama` arch mode + executed parity (opp. #2) |
| vLLM | export & inference runtime | none (Hub layout not loadable) | ✗ | **Integrate via format** (HF-Llama export); no plugin |
| SGLang | export & inference runtime | none | ✗ | same as vLLM |
| Apple MLX | export & inference runtime | none | ✗ | **Integrate via format** (`mlx_lm.convert` from HF export) |
| OpenVINO / Core ML | export & inference runtime | none | ✗ | **Ignore** (reach via ONNX / ExecuTorch Core ML backend) |
| torchao | quantization & pruning | INT8 WO PTQ, 8da4w QAT (legacy API), 2:4 sparsity | ◐ | **Integrate deeper** (config-generic, QATConfig) (opp. #5) |
| bitsandbytes | quantization & pruning | none (QLoRA not shipped, `docs/comparison.md:76`) | ✗ | **Defer**: only for QLoRA in `nnx.peft` (other researcher's area) |
| HQQ | quantization & pruning | none | ✗ | **Ignore** (stale; torchao covers it) |
| GPTQModel / AutoGPTQ | quantization & pruning | none | ✗ | **Ignore** direct; GPTQ via llm-compressor on HF export |
| llm-compressor | quantization & pruning | none | ✗ | **Integrate via format** (run on HF-Llama export → vLLM) |
| optimum-quanto | quantization & pruning | none | ✗ | **Ignore** (stale) |
| MLflow | tracking/reproducibility/provenance | none | ✗ | **Integrate (adapter)** (opp. #3) |
| W&B | tracking/reproducibility/provenance | per-epoch scalars | ◐ | **Integrate (enrich)**: config, artifacts, run.id tags |
| TensorBoard | tracking/reproducibility/provenance | per-epoch scalars | ◐ | keep; move onto shared sink protocol |
| Aim | tracking/reproducibility/provenance | none | ✗ | **Ignore** (no 2026 release) |
| DVC | tracking/reproducibility/provenance | NNx has its own content addressing + `IdentityRef` | ◐ | **Ignore** (docs recipe only: `hash_file` on DVC-tracked data) |
| ClearML | tracking/reproducibility/provenance | none | ✗ | **Ignore** (auto-patching; low marginal value) |
| Trackio | tracking/reproducibility/provenance | none | ✗ | **Integrate (free)** via the W&B-compatible API |
| (NNx own) provenance/bundles | tracking/reproducibility/provenance | manifests, bundles, history | ✅ | differentiator: keep |
| Optuna | HPO | `nnx.search` (sequential, validated, budgeted) | ✅ (for single-process) | keep; add multi-worker via storage (opp. #9) |
| Ray Tune | HPO / distributed | none | ✗ | **Ignore** adapter (API churn, scale out of scope); docs recipe |
| Ax / BoTorch | HPO | Optuna `GPSampler` stable in 5.0 (secondary) | ◐ | **Ignore** (reach BO via Optuna samplers) |
| SMAC3 | HPO | none | ✗ | **Ignore** |
| PyG | model building / data pipeline | GCN/SAGE/GAT, graph and link tasks | ◐ | **Integrate (tighten)**: `from_pyg` + PyG 2.8 lane |
| DGL | model building | none | ✗ | **Ignore** (stalled) |
| timm | model building | own `ConvNN` / `ViTNN`; any module via factories | ◐ | **Docs recipe** (`register_model_factory` + timm); no adapter |
| diffusers | training paradigms | toy DDPM (`docs/comparison.md:92-101`) | ◐ | **Ignore** (NNx scope is teaching) |
| sentence-transformers | model building | backbone source for `nnx.embeddings` | ◐ | keep; test on s-t 6.x |
| torchvision v2 | data pipeline | `NNDataset` (torchvision datasets) | ◐ | keep (transforms are the user's) |
| HF Hub | ecosystem & community | mixin save/push/load, NNx config | ◐ | **Integrate (enrich)**: `library_name`/tags, HF-Llama variant |
| MAPIE | evaluation/calibration/decision-making | no conformal | ✗ | **Replicate natively** (+ optional sklearn shim) (opp. #4) |
| TorchCP | evaluation/calibration/decision-making | no conformal | ✗ | **Replicate** (LGPL: don't vendor) |
| crepes | evaluation/calibration/decision-making | no conformal | ✗ | **Replicate** Mondrian idea; ignore library |
| netcal / torch-uncertainty | evaluation/calibration/decision-making | temperature scaling + reliability + ECE | ◐ | **Replicate** vector/matrix scaling, adaptive ECE (opp. #7) |
| lm-eval-harness | evaluation/calibration/decision-making | `CausalLMTask` perplexity/NLL only (`src/nnx/lm_tasks.py:160`) | ◐ | **Integrate (adapter)** (opp. #10) |
| torchmetrics | evaluation/calibration/decision-making | own mergeable `StreamingMetrics` | ✅ | **Ignore** (accept any `callable(y_true, y_pred)`) |
| Captum | evaluation / docs & DX | `nnx.viz.attribute` | ✅ | keep; test on Captum 0.9 |
| TransformerLens | model building / interpretability | none | ✗ | **Integrate via format** (HF-Llama → `TransformerBridge`) |
| nnsight | interpretability | `activation_map` only | ◐ | **Docs recipe**: `NNsight(model.net)`; no dependency |
| SAELens | interpretability | none | ✗ | **Ignore** |
| HF datasets | data pipeline | used only in LM examples | ◐ | **Integrate (thin)**: adapter + provenance identity (opp. #8) |
| WebDataset / Mosaic streaming / Lance / Ray Data / torchdata | data pipeline | none (single-node scope) | ✗ | **Ignore** (stale or multi-node scale); Lance only if demand |

#### NNx infra scorecard by rubric dimension (this researcher's scope)

| Rubric dimension | Score | Evidence |
|---|---|---|
| model building | ◐ | small built-in zoo; any `nn.Module` via factories (`docs/capabilities.md:120-123`) |
| training loop & callbacks | (not assessed here) | 5-hook `Callback` (`src/nnx/nn/callbacks.py:34-66`) |
| distributed (DDP/FSDP/TP/PP) | ◐ | single-node DDP only (`docs/comparison.md:55-64`) |
| precision & compilation | (not assessed here) | `CompileSpec` narrow (`docs/capabilities.md:61-66`) |
| PEFT | (not assessed here) | QLoRA absent (`docs/comparison.md:76`) |
| training paradigms (SFT/DPO/RL/SSL/diffusion) | (not assessed here) | — |
| data pipeline | ◐ | torchvision/PyG/pandas datasets, split manifests; no HF datasets / sharded streaming |
| export & inference runtime | ◐ | ONNX (1 executed profile), experimental GGUF, NNx Hub layout; no ExecuTorch/AOTI/HF-LLM format |
| quantization & pruning | ◐ | INT8 WO PTQ, 8da4w QAT (legacy torchao API), magnitude and 2:4 |
| tracking/reproducibility/provenance | ✅ local / ◐ external | manifests, bundles, journal ✅; TB/W&B scalars only, no MLflow |
| HPO | ◐ | validated sequential Optuna; no parallel workers |
| evaluation/calibration/decision-making | ◐ (strong core) | temperature, reliability, abstention, typed decisions; no conformal, no LLM harness |
| docs & developer experience | ✅ with stale spots | scoped docs; but `docs/hub.md:7` vLLM claim and `docs/gguf.md:156-161` rationale need fixing (§3) |
| ecosystem & community | ✗ | 0.5.0 Alpha (`pyproject.toml:21,69`); no Hub library tag |
| performance | (not measured) | no speed claims; compile "never guarantees a speedup" (`docs/capabilities.md:63-64`) |

### Inferences
- **The two most consequential infra gaps are format gaps, not runtime gaps.** First, NNx's LM cannot be loaded by any mainstream serving stack: its Hub layout uses NNx `config.json` and fused `w_qkv` names, and its GGUF uses a custom arch tag. Second, conformal prediction is missing even though NNx already has the calibration-split discipline it needs.
- **NNx's distinctive strengths should be carried into each integration**, not diluted: content-addressed ids, refusal-before-write, JSON artifacts with schema versions, and executed-parity conformance levels. For example, an MLflow logger should log `run.id`, the attempt id and the manifest SHA-256 as tags. An export adapter should add an executed conformance profile rather than claim support.

### Gaps
- Not checked in source: whether `WandbCallback` works on wandb 0.31 / Trackio 0.46 (likely, since the API is stable — inference), and whether `PyTorchModelHubMixin` behaves identically on huggingface_hub 2.x (2.0 removed 1.x-deprecated APIs, per a secondary source).
- Not checked: PyG 2.8.x support for torch 2.13–2.15 (the release notes list 2.9–2.12) against NNx's CI matrix.

---

## 3. Integrate, replicate or ignore: which integrations give the most value for the least maintenance

### Takeaway
Integrate through **formats** wherever possible, because a format adapter has one maintenance surface:
- an HF-Llama checkpoint exporter, and
- a stock-llama.cpp GGUF mode.

Integrate through **thin optional adapters** where NNx owns the call site:
- MLflow and Trackio/W&B loggers,
- ExecuTorch / `.pt2` export,
- an lm-eval model class,
- torchao configs.

**Replicate natively** small, high-value algorithms that fit NNx's artifact discipline: split and Mondrian conformal prediction, CQR, vector/matrix scaling and adaptive ECE.

**Ignore** stale libraries (AutoGPTQ, DGL, Aim, Mosaic streaming, WebDataset, torchdata DataPipes, optimum-quanto, HQQ) and scale-out infrastructure outside NNx's single-node scope (Ray Tune/Data, Lance, TensorRT direct).

### Cited Findings
- **NNx's TransformerNN matches llama.cpp's LLAMA layout.** NNx rotates consecutive pairs `(x[2k], x[2k+1])` (`src/nnx/nn/net/transformer_layers.py:116-137`). llama.cpp's `LLM_ARCH_LLAMA` uses `LLAMA_ROPE_TYPE_NORM`, "operating on pairs of consecutive head values" — [llama_cpp_python-0.3.38 sdist](https://files.pythonhosted.org/packages/6c/50/e3eba8a25c3927659da15d80bdc3f5ce8692f4f7cda16eeabde5185e1164/llama_cpp_python-0.3.38.tar.gz) (`vendor/llama.cpp/src/llama-model.cpp`, `llama_model_rope_type`). NNx writes `attn_q`/`attn_k` unpermuted (`src/nnx/interop/gguf/tensor_name_map.py:261-262`) and already writes the llama.cpp hyperparameter keys (`src/nnx/interop/gguf/writer.py:269-286`).
- **The NNx docs' rationale for refusing a `llama` relabel conflicts with that.** `docs/gguf.md:156-161` says "`TransformerNN` uses an interleaved RoPE layout, while stock LLaMA loaders expect the LLaMA split-half convention". That holds for HF `transformers` (rotate-half), but llama.cpp's GGUF `llama` arch expects the consecutive-pair (interleaved) layout, per the source above.
- **vLLM keys models by the `architectures` field.** It maps `LlamaForCausalLM` natively (`vllm/model_executor/models/registry.py:155`) and has a Transformers fallback backend (`registry.py:784-788`) — [vllm-0.34.0 sdist](https://files.pythonhosted.org/packages/92/21/6e0b077dc4a0b28f5a8ce8bb352a38d7196650d681fd4faa87f8dc622eff/vllm-0.34.0.tar.gz); [vLLM blog](https://vllm.ai/blog/transformers-backend/).
- **NNx's Hub `config.json` is `{"net_params": ..., "params": ...}`** (`docs/hub.md:137-142`). It has no `architectures` field, so it cannot match any vLLM registry key. That contradicts the doc claim that NNx safetensors are "readable by … vLLM / AutoGPTQ" (`docs/hub.md:5-7`). AutoGPTQ itself is dropped from Transformers — [Transformers GPTQ docs](https://huggingface.co/docs/transformers/v5.3.0/quantization/gptq).
- **PyTorch ≥2.9 defaults `torch.onnx.export` to `dynamo=True`** — [2.9.0 notes mirror](https://newreleases.io/project/pypi/torch/release/2.9.0). NNx defaults `dynamo=False` (`src/nnx/nn/nn_model.py:4344`).
- **ExecuTorch 1.6 pins `torch==2.15.0` and `torchao>=0.18.0`** — [executorch wheel METADATA](https://files.pythonhosted.org/packages/0d/47/55fe623e4adaa924e1de246cf239f97f6c59ab5fbc771c43abbda7610fab/executorch-1.6.0-cp313-cp313-manylinux_2_28_x86_64.whl).
- **NNx's QAT uses the legacy torchao quantizer** (`src/nnx/quantize/qat.py:95`). torchao 0.18's recommended path is `QATConfig` (`torchao/quantization/qat/api.py:43`) — [torchao wheel](https://files.pythonhosted.org/packages/c4/4d/485477bb8f05bd501016059c6d8abd742f830cb1b24ab7704e086c7cc35a/torchao-0.18.0-py3-none-any.whl).
- **MAPIE's API is sklearn-estimator-based** (`estimator: ClassifierMixin`, `prefit=True`) — [mapie wheel](https://files.pythonhosted.org/packages/67/d2/c2a652d10310b8e10731bcff875d0dd1b2fe1e682e73579ef33f428ad6ba/mapie-1.6.0-py3-none-any.whl). TorchCP is LGPL-3.0 — [arXiv](https://arxiv.org/html/2402.12683v5).
- **nnsight already wraps arbitrary `nn.Module`s** (`NNsight(Envoy)`) but hard-requires `transformers` — [nnsight sdist PKG-INFO](https://files.pythonhosted.org/packages/81/38/cae5e5b4dae82888b88ff9bfe7a7aa7e0f8024f1060532ac759ae00fe49d/nnsight-0.8.4.tar.gz).
- **Ray churn.** Ray Train V2 became the default in 2.51, and `Tuner(trainer)` is deprecated — [Ray docs](https://docs.ray.io/en/master/train/user-guides/hyperparameter-optimization.html).
- **Trackio** is a drop-in for the `wandb.init/log/finish` API — [Trackio docs](https://huggingface.co/docs/trackio/en/index).

### Inferences
Per-library decisions with reasons (value / maintenance judgments are my inference):

- **Inference and export**
  - *ONNX Runtime — integrate (extend).* NNx already depends on it, and the conformance harness exists. Add profiles for `TransformerNN` (with KV-cache off), `ConvNN` and quantized models. Change `to_onnx`'s default to `dynamo=True`, or emit a `FutureWarning`, to match PyTorch ≥2.9. Low maintenance.
  - *ExecuTorch — adapter.* It is NNx's only credible edge story and reuses `torch.export`. The exact torch pin forces a dedicated extra and CI lane, so the maintenance cost is medium.
  - *torch.export / AOTInductor — thin adapter* (`to_pt2`). Very low code; mark it experimental because AOTI was "prototype" in 2.9 docs.
  - *TensorRT / TensorRT-LLM — ignore direct.* NVIDIA-only, proprietary or mixed licences, heavy CI. Users reach TensorRT through ORT's TensorRT EP (inference, not verified here) and TensorRT-LLM through the HF export.
  - *llama.cpp — fix the existing writer* (stock `llama` mode + executed parity through `llama-cpp-python`). Highest value per line of code: one parameter plus one test.
  - *vLLM / SGLang / MLX / TensorRT-LLM — integrate via format, not plugins.* A vLLM out-of-tree plugin would track vLLM's fast internals (31 releases in 2026) and is the wrong trade-off.
- **Quantization**
  - *torchao — deepen.* Expose generic `AOBaseConfig`s and migrate QAT to `QATConfig` before the legacy quantizer disappears.
  - *bitsandbytes* — only as a QLoRA backend for the PEFT researcher.
  - *llm-compressor / GPTQModel* — users run them on the HF export; there is nothing to own in NNx.
  - *HQQ / optimum-quanto / AutoGPTQ* — ignore.
- **Tracking**
  - *MLflow — adapter* (most requested in enterprises; stable fluent API).
  - *W&B — enrich* the existing callback.
  - *Trackio — free* via the W&B API; document `WandbCallback(wandb_run=trackio.init(...))` or a tiny subclass.
  - *DVC / ClearML / Aim — ignore* (DVC overlaps NNx's content addressing; Aim is inactive).
- **HPO**
  - *Optuna* — keep. NNx's validated-plan search is a differentiator. Add multi-worker execution through Optuna storage instead of Ray.
  - *Ray Tune / Ax / SMAC* — ignore (Ax-style Bayesian optimization is reachable via Optuna's GPSampler/BoTorch sampler).
- **Domain**
  - *PyG* — tighten (`from_pyg`, PyG 2.8 lane).
  - *DGL* — drop.
  - *timm / diffusers* — docs recipes only.
  - *sentence-transformers / torchvision* — keep, with version lanes.
  - *HF Hub* — add `library_name: nnx` and tags (cheap discoverability; closes `docs/comparison.md:143`).
- **Evaluation and uncertainty**
  - *Conformal (MAPIE / TorchCP / crepes) — replicate natively.* The algorithms are short, NNx's split-id and JSON-artifact discipline is the value, and copying TorchCP code is licence-incompatible. Optionally add `as_sklearn_classifier()` so users can run MAPIE's richer menu (risk control, Venn-Abers) themselves.
  - *netcal / torch-uncertainty — replicate* vector/matrix scaling and adaptive ECE.
  - *lm-eval — adapter*, plus free use via the HF export.
  - *torchmetrics — ignore*; NNx accepts any callable metric.
- **Interpretability**
  - *Captum* — keep.
  - *nnsight / TransformerLens* — free via HF export plus docs recipes. Do not add dependencies (nnsight pulls `transformers`).
  - *SAELens* — ignore.
- **Data**
  - *HF datasets* — thin adapter plus provenance identity.
  - *Others* — ignore for NNx's single-node scope.

### Gaps
- That a relabelled NNx GGUF actually produces matching logits in stock llama.cpp is **not executed** here. Remaining risks:
  - tokenizer pre-tokenizer handling (`"default"` vs NNx's Whitespace pre-tokenizer, `writer.py:286`);
  - the hard-coded `rms_eps`;
  - the BOS/EOS special-token ids.

  A parity test is required before any claim.
- The exact interleaved→rotate-half permutation for the HF export (see opp. #1) is inference from the standard Meta→HF LLaMA conversion. It must be confirmed by a `transformers` logit-parity test.

---

## 4. Top 10 opportunities ranked by value / effort, with API sketches

### Takeaway
The ranking favours format exporters and thin, optional, lazily imported adapters that reuse NNx's existing conformance harness, artifact manifests and refusal semantics. Items 1–4 deliver the most user-visible value (serving, local runtimes, enterprise tracking, statistically guaranteed decisions) for days-not-weeks effort each. Effort and value ratings are my estimates (inference).

### Cited Findings
The evidence for each item is cited in sections 1–3. API sketches follow NNx idioms:
- module-level functions per subsystem (`nnx.interop.write_gguf(net, tokenizer, path)`, `src/nnx/interop/gguf/writer.py:137`);
- frozen params with builders (`docs/capabilities.md:250-255`);
- JSON artifacts with `save`/`load` (`TemperatureCalibrator`, `src/nnx/calibration.py:555`);
- explicit split ids (`calibration.py:905-918`);
- callbacks declaring `distributed` (`src/nnx/nn/callbacks.py:34-45`);
- extras that raise an `ImportError` naming the extra (`src/nnx/quantize/ptq.py:90-96`).

### Inferences

**1. HF-Llama checkpoint export for `TransformerNN`** — value: very high; effort: S–M. Module: new `src/nnx/interop/hf_llama.py`, plus an `export_conformance` profile.
- Unlocks vLLM, SGLang, TensorRT-LLM, MLX-LM, lm-eval `hf`, TransformerLens `TransformerBridge`, nnsight `LanguageModel`, optimum-executorch and llama.cpp's own converter.
```python
from nnx.interop import export_hf_llama          # extra: hf-export = ["safetensors>=0.7"]
info = export_hf_llama(net, tokenizer, "out/llama-hf", dtype="bf16")
# writes config.json {"architectures": ["LlamaForCausalLM"], "hidden_size": d_model,
#   "num_attention_heads": n_heads, "num_key_value_heads": n_heads, "rms_norm_eps": 1e-6,
#   "rope_theta": params.rope_base, "tie_word_embeddings": params.tie_embeddings, ...},
#   model.safetensors (HF names; q_proj/k_proj rows permuted per head from NNx's
#   consecutive-pair RoPE layout to HF rotate-half), tokenizer.json, generation_config.json,
#   nnx_export_manifest.json (SHA-256 per file, written last). Refuses PEFT adapters,
#   unbaked hooks and extra state_dict keys exactly as write_gguf does.
nnx.export_conformance.run_profile("transformer-hf-llama-cpu")   # transformers logits vs NNx logits
# downstream: `vllm serve out/llama-hf` | sglang | `mlx_lm.convert --hf-path out/llama-hf`
```
- Also correct `docs/hub.md:5-7` (the NNx Hub layout is not vLLM-loadable).

**2. Stock-llama.cpp GGUF mode with executed parity** — value: high; effort: S. Module: `src/nnx/interop/gguf/writer.py`, `src/nnx/export_conformance.py`, `docs/gguf.md`.
```python
from nnx.interop import write_gguf
write_gguf(net, tokenizer, "out/model.gguf", architecture="llama")   # today refused by docs guidance
# new profile: load with llama-cpp-python (extra: gguf-run = ["llama-cpp-python>=0.3.38"]),
# compare per-token logits on fixed prompts; record level="executed" only on pass.
nnx.export_conformance.run_profile("transformer-gguf-llamacpp-cpu")
# then stock tools work: `llama-quantize model.gguf model.Q4_K_M.gguf Q4_K_M`, `ollama create`
```
- Rewrite `docs/gguf.md:154-161`: the RoPE concern applies to HF loaders, not to llama.cpp's `llama` arch.

**3. Tracker protocol + `MLflowCallback` (and Trackio)** — value: high; effort: S. Module: `src/nnx/nn/callbacks.py`, or a new `src/nnx/tracking.py`.
```python
from nnx.tracking import MLflowCallback          # extra: mlflow = ["mlflow-skinny>=3.0"]
model.train(params, callbacks=[MLflowCallback(
    experiment="churn", log_artifacts=("run.yaml", "provenance"), log_checkpoints=("BEST",),
)])
# params: flattened NNModelParams/NNTrainParams.state(); tags: nnx.run_id, nnx.attempt_id,
# nnx.manifest_sha256; metrics: train/*, val/*, monitor/* per epoch (+ on_optimizer_update
# when asked); distributed = "writer". Same sink drives TensorBoard/W&B; Trackio via:
WandbCallback(wandb_run=trackio.init(project="churn"))
```
- `mlflow-skinny` keeps the dependency light (inference; the 3.18 wheel depends on `mlflow-skinny==3.18.0`).

**4. Native conformal prediction (`nnx.conformal`)** — value: high; effort: M. Module: new `src/nnx/conformal.py`, plus `calibration.py`, `abstention.py` and `bundles.py` (calibrator records).
```python
from nnx.conformal import fit_conformal_sets, fit_conformal_intervals
cp = fit_conformal_sets(cal_logits, cal_targets, model_id=mid, split_id="cal",
                        test_split_id="test", labels=labels, score="aps",   # "lac" | "aps" | "raps"
                        alpha=0.1, mondrian=False, calibrator=temperature)  # -> ConformalSets (JsonArtifact)
sets = cp.predict_sets(test_logits)                 # ids, member masks, set sizes
rep = cp.coverage_report(test_logits, test_targets, split_id="test")   # coverage, mean size, per-class
policy = AbstentionPolicy.from_conformal(cp, max_set_size=1)          # abstain when |set| > 1
iv = fit_conformal_intervals(lo, hi, y_cal, alpha=0.1, method="cqr", ...)   # regression
```
- Optional `nnx.conformal.as_sklearn_classifier(model)` lets MAPIE users bring NNx models (no dependency).

**5. Config-generic torchao quantization + `QATConfig` migration** — value: medium-high; effort: S. Module: `src/nnx/quantize/ptq.py`, `src/nnx/quantize/qat.py`.
```python
from nnx.quantize import quantize, QuantSpec
m4 = quantize(model, QuantSpec.builder().int4_weight_only(group_size=128).build())
m8 = quantize(model, QuantSpec.builder().int8_dynamic().build())          # Int8DynamicActivationInt8WeightConfig
mf = quantize(model, QuantSpec.builder().float8_dynamic().build())        # CUDA sm_89+
cb = QATLifecycleCallback(QuantSpec.builder().int4_weight_only(group_size=32).build())  # QATConfig prepare/convert
```
- The spec is recorded as a checkpoint transform so `from_checkpoint` rebuilds the topology. Keep `"8da4w"` as an alias.

**6. Export front door: `.pt2` (AOTInductor) and ExecuTorch `.pte`** — value: medium; effort: M. Module: `src/nnx/nn/nn_model.py` (beside `to_onnx`) and `src/nnx/export_conformance.py`.
```python
model.to_pt2("out/model.pt2", example_input, aoti=True)                 # torch.export + aoti_compile_and_package
model.to_executorch("out/model.pte", example_input, backend="xnnpack")  # extra: executorch (own CI lane)
nnx.export_conformance.run_profile("feedfwd-fp32-executorch-xnnpack")   # ExecuTorch runtime vs eager
```
- In the same PR, flip `to_onnx(dynamo=...)` to follow PyTorch ≥2.9, or warn.

**7. Calibration breadth: vector/matrix scaling and adaptive/classwise ECE** — value: medium; effort: S. Module: `src/nnx/calibration.py`.
```python
fit = nnx.calibration.fit_vector_scaling(logits, targets, model_id=mid, split_id="cal", test_split_id="test")
nnx.calibration.expected_calibration_error(bins, kind="adaptive")   # equal-mass bins; also "classwise"
```

**8. HF `datasets` adapter + dataset identity in provenance** — value: medium; effort: S. Module: `src/nnx/nn/dataset/`, `src/nnx/provenance.py`.
```python
ds = datasets.load_dataset("org/name", revision="<sha>")
ref = nnx.provenance.IdentityRef.from_hf_dataset(ds["train"])     # repo id, revision, config, split, fingerprint
data = NNTabularDataset.from_hf(ds, features=[...], target="label", id_column="id")
manifest = ExperimentManifest(..., data={"train": ref})
```

**9. Multi-worker `nnx.search` through Optuna storage** — value: medium; effort: S–M. Module: `src/nnx/search.py`.
```python
res = nnx.search.search(plan, space, apply=apply, monitor=mon, budget=SearchBudget(trials=64),
                        study_name="lr", storage=nnx.search.journal_storage("runs/lr.journal"))
# run the same script in N processes/GPUs; budget counted study-wide (already counts all trials,
# search.py docstring), orphaned-trial accounting already exists.
```
- Document Ray Tune (`OptunaSearch` + ASHA) as an external recipe rather than an adapter.

**10. lm-evaluation-harness adapter for `GenerativeNNModel`** — value: medium; effort: S–M. Module: `src/nnx/lm_tasks.py`.
```python
from nnx.lm_tasks import lm_eval_model            # registers "nnx" via lm_eval.api.registry.register_model
import lm_eval
res = lm_eval.simple_evaluate(model=lm_eval_model(gen_model, batch_size=8),
                              tasks=["lambada_openai", "hellaswag"])
# implements loglikelihood / loglikelihood_rolling / generate_until on top of
# GenerativeNNModel.generate and the CausalLMTask NLL path.
```

**Honourable mentions (XS each):**
- `library_name: nnx` + tags in the Hub model card (`nn_model.py:4715`).
- `GraphCollection.from_pyg(dataset)` plus a PyG 2.8 CI lane.
- An nnsight recipe in docs: `NNsight(model.net)`, no dependency.
- Version lanes for huggingface_hub 2.x and sentence-transformers 6.x, since NNx pins have no ceilings (`pyproject.toml:164,172`).

### Gaps
- Effort sizes are estimates. None of the API sketches has been prototyped or tested.
- Value rankings are judgment calls, not measured user demand: no NNx user survey or issue tracker data was available.
- How Optuna 5 handles concurrent workers on `JournalStorage` with NNx's `_TrialControl` (`search.py:346`) budget accounting needs a test.
