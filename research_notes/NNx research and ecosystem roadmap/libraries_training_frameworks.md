# Open-source deep-learning training frameworks and high-level libraries vs NNx (as of 2026-12-03)

Scope and method. NNx side: read-only checkout `nnx-develop` at develop `5235014f` (NNx `0.5.0`); every NNx claim cites `path:line` in that checkout. Competitor side: (a) PyPI JSON API queried on 2026-12-03 for versions, release dates and licence fields (script `scratchpad/research/frameworks/pypi_versions.py`); (b) GitHub repository pages fetched on 2026-12-03 for stars and status (WebFetch); (c) release wheels downloaded with `pip download --no-deps` and read with grep/unzip (never imported) to confirm APIs: lightning 2.6.6, transformers 5.25.1, accelerate 1.16.0, peft 0.22.0, trl 1.19.0, keras 3.15.1, skorch 1.4.0, pytorch-ignite 0.5.5, fastai 2.8.12, optax 0.2.9, equinox 0.13.8, flax 0.12.12, nnx 0.0.8; (d) web search for release notes and comparisons. pypistats.org, pepy.tech, flax.readthedocs.io, pytorch.org and keras.io were not reachable from this session (DNS/proxy refusal), so download numbers are partial and come from search snippets. Scores (✅ strong / ◐ partial / ✗ absent / n/a out of scope) are the researcher's judgement built from the cited facts, so they are listed under Inferences.

Scratch files: `/tmp/claude-0/-home-user-NNx/11f05a29-8365-5138-9342-787fd28b7c18/scratchpad/research/frameworks/` (`pypi_versions.py`, `smoke.py`, `bench.py`, unpacked wheels under `x/` and `xj/`).

## For each library: version, release cadence, adoption, licence, design philosophy and features

### Takeaway
Late 2026 has split into (1) general training loops (Lightning/Fabric, HF Trainer + Accelerate, Keras 3, Ignite), which stay healthy but release slowly; (2) a fast-moving LLM post-training stack (Transformers v5, TRL 1.x, PEFT, Axolotl, Unsloth) shipping weekly to monthly; and (3) scale-out systems (torchtitan, DeepSpeed, Megatron Core). Several libraries in the brief are dead or paused: MosaicML Composer and LLM Foundry were archived on 2026-10-23, torchtune stopped active development in July 2025, torchforge has paused, and NeMo has pivoted to speech. NNx (3 GitHub stars, first PyPI release June 2026) is a single-maintainer project competing on rigour, not scale.

### Cited Findings

**Status changes (drop or flag)**
- MosaicML Composer: GitHub banner "This repository was archived by the owner on Oct 23, 2026. It is now read-only"; 5.5k stars — [GitHub mosaicml/composer](https://github.com/mosaicml/composer). Last PyPI release `composer` 0.32.1 on 2025-07-26 (no 2026 releases) — [PyPI composer](https://pypi.org/project/composer/#history).
- LLM Foundry: archived on Oct 23, 2026; 4.5k stars — [GitHub mosaicml/llm-foundry](https://github.com/mosaicml/llm-foundry). Last PyPI release 0.22.0 on 2025-07-29 — [PyPI llm-foundry](https://pypi.org/project/llm-foundry/#history).
- torchtune: the README says "Torchtune is no longer actively maintained: torchtune development wound down in 2025"; 5.8k stars — [GitHub meta-pytorch/torchtune](https://github.com/meta-pytorch/torchtune). The issue "The future of torchtune" (2025-07-15) says "we are stopping active development on torchtune, effective immediately", with critical fixes only during 2025. A maintainer later confirmed torchforge as the successor — [torchtune#2883](https://github.com/meta-pytorch/torchtune/issues/2883). Last PyPI release 0.6.1 on 2025-04-07 — [PyPI torchtune](https://pypi.org/project/torchtune/#history).
- torchforge (the torchtune successor): the repo now says "Development in Forge has paused" and that LLM training at PyTorch is being consolidated into torchtitan; 708 stars; BSD-3-Clause — [GitHub meta-pytorch/torchforge](https://github.com/meta-pytorch/torchforge). PyPI: only 0.0.1 and 0.1.0rc1 (2025-10-22) — [PyPI torchforge](https://pypi.org/project/torchforge/#history).
- NeMo: "This repo has pivoted to focus on audio, speech, and multimodal LLMs". The final release before the split was v2.7.3, and NeMo Speech 3.0 is v3.0.0; 18.8k stars; Apache-2.0 — [GitHub NVIDIA-NeMo/NeMo](https://github.com/NVIDIA-NeMo/NeMo). PyPI `nemo-toolkit` 3.0.0 on 2026-08-07 — [PyPI nemo-toolkit](https://pypi.org/project/nemo-toolkit/#history).
- Megatron: "2026/11: Megatron Bridge will be merged into the Megatron-LM repository" — [GitHub NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM).
- skorch: the README describes the project as being in a "low development stage". Feature development has stopped, though maintenance continues — [GitHub skorch-dev/skorch](https://github.com/skorch-dev/skorch).
- LitGPT has had only one release in 2026 (0.5.13 on 2026-07-03) — [PyPI litgpt](https://pypi.org/project/litgpt/#history).

**Release table (versions and dates from PyPI JSON, 2026-12-03; stars from GitHub pages on the same day)**

| Library | Latest (date) | Releases 2025 / 2026 | Cadence 2026 | Stars | Licence |
|---|---|---|---|---|---|
| lightning / pytorch-lightning | 2.6.6 (2026-09-10); 2.6.0 on 2025-11-28 | 12 / 4 (pytorch-lightning) | patch about every 2–4 months | 31.5k | Apache-2.0 |
| transformers | 5.25.1 (2026-12-02); 5.0.0 on 2026-01-26 | 38 / 53 | weekly | 169.6k | Apache-2.0 |
| accelerate | 1.16.0 (2026-11-16) | 14 / 4 | quarterly | 10.0k | Apache-2.0 |
| trl | 1.19.0 (2026-11-25); 1.0.0 on 2026-03-30 | 25 / 36 | about every 1–2 weeks | 19.9k | Apache-2.0 |
| peft | 0.22.0 (2026-11-19) | 8 / 9 | about every 6–8 weeks | 21.9k | Apache-2.0 |
| keras | 3.15.1 (2026-07-29), with a parallel 3.12.x maintenance line | 11 / 10 | none Aug–Nov 2026 | 64.5k | Apache-2.0 |
| fastai | 2.8.12 (2026-09-09) | 8 / 6 | patch-level only | 28.3k | Apache-2.0 |
| composer (archived) | 0.32.1 (2025-07-26) | 5 / 0 | dead | 5.5k | licence not checked |
| llm-foundry (archived) | 0.22.0 (2025-07-29) | 9 / 0 | dead | 4.5k | licence not checked |
| skorch | 1.4.0 (2026-05-14) | 4 / 1 | maintenance | 6.2k | BSD-3-Clause |
| pytorch-ignite | 0.5.5 stable (2026-07-22); nightly 0.6.0.dev to 2026-11-24 | 2 stable in 2025 / 2 stable in 2026, plus nightlies | about 2 stable releases a year | 4.8k | BSD-3-Clause |
| torchtune (unmaintained) | 0.6.1 (2025-04-07) | 2 / 0 | dead | 5.8k | BSD-3-Clause |
| torchtitan | 0.4.0 (2026-10-28) | 3 / 3 | quarterly | 6.0k | BSD-3-Clause |
| deepspeed | 0.20.2 (2026-11-28) | 18 / 19 | about every 2–3 weeks | 43.4k | Apache-2.0 |
| megatron-core | 0.20.1 (2026-11-19) | many dev builds / 16 | monthly | 18.6k (Megatron-LM) | Apache-2.0 |
| nemo-toolkit | 3.0.0 (2026-08-07) | 26 / 7 | slowing (speech pivot) | 18.8k | Apache-2.0 |
| axolotl | 0.21.1 (2026-10-27) | 14 / 12 | monthly | 12.8k | Apache-2.0 |
| unsloth | 2026.11.13 (2026-11-30) | 124 / 117 | 2–3 a week (calendar versions) | 80.7k | Apache-2.0 core; AGPL-3.0 Studio UI |
| litgpt | 0.5.13 (2026-07-03) | 8 / 1 | slowing | 13.8k | Apache-2.0 |
| flax | 0.12.12 (2026-10-27) | 11 / 10 | monthly | 7.4k | Apache-2.0 |
| equinox | 0.13.8 (2026-05-05) | 7 / 6 | about every 1–2 months | 3.0k | Apache-2.0 |
| optax | 0.2.9 (2026-11-11) | 2 / 3 | slow | 2.4k | Apache-2.0 |
| **thekaveh-nnx (NNx)** | 0.5.0 (2026-11-26); first 0.2.0 on 2026-06-14 | 0 / 10 | about every 2 weeks | **3** (1 fork) | Apache-2.0 |

Sources: [PyPI release histories](https://pypi.org/) (`https://pypi.org/pypi/<pkg>/json` for every package above); stars and licences from the GitHub pages: [Lightning](https://github.com/Lightning-AI/pytorch-lightning), [Transformers](https://github.com/huggingface/transformers), [Accelerate](https://github.com/huggingface/accelerate), [TRL](https://github.com/huggingface/trl), [PEFT](https://github.com/huggingface/peft), [Keras](https://github.com/keras-team/keras), [fastai](https://github.com/fastai/fastai), [skorch](https://github.com/skorch-dev/skorch), [Ignite](https://github.com/pytorch/ignite), [torchtitan](https://github.com/pytorch/torchtitan), [DeepSpeed](https://github.com/deepspeedai/DeepSpeed), [Megatron-LM](https://github.com/NVIDIA/Megatron-LM), [Axolotl](https://github.com/axolotl-ai-cloud/axolotl), [Unsloth](https://github.com/unslothai/unsloth), [LitGPT](https://github.com/Lightning-AI/litgpt), [Flax](https://github.com/google/flax), [Equinox](https://github.com/patrick-kidger/equinox), [Optax](https://github.com/google-deepmind/optax), [NNx](https://github.com/thekaveh/nnx).

**Downloads (partial; snapshot dates unclear)**
- pytorch-lightning: about 11.36M downloads in the last 30 days (pepy.tech; the page listed 2.6.4 as latest, so the snapshot predates 2026-09-10) — [pepy pytorch-lightning](https://pepy.tech/project/pytorch-lightning).
- accelerate: about 20.06M in 30 days (pepy.tech; the page listed 1.15.0 as latest, so Sep–Nov 2026) — [pepy accelerate](https://pepy.tech/projects/accelerate).
- transformers: about 2.34 billion total downloads (pepy.tech; no monthly figure in the snippet) — [pepy transformers](https://pepy.tech/projects/transformers).
- unsloth: about 2.19M in the last month (pypistats snippet, date unclear) — [pypistats unsloth](https://pypistats.org/packages/unsloth).
- TRL: "3M monthly downloads" at v1.0 (March 2026) — [AlphaSignal](https://alphasignal.ai/news/hugging-face-s-trl-hits-v1-0-with-3m-monthly-downloads-and-a-stability-promise).
- Keras README: "nearly three million developers" use Keras 3 — [GitHub keras-team/keras](https://github.com/keras-team/keras).

**Per-library profiles (features grouped by rubric dimension)**

*PyTorch Lightning 2.6 + Lightning Fabric*
- Philosophy: organise PyTorch code into a `LightningModule` and let a `Trainer` run the engineering. Fabric is the "build your own trainer" layer. Its README lists strategies `ddp`, `deepspeed` and `fsdp`, multi-node, TPU and precision such as `"16-mixed"` — [GitHub Lightning](https://github.com/Lightning-AI/pytorch-lightning).
- Training loop & callbacks: `lightning/pytorch/callbacks/callback.py` defines 36 `on_*` hooks. The 2.6.6 callbacks package includes BatchSizeFinder, DeviceStatsMonitor, EarlyStopping, BaseFinetuning, GradientAccumulationScheduler, LambdaCallback, LearningRateFinder, LearningRateMonitor, ModelCheckpoint, ModelSummary, OnExceptionCheckpoint, BasePredictionWriter, ModelPruning, RichModelSummary, SpikeDetection, StochasticWeightAveraging, ThroughputMonitor, Timer and WeightAveraging (EMA/SWA over `torch.optim.swa_utils.AveragedModel`) — [lightning 2.6.6 wheel](https://pypi.org/project/lightning/2.6.6/) (`lightning/pytorch/callbacks/`).
- Distributed: PyTorch strategies `ddp`, `deepspeed`, `fsdp`, `model_parallel` and `xla`. Fabric adds `dp` and `xla_fsdp`. `ModelParallelStrategy` is marked experimental and "supports up to 2D parallelism" — [lightning 2.6.6 wheel](https://pypi.org/project/lightning/2.6.6/) (`strategies/`, `strategies/model_parallel.py:60-65`).
- Precision: `"transformer-engine"`, `"transformer-engine-float16"`, `"16-true"`, `"16-mixed"`, `"bf16-true"`, `"bf16-mixed"`, `"32-true"` and `"64-true"`, plus bitsandbytes and DeepSpeed/FSDP/XLA precision plugins — [lightning 2.6.6 wheel](https://pypi.org/project/lightning/2.6.6/) (`fabric/plugins/precision/precision.py:25-35`, `pytorch/plugins/precision/`).
- Tracking: loggers for Comet, CSV, LitLogger, MLflow, TensorBoard and W&B. The Neptune logger is now a stub that always raises `RuntimeError` ("Neptune has been sunset. Please migrate to LitLogger") — [lightning 2.6.6 wheel](https://pypi.org/project/lightning/2.6.6/) (`pytorch/loggers/neptune.py:18-40`). Neptune support was removed in the 2.6.4 patch — [newreleases 2.6.4](https://newreleases.io/project/pypi/lightning/release/2.6.4).
- Config/CLI: `LightningCLI` built on `jsonargparse[signatures]>=4.27.7` — [lightning 2.6.6 wheel](https://pypi.org/project/lightning/2.6.6/) (`pytorch/cli.py:39`).
- 2.6.0 (Nov 2025) added the `WeightAveraging` callback and a Torch-TensorRT integration — [newreleases 2.6.0](https://newreleases.io/project/pypi/lightning/release/2.6.0).
- Export: TorchScript and ONNX — [GitHub Lightning](https://github.com/Lightning-AI/pytorch-lightning).

*Hugging Face Transformers v5 Trainer + Accelerate*
- Transformers v5 positions itself as "the model-definition framework"; "Training frameworks, inference engines, and local runtimes build on that definition" — [GitHub transformers](https://github.com/huggingface/transformers). The v5 announcement blog is dated 2025-12-01, and the final 5.0.0 reached PyPI on 2026-01-26 — [HF blog transformers-v5](https://huggingface.co/blog/transformers-v5); [PyPI transformers](https://pypi.org/project/transformers/#history). InfoQ reports that TensorFlow and Flax support is being sunset and that `transformers serve` (an OpenAI-compatible API) was added — [InfoQ](https://infoq.com/news/2025/12/transformers-hugging-face/).
- Trainer: `TrainingArguments` has 114 `field(...)` entries, including `torch_compile`, `fsdp`, `deepspeed`, `parallelism_config`, `accelerator_config`, `neftune_noise_alpha`, `use_liger_kernel`, `gradient_checkpointing`, `auto_find_batch_size`, `hub_strategy`, `report_to`, `average_tokens_across_devices` and `tf32/bf16/fp16`. `OptimizerNames` has about 42 entries — [transformers 5.25.1 wheel](https://pypi.org/project/transformers/5.25.1/) (`training_args.py`). `TrainerCallback` has 16 event hooks (on_init_end, train/epoch/step/substep begin and end, pre/optimizer_step, evaluate, predict, prediction_step, save, log, push_begin) and a `TrainerControl` object — (`trainer_callback.py:295-429`).
- Tracking: `report_to` covers azure_ml, comet_ml, mlflow, neptune, tensorboard, trackio, wandb, codecarbon, clearml, dagshub, flyte, dvclive, swanlab and kubeflow (14) — (`integrations/integration_utils.py:2643-2658`).
- HPO: `Trainer.hyperparameter_search` with backends optuna, ray and wandb — (`trainer_utils.py:498-501`, `trainer.py:4554`).
- Quantization integrations: ~25 modules, including aqlm, awq, bitnet, bitsandbytes, compressed_tensors, eetq, fbgemm_fp8, finegrained_fp8, fp_quant, ggml/gguf, higgs, hqq, mxfp4, nvfp4, quanto, sinq, spqr, torchao and vptq — (`integrations/`).
- Export: the v5 `exporters` package has dynamo, executorch, onnx and openvino exporters, onnxruntime fusions and runners. The v5 release notes say `export()` returns an `ExportedModel` that can be pushed to and loaded from the Hub — (`exporters/`); [GitHub transformers releases](https://github.com/huggingface/transformers/releases).
- Recent distributed changes: v5.23.0 builds the tp, ep and fsdp plans together; v5.24.1 allows expert parallelism without TP — [GitHub transformers releases](https://github.com/huggingface/transformers/releases).
- Accelerate: `ParallelismConfig` composes `dp_replicate_size`, `dp_shard_size`, `tp_size`, `cp_size` and `sp_size` (ND parallelism), with FP8 recipes `AORecipeKwargs` (torchao) and `TERecipeKwargs` (Transformer Engine) — [accelerate 1.16.0 wheel](https://pypi.org/project/accelerate/1.16.0/) (`parallelism_config.py:39-60`, `utils/dataclasses.py:285,333`). The README describes `accelerate config` / `accelerate launch`, multi-node and TPU, and lists DeepSpeed, FSDP and Megatron-LM as experimental — [GitHub accelerate](https://github.com/huggingface/accelerate).

*TRL 1.x*
- v1.0 blog "TRL v1.0: Post-Training Library Built to Move with the Field" (2026-03-27); 1.0.0 on PyPI 2026-03-30. It promises semantic-versioned stable APIs, keeps research code in `trl.experimental`, and names next priorities as async GRPO, scaling, and "making training legible enough that agents can inspect and steer it" — [HF blog trl-v1](https://huggingface.co/blog/trl-v1); [MarkTechPost](https://www.marktechpost.com/2026/04/01/hugging-face-releases-trl-v1-0-a-unified-post-training-stack-for-sft-reward-modeling-dpo-and-grpo-workflows/). Coverage reports "75+ post-training methods" — [AlphaSignal](https://alphasignal.ai/news/hugging-face-s-trl-hits-v1-0-with-3m-monthly-downloads-and-a-stability-promise).
- Stable trainers in 1.19.0: SFT, DPO, GRPO, AsyncGRPO, RLOO, KTO, Reward and Distillation. Experimental: a2po, async_distillation, BEMA ref model, CPO, GKD, GMPO, GOLD, Harbor, IW-OPD, Online DPO, OpenReward, ORPO, SDFT, SDPO and server distillation — [trl 1.19.0 wheel](https://pypi.org/project/trl/1.19.0/) (`trl/trainer/`, `trl/experimental/`).
- AsyncGRPO generates rollouts on a separate vLLM server. The CLI has `trl sft|dpo|kto`. Trainers support DDP, DeepSpeed ZeRO and FSDP through Accelerate, with PEFT and Unsloth integrations — [GitHub TRL](https://github.com/huggingface/trl).

*PEFT 0.22*
- PEFT 0.22.0 ships 45+ tuner families: adalora, adamss, adaption_prompt, beft, boft, c3a, cartridge, cpt, deft, delora, fourierft, frod, glora, gralora, hira, hra, ia3, lily, ln_tuning, loha, lokr, lora (with DoRA and QLoRA via bitsandbytes), miss, mixed, multitask_prompt_tuning, oft, osf, p_tuning, paca, peanut, poly, prefix_tuning, prompt_tuning, psoft, pvera, randlora, road, shadow, shira, supertuning, tinylora, trainable_tokens, unilora, vblora, vera, waveft and xlora. It also has `merge_and_unload` and `add_weighted_adapter` — [peft 0.22.0 wheel](https://pypi.org/project/peft/0.22.0/) (`peft/tuners/`, `mixed_model.py:328`, `tuners/lora/model.py:797`).
- Multi-adapter support through `add_adapter`, `load_adapter` and `set_adapter` — [GitHub PEFT](https://github.com/huggingface/peft).
- Transformers v5 now requires `peft>=0.22.0` — [GitHub transformers releases](https://github.com/huggingface/transformers/releases).

*Keras 3 (multi-backend)*
- Backends are JAX, TensorFlow, PyTorch and OpenVINO (inference only), selected by `KERAS_BACKEND` before import. Keras accepts `tf.data` or PyTorch `DataLoader` inputs and lists PyTorch 2.6.0 as the minimum — [GitHub Keras](https://github.com/keras-team/keras).
- Quantization modes `("int8", "float8", "int4", "gptq", "awq")` through `Model.quantize(mode=...)` — [keras 3.15.1 wheel](https://pypi.org/project/keras/3.15.1/) (`dtype_policies/dtype_policy.py:6`, `models/model.py:450`).
- `Model.export` formats: `"tf_saved_model"`, `"onnx"`, `"openvino"`, `"litert"` and `"torch"` — (`models/model.py:657-696`).
- Distribution API (`DeviceMesh`, `TensorLayout`, `DataParallel`, `ModelParallel`, `LayoutMap`) has backend implementations only for JAX and TensorFlow, not PyTorch — (`distribution/distribution_lib.py:155-775`; `backend/{jax,tensorflow}/distribution_lib.py`).
- Built-in LoRA through `enable_lora()` on Dense, EinsumDense and Embedding — (`layers/core/dense.py:234`).
- EMA built into every optimizer (`use_ema=False, ema_momentum=0.99`), plus a `SwapEMAWeights` callback — (`optimizers/base_optimizer.py:75-76`, `callbacks/swap_ema_weights.py`).
- Fault tolerance through `BackupAndRestore` and an `OrbaxCheckpoint` callback — (`callbacks/backup_and_restore.py:9`, `callbacks/orbax_checkpoint.py`).
- KerasHub is a separate package (`keras-hub` 0.33.0, 2026-11-03; 19 releases in 2026) — [PyPI keras-hub](https://pypi.org/project/keras-hub/#history).

*fastai 2.8*
- Layered API, "approachable and rapidly productive" yet hackable. It has a two-way callback system that can change data, model or optimizer at any point, plus the DataBlock API — [GitHub fastai](https://github.com/fastai/fastai).
- Callbacks shipped: azureml, captum, channelslast, comet, fp16, mixup, tensorboard, tracker, wandb, schedule and more. `fastai/distributed.py` wraps DDP and uses `accelerate` when present — [fastai 2.8.12 wheel](https://pypi.org/project/fastai/2.8.12/) (`fastai/callback/`, `distributed.py:13-16`).

*PyTorch Ignite 0.5*
- An `Engine` plus events; any callable can be a handler; events can be filtered and custom events defined; "library, not framework" — [GitHub Ignite](https://github.com/pytorch/ignite).
- Handlers include checkpoint, early_stopping, `ema_handler`, lr_finder, param_scheduler, `time_limit`, `terminate_on_nan` and loggers for ClearML, MLflow, Neptune, Polyaxon, TensorBoard, Visdom, W&B and FB research. Metrics include fairness, gan, nlp, rec_sys, vision, clustering and HSIC/MMD packages — [pytorch-ignite 0.5.5 wheel](https://pypi.org/project/pytorch-ignite/0.5.5/) (`ignite/handlers/`, `ignite/metrics/`).

*skorch 1.4*
- scikit-learn-compatible wrappers (Pipeline, GridSearchCV) with callbacks such as LR schedulers, EpochScoring, EarlyStopping, Checkpoint and Freezer — [GitHub skorch](https://github.com/skorch-dev/skorch).
- Loggers: Neptune, W&B, TensorBoard, Sacred and MLflow. HF integration: tokenizers, `AccelerateMixin` and `HfHubStorage`. LLM `ZeroShotClassifier` / `FewShotClassifier` — [skorch 1.4.0 wheel](https://pypi.org/project/skorch/1.4.0/) (`callbacks/logging.py:67-971`, `hf.py:186-1118`, `llm/classifier.py:591,805`).

*Axolotl 0.21*
- One YAML config covers preprocessing, training, evaluation, quantization and inference.
- Methods: full FT, LoRA, QLoRA, GPTQ, QAT (int8/int4/FP8/NVFP4/MXFP4), FP8 mixed precision, DPO/IPO/KTO/ORPO, GRPO/GDPO, RM/PRM and multimodal.
- Parallelism: FSDP2, DeepSpeed, sequence parallel, multi-node (torchrun, Ray) and ND parallelism (CP+TP+FSDP).
- Kernels: Flash Attention 2/3/4, Liger, Cut Cross Entropy, SageAttention, Flex Attention, ScatterMoE and multipacking.
- 2026 additions: expert parallelism, Ringmaster context parallelism, async GRPO, GGUF export through `axolotl export` (2026/09) and selective activation checkpointing — [GitHub Axolotl](https://github.com/axolotl-ai-cloud/axolotl).

*Unsloth*
- Claims "2× faster with 70% less VRAM", with per-model notebook claims (for example gpt-oss 20B GRPO: 2× faster, 80% less memory). Self-reported, baseline not stated.
- Methods: LoRA, QLoRA, full FT, pretraining, RL/GRPO, DPO and FP8. Exports: GGUF, NVFP4 and FP8. Claims "Multi GPU setups" on NVIDIA/AMD/Intel. Has a Studio web UI (AGPL-3.0) — [GitHub Unsloth](https://github.com/unslothai/unsloth).
- Secondary comparisons dispute the scope of multi-GPU support and recommend prototyping in Unsloth, then moving to Axolotl for production — [MarkTechPost comparison 2026-07-22](https://www.marktechpost.com/2026/07/22/unsloth-vs-axolotl-vs-trl-vs-llama-factory-a-fine-tuning-framework-comparison-on-speed-vram-and-multi-gpu/); [particula.tech](https://particula.tech/blog/unsloth-vs-axolotl-vs-llama-factory-vs-trl).

*LitGPT*
- "No abstractions" single-file model implementations on Fabric. Pretrain, finetune, LoRA/QLoRA/Adapter/Adapter v2, FSDP, 4/8-bit quantization, YAML `config_hub` with CLI overrides, chat/serve/evaluate/export, 20+ model families — [GitHub LitGPT](https://github.com/Lightning-AI/litgpt).

*torchtitan 0.4*
- "A PyTorch native platform for training generative AI models".
- FSDP2/HSDP/DDP, TP and async TP, PP schedules (1F1B, Interleaved 1F1B, GPipe), context parallel (all-gather KV, Ulysses), MXFP8 and NVFP4, regional `torch.compile` with CUDA graphs, DCP with async saves, HF safetensors conversion, full/selective/regional activation checkpointing with CPU offload.
- Models: Llama 3, Qwen3, DeepSeek V3/V4, gpt-oss, FLUX. TitanRL (2026/08) adds GRPO/DAPO. Python recipes are selected with `--module/--config` — [GitHub torchtitan](https://github.com/pytorch/torchtitan).

*DeepSpeed 0.20*
- ZeRO / ZeRO-Infinity / ZeRO++, ZeRO-Offload, ZenFlow, SuperOffload, 3D parallelism, Ulysses SP, AutoTP for HF models, Muon optimizer, DeepCompile, Arctic Long Sequence Training, DeepSpeed-MoE and DeepNVMe. The 2025/12 news item announces "PyTorch-style backward and low-precision master states" — [GitHub DeepSpeed](https://github.com/deepspeedai/DeepSpeed).

*Megatron-LM / Megatron Core / Megatron Bridge*
- Parallelism: TP, PP, DP, EP, CP and Megatron FSDP (experimental). Precision: FP16/BF16/FP8/FP4 (MXFP8, NVFP4).
- Benchmark: DeepSeek-V3 on DGX-GB300 MXFP8 at 1,636 model TFLOPs/s per GPU (the news item says 1,648).
- 2026/10: a guide to reproducing runs, validating checkpoint resume and reducing determinism overhead at scale.
- Bridge converts HF↔Megatron checkpoints — [GitHub Megatron-LM](https://github.com/NVIDIA/Megatron-LM).

*JAX design references*
- Flax NNX: covered under its own key question below.
- Equinox: "models are just PyTrees"; filtered transformations; "Equinox isn't a framework"; `eqx.Module` only registers a PyTree — [GitHub Equinox](https://github.com/patrick-kidger/equinox). `eqx.tree_at` (functional model surgery) and `eqx.filter_grad` exist — [equinox 0.13.8 wheel](https://pypi.org/project/equinox/0.13.8/) (`_tree.py:58`, `_ad.py:185`).
- Optax: "small composable building blocks", with "readability and structuring code to match standard equations" — [GitHub Optax](https://github.com/google-deepmind/optax). It has `inject_hyperparams`, `MultiSteps` (gradient accumulation as an optimizer transform), contrib `muon` and `schedule_free_adamw` — [optax 0.2.9 wheel](https://pypi.org/project/optax/0.2.9/) (`schedules/_inject.py:65`, `transforms/_accumulation.py:239`, `contrib/_muon.py:524`, `contrib/_schedule_free.py:304`).

**Libraries not in the brief that matter in 2026 (PyPI data only; features not researched)**
- `ms-swift` 4.6.1 (2026-11-13; 32 releases in 2026); `openrlhf` 0.12.0 (2026-11-27; 22 releases in 2026); `verl` 0.9.1 (2026-09-20); `llamafactory` 0.9.5 (2026-05-30; 1 release in 2026); `oumi` 0.9 (2026-09-16); `nemo-automodel` 0.7.0 (2026-10-21); `megatron-bridge` 0.7.1 (2026-11-20). `nanotron` is dead (last release 0.4 on 2024-03-05) — [PyPI](https://pypi.org/) JSON for each package.

**NNx (as audited)**
- Package `thekaveh-nnx` 0.5.0, Apache-2.0, "Lightweight PyTorch training/eval/visualization toolkit" — `pyproject.toml:18-26`. GitHub: 3 stars, 1 fork, description "Lightweight PyTorch toolkit for training, fine-tuning, and exporting modern neural nets" — [GitHub thekaveh/nnx](https://github.com/thekaveh/nnx).
- Entry points: `NNModel` and `Trainer` plus the `train_step_fn` / `eval_step_fn` / `trainer_step_fn` hooks; content-addressed `runs/<id>/` — `docs/architecture.md:5-8`.
- `NNModel.train(params, callbacks, train_step_fn, eval_step_fn, salt, components, objective, provenance, history, compile, distributed)` — `src/nnx/nn/nn_model.py:5159-5172`.

### Inferences
- The brief's "MosaicML Composer / LLM Foundry" and "torchtune" entries should be dropped from the forward-looking comparison and kept only as history; `docs/comparison.md` still recommends Composer (§1 table and §4).
- NNx's stated niche (one-node, research, small and medium models, rigour) is now uncontested by maintained, general-purpose loops other than Lightning, Keras and Ignite. fastai and skorch are effectively in maintenance mode, so NNx's real comparison set is Lightning/Fabric, HF Trainer/Accelerate, Keras 3 and Ignite.
- Release cadence correlates with the LLM post-training market (Unsloth 117, TRL 36 and Transformers 53 releases in 2026), not with generic loops (Lightning 4, Accelerate 4). NNx's two-week cadence is respectable for a single maintainer.

### Gaps
- Monthly PyPI downloads for most libraries (lightning, transformers, peft, keras, deepspeed and others) could not be gathered because pypistats.org and pepy.tech were unreachable; the snippets above have unclear snapshot dates.
- Composer and LLM Foundry licences were not checked (their PyPI licence fields are empty). Their archival reason has no official statement; only the GitHub banner was found.
- Unsloth's multi-GPU scope and speed claims are self-reported; no independent benchmark was read.
- Features of ms-swift, OpenRLHF, verl, LLaMA-Factory and Oumi were not researched.

## Flax NNX: what it is and what the name clash means for NNx's discoverability and branding

### Takeaway
"Flax NNX" is Google's current Flax API for JAX (released 2024; `flax.nnx`). It began as a standalone PyPI package literally named `nnx` ("Neural Networks for JAX"), which still occupies the `nnx` PyPI name and the top-level `import nnx`. NNx (`thekaveh-nnx`) also installs a top-level `nnx` package, and a web search for "nnx neural network library python" returns only Flax NNX results. NNx has a real discoverability problem and a latent import collision, and its docs never mention Flax to disambiguate.

### Cited Findings
- Flax README: Flax NNX is "a new simplified Flax API", "Released in 2024", evolved from Linen (released 2020), with "first class support for Python reference semantics" and models as regular Python objects; 7.4k stars — [GitHub google/flax](https://github.com/google/flax).
- Flax docs: "Flax Linen API is not going to be deprecated in the near future… However, new users are encouraged to use Flax NNX" — [Flax docs: Why Flax NNX](https://flax.readthedocs.io/en/latest/why.html), via search snippet (the page could not be fetched directly).
- Current Flax 0.12.12 (2026-10-27) exports `nnx.split`, `nnx.merge`, `nnx.state`, `nnx.Optimizer` and `nnx.LoRAParam` — [flax 0.12.12 wheel](https://pypi.org/project/flax/0.12.12/) (`flax/nnx/__init__.py:57-183`).
- PyPI `nnx` (0.0.0–0.0.8, 2023-03-18 to 2023-07-12): author Cristian Garcia; requires jax, jaxlib and optax; Python `>=3.9,<3.12`. Its README says "NNX — Neural Networks for JAX … a simple yet powerful module system that adheres to standard Python semantics", and its wheel installs a top-level `nnx/` package — [PyPI nnx](https://pypi.org/project/nnx/0.0.8/) (wheel inspected).
- A search summary describes the PyPI `nnx` package as "an earlier proof of concept" of the Flax module-system design — [PyPI nnx 0.0.7](https://pypi.org/project/nnx/0.0.7).
- The search "nnx neural network library python" returned only flax.readthedocs.io NNX pages and the PyPI `nnx` package; no NNx (PyTorch) result appeared — [WebSearch results incl. Flax NNX basics](https://flax.readthedocs.io/en/latest/nnx_basics.html).
- NNx installs as `pip install thekaveh-nnx` and imports as `import nnx` — `README.md:70-71`. NNx's README, PYPI_README and docs contain no "flax" or "jax" mention (grep, 0 hits).

### Inferences
- Discoverability: "NNX" in ML search results means Flax NNX. Google's docs, tutorials and the JAX community use the term constantly, so an NNx (PyTorch) user searching "nnx lora" or "nnx trainer" will land on Flax.
- Import collision: both the 2023 `nnx` package and `thekaveh-nnx` install `nnx/__init__.py`. Co-installation is possible only on Python 3.11 (NNx needs `>=3.11`; old `nnx` needs `<3.12`), so the practical risk is low. But anyone asking an LLM assistant or search engine about "nnx" will get Flax NNX APIs (`nnx.Module`, `nnx.Rngs`, `nnx.jit`), which is a documentation-confusion risk, especially for AI-assisted coding.
- Low-cost mitigations, in priority order:
  1. Add a one-line disambiguation to README, PYPI_README and the docs index ("NNx is a PyTorch toolkit; it is unrelated to Flax NNX (`flax.nnx`) for JAX").
  2. Brand consistently as "NNx for PyTorch" (or "NNx-torch") in titles and the PyPI summary; the current summary does not say what NNx is beyond "Lightweight PyTorch …".
  3. Add GitHub topics and PyPI keywords that pair "nnx" with "pytorch".
  4. Before 1.0, consider whether the import name should change (for example `nnxt`), because a rename gets harder as adoption grows.
  This is the researcher's recommendation, not a sourced fact.

### Gaps
- The Cristian Garcia identity (as Flax NNX lead) is inferred from the matching name and description, not confirmed from a Flax source.
- No search-engine ranking data beyond one query was gathered.

## For each rubric dimension: best-in-class approach today, what NNx has, and scores for every library

### Takeaway
NNx is strong (✅) in two dimensions: **tracking/reproducibility/provenance** (content-addressed runs, commit-marker resume, provenance manifests, bundles) and **evaluation/calibration/decision-making** (calibration, abstention, typed decisions, paired comparisons). No competitor matches either. It is partial (◐) in most others: functional but narrow DDP, precision and compile, six PEFT methods, a five-hook callback bus. It is absent or weak (✗) in **ecosystem & community** and **performance at scale**. Its `docs/comparison.md` is broadly honest but stale (last checked 2026-08-08) and has a few factual errors noted below.

### Cited Findings

**NNx facts per dimension (with path:line)**
- *Model building*:
  - Built-in nets: `FeedFwdNN`, `FeedFwdMoENN`, `ConvNN`, `GraphConvNN`, `GraphSageNN`, `GraphAttNN`, `TransformerNN` (decoder-only with RMSNorm, RoPE, SwiGLU, tied embeddings and a KV cache) and `ViTNN` — `docs/capabilities.md:181-190`.
  - Any `torch.nn.Module` through `register_model_factory`/`ModelSpec` or `NNModel(module=m)` — `docs/capabilities.md:120-123`.
  - Model surgery: widen, deepen, drop_layer, low_rank_factorize and expand_embedding — `src/nnx/surgery/`; `docs/capabilities.md:171-174`.
  - No pretrained model zoo; Hub publishing only — `docs/comparison.md:143-145`.
- *Training loop & callbacks*:
  - `Callback` hooks: `on_train_begin`, `on_epoch_begin`, `on_epoch_end`, `on_train_end` and `on_optimizer_update` (objective runs) — `src/nnx/nn/callbacks.py:48-66`. No per-batch, backward, pre-step, validation, checkpoint-save or exception hooks.
  - An internal per-update listener list (`ctx.update_listeners`) exists — `src/nnx/nn/nn_model.py:6927`, dispatched at `:5660`, used by `nnx.search` at `src/nnx/search.py:370`.
  - Built-in callbacks: EarlyStopping, ModelCheckpoint, LRMonitor, TensorBoardCallback and WandbCallback — `src/nnx/nn/callbacks.py:154-682`.
  - Five schedulers, gradient accumulation (`accumulate_grad_batches`) and clipping — `docs/capabilities.md:17-20`; `src/nnx/nn/params/nn_optim_params.py:25-41`.
  - Warm resume restores optimizer, scheduler, scaler, loader generators and every RNG stream, and refuses a torn resume point — `docs/capabilities.md:77-80`. LAST is the commit marker, and history newer than LAST is truncated on load — `docs/architecture.md:50-69`.
  - Multi-optimizer `Trainer` (GAN, actor-critic) — `docs/capabilities.md:33-38`.
- *Distributed*: single-node DDP under torchrun only, with "Exact global batches" and collective agreement. Scope is "one node, FP32, the default train and validation steps, one optimizer, a fixed topology without batch normalization, map-style datasets"; multi-node, FSDP/DeepSpeed, mixed precision, `compile=`, custom steps and history journals are out — `src/nnx/distributed.py:1-70`.
- *Precision & compilation*:
  - `PrecisionPolicy(mode="fp32"|"fp16"|"bf16", fallback="error"|"fp32")`: autocast only, parameters stay FP32; not covering lr_finder, diffusion sampling or generation — `src/nnx/precision.py:1-33,113-124`. No FP8 and no "true" half precision.
  - `CompileSpec(backend="inductor", mode, fullgraph, dynamic, on_failure)` compiles only the built-in FP32 forward on built-in non-graph nets. It is refused with custom steps, reduced precision or QAT, not used with DDP or quantization, and "no speedup is guaranteed" — `src/nnx/compilation.py:1-21,98-110`.
  - `CompileRecord` records requested and effective state, including graph breaks — `src/nnx/compilation.py:39-55`.
- *PEFT*: LoRA, DoRA, IA3, prefix tuning, prompt tuning and adapters — `docs/capabilities.md:155-159`. `nnx.peft.lora` has `apply_lora_to`, `save_lora_weights` and `load_lora_weights` but no merge function (grep for "merge" in `src/nnx/peft/` finds nothing) — `src/nnx/peft/lora.py:177,280,322`. `TransformRecipe` records LoRA/SVD transforms in checkpoints — `docs/capabilities.md:175-177`.
- *Training paradigms*: supervised; KD (soft, feature, born-again); offline distillation; SimCLR, Mixup and CutMix; MoE; I-JEPA; DPO; toy DDPM diffusion; causal-LM task — `docs/capabilities.md:125-148,184-187`. There is no GRPO/PPO or reward modelling (grep for "grpo" finds nothing), and DPO is the only preference method.
- *Data pipeline*:
  - Datasets: `NNDataset` (torchvision), `NNGraphDataset` (PyG), `NNTabularDataset` (pandas) and `NNPreferenceDataset`.
  - `plan_split` produces replayable group, chronological and stratified `SplitManifest`s; `Standardizer` is fit on train rows only — `docs/capabilities.md:214-222`; `src/nnx/data_splits.py:596`.
  - DDP loaders take map-style datasets only — `src/nnx/distributed.py:439-470`.
  - No HF `datasets` integration and no LM sequence packing (grep finds neither; DPO has `prompt_packing` only — `src/nnx/paradigms/dpo.py:53`).
- *Export & inference runtime*:
  - `NNModel.to_onnx` (legacy or dynamo) — `src/nnx/nn/nn_model.py:4336`.
  - ONNX Runtime parity checks — `src/nnx/export_conformance.py:143,613`.
  - Experimental GGUF writer: `write_gguf(transformer_nn, tokenizer, out_path, architecture="nnx_transformer", quantization="F16")` — `src/nnx/interop/gguf/writer.py:137-145`. "stock llama.cpp, Ollama, and LM Studio do not implement" its architecture — `docs/gguf.md:10`; `docs/capabilities.md:205-207`.
  - safetensors and Hub `save_pretrained`/`push_to_hub`/`from_pretrained` — `src/nnx/nn/nn_model.py:4715,4766`. FAISS export for embeddings — `docs/capabilities.md:208-210`.
- *Quantization & pruning*: `quantize_int8` (torchao INT8 weight-only PTQ), QAT 8da4w through `qat_train_step_factory` + `QATLifecycleCallback`, `magnitude_prune`, and `semi_structured_24` (2:4) — `src/nnx/quantize/ptq.py:44`, `src/nnx/quantize/qat.py:193,250`, `src/nnx/prune/magnitude.py:39`, `src/nnx/prune/semi_structured.py:33`. No 4-bit, NF4, GPTQ, AWQ or FP8 (grep for bitsandbytes/nf4 finds nothing).
- *Tracking/reproducibility/provenance*:
  - Run id is the MD5 of the config `state()`; `run.yaml`, `idps.csv` and `metadata.yaml` are written — `docs/capabilities.md:70-72`.
  - `ExperimentManifest` gives a SHA-256 fingerprint and attempt records; `provenance.compare` diffs plans — `src/nnx/provenance.py:297,912`.
  - Verified portable bundles: `export_bundle`, `validate_bundle` and `reconstruct_bundle` — `src/nnx/bundles.py:1063,1144,1406`.
  - Bounded `HistoryJournal` — `src/nnx/history.py:110`.
  - `set_seed` seeds every RNG and cuDNN — `docs/capabilities.md:259-260`.
  - Loggers: TensorBoard and W&B only; no MLflow (grep finds none).
- *HPO*: `nnx.search.search(plan, space, apply=, monitor=, budget=, study_name=)` is a validated, budgeted, sequential Optuna study that supports pruners and per-trial update and deadline caps. "A seeded TPESampler is reproducible only sequentially" — `src/nnx/search.py:1-70,556-625`.
- *Evaluation/calibration/decision-making*:
  - `fit_temperature` reports NLL, Brier and reliability; ECE — `src/nnx/calibration.py:246-376,905`.
  - `AbstentionPolicy`, `select_threshold` and `risk_coverage_curve` — `src/nnx/abstention.py:483,1141,1340`.
  - `nnx.decisions` provides typed Choice/Boolean/Score results with NLI and Jev providers and a replay benchmark — `docs/capabilities.md:238-241`; `docs/comparison.md:177-188`.
  - Multi-seed paired comparisons; streaming mergeable metrics; ranking (MRR/NDCG) — `docs/capabilities.md:110-112,224-237`.
- *Docs & developer experience*:
  - 18+ numbered docs pages (capabilities, concepts, quickstart, recipes, feature-composition matrix); builders; enum factories; PEP 561 `py.typed` — `docs/capabilities.md:243-274`.
  - Friction measured: `NNOptimParams` requires `weight_decay` and `momentum` (no defaults) — `src/nnx/nn/params/nn_optim_params.py:180-181`. A first smoke test without them raised `TypeError: NNOptimParams.__init__() missing 2 required keyword-only arguments` (researcher's run).
  - Run ids are content-addressed, so re-running the quickstart raises `FileExistsError` unless `overwrite_existing=True` — `docs/quickstart.md:53`.
  - No CLI (no argparse/typer/jsonargparse entry point in `src/nnx`).
- *Ecosystem & community*: 3 stars and 1 fork — [GitHub thekaveh/nnx](https://github.com/thekaveh/nnx). First PyPI release 2026-06-14 — [PyPI thekaveh-nnx](https://pypi.org/project/thekaveh-nnx/#history).
- *Performance* (researcher's micro-benchmark, CPU, 4 cores, torch 2.15.0; `scratchpad/research/frameworks/bench.py`):
  - Workload: a tiny MLP (8→32→16→3), 4,096 samples, batch 32, 128 steps per epoch.
  - NNx `NNModel.train` took 4.51 s for 5 epochs (1.81 s for 1 epoch). An equivalent plain PyTorch loop took 0.44 s for 5 epochs, about 10× faster.
  - NNx's progress bar showed roughly 125–175 it/s against about 1,450 it/s for plain PyTorch.
  - The NNx figure includes run persistence (phase checkpoints, history) and tqdm.

**Best-in-class approach per dimension (today)**
- Model building: HF Transformers v5 as the shared model-definition layer, with inference and training frameworks "build[ing] on that definition" — [GitHub transformers](https://github.com/huggingface/transformers). Keras 3 layers + KerasHub presets for multi-backend — [GitHub Keras](https://github.com/keras-team/keras). Equinox/Flax NNX for Pythonic, reference-semantics modules — [GitHub Equinox](https://github.com/patrick-kidger/equinox).
- Training loop & callbacks: Lightning's 36-hook `Callback` with about 20 built-in callbacks (OnExceptionCheckpoint, SpikeDetection, ThroughputMonitor, WeightAveraging, BatchSizeFinder) — [lightning 2.6.6 wheel](https://pypi.org/project/lightning/2.6.6/). Ignite's event filtering and custom events — [GitHub Ignite](https://github.com/pytorch/ignite).
- Distributed: torchtitan / Megatron Core composable FSDP2 + TP + PP + CP + EP with DCP async checkpointing — [GitHub torchtitan](https://github.com/pytorch/torchtitan); [GitHub Megatron-LM](https://github.com/NVIDIA/Megatron-LM). For a user-friendly API, Accelerate `ParallelismConfig` — [accelerate 1.16.0 wheel](https://pypi.org/project/accelerate/1.16.0/).
- Precision & compilation: MXFP8/NVFP4 training and regional compile + CUDA graphs (torchtitan); Transformer Engine / torchao FP8 recipes (Accelerate, Lightning); DeepSpeed DeepCompile — sources above.
- PEFT: HF PEFT 0.22 (45+ methods, merge/unload, weighted adapters) — [peft 0.22.0 wheel](https://pypi.org/project/peft/0.22.0/).
- Training paradigms: TRL 1.x (SFT, DPO, GRPO, AsyncGRPO with vLLM, RLOO, KTO, Reward, Distillation + experimental) — [trl 1.19.0 wheel](https://pypi.org/project/trl/1.19.0/). Axolotl for breadth via YAML — [GitHub Axolotl](https://github.com/axolotl-ai-cloud/axolotl).
- Data pipeline: HF `datasets` + TRL packing; Axolotl multipacking and cloud storage sources — [GitHub Axolotl](https://github.com/axolotl-ai-cloud/axolotl). Keras supporting `tf.data` and `DataLoader` — [GitHub Keras](https://github.com/keras-team/keras).
- Export & inference runtime: Keras `Model.export` (SavedModel, ONNX, OpenVINO, LiteRT, torch) — [keras 3.15.1 wheel](https://pypi.org/project/keras/3.15.1/). HF v5 exporters (dynamo, ExecuTorch, ONNX, OpenVINO) — [transformers 5.25.1 wheel](https://pypi.org/project/transformers/5.25.1/). Unsloth/Axolotl GGUF export for llama.cpp/Ollama — [GitHub Unsloth](https://github.com/unslothai/unsloth); [GitHub Axolotl](https://github.com/axolotl-ai-cloud/axolotl).
- Quantization & pruning: HF Transformers' ~25 quantization backends; Keras `quantize("int8"|"float8"|"int4"|"gptq"|"awq")`; Axolotl QAT int4/FP8/NVFP4/MXFP4 — sources above.
- Tracking/reproducibility/provenance: HF `report_to` (14 trackers); Lightning loggers + LitLogger — sources above. Reproducibility at scale: Megatron's 2026/10 determinism and resume-validation guide — [GitHub Megatron-LM](https://github.com/NVIDIA/Megatron-LM). No competitor found with content-addressed run identity or provenance manifests (see Gaps).
- HPO: HF `Trainer.hyperparameter_search` (Optuna/Ray/W&B backends) — [transformers 5.25.1 wheel](https://pypi.org/project/transformers/5.25.1/). skorch through sklearn `GridSearchCV` — [GitHub skorch](https://github.com/skorch-dev/skorch).
- Evaluation/calibration/decision-making: no training framework surveyed ships calibration or abstention. Closest: Ignite's metric breadth (fairness, rec_sys and others) — [pytorch-ignite 0.5.5 wheel](https://pypi.org/project/pytorch-ignite/0.5.5/); skorch's LLM `ZeroShotClassifier` with probabilities — [skorch 1.4.0 wheel](https://pypi.org/project/skorch/1.4.0/); LitGPT `evaluate` — [GitHub LitGPT](https://github.com/Lightning-AI/litgpt).
- Docs & DX: Lightning/Keras/HF docs; Unsloth notebooks + Studio UI; Axolotl single-YAML; TRL/LitGPT CLIs — sources above.
- Ecosystem & community: Transformers (169.6k stars), Unsloth (80.7k), Keras (64.5k), DeepSpeed (43.4k), Lightning (31.5k) — sources above.
- Performance: Megatron Core (1,636 TFLOPs/s/GPU, DeepSeek-V3 MXFP8 on GB300) — [GitHub Megatron-LM](https://github.com/NVIDIA/Megatron-LM). Unsloth kernel claims (2×) — [GitHub Unsloth](https://github.com/unslothai/unsloth).

**Check of `docs/comparison.md` claims (NNx's own competitor page)**
- "Competitor behavior was last checked … on 2026-08-08" — `docs/comparison.md:6-7`. Four months stale at review time; Composer and LLM Foundry were archived on 2026-10-23 — [GitHub composer](https://github.com/mosaicml/composer).
- Accurate: "Callback bus … 5 hooks" (`docs/comparison.md:51`) matches `src/nnx/nn/callbacks.py:48-66`. Lightning's "~30 hooks" is an undercount: 36 `on_*` hooks in 2.6.6 — [lightning 2.6.6 wheel](https://pypi.org/project/lightning/2.6.6/). Note that `docs/capabilities.md:52-55` lists only the four `on_{train,epoch}_{begin,end}` hooks, so NNx's own docs are internally inconsistent.
- Accurate: FSDP and DeepSpeed "Not shipped" (`docs/comparison.md:60-61`); compile not with DDP or quantization (`:62`); `merge_lora` "Not shipped" (`:79`), all confirmed in source as above.
- Understated: the PEFT table (`docs/comparison.md:66-79`) lists 10 HF PEFT methods; PEFT 0.22 has 45+ tuner families — [peft 0.22.0 wheel](https://pypi.org/project/peft/0.22.0/).
- Wrong or stale: §3.8 says Lightning ships "MLflow / Comet / Neptune / Aim" loggers (`docs/comparison.md:134`). Lightning 2.6.6 ships MLflow and Comet, but its Neptune logger always raises `RuntimeError` (Neptune was sunset), and there is no Aim logger in core Lightning — [lightning 2.6.6 wheel](https://pypi.org/project/lightning/2.6.6/) (`pytorch/loggers/`).
- Stale: the "Use Composer when …" recommendation (`docs/comparison.md:25,206`) points at an archived project.
- Missing: the page does not mention Keras 3, Ignite, Axolotl, Unsloth, torchtitan or DeepSpeed, or that Accelerate now has ND parallelism (`ParallelismConfig`) — [accelerate 1.16.0 wheel](https://pypi.org/project/accelerate/1.16.0/).

### Inferences

**Feature matrix A: general-purpose training frameworks** (✅ strong, ◐ partial, ✗ absent, n/a out of scope, ? not verified; † archived)

| Dimension | NNx | Lightning + Fabric | HF Trainer + Accelerate | Keras 3 | fastai | Ignite | skorch | Composer† |
|---|---|---|---|---|---|---|---|---|
| model building | ◐ built-in MLP/Conv/GNN/Transformer/ViT/MoE + surgery; no pretrained zoo | ◐ bring your own module | ✅ Transformers zoo | ✅ layers + KerasHub | ◐ app learners | ✗ bring your own | ✗ bring your own | ◐ |
| training loop & callbacks | ◐ 5 hooks, no per-batch; best-in-class resume integrity | ✅ 36 hooks, ~20 callbacks | ✅ 16 events + control | ✅ fit + ~15 callbacks | ✅ two-way callbacks | ✅ events/handlers | ✅ sklearn-style | ✅ |
| distributed (DDP/FSDP/TP/PP) | ◐ single-node DDP, FP32, default step | ✅ DDP/FSDP/DeepSpeed/2D/XLA | ✅ ND parallel (dp/fsdp/tp/cp/sp) | ◐ JAX/TF only | ◐ DDP via Accelerate | ◐ DDP/Horovod/XLA | ◐ via Accelerate | ✅ |
| precision & compilation | ◐ fp16/bf16 autocast; narrow compile | ✅ incl. TE FP8, bf16-true | ✅ FP8 (TE/torchao), compile, Liger | ◐ dtype policies, XLA jit | ◐ fp16/bf16 | ◐ AMP | ◐ via Accelerate | ✅ |
| PEFT | ◐ 6 methods, no merge/QLoRA | ✗ (external) | ✅ via PEFT | ◐ built-in LoRA | ✗ | ✗ | ✗ | ◐ |
| training paradigms (SFT/DPO/RL/SSL/diffusion) | ◐ SFT/DPO/KD/JEPA/contrastive/toy DDPM; no RL | ◐ generic | ◐ alone (✅ with TRL) | ◐ | ◐ | ◐ | ✗ | ◐ |
| data pipeline | ◐ replayable splits, train-only preprocessing; no HF datasets/packing | ◐ DataModule | ✅ datasets + collators | ◐ tf.data / DataLoader | ✅ DataBlock | ◐ | ◐ | ✅ (streaming) |
| export & inference runtime | ◐ ONNX + ORT conformance; non-standard GGUF | ◐ ONNX/TorchScript/TensorRT | ✅ v5 exporters, serve | ✅ 5 export formats | ◐ pickle | ✗ | ◐ pickle | ◐ |
| quantization & pruning | ◐ INT8 WO PTQ, QAT 8da4w, magnitude/2:4 | ◐ bnb plugin, pruning callback | ✅ ~25 backends | ✅ int8/fp8/int4/GPTQ/AWQ | ✗ | ✗ | ✗ | ? |
| tracking/reproducibility/provenance | ✅ content-addressed runs, provenance, bundles (loggers only ◐) | ✅ loggers (provenance ◐) | ✅ 14 trackers (provenance ◐) | ◐ | ◐ | ✅ 8+ loggers | ◐ 5 loggers | ✅ |
| HPO | ◐ budgeted sequential Optuna | ◐ external only | ✅ Optuna/Ray/W&B | ◐ KerasTuner (separate) | ✗ | ? | ✅ sklearn search | ? |
| evaluation/calibration/decision-making | ✅ calibration, abstention, decisions, paired comparisons | ◐ validate/test + torchmetrics | ◐ compute_metrics | ◐ metrics | ◐ interpretation | ◐ rich metrics | ◐ sklearn ecosystem | ◐ |
| docs & developer experience | ◐ thorough but verbose; no CLI | ✅ incl. LightningCLI | ✅ | ✅ | ✅ | ◐ | ✅ | ✗ |
| ecosystem & community | ✗ 3 stars | ✅ | ✅ | ✅ | ◐ (maintenance) | ◐ | ◐ (maintenance) | ✗ |
| performance | ✗ ~10× loop overhead on tiny CPU model; no kernels | ◐ | ✅ kernels by default (v5), Liger | ◐ | ◐ | ◐ | ◐ | ✅ (historical) |

**Feature matrix B: LLM, PEFT and scale-out stack** (‡ unmaintained or paused)

| Dimension | TRL | PEFT | Axolotl | Unsloth | LitGPT | torchtitan | DeepSpeed | Megatron Core/Bridge | NeMo (speech) | torchtune‡ |
|---|---|---|---|---|---|---|---|---|---|---|
| model building | ◐ (Transformers) | n/a | ✅ | ✅ | ✅ | ◐ | ◐ | ✅ | ✅ (speech) | ◐ |
| training loop & callbacks | ✅ (HF callbacks) | n/a | ◐ YAML | ◐ | ◐ | ◐ hackable | ◐ engine | ◐ | ◐ | ◐ |
| distributed (DDP/FSDP/TP/PP) | ✅ | n/a | ✅ ND/EP/SP | ◐ disputed | ✅ FSDP | ✅ 4D+ | ✅ ZeRO/SP/TP | ✅ 5D | ✅ | ◐ |
| precision & compilation | ✅ | n/a | ✅ FP8/FA4/Liger | ✅ kernels/FP8 | ◐ | ✅ MXFP8/NVFP4 | ✅ DeepCompile | ✅ FP8/FP4 | ✅ | ◐ |
| PEFT | ✅ | ✅ 45+ | ✅ | ✅ | ✅ | ✗ | ? | ? | ? | ✅ |
| training paradigms | ✅ SFT/DPO/GRPO/KTO/RM | n/a | ✅ | ✅ | ◐ | ◐ pretrain + TitanRL | ◐ | ◐ | ◐ | ◐ |
| data pipeline | ✅ | n/a | ✅ | ✅ | ◐ | ◐ | ✗ | ✅ | ✅ | ◐ |
| export & inference runtime | ◐ vLLM rollouts | ◐ merge | ✅ GGUF | ✅ GGUF/FP8/NVFP4 | ✅ serve | ◐ to HF | ◐ | ◐ HF↔Megatron | ◐ | ◐ |
| quantization & pruning | ◐ | ◐ | ✅ QAT | ✅ | ✅ 4/8-bit | ◐ | ◐ | ◐ | ? | ◐ |
| tracking/reproducibility/provenance | ✅ | n/a | ✅ | ◐ | ◐ | ◐ | ◐ | ◐ determinism guide | ◐ | ◐ |
| HPO | ◐ (inherits HF) | n/a | ? | ✗ | ✗ | ✗ | ? | ✗ | ? | ✗ |
| evaluation/calibration/decision-making | ◐ judges | n/a | ◐ | ✗ | ◐ evaluate | ✗ | ✗ | ◐ | ◐ | ◐ |
| docs & developer experience | ✅ CLI | ✅ | ✅ | ✅ | ✅ | ◐ | ◐ | ◐ | ◐ | ✗ |
| ecosystem & community | ✅ | ✅ | ✅ | ✅ | ◐ | ◐ | ✅ | ✅ | ◐ | ✗ |
| performance | ◐ | n/a | ✅ | ✅ | ◐ | ✅ | ✅ | ✅ | ✅ | ◐ |

**JAX references** (design ideas only; NNx should borrow ideas, not compete): Flax NNX ✅ model building (reference semantics, `split`/`merge`/`state`, typed variables such as `LoRAParam`); Equinox ✅ model building and surgery (`tree_at`, filtered transforms); Optax ✅ optimizers as composable transforms (`MultiSteps`, `inject_hyperparams`, `muon`, `schedule_free_adamw`). Other dimensions are n/a.

**Where NNx stands per dimension**
- *Ahead of every library surveyed*: tracking/reproducibility/provenance (identity and integrity, not logger breadth) and evaluation/calibration/decision-making.
- *At parity with general loops (Keras, fastai, Ignite)*:
  - PEFT breadth: ahead of Lightning, Keras, fastai and Ignite, far behind PEFT, TRL and Axolotl.
  - Quantization and pruning: ahead of fastai, Ignite and skorch, behind Keras and HF.
  - HPO: behind HF and skorch, ahead of Lightning core and fastai.
  - Training paradigms: broader than any generic loop (JEPA, DPO, KD, diffusion in one package), behind TRL, Axolotl and Unsloth for LLM post-training.
- *Behind*: callbacks (5 hooks against 16–36), distributed (one node, FP32, default step), precision (no FP8 or bf16-true; compile too narrow to matter), data (no HF datasets or packing), export (its GGUF is not loadable by stock runtimes, while Unsloth and Axolotl export standard GGUF), ecosystem, and performance (loop overhead on small models; no kernels).
- NNx's "refuse what is not covered" design (for example DDP refusing custom steps, AMP and compile: `src/nnx/distributed.py:65-70`) makes it trustworthy. It also means combinations users take for granted elsewhere (DDP + bf16, DDP + custom step, compile + DDP) are simply unavailable. The cost compounds as more features are added.
- The roughly 10× overhead on a tiny CPU model matters for NNx's own niche (tabular, GNN and small research models, where per-step bookkeeping dominates), much less for GPU-heavy transformers. This is one micro-benchmark on one machine and should be reproduced with profiling before acting on it.

### Gaps
- No GPU benchmark of NNx against Lightning or HF was run (no GPU here); the performance score rests on one CPU micro-benchmark plus the absence of performance features.
- Several "?" cells (Composer quantization and HPO, Ignite HPO, Axolotl HPO, DeepSpeed and Megatron PEFT, NeMo) were not verified within budget.
- No source was found that checks whether any competitor offers content-addressed run identity or signed or verified run bundles. Absence was inferred from the features and docs listed, not proven.
- HF v5 `exporters/runners` was not inspected for numerical-parity checking comparable to `nnx.export_conformance`.

## Which features users rely on most, and which of them NNx lacks

### Takeaway
No usage telemetry is public, but cross-library consensus and 2026 comparison articles point to the same core set: callbacks, checkpoint/resume, logging integrations, multi-GPU launch, mixed precision (now FP8), gradient accumulation, config files or a CLI, a model hub, and recipes. Selection articles rank frameworks on speed, VRAM and multi-GPU. NNx has accumulation, resume (best-in-class integrity), basic mixed precision and Hub push. It lacks per-step callbacks, mainstream logger breadth (MLflow), multi-node/sharded launch, FP8, a config/CLI layer, pretrained-model loading and recipes.

### Cited Findings
- A 2026 comparison frames framework choice on "Speed, VRAM, and Multi-GPU" — [MarkTechPost 2026-07-22](https://www.marktechpost.com/2026/07/22/unsloth-vs-axolotl-vs-trl-vs-llama-factory-a-fine-tuning-framework-comparison-on-speed-vram-and-multi-gpu/). Practitioner guides recommend "prototype in Unsloth and move to Axolotl for production" — [particula.tech](https://particula.tech/blog/unsloth-vs-axolotl-vs-llama-factory-vs-trl).
- TRL's v1 roadmap names async GRPO, better scaling, and making training legible to agents — [HF blog trl-v1](https://huggingface.co/blog/trl-v1).
- Every maintained general framework ships checkpoint/resume plus loggers:
  - Lightning: ModelCheckpoint, OnExceptionCheckpoint, 6 loggers — [lightning 2.6.6 wheel](https://pypi.org/project/lightning/2.6.6/).
  - HF: `resume_from_checkpoint`, 14 trackers — [transformers 5.25.1 wheel](https://pypi.org/project/transformers/5.25.1/).
  - Keras: ModelCheckpoint, BackupAndRestore, TensorBoard, CSVLogger — [keras 3.15.1 wheel](https://pypi.org/project/keras/3.15.1/).
  - Ignite: checkpoint, 8+ loggers — [pytorch-ignite 0.5.5 wheel](https://pypi.org/project/pytorch-ignite/0.5.5/).
- Config-file or CLI-first workflows are standard in LLM tools: LightningCLI (jsonargparse); Axolotl single YAML; `trl sft|dpo|kto`; LitGPT `config_hub` + CLI; `accelerate config/launch` — sources in the per-library section.
- EMA / weight averaging is built into Lightning (`WeightAveraging`, 2.6.0), Keras (`use_ema`, `SwapEMAWeights`) and Ignite (`ema_handler`) — wheel sources above.
- Batch-size and throughput helpers: Lightning `BatchSizeFinder` and `ThroughputMonitor`; HF `auto_find_batch_size` — wheel sources above.
- NNx status for each core feature:
  - Callbacks: 5 hooks — `src/nnx/nn/callbacks.py:48-66`.
  - Resume: full state, torn-resume refusal — `docs/capabilities.md:77-80`.
  - Loggers: TensorBoard and W&B "basic"; MLflow/Comet/Neptune/Aim "Not shipped" — `docs/comparison.md:132-135`.
  - Multi-GPU: single-node DDP — `src/nnx/distributed.py:65-70`.
  - Mixed precision: fp16/bf16 autocast — `src/nnx/precision.py:1-24`.
  - Gradient accumulation — `src/nnx/nn/params/nn_optim_params.py:25-41`.
  - Config: frozen dataclasses with `state()`/`from_state()`, `ExperimentPlan` — `docs/capabilities.md:84-89,245-249`; no CLI.
  - Hub push/pull — `src/nnx/nn/nn_model.py:4715-4766`.
  - Recipes: `docs/quickstart-recipes.md` (docs only).
  - LR finder: present — `docs/capabilities.md:261-263`.
  - EMA: only inside JEPA (`update_ema`) — `src/nnx/paradigms/jepa.py:70`.
  - Batch-size finder: none (grep finds nothing).

### Inferences

| Commonly relied-on feature | Present in (examples) | NNx status |
|---|---|---|
| Rich callbacks (per-step) | Lightning, HF, Keras, Ignite, fastai | ◐ epoch-level plus optimizer-update only |
| Checkpoint + resume | all | ✅ (strongest integrity of the set) |
| Logging integrations | Lightning (6), HF (14), Ignite (8+) | ◐ TensorBoard + W&B only |
| Multi-GPU / multi-node launch | Lightning, Accelerate, TRL, Axolotl, torchtitan, DeepSpeed | ◐ single-node DDP, FP32 only |
| Mixed precision incl. FP8 | Lightning (TE), Accelerate (TE/torchao), Axolotl, torchtitan | ◐ fp16/bf16 only |
| Gradient accumulation | all | ✅ |
| Gradient / activation checkpointing | HF, torchtitan, Axolotl | ✗ (internal use in ranking only — `src/nnx/ranking.py:57`) |
| Config files / CLI | LightningCLI, Axolotl, TRL, LitGPT, accelerate | ◐ config objects, no CLI or YAML entry point |
| Model hub (pull pretrained) | HF, KerasHub, LitGPT, Unsloth | ◐ push/pull own models; no pretrained zoo |
| Recipes | Axolotl examples, LitGPT config_hub, torchtitan recipes | ◐ docs recipes only |
| EMA / SWA | Lightning, Keras, Ignite | ✗ (JEPA-internal only) |
| Batch-size finder / throughput monitor | Lightning, HF | ✗ |
| HPO | HF, skorch | ◐ |

### Gaps
- No primary-source usage survey (for example the State of AI or Kaggle survey for 2026) was found; "relied on most" is inferred from cross-library consensus and comparison articles.

## What NNx offers that these frameworks lack, and whether it is a real differentiator

### Takeaway
NNx's distinctive features are calibration, abstention and typed decisions, content-addressed runs with provenance manifests, verified bundles, ONNX export conformance, exact-batch DDP semantics, an explicit feature-composition (refusal) matrix, model surgery and replayable data splits. None of the surveyed training frameworks ships calibration, abstention or provenance as first-class features. These are real differentiators for regulated or decision-critical ML and small-model research, but not for the dominant 2026 market (LLM post-training at speed and scale). The GGUF interop is **not** a differentiator: NNx's GGUF uses a custom architecture tag that stock llama.cpp and Ollama cannot run, while Unsloth and Axolotl export standard GGUF.

### Cited Findings
- Calibration: `fit_temperature` on a named calibration split with NLL, Brier, reliability and ECE — `src/nnx/calibration.py:246-376,905`. No calibration module was found in the Lightning 2.6.6, HF Trainer 5.25.1, Keras 3.15.1, skorch 1.4.0, Ignite 0.5.5 or fastai 2.8.12 wheels (grep for "calibrat" hits only Keras's quantization-calibration code) — wheels as above.
- Abstention and selective prediction: `AbstentionPolicy`, `risk_coverage_curve`, `select_threshold` (risk ceiling) and `decide` — `src/nnx/abstention.py:483,1141,1340,1451`. Not found in any surveyed framework.
- Typed decisions with replayable benchmark records (`nnx.decision-record/1`; coverage statuses; budgets) — `docs/comparison.md:177-188`. The nearest competitor feature is skorch's `ZeroShotClassifier` / `FewShotClassifier` over LLMs — [skorch 1.4.0 wheel](https://pypi.org/project/skorch/1.4.0/) (`llm/classifier.py:591,805`).
- Provenance: `ExperimentManifest` (SHA-256 fingerprint, attempt records) and `compare` — `src/nnx/provenance.py:297,912`. Run id = MD5 of config state — `docs/capabilities.md:70-72`. The nearest competitor item is Megatron's 2026/10 guide on reproducing runs and validating resume — [GitHub Megatron-LM](https://github.com/NVIDIA/Megatron-LM).
- Bundles: `export_bundle`, `validate_bundle` and `reconstruct_bundle` with integrity, capability and reconstruction errors — `src/nnx/bundles.py:121-136,1063-1406`. Competitors' closest equivalents are HF `save_pretrained`/Hub and the v5 `ExportedModel` Hub push — [GitHub transformers releases](https://github.com/huggingface/transformers/releases).
- Export conformance: ONNX Runtime numerical parity profiles — `src/nnx/export_conformance.py:143,613`.
- GGUF: `architecture="nnx_transformer"` by default; "stock llama.cpp, Ollama, and LM Studio do not implement" it — `src/nnx/interop/gguf/writer.py:142`; `docs/gguf.md:10`. Unsloth exports GGUF — [GitHub Unsloth](https://github.com/unslothai/unsloth). Axolotl added `axolotl export` to GGUF in 2026/09 — [GitHub Axolotl](https://github.com/axolotl-ai-cloud/axolotl).
- Exact global-batch DDP with collective error agreement ("Agreement, not hangs") — `src/nnx/distributed.py:8-31`.
- Feature-composition matrix of verified, refused and unverified combinations — `docs/comparison.md:10-15`.
- `TransformerNN` already has the Llama-family building blocks (RMSNorm, RoPE, SwiGLU, tied embeddings, KV cache) — `docs/capabilities.md:188-190`.

### Inferences
- Real differentiators: (1) the calibration → abstention → typed-decision chain, with JSON artifacts, ties a trained model to a deployment decision rule, which no training framework does; (2) integrity-first persistence (commit marker, torn-resume refusal, content-addressed ids, verified bundles, provenance); (3) the explicit refusal matrix. They appeal to regulated industries, scientific ML and teams that must defend a model decision. That audience is underserved but small, and it values these features only if the basics (callbacks, logging, bf16 DDP) are not a blocker.
- Weak differentiators: model surgery (Equinox `tree_at` and plain PyTorch give generic surgery; the composition with the loop is the only edge); GNN, LM, diffusion and JEPA breadth (each is a toy next to PyG, TRL, diffusers and so on, as NNx's own docs admit: `docs/comparison.md:101`).
- Not a differentiator: GGUF. It is a liability as marketed, because users expect GGUF to run in llama.cpp or Ollama. Mapping `TransformerNN` to the stock `llama` GGUF architecture looks feasible (same block family), which would turn it into a real feature; this is unverified.
- To make the differentiators matter, NNx should expose them where users already are, for example a calibration and abstention callback usable from Lightning or HF Trainer, or provenance records exported to MLflow. This is a strategic suggestion.

### Gaps
- torchmetrics (which has calibration-error metrics) and conformal-prediction libraries (MAPIE, TorchCP) were not inspected in this pass. They are post-hoc evaluation libraries, not training frameworks, but they bound the novelty of `nnx.calibration` and `nnx.abstention`.
- The feasibility of llama.cpp-compatible GGUF for `TransformerNN` (bias terms, RoPE variant, tensor naming) was not checked.

## Top 10 features NNx should add, ranked by value/effort, with API sketches in NNx style

### Takeaway
The highest-leverage additions are cheap generalisations of the existing loop. In order: per-step callback hooks, a Logger protocol with MLflow/CSV, an EMA/weight-averaging callback, LoRA merge (then QLoRA), and llama.cpp-compatible GGUF. Then come a config/CLI layer, batch-size and throughput tooling with activation checkpointing, HF-datasets streaming with packing, a GRPO objective, and finally FSDP2/multi-node, which has the highest value but the highest cost given NNx's exactness guarantees.

### Cited Findings (evidence behind each pick)
- Per-step hooks: Lightning 36 hooks, HF 16 events, while NNx has 5 hooks and an internal `ctx.update_listeners` — [lightning 2.6.6 wheel](https://pypi.org/project/lightning/2.6.6/); [transformers 5.25.1 wheel](https://pypi.org/project/transformers/5.25.1/); `src/nnx/nn/callbacks.py:48-66`; `src/nnx/nn/nn_model.py:5660,6927`.
- Loggers: HF 14 trackers; Lightning MLflow/Comet/CSV/LitLogger; NNx TensorBoard + W&B only — sources above; `src/nnx/nn/callbacks.py:635-728`.
- EMA: Lightning `WeightAveraging` (2.6.0), Keras `use_ema`, Ignite `ema_handler`; NNx `update_ema` exists for JEPA — sources above; `src/nnx/paradigms/jepa.py:70`.
- LoRA merge and QLoRA: PEFT `merge_and_unload`; NNx lists merge and QLoRA as "Not shipped" — [peft 0.22.0 wheel](https://pypi.org/project/peft/0.22.0/); `docs/comparison.md:76-79`.
- GGUF: `write_gguf(..., architecture="nnx_transformer")` already takes an architecture argument — `src/nnx/interop/gguf/writer.py:137-145`. Competitors export stock GGUF — [GitHub Unsloth](https://github.com/unslothai/unsloth); [GitHub Axolotl](https://github.com/axolotl-ai-cloud/axolotl).
- CLI/config: LightningCLI, Axolotl YAML, TRL CLI and LitGPT config_hub. NNx already round-trips config through `state()`/`from_state()` and `ExperimentPlan.validate()` — `docs/capabilities.md:84-89,245-249`.
- Batch-size, throughput and activation checkpointing: Lightning BatchSizeFinder and ThroughputMonitor; HF `auto_find_batch_size` and `gradient_checkpointing`; torchtitan selective AC — sources above. NNx has `lr_finder` as the template (restores model and RNG state) — `docs/capabilities.md:261-263`.
- Data streaming and packing: TRL and Axolotl multipacking; NNx DDP loaders accept map-style datasets only — `src/nnx/distributed.py:65-70`.
- GRPO: TRL GRPO/AsyncGRPO, Unsloth GRPO, Axolotl GRPO/GDPO, torchtitan TitanRL. NNx has no RL (grep).
- FSDP2: torchtitan, Accelerate `ParallelismConfig`, Lightning FSDP/ModelParallel. NNx refuses everything beyond single-node FP32 DDP — `src/nnx/distributed.py:65-70`.

### Inferences

| Rank | Feature | Value | Effort | NNx modules touched |
|---|---|---|---|---|
| 1 | Per-step callback hooks | High | S–M | `nn/callbacks.py`, `nn/nn_model.py`, `trainer/trainer.py`, `distributed.py` |
| 2 | Logger protocol + MLflow/CSV loggers | High | S | new `loggers.py`, `nn/callbacks.py`, `provenance.py` |
| 3 | EMA / weight-averaging callback | Med–High | S | `nn/callbacks.py`, `nn/enum/checkpoints.py`, `paradigms/jepa.py` |
| 4 | LoRA merge/unmerge, then QLoRA (NF4 base) | High | S (merge) / M (QLoRA) | `peft/lora.py`, `peft/dora.py`, `transforms.py`, `quantize/` |
| 5 | llama.cpp-compatible GGUF (`architecture="llama"`) + parity check | Med–High | M | `interop/gguf/writer.py`, `interop/ollama.py`, `export_conformance.py` |
| 6 | Config file + CLI (`nnx fit/validate/resume/export`) | Med–High | M | new `cli.py`, `plans.py`, `nn/params/*` |
| 7 | Batch-size finder, throughput/MFU monitor, activation checkpointing | Medium | S–M | new `tuning.py` (sibling of `lr_finder.py`), `nn/callbacks.py`, `benchmarking.py`, `nn/params/nn_transformer_params.py` |
| 8 | HF-datasets streaming + sequence packing for `CausalLMTask` | Med–High | M | `nn/dataset/`, `lm_tasks.py`, `distributed.py` (iterable sharding), `provenance.py` |
| 9 | GRPO objective (online RL with reward functions) | Med–High | M–L | new `paradigms/grpo.py`, `objectives.py`, `generation/` |
| 10 | FSDP2 strategy + multi-node, bf16 under DDP | High | L | `distributed.py`, `precision.py`, `nn/params/nn_checkpoint.py` (DCP), `compilation.py` |

API sketches, written to match NNx's frozen-params, builder, explicit-refusal and recorded-state style. These are proposals, not existing APIs.

1. **Per-step callback hooks** (promote `ctx.update_listeners` to the public bus):
```python
class Callback:
    distributed: Optional[str] = None  # unchanged rank contract
    def on_train_batch_begin(self, ctx, batch_idx: int) -> None: ...
    def on_train_batch_end(self, ctx, batch_idx: int, step: StepRecord) -> None: ...   # detached loss/metrics
    def on_before_backward(self, ctx, loss: torch.Tensor) -> None: ...
    def on_before_optimizer_step(self, ctx, event: PendingUpdate) -> None: ...         # grads unscaled, before clip
    def on_validation_end(self, ctx, record: NNEvaluationDataPoint) -> None: ...
    def on_save_checkpoint(self, ctx, tag: Checkpoints, state: dict) -> None: ...
    def on_exception(self, ctx, error: BaseException) -> None: ...                   # cleanup or emergency checkpoint
```
Under `DDP()`, a hook that can change control flow must declare `distributed="all"`, or it is refused as today.

2. **Logger protocol** (`nnx.loggers`):
```python
from nnx.loggers import MLflowLogger, CSVLogger
run = model.train(params, loggers=[MLflowLogger(experiment="churn", tracking_uri="file:./mlruns"), CSVLogger()])
class Logger(Protocol):                      # writer rank only under DDP
    def log_run(self, run_id: str, params_state: Mapping[str, Any], provenance: Optional[ProvenanceRecord]) -> None: ...
    def log_metrics(self, step: int, metrics: Mapping[str, float]) -> None: ...
    def log_artifact(self, path: str, kind: Literal["checkpoint", "bundle", "calibration", "abstention"]) -> None: ...
    def finalize(self, status: Literal["completed", "failed", "stopped"]) -> None: ...
```
`TensorBoardCallback` and `WandbCallback` become adapters. `run.id` and the provenance fingerprint are logged as tags, which carries NNx's differentiator into MLflow.

3. **EMA / weight averaging**:
```python
from nnx import WeightAveraging, Checkpoints
ema = WeightAveraging.builder().ema(decay=0.999).start_after_updates(100).evaluate_with("ema").build()
run = model.train(params, callbacks=[ema])
best_ema = NNModel.from_checkpoint(run.id, Checkpoints.EMA)   # averaged weights persisted beside LAST; state resumes
```

4. **LoRA merge, then QLoRA**:
```python
from nnx.peft import apply_lora_to, merge_lora, unmerge_lora
apply_lora_to(model.net, "blocks.*.attn.*", r=16, alpha=32)
model.train(params)
n = merge_lora(model.net)        # LoRALinear -> nn.Linear(W + scale * B @ A); TransformRecipe records "lora_merged"
model.to_onnx("m.onnx", x)       # export and GGUF then need no adapter support
apply_lora_to(model.net, "blocks.*", r=16, base=nnx.quantize.NF4(double_quant=True))  # QLoRA; refused under compile= like QAT
```

5. **Stock-runtime GGUF**:
```python
from nnx.interop import write_gguf
write_gguf(model.net, tok, "tiny.gguf", architecture="llama", quantization="F16")  # maps TransformerNN tensors to llama.cpp names; refuses unsupported configs
report = nnx.export_conformance.check_gguf("tiny.gguf", reference=model, prompts=probe_prompts)   # greedy-token parity, like the ONNX profile
```

6. **Config + CLI** (YAML mirrors `run.yaml`; data and callbacks given as `module:factory` import paths):
```bash
nnx validate experiment.yaml                     # ExperimentPlan.validate(): every problem, no data read
nnx fit experiment.yaml --set train.n_epochs=20 --set optim.max_lr=3e-4
nnx resume runs/<id> --checkpoint last
nnx export runs/<id> --format onnx --conformance default
```

7. **Batch size, throughput, activation checkpointing**:
```python
from nnx.tuning import find_batch_size
res = find_batch_size(model, params, mode="power", max_trials=8)         # restores model and RNG like lr_finder
model.train(params.with_batch_size(res.batch_size),
            callbacks=[ThroughputMonitor(flops_per_sample=res.flops_per_sample)])  # samples/s, tokens/s, MFU in history
NNTransformerParams.builder()...activation_checkpointing("blocks").build()
```

8. **Streaming text data + packing**:
```python
ds = NNTextDataset.from_hf("HuggingFaceFW/fineweb-edu", split="train", revision="<sha>", streaming=True,
                           tokenizer=tok, max_seq_len=1024, packing=PackingSpec(document_mask=True))
task = CausalLMTask(...)   # packed batches carry a doc mask so attention never crosses documents
# the dataset revision and shard digests go into ExperimentManifest
```

9. **GRPO objective**:
```python
from nnx.paradigms import grpo_objective, RewardSpec
obj = grpo_objective(reference=ref_model, group_size=8, kl_beta=0.04,
                     rewards=(RewardSpec("exact_match", fn=exact_match, weight=1.0),),
                     sampling=LogitsChain.builder().temperature(1.0).top_p(0.95).build())
run = model.train(params, objective=obj)   # rewards, KL and advantages recorded per committed update
```

10. **FSDP2 / multi-node**:
```python
# torchrun --nnodes=2 --nproc_per_node=8 train.py
run = model.train(params, distributed=nnx.distributed.FSDP(reshard_after_forward=True,
                                                         precision=PrecisionPolicy(mode="bf16"),
                                                         checkpoint="dcp"))
# keep "agreement, not hangs" and exact global batches; still refuse anything unproven (record in feature-composition.yaml)
```

Honourable mentions, not ranked:
- FP8 precision mode through torchao.
- Compile coverage for custom steps and DDP.
- Parallel Optuna trials (shared storage), extending `src/nnx/search.py`.
- Pretrained Llama/Qwen/SmolLM weight loaders into `TransformerNN` (building on `nnx.finetune.loading`).
- Beam search; spike detection; an lm-eval-harness bridge.
- Conformal prediction sets, extending `nnx.abstention`.
- An Optax-style composable optimizer transform chain on `NNOptimParams.builder()`, for example `.adamw(...).clip(1.0).accumulate(4).ema(0.999)`, inspired by Optax `MultiSteps` and `inject_hyperparams`.
- Flax NNX-style typed parameter filters (`LoRAParam`) in `NNParamGroupSpec`.
- Equinox-style functional `tree_at` for surgery returning new modules.

Also quick doc fixes: update `docs/comparison.md` (drop Composer, fix the Lightning logger row, refresh the check date, list PEFT 45+ methods, add Keras/Axolotl/Unsloth/torchtitan rows) and make `docs/capabilities.md:52-55` list `on_optimizer_update`.

Rationale for the ordering. Items 1–4 are small changes to existing modules that remove the most frequent adoption blockers (cannot hook per step, cannot log to MLflow, no EMA, cannot export a LoRA model). Item 5 converts a misleading feature into a real one. Items 6–8 address workflow and data scale. Items 9–10 are large and should follow only if NNx decides to compete in LLM post-training or multi-GPU training at all. Its documented niche says it is "the wrong tool" there (`docs/comparison.md:64,213`), so 9–10 are a strategy decision.

### Gaps
- Effort estimates are the researcher's judgement from module sizes (for example `nn/nn_model.py` is 6,937 lines and `distributed.py` 728 lines), not from a design spike.
- No user interviews or issue-tracker data were available to rank value; value is inferred from cross-library consensus.
