# Work order: open issues on 2026-12-06

Every open issue (134), in the order a worker should take them. Develop was at `38b8773a`.

- **Order rule:** highest priority first, then the lower issue number. An issue never comes before its open blockers, and a blocker takes the priority of the most urgent issue it unblocks (no blocker is ranked below what it blocks today).
- **Blockers:** read from each issue's **Blocked by** line. Only blockers that were still open are listed, and each one appears earlier in this list.
- **Start now:** the issue has no open blocker.
- **No code:** DEC-018 (#994), DEC-020 (#996), DEC-023 (#999) and DEC-027 (#1003) only need the worker's check and a close, as their decision comments say. DEC-017 (#993) closes once FEAT-060 (#909) lands.

Top 100: `#1178, #1179, #1180, #1192, #1193, #1201, #863, #872, #874, #907, #920, #921, #922, #991, #1181, #1182, #1183, #1184, #1185, #1186, #1187, #1188, #1189, #1190, #1194, #1195, #1196, #1197, #1199, #1200, #1202, #1203, #1204, #1205, #1207, #1208, #1209, #1210, #1211, #1212, #1213, #1214, #1216, #1217, #1218, #1222, #1223, #1219, #1225, #1228, #1231, #1233, #1229, #1236, #1241, #1237, #1238, #1242, #1249, #1250, #909, #917, #924, #927, #928, #932, #933, #934, #938, #939, #941, #944, #923, #925, #926, #946, #947, #956, #959, #968, #974, #979, #981, #985, #986, #988, #989, #992, #990, #993, #994, #995, #996, #997, #998, #999, #1000, #1001, #970, #1002`

| Rank | Issue | ID | Priority | Start now | Blocked by | Title |
|---:|---|---|---|---|---|---|
| 1 | [#1178](https://github.com/thekaveh/NNx/issues/1178) | FIX-159 | P1 | yes | - | Refuse to save or reload a net whose module types differ from a freshly built one |
| 2 | [#1179](https://github.com/thekaveh/NNx/issues/1179) | FIX-160 | P1 |  | #1178 | Refuse to save a net that carries live forward hooks or pre-hooks |
| 3 | [#1180](https://github.com/thekaveh/NNx/issues/1180) | FIX-161 | P1 | yes | - | Make the objective part of the run id |
| 4 | [#1192](https://github.com/thekaveh/NNx/issues/1192) | FEAT-144 | P1 | yes | - | Record the default classification step from bounded confusion counts instead of per-batch scikit-learn metrics |
| 5 | [#1193](https://github.com/thekaveh/NNx/issues/1193) | FEAT-145 | P1 | yes | - | Use SDPA's is_causal instead of a float mask, and drop the mask for one-token decode |
| 6 | [#1201](https://github.com/thekaveh/NNx/issues/1201) | FEAT-153 | P1 | yes | - | Fire on_optimizer_update on every training path and accept update listeners in Trainer |
| 7 | [#863](https://github.com/thekaveh/NNx/issues/863) | FIX-106 | P2 | yes | - | Let compare_reports compare reports of different revisions on request |
| 8 | [#872](https://github.com/thekaveh/NNx/issues/872) | FIX-115 | P2 | yes | - | Flush standalone artifact files with F_FULLFSYNC on macOS |
| 9 | [#874](https://github.com/thekaveh/NNx/issues/874) | FIX-117 | P2 | yes | - | Write the tokenizer file through a unique partial file |
| 10 | [#907](https://github.com/thekaveh/NNx/issues/907) | FIX-150 | P2 | yes | - | Route _artifacts.atomic_torch_save through the shared flush and file-mode helpers |
| 11 | [#920](https://github.com/thekaveh/NNx/issues/920) | FEAT-071 | P2 |  | #872, #874, #907 | Add a shared atomic-I/O module (part 1 of 3) |
| 12 | [#921](https://github.com/thekaveh/NNx/issues/921) | FEAT-072 | P2 |  | #920 | Move the checkpoint, run, history and bundle writers onto nnx._atomic_io (part 2 of 3) |
| 13 | [#922](https://github.com/thekaveh/NNx/issues/922) | FEAT-073 | P2 |  | #874, #921 | Move the remaining atomic writers onto nnx._atomic_io and drop their local imports (part 3 of 3) |
| 14 | [#991](https://github.com/thekaveh/NNx/issues/991) | DEC-015 | P2 | yes | - | Decide whether the MPS workflow keeps its ComfyUI and Ollama GPU coordination |
| 15 | [#1181](https://github.com/thekaveh/NNx/issues/1181) | FIX-162 | P2 | yes | - | Refuse a parameter-group pattern that matches no parameter |
| 16 | [#1182](https://github.com/thekaveh/NNx/issues/1182) | FIX-163 | P2 |  | #1178 | Keep pruned weights at zero while fine-tuning a pruned model |
| 17 | [#1183](https://github.com/thekaveh/NNx/issues/1183) | FIX-164 | P2 | yes | - | Refuse DPO batches whose rows are not (prompt, chosen, rejected) before the forward |
| 18 | [#1184](https://github.com/thekaveh/NNx/issues/1184) | FIX-165 | P2 | yes | - | Write each checkpoint's optimizer state once |
| 19 | [#1185](https://github.com/thekaveh/NNx/issues/1185) | FIX-166 | P2 | yes | - | Store LoRA rank, alpha and scaling in the adapter file and refuse a mismatched load |
| 20 | [#1186](https://github.com/thekaveh/NNx/issues/1186) | FIX-167 | P2 | yes | - | Correct docs/gguf.md's RoPE rationale for llama.cpp |
| 21 | [#1187](https://github.com/thekaveh/NNx/issues/1187) | FIX-168 | P2 | yes | - | Remove the claim that vLLM and AutoGPTQ read NNx Hub safetensors |
| 22 | [#1188](https://github.com/thekaveh/NNx/issues/1188) | FIX-169 | P2 | yes | - | State that to_onnx uses the TorchScript exporter by default |
| 23 | [#1189](https://github.com/thekaveh/NNx/issues/1189) | FIX-170 | P2 | yes | - | Bring docs/comparison.md up to date |
| 24 | [#1190](https://github.com/thekaveh/NNx/issues/1190) | FIX-172 | P2 | yes | - | Tell readers NNx is not Google's Flax NNX |
| 25 | [#1194](https://github.com/thekaveh/NNx/issues/1194) | FEAT-146 | P2 | yes | - | Build Adam and AdamW with fused=True where torch supports it |
| 26 | [#1195](https://github.com/thekaveh/NNx/issues/1195) | FEAT-147 | P2 | yes | - | Rescale accumulated gradients with one foreach call |
| 27 | [#1196](https://github.com/thekaveh/NNx/issues/1196) | FEAT-148 | P2 | yes | - | Let NNx-built DataLoaders use workers and pinned memory |
| 28 | [#1197](https://github.com/thekaveh/NNx/issues/1197) | FEAT-149 | P2 |  | #1192 | Add a train-step overhead benchmark and a CI job that gates it |
| 29 | [#1199](https://github.com/thekaveh/NNx/issues/1199) | FEAT-151 | P2 | yes | - | Read all of a microbatch's loss terms from the device in one transfer |
| 30 | [#1200](https://github.com/thekaveh/NNx/issues/1200) | FEAT-152 | P2 |  | #1199 | Allow compile= with objective runs and bf16 |
| 31 | [#1202](https://github.com/thekaveh/NNx/issues/1202) | FEAT-154 | P2 |  | #1201 | Add an on_batch_end callback hook |
| 32 | [#1203](https://github.com/thekaveh/NNx/issues/1203) | FEAT-155 | P2 |  | #1181, #1194 | Pass parameter names to optimizer factories |
| 33 | [#1204](https://github.com/thekaveh/NNx/issues/1204) | FEAT-156 | P2 | yes | - | Call optimizer.train() and optimizer.eval() around validation and checkpoints |
| 34 | [#1205](https://github.com/thekaveh/NNx/issues/1205) | FEAT-157 | P2 | yes | - | Add warmup-stable-decay and constant LR schedulers |
| 35 | [#1207](https://github.com/thekaveh/NNx/issues/1207) | FEAT-159 | P2 | yes | - | Add eval_step_fn to Trainer |
| 36 | [#1208](https://github.com/thekaveh/NNx/issues/1208) | FEAT-160 | P2 |  | #1201 | Add an EMA weight-averaging callback and a shared EMA teacher |
| 37 | [#1209](https://github.com/thekaveh/NNx/issues/1209) | FEAT-161 | P2 | yes | - | Add a logger protocol and a CSV logger |
| 38 | [#1210](https://github.com/thekaveh/NNx/issues/1210) | FEAT-162 | P2 |  | #1209 | Add an MLflow logger |
| 39 | [#1211](https://github.com/thekaveh/NNx/issues/1211) | FEAT-163 | P2 | yes | - | Let GenerativeNNModel host any registered net that implements forward_with_cache, and return token ids |
| 40 | [#1212](https://github.com/thekaveh/NNx/issues/1212) | FEAT-164 | P2 | yes | - | Batch the logits processors and next-token sampling |
| 41 | [#1213](https://github.com/thekaveh/NNx/issues/1213) | FEAT-165 | P2 |  | #1193 | Run TransformerNN.forward_with_cache on left-padded batches |
| 42 | [#1214](https://github.com/thekaveh/NNx/issues/1214) | FEAT-166 | P2 |  | #1211, #1212, #1213 | Add GenerativeNNModel.sample returning completion ids, masks and log-probs |
| 43 | [#1216](https://github.com/thekaveh/NNx/issues/1216) | FEAT-168 | P2 |  | #1193 | Add a bidirectional option to TransformerNN |
| 44 | [#1217](https://github.com/thekaveh/NNx/issues/1217) | FEAT-169 | P2 |  | #1216 | Add QK-norm to TransformerNN attention |
| 45 | [#1218](https://github.com/thekaveh/NNx/issues/1218) | FEAT-170 | P2 |  | #1217 | Add a gated attention output option to TransformerNN |
| 46 | [#1222](https://github.com/thekaveh/NNx/issues/1222) | FEAT-174 | P2 | yes | - | Export TransformerNN as a Hugging Face Llama checkpoint |
| 47 | [#1223](https://github.com/thekaveh/NNx/issues/1223) | FEAT-175 | P2 | yes | - | Write stock llama-architecture GGUF files |
| 48 | [#1219](https://github.com/thekaveh/NNx/issues/1219) | FEAT-171 | P2 |  | #1213, #1218, #1222, #1223 | Add grouped-query attention to TransformerNN |
| 49 | [#1225](https://github.com/thekaveh/NNx/issues/1225) | FEAT-177 | P2 | yes | - | Add executed ONNX parity profiles for TransformerNN and ConvNN |
| 50 | [#1228](https://github.com/thekaveh/NNx/issues/1228) | FEAT-180 | P2 |  | #1183 | Make DPO's response log-prob helper public |
| 51 | [#1231](https://github.com/thekaveh/NNx/issues/1231) | FEAT-183 | P2 |  | #1185 | Add LoRA merge, unmerge and disable |
| 52 | [#1233](https://github.com/thekaveh/NNx/issues/1233) | FEAT-185 | P2 | yes | - | Add a frozen reference-model component saved once per run |
| 53 | [#1229](https://github.com/thekaveh/NNx/issues/1229) | FEAT-181 | P2 |  | #1183, #1228, #1233 | Add dpo_objective with TRL's loss types and a single concatenated forward |
| 54 | [#1236](https://github.com/thekaveh/NNx/issues/1236) | FEAT-188 | P2 |  | #1180 | Add a StochasticObjective base with a checkpointed generator |
| 55 | [#1241](https://github.com/thekaveh/NNx/issues/1241) | FEAT-193 | P2 | yes | - | Let objectives declare batch coupling so accumulation is refused uniformly |
| 56 | [#1237](https://github.com/thekaveh/NNx/issues/1237) | FEAT-189 | P2 |  | #1180, #1236, #1241 | Add a flow-matching objective |
| 57 | [#1238](https://github.com/thekaveh/NNx/issues/1238) | FEAT-190 | P2 |  | #1237 | Add an ODE sampler with Euler and Heun steps and classifier-free guidance |
| 58 | [#1242](https://github.com/thekaveh/NNx/issues/1242) | FEAT-194 | P2 | yes | - | Add nnx.capture for activation statistics over named modules |
| 59 | [#1249](https://github.com/thekaveh/NNx/issues/1249) | FEAT-201 | P2 | yes | - | Add split-conformal prediction sets with a JSON artifact |
| 60 | [#1250](https://github.com/thekaveh/NNx/issues/1250) | FEAT-202 | P2 |  | #1249 | Add a set-size abstention policy fed by a conformal artifact |
| 61 | [#909](https://github.com/thekaveh/NNx/issues/909) | FEAT-060 | P3 |  | #1250 | Move abstention.decide into nnx.decisions and break the import cycle |
| 62 | [#917](https://github.com/thekaveh/NNx/issues/917) | FEAT-068 | P3 | yes | - | Rename the test_pass2_*_series modules after what they test |
| 63 | [#924](https://github.com/thekaveh/NNx/issues/924) | FEAT-075 | P3 |  | #1178, #1179 | Move the transform-replay helpers into nnx.transforms (part 2 of 5) |
| 64 | [#927](https://github.com/thekaveh/NNx/issues/927) | FEAT-078 | P3 | yes | - | Move the lazy-module descriptor into nnx.models (part 5 of 5) |
| 65 | [#928](https://github.com/thekaveh/NNx/issues/928) | FEAT-079 | P3 |  | #1201, #1202, #1207 | Extract four helpers from NNModel._train_impl |
| 66 | [#932](https://github.com/thekaveh/NNx/issues/932) | FEAT-083 | P3 | yes | - | Share one warn-while-failing helper |
| 67 | [#933](https://github.com/thekaveh/NNx/issues/933) | FEAT-084 | P3 | yes | - | Replace two raw warnings.warn calls with _warn_at_user_frame |
| 68 | [#934](https://github.com/thekaveh/NNx/issues/934) | FEAT-085 | P3 | yes | - | Share the JSON parse wrappers of history and provenance |
| 69 | [#938](https://github.com/thekaveh/NNx/issues/938) | FEAT-089 | P3 | yes | - | Pass NNCheckpoint.save's training state as one value (part 2 of 3) |
| 70 | [#939](https://github.com/thekaveh/NNx/issues/939) | FEAT-090 | P3 |  | #938 | Derive single vs named optimizers instead of passing trainer= and named= (part 3 of 3) |
| 71 | [#941](https://github.com/thekaveh/NNx/issues/941) | FEAT-092 | P3 | yes | - | Share the Hub strict-load sequence between the preflight and the load |
| 72 | [#944](https://github.com/thekaveh/NNx/issues/944) | FEAT-095 | P3 |  | #924, #1178, #1180, #1201, #1202, #1204 | Hoist nn_model.py's needless function-local imports |
| 73 | [#923](https://github.com/thekaveh/NNx/issues/923) | FEAT-074 | P3 |  | #928, #932, #938, #939, #944, #1205 | Move the resume machinery out of nn_model.py (part 1 of 5) |
| 74 | [#925](https://github.com/thekaveh/NNx/issues/925) | FEAT-076 | P3 |  | #922, #923, #924, #941, #944 | Move the Hub I/O helpers into nnx/nn/_hub.py (part 3 of 5) |
| 75 | [#926](https://github.com/thekaveh/NNx/issues/926) | FEAT-077 | P3 |  | #923, #928, #944 | Move the DDP fit helpers into nnx/nn/_ddp_fit.py (part 4 of 5) |
| 76 | [#946](https://github.com/thekaveh/NNx/issues/946) | FEAT-097 | P3 | yes | - | Share one thaw function for frozen JSON values (part 2 of 2) |
| 77 | [#947](https://github.com/thekaveh/NNx/issues/947) | FEAT-098 | P3 | yes | - | Read run.yaml and idps.csv through one helper each |
| 78 | [#956](https://github.com/thekaveh/NNx/issues/956) | FEAT-107 | P3 | yes | - | Build to_onnx's and netron_export's export arguments in one place |
| 79 | [#959](https://github.com/thekaveh/NNx/issues/959) | FEAT-110 | P3 |  | #1180, #1236 | Share the knowledge-distillation loss and move KDObjective beside it |
| 80 | [#968](https://github.com/thekaveh/NNx/issues/968) | FEAT-119 | P3 |  | #1182 | Move the module-path walkers out of peft/_targets.py |
| 81 | [#974](https://github.com/thekaveh/NNx/issues/974) | FEAT-125 | P3 |  | #1185, #1231 | Share save and load bodies across the four PEFT adapter families |
| 82 | [#979](https://github.com/thekaveh/NNx/issues/979) | FEAT-130 | P3 |  | #956 | Share the NNModel unwrap in nnx.viz and hoist its imports |
| 83 | [#981](https://github.com/thekaveh/NNx/issues/981) | FEAT-132 | P3 |  | #1183, #1228 | Share DPO's empty-row lookup |
| 84 | [#985](https://github.com/thekaveh/NNx/issues/985) | FEAT-136 | P3 |  | #909 | Hoist needless function-local imports in nnx.decisions |
| 85 | [#986](https://github.com/thekaveh/NNx/issues/986) | FEAT-137 | P3 |  | #1180 | Hoist needless function-local imports in offline distillation |
| 86 | [#988](https://github.com/thekaveh/NNx/issues/988) | FEAT-139 | P3 |  | #924, #946, #968, #1178, #1182 | Hoist needless function-local imports in nnx.transforms |
| 87 | [#989](https://github.com/thekaveh/NNx/issues/989) | FEAT-140 | P3 |  | #921, #1225 | Hoist needless function-local imports in bundles and export_conformance |
| 88 | [#992](https://github.com/thekaveh/NNx/issues/992) | DEC-016 | P3 | yes | - | Decide whether benchmark records keep a provider's own false probability |
| 89 | [#990](https://github.com/thekaveh/NNx/issues/990) | FEAT-141 | P3 |  | #992 | Add docstrings to the nnx.decisions members api.md lists without one |
| 90 | [#993](https://github.com/thekaveh/NNx/issues/993) | DEC-017 | P3 |  | #909 | Decide whether nnx.decisions moves to its own distribution |
| 91 | [#994](https://github.com/thekaveh/NNx/issues/994) | DEC-018 | P3 | yes | - | Decide whether nnx.export_conformance moves out of the runtime package |
| 92 | [#995](https://github.com/thekaveh/NNx/issues/995) | DEC-019 | P3 | yes | - | Decide how export_bundle treats run configs nested deeper than its 64-level bound |
| 93 | [#996](https://github.com/thekaveh/NNx/issues/996) | DEC-020 | P3 | yes | - | Decide whether NNx adds save and load helpers for DoRA adapters |
| 94 | [#997](https://github.com/thekaveh/NNx/issues/997) | DEC-021 | P3 |  | #907, #922 | Decide which permission bits NNx gives the files it writes |
| 95 | [#998](https://github.com/thekaveh/NNx/issues/998) | DEC-022 | P3 | yes | - | Decide whether the .maintenance/ ledgers stay in the repository |
| 96 | [#999](https://github.com/thekaveh/NNx/issues/999) | DEC-023 | P3 | yes | - | Decide whether dev and docs tooling leave the published PyPI extras |
| 97 | [#1000](https://github.com/thekaveh/NNx/issues/1000) | DEC-024 | P3 | yes | - | Decide whether LogitsChain is deprecated in favour of OrderedLogitsPipeline |
| 98 | [#1001](https://github.com/thekaveh/NNx/issues/1001) | DEC-025 | P3 |  | #909, #985 | Decide which input-modality rule nnx.decisions shares |
| 99 | [#970](https://github.com/thekaveh/NNx/issues/970) | FEAT-121 | P3 |  | #863, #909, #985, #990, #992, #993, #1001, #1250 | Split decisions/benchmark.py by responsibility |
| 100 | [#1002](https://github.com/thekaveh/NNx/issues/1002) | DEC-026 | P3 | yes | - | Decide one probability floor for link-task NLL |
| | | | | | | **Beyond the top 100** |
| 101 | [#1003](https://github.com/thekaveh/NNx/issues/1003) | DEC-027 | P3 | yes | - | Decide whether train_contrastive becomes a thin wrapper over NNModel.train |
| 102 | [#1144](https://github.com/thekaveh/NNx/issues/1144) | FEAT-142 | P3 | yes | - | Report an all-masked classification microbatch's metrics as unset |
| 103 | [#1145](https://github.com/thekaveh/NNx/issues/1145) | FEAT-143 | P3 | yes | - | Remove the inert noqa: BLE001 markers from tests/ddp_scenarios.py and example 11 |
| 104 | [#1191](https://github.com/thekaveh/NNx/issues/1191) | FIX-173 | P3 |  | #1189 | Record the roadmap's non-goals and deferred items in docs/comparison.md |
| 105 | [#1198](https://github.com/thekaveh/NNx/issues/1198) | FEAT-150 | P3 | yes | - | Add a verbose switch to train() |
| 106 | [#1206](https://github.com/thekaveh/NNx/issues/1206) | FEAT-158 | P3 | yes | - | Add z-loss to CausalLMTask |
| 107 | [#1215](https://github.com/thekaveh/NNx/issues/1215) | FEAT-167 | P3 |  | #1213, #1214 | Preallocate the KV cache instead of growing it with torch.cat |
| 108 | [#1220](https://github.com/thekaveh/NNx/issues/1220) | FEAT-172 | P3 |  | #1219, #1222 | Add a Dynamic Tanh normalization option to TransformerNN |
| 109 | [#1221](https://github.com/thekaveh/NNx/issues/1221) | FEAT-173 | P3 |  | #1213, #1219, #1220, #1222 | Add activation checkpointing to TransformerNN blocks |
| 110 | [#1224](https://github.com/thekaveh/NNx/issues/1224) | FEAT-176 | P3 |  | #922, #1223 | Write Q8_0 and Q4_0 GGUF tensors |
| 111 | [#1226](https://github.com/thekaveh/NNx/issues/1226) | FEAT-178 | P3 |  | #922, #956, #1225 | Export a model as a torch.export / AOTInductor package |
| 112 | [#1227](https://github.com/thekaveh/NNx/issues/1227) | FEAT-179 | P3 |  | #992, #1249 | Publish JSON Schemas and golden vectors for bundles, calibrators, abstention policies and decision records |
| 113 | [#1230](https://github.com/thekaveh/NNx/issues/1230) | FEAT-182 | P3 |  | #917, #1183, #1228, #1229, #1233 | Add kto_objective and an unpaired preference dataset |
| 114 | [#1232](https://github.com/thekaveh/NNx/issues/1232) | FEAT-184 | P3 |  | #974, #1231 | Add rsLoRA scaling, PiSSA initialisation and freeze_others to apply_lora_to |
| 115 | [#1234](https://github.com/thekaveh/NNx/issues/1234) | FEAT-186 | P3 |  | #1214, #1233 | Add a GRPO-family objective |
| 116 | [#1235](https://github.com/thekaveh/NNx/issues/1235) | FEAT-187 | P3 |  | #1214, #1233, #1234 | Add an on-policy distillation objective |
| 117 | [#1239](https://github.com/thekaveh/NNx/issues/1239) | FEAT-191 | P3 |  | #1241 | Add the SigLIP sigmoid contrastive loss and objective |
| 118 | [#1240](https://github.com/thekaveh/NNx/issues/1240) | FEAT-192 | P3 |  | #1236, #1241 | Add SIGReg and a LeJEPA objective |
| 119 | [#1243](https://github.com/thekaveh/NNx/issues/1243) | FEAT-195 | P3 |  | #988, #1178 | Add a QuantizedLinear container that saves and reloads |
| 120 | [#1244](https://github.com/thekaveh/NNx/issues/1244) | FEAT-196 | P3 |  | #924, #946, #988, #1178, #1243 | Open the transform recipe to registered op types |
| 121 | [#1245](https://github.com/thekaveh/NNx/issues/1245) | FEAT-197 | P3 |  | #968, #1242, #1243 | Add GPTQ weight quantization |
| 122 | [#1246](https://github.com/thekaveh/NNx/issues/1246) | FEAT-198 | P3 |  | #1182, #1242 | Add Wanda pruning |
| 123 | [#1247](https://github.com/thekaveh/NNx/issues/1247) | FEAT-199 | P3 |  | #968 | Move QAT onto torchao's QATConfig |
| 124 | [#1248](https://github.com/thekaveh/NNx/issues/1248) | FEAT-200 | P3 |  | #925, #944 | Add model merging: task arithmetic, TIES and DARE |
| 125 | [#1251](https://github.com/thekaveh/NNx/issues/1251) | FEAT-203 | P3 |  | #1249 | Add a conformal risk-control basis to select_threshold |
| 126 | [#1252](https://github.com/thekaveh/NNx/issues/1252) | FEAT-204 | P3 |  | #1249 | Add vector and matrix temperature scaling and adaptive ECE |
| 127 | [#1253](https://github.com/thekaveh/NNx/issues/1253) | FEAT-205 | P3 |  | #944 | Add a pinball loss and quantile predictions |
| 128 | [#1254](https://github.com/thekaveh/NNx/issues/1254) | FEAT-206 | P3 |  | #1144, #1192 | Gather confusion counts instead of outputs under DDP |
| 129 | [#1255](https://github.com/thekaveh/NNx/issues/1255) | FEAT-207 | P3 | yes | - | Add a Hugging Face datasets adapter that records the dataset identity |
| 130 | [#1256](https://github.com/thekaveh/NNx/issues/1256) | DEC-028 | P3 | yes | - | Decide whether seed= keeps turning off the cuDNN autotuner |
| 131 | [#1257](https://github.com/thekaveh/NNx/issues/1257) | DEC-029 | P3 |  | #956, #1188, #1225 | Decide whether to_onnx follows torch's dynamo exporter default |
| 132 | [#1258](https://github.com/thekaveh/NNx/issues/1258) | DEC-030 | P3 |  | #1190 | Decide whether NNx renames its import or distribution before 1.0 |
| 133 | [#1259](https://github.com/thekaveh/NNx/issues/1259) | DEC-031 | P3 | yes | - | Decide NNx's parallelism scope: single-node DDP plus a handoff to sharding frameworks |
| 134 | [#1260](https://github.com/thekaveh/NNx/issues/1260) | DEC-032 | P3 | yes | - | Decide whether NNx adds a config file and an nnx command-line tool |
