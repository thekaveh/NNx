# Board sync: issues filed and revised on 2026-12-03, decisions recorded on 2026-12-05

Every issue below was created or had its body rewritten on 2026-12-03. Sync the project board with these issues:

- add each newly filed issue to the board;
- refresh each revised issue's card: its priority, size and blockers may have changed;
- re-read a revised body before starting work on it, because its steps, line numbers and dependencies were re-verified at develop `a237f15`.

Line numbers in every body are those of develop `a237f15`, and the permalinks show that code. Each merge to develop shifts some of them (#1261 already added 8 lines to `nn_model.py` below L2640), so a worker finds the code by the function name and the quoted text the body gives.

The **Blocked by** column lists only the blockers that were still open when the list was made. All 18 DECISION issues were decided on 2026-12-05 (section 4). Issues closed since 2026-12-03 show "closed since" in the Status column.

## 1. Newly filed: 83 issues (#1178–#1260)

Label on all of them: `roadmap: 2026-12-03`. The source files are the `*.md` tickets in this folder; FEAT-179, FEAT-181, FEAT-186 and FEAT-204 continue their Proposal in the issue's first comment.

| Issue | ID | Priority | Size | Status | Blocked by | Title |
|---|---|---|---|---|---|---|
| [#1178](https://github.com/thekaveh/NNx/issues/1178) | FIX-159 | P1 | M | READY | none | Refuse to save or reload a net whose module types differ from a freshly built one |
| [#1179](https://github.com/thekaveh/NNx/issues/1179) | FIX-160 | P1 | S | READY | #1178 | Refuse to save a net that carries live forward hooks or pre-hooks |
| [#1180](https://github.com/thekaveh/NNx/issues/1180) | FIX-161 | P1 | M | READY | none | Make the objective part of the run id |
| [#1181](https://github.com/thekaveh/NNx/issues/1181) | FIX-162 | P2 | S | READY | none | Refuse a parameter-group pattern that matches no parameter |
| [#1182](https://github.com/thekaveh/NNx/issues/1182) | FIX-163 | P2 | L | READY | #1178 | Keep pruned weights at zero while fine-tuning a pruned model |
| [#1183](https://github.com/thekaveh/NNx/issues/1183) | FIX-164 | P2 | S | READY | none | Refuse DPO batches whose rows are not (prompt, chosen, rejected) before the forward |
| [#1184](https://github.com/thekaveh/NNx/issues/1184) | FIX-165 | P2 | S | READY | none | Write each checkpoint's optimizer state once |
| [#1185](https://github.com/thekaveh/NNx/issues/1185) | FIX-166 | P2 | M | READY | none | Store LoRA rank, alpha and scaling in the adapter file and refuse a mismatched load |
| [#1186](https://github.com/thekaveh/NNx/issues/1186) | FIX-167 | P2 | S | READY | none | Correct docs/gguf.md's RoPE rationale for llama.cpp |
| [#1187](https://github.com/thekaveh/NNx/issues/1187) | FIX-168 | P2 | S | READY | none | Remove the claim that vLLM and AutoGPTQ read NNx Hub safetensors |
| [#1188](https://github.com/thekaveh/NNx/issues/1188) | FIX-169 | P2 | S | READY | none | State that to_onnx uses the TorchScript exporter by default |
| [#1189](https://github.com/thekaveh/NNx/issues/1189) | FIX-170 | P2 | S | READY | none | Bring docs/comparison.md up to date |
| [#1190](https://github.com/thekaveh/NNx/issues/1190) | FIX-172 | P2 | S | READY | none | Tell readers NNx is not Google's Flax NNX |
| [#1191](https://github.com/thekaveh/NNx/issues/1191) | FIX-173 | P3 | S | READY | #1189 | Record the roadmap's non-goals and deferred items in docs/comparison.md |
| [#1192](https://github.com/thekaveh/NNx/issues/1192) | FEAT-144 | P1 | M | READY | none | Record the default classification step from bounded confusion counts instead of per-batch scikit-learn metrics |
| [#1193](https://github.com/thekaveh/NNx/issues/1193) | FEAT-145 | P1 | S | READY | none | Use SDPA's is_causal instead of a float mask, and drop the mask for one-token decode |
| [#1194](https://github.com/thekaveh/NNx/issues/1194) | FEAT-146 | P2 | M | READY | none | Build Adam and AdamW with fused=True where torch supports it |
| [#1195](https://github.com/thekaveh/NNx/issues/1195) | FEAT-147 | P2 | M | READY | none | Rescale accumulated gradients with one foreach call |
| [#1196](https://github.com/thekaveh/NNx/issues/1196) | FEAT-148 | P2 | M | READY | none | Let NNx-built DataLoaders use workers and pinned memory |
| [#1197](https://github.com/thekaveh/NNx/issues/1197) | FEAT-149 | P2 | M | READY | #1192 | Add a train-step overhead benchmark and a CI job that gates it |
| [#1198](https://github.com/thekaveh/NNx/issues/1198) | FEAT-150 | P3 | M | READY | none | Add a verbose switch to train() |
| [#1199](https://github.com/thekaveh/NNx/issues/1199) | FEAT-151 | P2 | S | READY | none | Read all of a microbatch's loss terms from the device in one transfer |
| [#1200](https://github.com/thekaveh/NNx/issues/1200) | FEAT-152 | P2 | M | READY | #1199 | Allow compile= with objective runs and bf16 |
| [#1201](https://github.com/thekaveh/NNx/issues/1201) | FEAT-153 | P1 | M | READY | none | Fire on_optimizer_update on every training path and accept update listeners in Trainer |
| [#1202](https://github.com/thekaveh/NNx/issues/1202) | FEAT-154 | P2 | S | READY | #1201 | Add an on_batch_end callback hook |
| [#1203](https://github.com/thekaveh/NNx/issues/1203) | FEAT-155 | P2 | M | READY | #1181, #1194 | Pass parameter names to optimizer factories |
| [#1204](https://github.com/thekaveh/NNx/issues/1204) | FEAT-156 | P2 | S | READY | none | Call optimizer.train() and optimizer.eval() around validation and checkpoints |
| [#1205](https://github.com/thekaveh/NNx/issues/1205) | FEAT-157 | P2 | M | READY | none | Add warmup-stable-decay and constant LR schedulers |
| [#1206](https://github.com/thekaveh/NNx/issues/1206) | FEAT-158 | P3 | S | READY | none | Add z-loss to CausalLMTask |
| [#1207](https://github.com/thekaveh/NNx/issues/1207) | FEAT-159 | P2 | S | READY | none | Add eval_step_fn to Trainer |
| [#1208](https://github.com/thekaveh/NNx/issues/1208) | FEAT-160 | P2 | L | READY | #1201 | Add an EMA weight-averaging callback and a shared EMA teacher |
| [#1209](https://github.com/thekaveh/NNx/issues/1209) | FEAT-161 | P2 | M | READY | none | Add a logger protocol and a CSV logger |
| [#1210](https://github.com/thekaveh/NNx/issues/1210) | FEAT-162 | P2 | M | READY | #1209 | Add an MLflow logger |
| [#1211](https://github.com/thekaveh/NNx/issues/1211) | FEAT-163 | P2 | M | READY | none | Let GenerativeNNModel host any registered net that implements forward_with_cache, and return token ids |
| [#1212](https://github.com/thekaveh/NNx/issues/1212) | FEAT-164 | P2 | M | READY | none | Batch the logits processors and next-token sampling |
| [#1213](https://github.com/thekaveh/NNx/issues/1213) | FEAT-165 | P2 | M | READY | #1193 | Run TransformerNN.forward_with_cache on left-padded batches |
| [#1214](https://github.com/thekaveh/NNx/issues/1214) | FEAT-166 | P2 | L | READY | #1211, #1212, #1213 | Add GenerativeNNModel.sample returning completion ids, masks and log-probs |
| [#1215](https://github.com/thekaveh/NNx/issues/1215) | FEAT-167 | P3 | M | READY | #1213, #1214 | Preallocate the KV cache instead of growing it with torch.cat |
| [#1216](https://github.com/thekaveh/NNx/issues/1216) | FEAT-168 | P2 | M | READY | #1193 | Add a bidirectional option to TransformerNN |
| [#1217](https://github.com/thekaveh/NNx/issues/1217) | FEAT-169 | P2 | S | READY | #1216 | Add QK-norm to TransformerNN attention |
| [#1218](https://github.com/thekaveh/NNx/issues/1218) | FEAT-170 | P2 | S | READY | #1217 | Add a gated attention output option to TransformerNN |
| [#1219](https://github.com/thekaveh/NNx/issues/1219) | FEAT-171 | P2 | M | READY | #1218, #1213, #1222, #1223 | Add grouped-query attention to TransformerNN |
| [#1220](https://github.com/thekaveh/NNx/issues/1220) | FEAT-172 | P3 | S | READY | #1219 | Add a Dynamic Tanh normalization option to TransformerNN |
| [#1221](https://github.com/thekaveh/NNx/issues/1221) | FEAT-173 | P3 | S | READY | #1220 | Add activation checkpointing to TransformerNN blocks |
| [#1222](https://github.com/thekaveh/NNx/issues/1222) | FEAT-174 | P2 | M | READY | none | Export TransformerNN as a Hugging Face Llama checkpoint |
| [#1223](https://github.com/thekaveh/NNx/issues/1223) | FEAT-175 | P2 | M | READY | none | Write stock llama-architecture GGUF files |
| [#1224](https://github.com/thekaveh/NNx/issues/1224) | FEAT-176 | P3 | M | READY | #1223, #922 | Write Q8_0 and Q4_0 GGUF tensors |
| [#1225](https://github.com/thekaveh/NNx/issues/1225) | FEAT-177 | P2 | M | READY | none | Add executed ONNX parity profiles for TransformerNN and ConvNN |
| [#1226](https://github.com/thekaveh/NNx/issues/1226) | FEAT-178 | P3 | M | READY | #1225, #922, #956 | Export a model as a torch.export / AOTInductor package |
| [#1227](https://github.com/thekaveh/NNx/issues/1227) | FEAT-179 | P3 | M | READY | #1249, #992 | Publish JSON Schemas and golden vectors for bundles, calibrators, abstention policies and decision records |
| [#1228](https://github.com/thekaveh/NNx/issues/1228) | FEAT-180 | P2 | M | READY | #1183 | Make DPO's response log-prob helper public |
| [#1229](https://github.com/thekaveh/NNx/issues/1229) | FEAT-181 | P2 | L | READY | #1228, #1233 | Add dpo_objective with TRL's loss types and a single concatenated forward |
| [#1230](https://github.com/thekaveh/NNx/issues/1230) | FEAT-182 | P3 | L | READY | #1229, #1233, #917 | Add kto_objective and an unpaired preference dataset |
| [#1231](https://github.com/thekaveh/NNx/issues/1231) | FEAT-183 | P2 | M | READY | #1185 | Add LoRA merge, unmerge and disable |
| [#1232](https://github.com/thekaveh/NNx/issues/1232) | FEAT-184 | P3 | M | READY | #1231, #974 | Add rsLoRA scaling, PiSSA initialisation and freeze_others to apply_lora_to |
| [#1233](https://github.com/thekaveh/NNx/issues/1233) | FEAT-185 | P2 | L | READY | none | Add a frozen reference-model component saved once per run |
| [#1234](https://github.com/thekaveh/NNx/issues/1234) | FEAT-186 | P3 | L | READY | #1214, #1233 | Add a GRPO-family objective |
| [#1235](https://github.com/thekaveh/NNx/issues/1235) | FEAT-187 | P3 | M | READY | #1234 | Add an on-policy distillation objective |
| [#1236](https://github.com/thekaveh/NNx/issues/1236) | FEAT-188 | P2 | M | READY | #1180 | Add a StochasticObjective base with a checkpointed generator |
| [#1237](https://github.com/thekaveh/NNx/issues/1237) | FEAT-189 | P2 | L | READY | #1236, #1241 | Add a flow-matching objective |
| [#1238](https://github.com/thekaveh/NNx/issues/1238) | FEAT-190 | P2 | M | READY | #1237 | Add an ODE sampler with Euler and Heun steps and classifier-free guidance |
| [#1239](https://github.com/thekaveh/NNx/issues/1239) | FEAT-191 | P3 | M | READY | #1241 | Add the SigLIP sigmoid contrastive loss and objective |
| [#1240](https://github.com/thekaveh/NNx/issues/1240) | FEAT-192 | P3 | M | READY | #1236, #1241 | Add SIGReg and a LeJEPA objective |
| [#1241](https://github.com/thekaveh/NNx/issues/1241) | FEAT-193 | P2 | S | READY | none | Let objectives declare batch coupling so accumulation is refused uniformly |
| [#1242](https://github.com/thekaveh/NNx/issues/1242) | FEAT-194 | P2 | M | READY | none | Add nnx.capture for activation statistics over named modules |
| [#1243](https://github.com/thekaveh/NNx/issues/1243) | FEAT-195 | P3 | M | READY | #1178, #988 | Add a QuantizedLinear container that saves and reloads |
| [#1244](https://github.com/thekaveh/NNx/issues/1244) | FEAT-196 | P3 | L | READY | #1178, #1243 | Open the transform recipe to registered op types |
| [#1245](https://github.com/thekaveh/NNx/issues/1245) | FEAT-197 | P3 | L | READY | #1242, #1243, #968 | Add GPTQ weight quantization |
| [#1246](https://github.com/thekaveh/NNx/issues/1246) | FEAT-198 | P3 | M | READY | #1242, #1182 | Add Wanda pruning |
| [#1247](https://github.com/thekaveh/NNx/issues/1247) | FEAT-199 | P3 | M | READY | #968 | Move QAT onto torchao's QATConfig |
| [#1248](https://github.com/thekaveh/NNx/issues/1248) | FEAT-200 | P3 | L | READY | #944, #925 | Add model merging: task arithmetic, TIES and DARE |
| [#1249](https://github.com/thekaveh/NNx/issues/1249) | FEAT-201 | P2 | L | READY | none | Add split-conformal prediction sets with a JSON artifact |
| [#1250](https://github.com/thekaveh/NNx/issues/1250) | FEAT-202 | P2 | M | READY | #1249 | Add a set-size abstention policy fed by a conformal artifact |
| [#1251](https://github.com/thekaveh/NNx/issues/1251) | FEAT-203 | P3 | M | READY | #1249 | Add a conformal risk-control basis to select_threshold |
| [#1252](https://github.com/thekaveh/NNx/issues/1252) | FEAT-204 | P3 | L | READY | #1249 | Add vector and matrix temperature scaling and adaptive ECE |
| [#1253](https://github.com/thekaveh/NNx/issues/1253) | FEAT-205 | P3 | L | READY | #944 | Add a pinball loss and quantile predictions |
| [#1254](https://github.com/thekaveh/NNx/issues/1254) | FEAT-206 | P3 | M | READY | #1192, #1144 | Gather confusion counts instead of outputs under DDP |
| [#1255](https://github.com/thekaveh/NNx/issues/1255) | FEAT-207 | P3 | M | READY | none | Add a Hugging Face datasets adapter that records the dataset identity |
| [#1256](https://github.com/thekaveh/NNx/issues/1256) | DEC-028 | P3 | M | DECISION | none | Decide whether seed= keeps turning off the cuDNN autotuner |
| [#1257](https://github.com/thekaveh/NNx/issues/1257) | DEC-029 | P3 | M | DECISION | #1188, #956 | Decide whether to_onnx follows torch's dynamo exporter default |
| [#1258](https://github.com/thekaveh/NNx/issues/1258) | DEC-030 | P3 | M | DECISION | #1190 | Decide whether NNx renames its import or distribution before 1.0 |
| [#1259](https://github.com/thekaveh/NNx/issues/1259) | DEC-031 | P3 | M | DECISION | none | Decide NNx's parallelism scope: single-node DDP plus a handoff to sharding frameworks |
| [#1260](https://github.com/thekaveh/NNx/issues/1260) | DEC-032 | P3 | M | DECISION | none | Decide whether NNx adds a config file and an nnx command-line tool |

## 2. Revised: 69 existing open issues

Each body was re-verified at develop `a237f15`: permalinks and line numbers, quoted code, merged blockers, overlaps with other issues (each pair now names the other under Blocks or Related, with a rebase note), and a `Check:` command on every acceptance criterion. Labels changed only on #872 and #874 (P3 → P2, because they block the P2 atomic-I/O chain).

| Issue | ID | Priority | Size | Status | Blocked by | Title |
|---|---|---|---|---|---|---|
| [#863](https://github.com/thekaveh/NNx/issues/863) | FIX-106 | P2 | S | READY | none | Let compare_reports compare reports of different revisions on request |
| [#872](https://github.com/thekaveh/NNx/issues/872) | FIX-115 | P2 (label P3 → P2) | S | READY | none | Flush standalone artifact files with F_FULLFSYNC on macOS |
| [#873](https://github.com/thekaveh/NNx/issues/873) | FIX-116 | P2 | M | closed since | none | Apply the current umask at write time and keep an existing file's mode |
| [#874](https://github.com/thekaveh/NNx/issues/874) | FIX-117 | P2 (label P3 → P2) | S | READY | none | Write the tokenizer file through a unique partial file |
| [#885](https://github.com/thekaveh/NNx/issues/885) | FIX-128 | P2 | M | closed since | none | Route quantize, prune, GGUF, Jev and search imports through nnx._optional.require |
| [#886](https://github.com/thekaveh/NNx/issues/886) | FIX-129 | P2 | M | closed since | none | Route embeddings, viz, onnxscript and Hub imports through nnx._optional.require |
| [#907](https://github.com/thekaveh/NNx/issues/907) | FIX-150 | P2 | S | READY | none | Route _artifacts.atomic_torch_save through the shared flush and file-mode helpers |
| [#909](https://github.com/thekaveh/NNx/issues/909) | FEAT-060 | P3 | M | READY | #1250 | Move abstention.decide into nnx.decisions and break the import cycle |
| [#917](https://github.com/thekaveh/NNx/issues/917) | FEAT-068 | P3 | M | READY | none | Rename the test_pass2_*_series modules after what they test |
| [#920](https://github.com/thekaveh/NNx/issues/920) | FEAT-071 | P2 | M | READY | #872, #874, #907 | Add a shared atomic-I/O module (part 1 of 3) |
| [#921](https://github.com/thekaveh/NNx/issues/921) | FEAT-072 | P2 | M | READY | #920 | Move the checkpoint, run, history and bundle writers onto nnx._atomic_io (part 2 of 3) |
| [#922](https://github.com/thekaveh/NNx/issues/922) | FEAT-073 | P2 | M | READY | #921, #874 | Move the remaining atomic writers onto nnx._atomic_io and drop their local imports (part 3 of 3) |
| [#923](https://github.com/thekaveh/NNx/issues/923) | FEAT-074 | P3 | L | READY | #928, #932, #938, #939, #944, #1205 | Move the resume machinery out of nn_model.py (part 1 of 5) |
| [#924](https://github.com/thekaveh/NNx/issues/924) | FEAT-075 | P3 | M | READY | #1178, #1179 | Move the transform-replay helpers into nnx.transforms (part 2 of 5) |
| [#925](https://github.com/thekaveh/NNx/issues/925) | FEAT-076 | P3 | L | READY | #922, #923, #924, #941, #944 | Move the Hub I/O helpers into nnx/nn/_hub.py (part 3 of 5) |
| [#926](https://github.com/thekaveh/NNx/issues/926) | FEAT-077 | P3 | L | READY | #923, #928, #944 | Move the DDP fit helpers into nnx/nn/_ddp_fit.py (part 4 of 5) |
| [#927](https://github.com/thekaveh/NNx/issues/927) | FEAT-078 | P3 | M | READY | none | Move the lazy-module descriptor into nnx.models (part 5 of 5) |
| [#928](https://github.com/thekaveh/NNx/issues/928) | FEAT-079 | P3 | M | READY | #1201, #1202, #1207 | Extract four helpers from NNModel._train_impl |
| [#931](https://github.com/thekaveh/NNx/issues/931) | FEAT-082 | P3 | S | closed since | #1179, #1185, #1200 | Move _warn_at_user_frame to a standard-library-only module |
| [#932](https://github.com/thekaveh/NNx/issues/932) | FEAT-083 | P3 | S | READY | none | Share one warn-while-failing helper |
| [#933](https://github.com/thekaveh/NNx/issues/933) | FEAT-084 | P3 | S | READY | none | Replace two raw warnings.warn calls with _warn_at_user_frame |
| [#934](https://github.com/thekaveh/NNx/issues/934) | FEAT-085 | P3 | M | READY | none | Share the JSON parse wrappers of history and provenance |
| [#938](https://github.com/thekaveh/NNx/issues/938) | FEAT-089 | P3 | M | READY | none | Pass NNCheckpoint.save's training state as one value (part 2 of 3) |
| [#939](https://github.com/thekaveh/NNx/issues/939) | FEAT-090 | P3 | M | READY | #938 | Derive single vs named optimizers instead of passing trainer= and named= (part 3 of 3) |
| [#941](https://github.com/thekaveh/NNx/issues/941) | FEAT-092 | P3 | M | READY | none | Share the Hub strict-load sequence between the preflight and the load |
| [#944](https://github.com/thekaveh/NNx/issues/944) | FEAT-095 | P3 | M | READY | #924, #1178, #1180, #1201, #1202, #1204 | Hoist nn_model.py's needless function-local imports |
| [#946](https://github.com/thekaveh/NNx/issues/946) | FEAT-097 | P3 | M | READY | none | Share one thaw function for frozen JSON values (part 2 of 2) |
| [#947](https://github.com/thekaveh/NNx/issues/947) | FEAT-098 | P3 | M | READY | none | Read run.yaml and idps.csv through one helper each |
| [#948](https://github.com/thekaveh/NNx/issues/948) | FEAT-099 | P3 | S | closed since | #1194 | Share the metadata.yaml record reader |
| [#950](https://github.com/thekaveh/NNx/issues/950) | FEAT-101 | P3 | S | closed since | #1178, #1179 | Build the state dict once per save_pretrained |
| [#951](https://github.com/thekaveh/NNx/issues/951) | FEAT-102 | P3 | S | closed since | none | Name the tokenizer file once and annotate the Hub stub NoReturn |
| [#956](https://github.com/thekaveh/NNx/issues/956) | FEAT-107 | P3 | M | READY | none | Build to_onnx's and netron_export's export arguments in one place |
| [#957](https://github.com/thekaveh/NNx/issues/957) | FEAT-108 | P3 | S | closed since | #1178 | Replay transforms on a bare module in the Hub preflight |
| [#959](https://github.com/thekaveh/NNx/issues/959) | FEAT-110 | P3 | M | READY | #1180, #1236 | Share the knowledge-distillation loss and move KDObjective beside it |
| [#960](https://github.com/thekaveh/NNx/issues/960) | FEAT-111 | P3 | S | closed since | #1236 | Share forward noising between the diffusion step and objective |
| [#968](https://github.com/thekaveh/NNx/issues/968) | FEAT-119 | P3 | M | READY | #1182 | Move the module-path walkers out of peft/_targets.py |
| [#970](https://github.com/thekaveh/NNx/issues/970) | FEAT-121 | P3 | L | READY | #993, #909, #985, #990, #863, #992, #1001, #1250 | Split decisions/benchmark.py by responsibility |
| [#974](https://github.com/thekaveh/NNx/issues/974) | FEAT-125 | P3 | M | READY | #1185, #1231 | Share save and load bodies across the four PEFT adapter families |
| [#979](https://github.com/thekaveh/NNx/issues/979) | FEAT-130 | P3 | S | READY | #956 | Share the NNModel unwrap in nnx.viz and hoist its imports |
| [#980](https://github.com/thekaveh/NNx/issues/980) | FEAT-131 | P3 | S | closed since | none | Share the post-mix step of Mixup and CutMix |
| [#981](https://github.com/thekaveh/NNx/issues/981) | FEAT-132 | P3 | S | READY | #1183, #1228 | Share DPO's empty-row lookup |
| [#983](https://github.com/thekaveh/NNx/issues/983) | FEAT-134 | P3 | S | closed since | none | Share one non-empty-text validator |
| [#985](https://github.com/thekaveh/NNx/issues/985) | FEAT-136 | P3 | S | READY | #909 | Hoist needless function-local imports in nnx.decisions |
| [#986](https://github.com/thekaveh/NNx/issues/986) | FEAT-137 | P3 | S | READY | #1180 | Hoist needless function-local imports in offline distillation |
| [#988](https://github.com/thekaveh/NNx/issues/988) | FEAT-139 | P3 | M | READY | #1178, #1182, #924, #946, #968 | Hoist needless function-local imports in nnx.transforms |
| [#989](https://github.com/thekaveh/NNx/issues/989) | FEAT-140 | P3 | M | READY | #921, #1225 | Hoist needless function-local imports in bundles and export_conformance |
| [#990](https://github.com/thekaveh/NNx/issues/990) | FEAT-141 | P3 | M | READY | #992 | Add docstrings to the nnx.decisions members api.md lists without one |
| [#991](https://github.com/thekaveh/NNx/issues/991) | DEC-015 | P2 | M | DECISION | none | Decide whether the MPS workflow keeps its ComfyUI and Ollama GPU coordination |
| [#992](https://github.com/thekaveh/NNx/issues/992) | DEC-016 | P3 | M | DECISION | none | Decide whether benchmark records keep a provider's own false probability |
| [#993](https://github.com/thekaveh/NNx/issues/993) | DEC-017 | P3 | L | DECISION | #909 | Decide whether nnx.decisions moves to its own distribution |
| [#994](https://github.com/thekaveh/NNx/issues/994) | DEC-018 | P3 | S | DECISION | none | Decide whether nnx.export_conformance moves out of the runtime package |
| [#995](https://github.com/thekaveh/NNx/issues/995) | DEC-019 | P3 | S | DECISION | none | Decide how export_bundle treats run configs nested deeper than its 64-level bound |
| [#996](https://github.com/thekaveh/NNx/issues/996) | DEC-020 | P3 | S | DECISION | none | Decide whether NNx adds save and load helpers for DoRA adapters |
| [#997](https://github.com/thekaveh/NNx/issues/997) | DEC-021 | P3 | S | DECISION | #907, #922 | Decide which permission bits NNx gives the files it writes |
| [#998](https://github.com/thekaveh/NNx/issues/998) | DEC-022 | P3 | S | DECISION | none | Decide whether the .maintenance/ ledgers stay in the repository |
| [#999](https://github.com/thekaveh/NNx/issues/999) | DEC-023 | P3 | M | DECISION | none | Decide whether dev and docs tooling leave the published PyPI extras |
| [#1000](https://github.com/thekaveh/NNx/issues/1000) | DEC-024 | P3 | S | DECISION | none | Decide whether LogitsChain is deprecated in favour of OrderedLogitsPipeline |
| [#1001](https://github.com/thekaveh/NNx/issues/1001) | DEC-025 | P3 | S | DECISION | #909, #985 | Decide which input-modality rule nnx.decisions shares |
| [#1002](https://github.com/thekaveh/NNx/issues/1002) | DEC-026 | P3 | S | DECISION | none | Decide one probability floor for link-task NLL |
| [#1003](https://github.com/thekaveh/NNx/issues/1003) | DEC-027 | P3 | M | DECISION | none | Decide whether train_contrastive becomes a thin wrapper over NNModel.train |
| [#1136](https://github.com/thekaveh/NNx/issues/1136) | FIX-151 | P2 | M | closed since | none | Register every on-use optional package in nnx._optional and derive the registry test from src |
| [#1138](https://github.com/thekaveh/NNx/issues/1138) | FIX-153 | P3 | S | closed since | #989, #917 | Validate a bundle's recorded source run id with platform-independent rules |
| [#1139](https://github.com/thekaveh/NNx/issues/1139) | FIX-154 | P3 | S | closed since | none | Refuse sparse, quantized and meta tensors by key in export_to_safetensors |
| [#1140](https://github.com/thekaveh/NNx/issues/1140) | FIX-155 | P3 | S | closed since | none | Encode safetensors checkpoint metadata before creating its directory, and correct the _from_pretrained docstring |
| [#1141](https://github.com/thekaveh/NNx/issues/1141) | FIX-156 | P3 | S | closed since | none | Add the GGUF runtime caveat to docs/index.md |
| [#1142](https://github.com/thekaveh/NNx/issues/1142) | FIX-157 | P3 | S | closed since | none | Describe every-path matching in nnx.prune and test semi_structured_24's swap-once filter |
| [#1143](https://github.com/thekaveh/NNx/issues/1143) | FIX-158 | P3 | S | closed since | none | Re-quantize the README banner so its dark areas keep their texture |
| [#1144](https://github.com/thekaveh/NNx/issues/1144) | FEAT-142 | P3 | S | READY | none | Report an all-masked classification microbatch's metrics as unset |
| [#1145](https://github.com/thekaveh/NNx/issues/1145) | FEAT-143 | P3 | S | READY | none | Remove the inert noqa: BLE001 markers from tests/ddp_scenarios.py and example 11 |

## 3. Reviewed and left unedited

- [#890](https://github.com/thekaveh/NNx/issues/890) [FIX-133] Document that test_split_id is required, and the new threshold refusals: already done on develop (18e10ed3, PR #1176); closed by the promotion to main.
- [#1137](https://github.com/thekaveh/NNx/issues/1137) [FIX-152] Count a TorchScript module's tensors as read in to_onnx's unread-state check: fixed by PR #1261 and closed while the review ran.

## 4. Decisions recorded on 2026-12-05

The owner chose an option on every DECISION issue; each choice is the first comment on its issue. The worker now implements the chosen option from the issue's **If option X, the worker does:** list, or closes the issue where that list says so.

| Issue | ID | Chosen | Next |
|---|---|---|---|
| [#991](https://github.com/thekaveh/NNx/issues/991) | DEC-015 | A: drop the lock script; GPU steps run under an owner-set wrapper command | implement; the owner sets the repository variable `NNX_MPS_GPU_WRAPPER` on the runner machine |
| [#992](https://github.com/thekaveh/NNx/issues/992) | DEC-016 | A: records keep the provider's own `p_false` | implement the chosen option |
| [#993](https://github.com/thekaveh/NNx/issues/993) | DEC-017 | A: `nnx.decisions` stays in NNx | close once FEAT-060 (#909) lands (no source change) |
| [#994](https://github.com/thekaveh/NNx/issues/994) | DEC-018 | A: `nnx.export_conformance` stays public (already in effect; close) | confirm the check on develop and close (no source change) |
| [#995](https://github.com/thekaveh/NNx/issues/995) | DEC-019 | A: `export_bundle` refuses deep configs up front; bound stays 64 | implement the chosen option |
| [#996](https://github.com/thekaveh/NNx/issues/996) | DEC-020 | A: no DoRA save/load helpers; DoRA persists through `state_dict()` | close (no source change) |
| [#997](https://github.com/thekaveh/NNx/issues/997) | DEC-021 | A: user exports follow the umask; run and checkpoint files stay 0600 | implement the chosen option |
| [#998](https://github.com/thekaveh/NNx/issues/998) | DEC-022 | A: delete `.maintenance/` | implement the chosen option |
| [#999](https://github.com/thekaveh/NNx/issues/999) | DEC-023 | B: keep `dev` and `docs` as extras | close (no source change) |
| [#1000](https://github.com/thekaveh/NNx/issues/1000) | DEC-024 | A: keep both `LogitsChain` and `OrderedLogitsPipeline` | implement the chosen option |
| [#1001](https://github.com/thekaveh/NNx/issues/1001) | DEC-025 | B: share the benchmark's input-modality rule | implement the chosen option |
| [#1002](https://github.com/thekaveh/NNx/issues/1002) | DEC-026 | A: keep the `1e-300` floor as named constants | implement the chosen option |
| [#1003](https://github.com/thekaveh/NNx/issues/1003) | DEC-027 | A: keep `train_contrastive`'s own loop | close (no source change) |
| [#1256](https://github.com/thekaveh/NNx/issues/1256) | DEC-028 | A: a `determinism` setting (`strict`, `fast` or `seeded`) on the train params | implement the chosen option |
| [#1257](https://github.com/thekaveh/NNx/issues/1257) | DEC-029 | A: follow torch's default ONNX exporter once FEAT-177 lands | implement the chosen option |
| [#1258](https://github.com/thekaveh/NNx/issues/1258) | DEC-030 | A: keep the `nnx` name; re-check before 1.0 by a fixed rule | implement the chosen option |
| [#1259](https://github.com/thekaveh/NNx/issues/1259) | DEC-031 | A: stay single-node DDP; bridge to Accelerate, Fabric or torchtitan | implement the chosen option |
| [#1260](https://github.com/thekaveh/NNx/issues/1260) | DEC-032 | A: add an `nnx` command (`validate`, `fit`, `resume`, `export`) | implement the chosen option |

## 5. Bodies edited on 2026-12-05 to match the decisions

Re-read these before starting them: each now states the chosen option instead of "undecided" or "if option X".

- Roadmap issues: [#1185](https://github.com/thekaveh/NNx/issues/1185) FIX-166, [#1188](https://github.com/thekaveh/NNx/issues/1188) FIX-169, [#1191](https://github.com/thekaveh/NNx/issues/1191) FIX-173, [#1197](https://github.com/thekaveh/NNx/issues/1197) FEAT-149, [#1210](https://github.com/thekaveh/NNx/issues/1210) FEAT-162, [#1211](https://github.com/thekaveh/NNx/issues/1211) FEAT-163, [#1212](https://github.com/thekaveh/NNx/issues/1212) FEAT-164, [#1213](https://github.com/thekaveh/NNx/issues/1213) FEAT-165, [#1214](https://github.com/thekaveh/NNx/issues/1214) FEAT-166, [#1225](https://github.com/thekaveh/NNx/issues/1225) FEAT-177, [#1226](https://github.com/thekaveh/NNx/issues/1226) FEAT-178, [#1227](https://github.com/thekaveh/NNx/issues/1227) FEAT-179, [#1229](https://github.com/thekaveh/NNx/issues/1229) FEAT-181, [#1231](https://github.com/thekaveh/NNx/issues/1231) FEAT-183, [#1232](https://github.com/thekaveh/NNx/issues/1232) FEAT-184, [#1234](https://github.com/thekaveh/NNx/issues/1234) FEAT-186, [#1239](https://github.com/thekaveh/NNx/issues/1239) FEAT-191, [#1250](https://github.com/thekaveh/NNx/issues/1250) FEAT-202, [#1253](https://github.com/thekaveh/NNx/issues/1253) FEAT-205.
- Older issues: [#934](https://github.com/thekaveh/NNx/issues/934) FEAT-085, [#970](https://github.com/thekaveh/NNx/issues/970) FEAT-121, [#974](https://github.com/thekaveh/NNx/issues/974) FEAT-125, [#989](https://github.com/thekaveh/NNx/issues/989) FEAT-140, [#996](https://github.com/thekaveh/NNx/issues/996) DEC-020.
- FEAT-179 (#1227) now waits for DEC-016 (#992) and its decision-record schema describes the optional `p_false` key.
