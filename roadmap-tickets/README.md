# Roadmap tickets: NNx research and ecosystem roadmap

84 tickets for the thekaveh/NNx board that implement the recommendations of the roadmap study (`../reports/NNx research and ecosystem roadmap.md`), in the board's own format (Summary, Context, Acceptance criteria, Evidence, Scope, Dependencies). Each is detailed enough for a junior engineer to implement without guessing.

- **Written against:** develop `747ac31`. The study's measurements were taken at develop `5235014`. The research notes and scripts are linked at commit `173f95b`.
- **Scope:** the study's P0, P1 and P2 tiers, plus decision tickets for its strategic calls. Its P3 and Decline items are recorded as non-goals by FIX-173.
- **Checked against the board's open and closed issues.** Each ticket's `related_issues:` lists the issues it builds on.

| | P1 | P2 | P3 | Total |
|---|---:|---:|---:|---:|
| FIX | 3 | 11 | 1 | 15 |
| FEAT | 3 | 36 | 25 | 64 |
| DEC | 0 | 0 | 5 | 5 |
| **All** | 6 | 47 | 31 | 84 |

- **READY:** start once the tickets in `Blocked by` have merged.
- **DECISION:** the owner records an option in a comment first; the worker steps for each option are in the ticket.
- **Order:** a work order that respects every dependency, highest priority first.
- **Labels:** every ticket also carries `roadmap: 2026-12-03`.
- **Posting:** `python3 _meta/post_tickets.py` (dry run), then `--yes`. `_meta/posted.json` records each ID's issue number, so a rerun never posts a ticket twice. Tickets with status DROP are skipped. A body longer than GitHub allows (FEAT-179, FEAT-181, FEAT-186 and FEAT-204) is split at a Proposal step, and the rest of the Proposal is posted as the issue's first comment.
- **Board:** these are issues in the repository's Issues list. To put every issue on a GitHub Projects board and keep its Status in step, run `python3 ../review-tickets/_meta/sync_project.py` (dry run), then `--yes`; it covers every issue in the repository, including these. It needs `gh` with the `project` scope.

| Order | ID | Issue | Title | Pri | Size | Status | Blocked by | Sources | Board history |
|---:|---|---|---|---|---|---|---|---|---|
| 1 | [FIX-159](FIX-159.md) | — | Refuse to save or reload a net whose module types differ from a freshly built one | P1 | M | READY | — | PB Q2, PB Q14 QR-3, code/post_b/12_bitnet.out, code/post_b/11_rotation.out, R: Model-efficiency methods | #924, #957, #238, #508, #509, #524, #525, #767 |
| 2 | [FIX-160](FIX-160.md) | — | Refuse to save a net that carries live forward hooks or pre-hooks | P1 | S | READY | FIX-159 | PB Q2, PB Q14 QR-3, code/post_b/11_rotation.out | #509, #524, #525, #924 |
| 3 | [FIX-161](FIX-161.md) | — | Make the objective part of the run id | P1 | M | READY | — | GA Q5 P-OBJ-SPEC, code/gen_a/10_objective_run_id.out, AA sharp edges | #83, #214, #257, #959 |
| 7 | [FIX-162](FIX-162.md) | — | Refuse a parameter-group pattern that matches no parameter | P2 | S | READY | — | AA sharp edges (P-NAMED-PARAMS), code/arch_a/07_mhc.out | #259, #235 |
| 8 | [FIX-163](FIX-163.md) | — | Keep pruned weights at zero while fine-tuning a pruned model | P2 | L | READY | — | PB Q14 P-PRUNE-REGISTRY (mask op), PB Q9, code/post_b/14_wanda.out | #1142, #906, #508, #523, #525, #238, #924, #957, #988 |
| 9 | [FIX-164](FIX-164.md) | — | Refuse DPO batches whose rows are not (prompt, chosen, rejected) before the forward | P2 | S | READY | — | PA Q12 P-PREF-LOSS (stricter batch check), PA Q5, code/post_a/05_kto.out | #888, #981 |
| 10 | [FIX-165](FIX-165.md) | — | Write each checkpoint's optimizer state once | P2 | S | READY | — | GB §9 (P-CKPT-ALIAS), src/nnx/nn/params/nn_checkpoint.py L861-L872 | #394, #439, #443, #921, #937, #938 |
| 11 | [FIX-166](FIX-166.md) | — | Store LoRA rank, alpha and scaling in the adapter file and refuse a mismatched load | P2 | M | READY | — | PA Q12 P-LORA-OPS L3, PA Q7, code/post_a/07_lora_upgrades.out | #974, #996, #201, #876 |
| 12 | [FIX-167](FIX-167.md) | — | Correct docs/gguf.md's RoPE rationale for llama.cpp | P2 | S | READY | — | LS: GGUF finding (llama.cpp RoPE layout), R: Three docs claims are wrong | #905, #1141, #255 |
| 13 | [FIX-168](FIX-168.md) | — | Remove the claim that vLLM and AutoGPTQ read NNx Hub safetensors | P2 | S | READY | — | LS §1 (vLLM, AutoGPTQ), R: Three docs claims are wrong | #1140 |
| 14 | [FIX-169](FIX-169.md) | — | State that to_onnx uses the TorchScript exporter by default | P2 | S | READY | — | LS: ONNX finding (torch 2.9 dynamo default), R: Three docs claims are wrong | #865, #956, #1137, #255 |
| 15 | [FIX-170](FIX-170.md) | — | Bring docs/comparison.md up to date | P2 | S | READY | — | LT: Errors in docs/comparison.md, R: Feature matrix against the frameworks that matter in 2026 | #1141 |
| 16 | [FIX-171](FIX-171.md) | — | Bound the huggingface_hub and sentence-transformers extras below their next major versions | P2 | S | DROP | — | LS: unbounded extras (L242, L565); huggingface_hub 2.0 removals (L128, L352) | #789, #886 |
| 17 | [FIX-172](FIX-172.md) | — | Tell readers NNx is not Google's Flax NNX | P2 | S | READY | — | LT: Flax NNX name clash, R: The name clash is a real discoverability cost | #1141, #905 |
| 54 | [FIX-173](FIX-173.md) | — | Record the roadmap's non-goals and deferred items in docs/comparison.md | P3 | S | READY | FIX-170 | R: P3 table, R: Decline table, ML: verdict by meaning and by language, PERF Q5 (parallelism) | #265, #420 |
| 4 | [FEAT-144](FEAT-144.md) | — | Record the default classification step from bounded confusion counts instead of per-batch scikit-learn metrics | P1 | M | READY | — | PERF §2(a-c) and §3 rank 1, INV (profile), GB §1 (P-FAST-RECORD), ML Q1 | #242, #1144 |
| 5 | [FEAT-145](FEAT-145.md) | — | Use SDPA's is_causal instead of a float mask, and drop the mask for one-token decode | P1 | S | READY | — | PERF §2(h) and §3 rank 3, AA (Flash eligibility), R: Measured hot spots | #203, #261 |
| 18 | [FEAT-146](FEAT-146.md) | — | Build Adam and AdamW with fused=True where torch supports it | P2 | M | READY | — | PERF §2(g) and §3 rank 4, R: Measured hot spots and Ranked avenues rank 2 | #502, #928, #948 |
| 19 | [FEAT-147](FEAT-147.md) | — | Rescale accumulated gradients with one foreach call | P2 | M | READY | — | PERF §2(c) and §3 rank 12, R: Measured hot spots and Ranked avenues rank 4 | #576, #928 |
| 20 | [FEAT-148](FEAT-148.md) | — | Let NNx-built DataLoaders use workers and pinned memory | P2 | M | READY | — | PERF §1 and §3 rank 8, R: Measured hot spots and Ranked avenues rank 5 | #222 |
| 21 | [FEAT-149](FEAT-149.md) | — | Add a train-step overhead benchmark and a CI job that gates it | P2 | M | READY | FEAT-144 | PERF §2(a-c) and §3 rank 11, R: Measured hot spots | #242 |
| 55 | [FEAT-150](FEAT-150.md) | — | Add a verbose switch to train() | P3 | M | READY | — | PA Q12 (P-VERBOSE) | #190, #928 |
| 22 | [FEAT-151](FEAT-151.md) | — | Read all of a microbatch's loss terms from the device in one transfer | P2 | S | READY | — | GA Q5 (P-AMP A5), PERF §2 (host syncs) | #214, #576 |
| 23 | [FEAT-152](FEAT-152.md) | — | Allow compile= with objective runs and bf16 | P2 | M | READY | FEAT-151 | PERF §2 (compile wrapper, scope), GA Q5 (P-AMP A4) | #510, #264 |
| 6 | [FEAT-153](FEAT-153.md) | — | Fire on_optimizer_update on every training path and accept update listeners in Trainer | P1 | M | READY | — | AA §5 (Does on_optimizer_update fire…), AB §14 P-STEP-HOOKS, LT top-10 item 1 | #928, #939, #768, #540, #214 |
| 24 | [FEAT-154](FEAT-154.md) | — | Add an on_batch_end callback hook | P2 | S | READY | FEAT-153 | LT top-10 item 1, AB §14 P-STEP-HOOKS | #540, #768 |
| 25 | [FEAT-155](FEAT-155.md) | — | Pass parameter names to optimizer factories | P2 | M | READY | FIX-162, FEAT-146 | AB §14 P-NAMED-PARAMS, AB §7 (Muon), code/arch_b/14_muon.py | #235, #502, #1136 |
| 26 | [FEAT-156](FEAT-156.md) | — | Call optimizer.train() and optimizer.eval() around validation and checkpoints | P2 | S | READY | — | AB §14 P-OPT-MODE, AB code/arch_b/16_schedule_free.out | — |
| 27 | [FEAT-157](FEAT-157.md) | — | Add warmup-stable-decay and constant LR schedulers | P2 | M | READY | — | AB §14 P-SCHED (S part), AB §11 (Core 18 WSD), AB §9 (constant STEP workaround), code/arch_b/18_wsd_mup.py | #236, #506, #546, #547 |
| 56 | [FEAT-158](FEAT-158.md) | — | Add z-loss to CausalLMTask | P3 | S | READY | — | AB §5 (Core 12, z-loss), AB §14 P-Z-LOSS, code/arch_b/12_attention_stability.py | #251, #215 |
| 28 | [FEAT-159](FEAT-159.md) | — | Add eval_step_fn to Trainer | P2 | S | READY | — | AB §14 P-TRAINER-EVAL, GB P-TRAINER-EVAL | #548, #565 |
| 29 | [FEAT-160](FEAT-160.md) | — | Add an EMA weight-averaging callback and a shared EMA teacher | P2 | L | READY | FEAT-153 | GA Q5 P-EMA (E1, E3), LT top-10 item 3, LT §Callbacks (EMA / SWA row) | #257, #531, #560, #782, #215, #87 |
| 30 | [FEAT-161](FEAT-161.md) | — | Add a logger protocol and a CSV logger | P2 | M | READY | — | LT top-10 item 2, LS opportunity 3 (logging) | #1136, #540, #526 |
| 31 | [FEAT-162](FEAT-162.md) | — | Add an MLflow logger | P2 | M | READY | FEAT-161 | LS opportunity 3 (logging), LT top-10 item 2 | #1136, #885, #886, #999 |
| 32 | [FEAT-163](FEAT-163.md) | — | Let GenerativeNNModel host any registered net that implements forward_with_cache, and return token ids | P2 | M | READY | — | AA P-GEN, PA Q12 P-GEN, AA code/arch_a/01_gated_attention.out | #1000, #216, #84, #559, #964 |
| 33 | [FEAT-164](FEAT-164.md) | — | Batch the logits processors and next-token sampling | P2 | M | READY | — | PA Q12 P-GEN G1-G2, PB Q14 P-GEN | #1000, #578, #254, #964 |
| 34 | [FEAT-165](FEAT-165.md) | — | Run TransformerNN.forward_with_cache on left-padded batches | P2 | M | READY | FEAT-145 | PA Q12 P-GEN G3, PB Q14 P-GEN | #203, #1000 |
| 35 | [FEAT-166](FEAT-166.md) | — | Add GenerativeNNModel.sample returning completion ids, masks and log-probs | P2 | L | READY | FEAT-163, FEAT-164, FEAT-165 | PA Q12 P-GEN G4, PA code/post_a/01_grpo.py, PB Q14 P-GEN | #1000, #84, #964 |
| 57 | [FEAT-167](FEAT-167.md) | — | Preallocate the KV cache instead of growing it with torch.cat | P3 | M | READY | FEAT-165, FEAT-166 | PERF §2 (generation), PB P-GEN static cache | #264, #444 |
| 36 | [FEAT-168](FEAT-168.md) | — | Add a bidirectional option to TransformerNN | P2 | M | READY | FEAT-145 | GA Q5 P-TFM-OPTS T1, GA code/gen_a/05_masked_diffusion_lm.out | #85, #525, #889, #203 |
| 37 | [FEAT-169](FEAT-169.md) | — | Add QK-norm to TransformerNN attention | P2 | S | READY | FEAT-168 | AB §14 P-TFM-OPTS, AB code/arch_b/12_attention_stability.py, AA (attention stability bundle) | #261, #525, #889 |
| 38 | [FEAT-170](FEAT-170.md) | — | Add a gated attention output option to TransformerNN | P2 | S | READY | FEAT-169 | AA P-TFM-OPTS (gated attention), AA code/arch_a/01_gated_attention.py | #515, #525, #889 |
| 41 | [FEAT-171](FEAT-171.md) | — | Add grouped-query attention to TransformerNN | P2 | M | READY | FEAT-165, FEAT-170, FEAT-174, FEAT-175 | AA P-TFM-OPTS GQA, AA code/arch_a/01_gated_attention.py | #525, #972 |
| 58 | [FEAT-172](FEAT-172.md) | — | Add a Dynamic Tanh normalization option to TransformerNN | P3 | S | READY | FEAT-171 | AB P-TFM-OPTS norm, AB code/arch_b/10_dyt.py | #261, #525, #889 |
| 59 | [FEAT-173](FEAT-173.md) | — | Add activation checkpointing to TransformerNN blocks | P3 | S | READY | FEAT-172 | PERF §3 rank 10, LT top-10 item 7 | — |
| 39 | [FEAT-174](FEAT-174.md) | — | Export TransformerNN as a Hugging Face Llama checkpoint | P2 | M | READY | — | LS opportunity 1, R: Consequence for vLLM, R: Three docs claims are wrong | #885, #925, #261 |
| 40 | [FEAT-175](FEAT-175.md) | — | Write stock llama-architecture GGUF files | P2 | M | READY | — | LS opportunity 2, R: Consequence for GGUF, R: Three docs claims are wrong | #255, #885, #905, #1141, #972 |
| 60 | [FEAT-176](FEAT-176.md) | — | Write Q8_0 and Q4_0 GGUF tensors | P3 | M | READY | FEAT-175 | PB Q14 QR-8, code/post_b/09_gptq.out | #972, #885 |
| 42 | [FEAT-177](FEAT-177.md) | — | Add executed ONNX parity profiles for TransformerNN and ConvNN | P2 | M | READY | — | ML phase 1, LS (ONNX), R: Three docs claims are wrong | #255, #994, #865, #956 |
| 61 | [FEAT-178](FEAT-178.md) | — | Export a model as a torch.export / AOTInductor package | P3 | M | READY | FEAT-177 | ML phase 1, LS opportunity 6, R: Verdict by meaning | #956, #865, #994 |
| 62 | [FEAT-179](FEAT-179.md) | — | Publish JSON Schemas and golden vectors for bundles, calibrators, abstention policies and decision records | P3 | M | READY | FEAT-201 | ML phase 2, R: Verdict by meaning | #992, #995, #1138 |
| 43 | [FEAT-180](FEAT-180.md) | — | Make DPO's response log-prob helper public | P2 | M | READY | FIX-164 | PA Q12 P-PREF-LOSS F1, PA Q3, code/post_a/03_dpo_family.py, code/post_a/05_kto.py | #888, #981 |
| 46 | [FEAT-181](FEAT-181.md) | — | Add dpo_objective with TRL's loss types and a single concatenated forward | P2 | L | READY | FEAT-180, FEAT-185 | PA Q12 P-PREF-LOSS F2, PA Q3, PA Q4, code/post_a/03_dpo_family.py, code/post_a/04_simpo_orpo.py | #888, #981, #959, #1003 |
| 63 | [FEAT-182](FEAT-182.md) | — | Add kto_objective and an unpaired preference dataset | P3 | L | READY | FEAT-181, FEAT-185 | PA Q12 P-PREF-LOSS F4, PA Q5, code/post_a/05_kto.py, code/post_a/05_kto.out | #888, #981 |
| 44 | [FEAT-183](FEAT-183.md) | — | Add LoRA merge, unmerge and disable | P2 | M | READY | FIX-166 | PA Q12 P-LORA-OPS L1-L2, PA Q7, code/post_a/07_lora_upgrades.py | #996, #974, #201 |
| 64 | [FEAT-184](FEAT-184.md) | — | Add rsLoRA scaling, PiSSA initialisation and freeze_others to apply_lora_to | P3 | M | READY | FEAT-183 | PA Q12 P-LORA-OPS L1-L3, PA Q7, code/post_a/07_lora_upgrades.py | #996, #974 |
| 45 | [FEAT-185](FEAT-185.md) | — | Add a frozen reference-model component saved once per run | P2 | L | READY | — | PA Q12 P-AMP-PARADIGMS A1-A2, code/post_a/01_grpo.py, code/post_a/01_grpo.out | — |
| 65 | [FEAT-186](FEAT-186.md) | — | Add a GRPO-family objective | P3 | L | READY | FEAT-166, FEAT-185 | PA Q12 P-RL R1, PA Q1, PA Q2, code/post_a/01_grpo.py, code/post_a/02_grpo_variants.py | #996 |
| 66 | [FEAT-187](FEAT-187.md) | — | Add an on-policy distillation objective | P3 | M | READY | FEAT-186 | PA Q12 P-RL R2 (twin), PA Q6, code/post_a/06_onpolicy_distill.py | #959 |
| 47 | [FEAT-188](FEAT-188.md) | — | Add a StochasticObjective base with a checkpointed generator | P2 | M | READY | FIX-161 | GA Q5 P-OBJ-BASE, GB P-SAMPLED-OBJ | #960, #257 |
| 49 | [FEAT-189](FEAT-189.md) | — | Add a flow-matching objective | P2 | L | READY | FEAT-188, FEAT-193 | GA Q5 P-FLOW F1, code/gen_a/01_flow_matching.py | #960, #1136, #257 |
| 50 | [FEAT-190](FEAT-190.md) | — | Add an ODE sampler with Euler and Heun steps and classifier-free guidance | P2 | M | READY | FEAT-189 | GA Q5 P-FLOW F2, code/gen_a/01_flow_matching.py | #257 |
| 67 | [FEAT-191](FEAT-191.md) | — | Add the SigLIP sigmoid contrastive loss and objective | P3 | M | READY | FEAT-193 | GA Q5 P-SSL-LOSSES S1, code/gen_a/08_siglip.py | #1003 |
| 68 | [FEAT-192](FEAT-192.md) | — | Add SIGReg and a LeJEPA objective | P3 | M | READY | FEAT-188, FEAT-193 | GA Q5 P-SSL-LOSSES S2, code/gen_a/06_lejepa_sigreg.py | — |
| 48 | [FEAT-193](FEAT-193.md) | — | Let objectives declare batch coupling so accumulation is refused uniformly | P2 | S | READY | — | GA Q5 P-AMP A2, code/gen_a/08_siglip.out | — |
| 51 | [FEAT-194](FEAT-194.md) | — | Add nnx.capture for activation statistics over named modules | P2 | M | READY | — | PB Q14 P-CALIB-CAPTURE, PB Q3, GB P-CALIB-CAPTURE, code/post_b/09_gptq.py, code/post_b/14_wanda.py | #906, #1142 |
| 69 | [FEAT-195](FEAT-195.md) | — | Add a QuantizedLinear container that saves and reloads | P3 | M | READY | FIX-159 | PB Q14 QR-1, PB Q2, PB Q4, code/post_b/09_gptq.py | #238, #924, #957 |
| 70 | [FEAT-196](FEAT-196.md) | — | Open the transform recipe to registered op types | P3 | L | READY | FIX-159, FEAT-195 | PB Q14 QR-2, PB Q6, R: Model-efficiency methods, code/post_b/11_rotation.py | #238, #509, #767, #924, #940, #957 |
| 71 | [FEAT-197](FEAT-197.md) | — | Add GPTQ weight quantization | P3 | L | READY | FEAT-194, FEAT-195 | PB Q14 QR-4, PB Q4, code/post_b/09_gptq.py, code/post_b/09_gptq.out | #227, #906, #885, #968 |
| 72 | [FEAT-198](FEAT-198.md) | — | Add Wanda pruning | P3 | M | READY | FIX-163, FEAT-194 | PB Q14 P-PRUNE-REGISTRY, PB Q9, code/post_b/14_wanda.py, code/post_b/14_wanda.out | #906, #1142, #525 |
| 73 | [FEAT-199](FEAT-199.md) | — | Move QAT onto torchao's QATConfig | P3 | M | READY | — | PB Q14 QR-7, LS torchao QAT (source-verified), LS opportunity 5 | #885, #957, #924, #944, #968, #1136, #113, #87, #509, #940, #526 |
| 74 | [FEAT-200](FEAT-200.md) | — | Add model merging: task arithmetic, TIES and DARE | P3 | L | READY | — | PB Q14 P-MERGE, PB Q10, code/post_b/15_merge.py, code/post_b/15_merge.out | #241, #227, #509, #923 |
| 52 | [FEAT-201](FEAT-201.md) | — | Add split-conformal prediction sets with a JSON artifact | P2 | L | READY | — | GB §7 P-CONFORMAL (core), GB code/gen_b/15_conformal.py, LS opportunity 4 | #217, #218, #890, #1004 |
| 53 | [FEAT-202](FEAT-202.md) | — | Add a set-size abstention policy fed by a conformal artifact | P2 | M | READY | FEAT-201 | GB §7 P-CONFORMAL (set_size kind) | #218, #890, #909, #1001 |
| 75 | [FEAT-203](FEAT-203.md) | — | Add a conformal risk-control basis to select_threshold | P3 | M | READY | FEAT-201 | GB §7 P-CONFORMAL (CRC basis), abstention.py L1198-L1220 | #218, #890, #1004 |
| 76 | [FEAT-204](FEAT-204.md) | — | Add vector and matrix temperature scaling and adaptive ECE | P3 | L | READY | FEAT-201 | LS opportunity 7, R (calibration breadth) | #217, #218, #890, #1004 |
| 77 | [FEAT-205](FEAT-205.md) | — | Add a pinball loss and quantile predictions | P3 | L | READY | — | GB §4 P-QUANTILE, code/gen_b/12_quantile_forecaster.py, tasks.py L87-L248 | #212 |
| 78 | [FEAT-206](FEAT-206.md) | — | Gather confusion counts instead of outputs under DDP | P3 | M | READY | FEAT-144 | PERF §3 rank 15, PERF §4 large-scale item 1, PERF §2 (DDP) | #576, #503 |
| 79 | [FEAT-207](FEAT-207.md) | — | Add a Hugging Face datasets adapter that records the dataset identity | P3 | M | READY | — | LS opportunity 8, LT top-10 item 8, _optional.py L25-L41, provenance.py L136-L199 | #885, #1136 |
| 80 | [DEC-028](DEC-028.md) | — | Decide whether seed= keeps turning off the cuDNN autotuner | P3 | M | DECISION | — | PERF §1 and §3 rank 13 (seeding.py), R: Measured hot spots | #527, #570, #948, #987 |
| 81 | [DEC-029](DEC-029.md) | — | Decide whether to_onnx follows torch's dynamo exporter default | P3 | M | DECISION | FIX-169 | LS: ONNX finding (torch 2.9 dynamo default), R: Three docs claims are wrong | #865, #956, #1137 |
| 82 | [DEC-030](DEC-030.md) | — | Decide whether NNx renames its import or distribution before 1.0 | P3 | M | DECISION | FIX-172 | LT: Flax NNX name clash, R: The name clash is a real discoverability cost | #993 |
| 83 | [DEC-031](DEC-031.md) | — | Decide NNx's parallelism scope: single-node DDP plus a handoff to sharding frameworks | P3 | M | DECISION | — | PERF Q5 (parallelism), R: Parallelism: speed up single-node DDP, and hand sharding to other frameworks | #265, #420 |
| 84 | [DEC-032](DEC-032.md) | — | Decide whether NNx adds a config file and an nnx command-line tool | P3 | M | DECISION | — | LT: top-10 item 6 (config + CLI), R: P2 table | #255, #947 |
