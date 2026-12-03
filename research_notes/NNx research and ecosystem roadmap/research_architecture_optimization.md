# Recent neural-network architecture and optimization advances (2025 to Dec 2026) with public code, and how NNx could express them

Scope note: researched on 2026-12-03. arxiv.org and huggingface.co could not be fetched from this session (WebFetch: host not allowed), so arXiv facts below come from WebSearch result summaries of the arXiv/venue pages, GitHub pages fetched directly, and real source code read from PyPI wheels (`transformers 5.25.1`, `fla-core`/`flash-linear-attention 0.6.0`, `schedulefree 1.4.1`, local `torch 2.15`). Star counts are as shown on GitHub at fetch time (Dec 2026). "Verified" means seen in a cited source; "inference" means my judgment. NNx references are to the read-only checkout `/tmp/claude-0/-home-user-NNx/11f05a29-8365-5138-9342-787fd28b7c18/scratchpad/nnx-develop` (develop 5235014f), cited as `path:line` relative to it.

## 1. Which recent advances belong on the shortlist, and how do they score on the shared rubric?

### Takeaway
Eighteen methods made the list. Four stand out on adoption: (1) Muon-family optimizers (Kimi K2, GLM-4.5, DeepSeek-V4; now `torch.optim.Muon`); (2) the hybrid "linear attention plus a few gated full-attention layers" stack (Gated DeltaNet / KDA with SDPA output gating in Qwen3-Next, Qwen3.5 and Kimi Linear); (3) DeepSeek-style fine-grained MoE with auxiliary-loss-free balancing; (4) new residual-stream designs from 2026 (mHC in DeepSeek-V4, Attention Residuals from Kimi). The 2025 benchmark study by Wen et al. tempers optimizer claims: against a well-tuned AdamW, speedups are at most about 1.4x and shrink with model size.

### Cited Findings

#### Scoring table (rubric dimensions: (1) impact & adoption 0–3; (2) code & license; (3) recency; (4) relevance to NNx users 0–3; (5) complexity S/M/L; (6) compute to demonstrate small-scale; (7) NNx fit A/B/C/D)

| # | Method | (1) Impact & adoption | (2) Code & license | (3) Date / venue | (4) NNx relevance | (5) Complexity | (6) Demo compute | (7) NNx fit |
|---|---|---|---|---|---|---|---|---|
| 1 | Muon (+ Moonshot RMS-matched Muon, MuonClip/QK-clip) | 3 | KellerJordan/Muon MIT; MoonshotAI/Moonlight MIT; `torch.optim.Muon` in PyTorch core | Dec 2024 blog; Feb 2025 (Moonlight); Jul 2025 (MuonClip) | 3 | S | CPU-minutes | A today (ndim-split factory, tested); B for name-aware routing + QK-clip hook |
| 2 | Gated attention (SDPA output gate) | 3 | qiuzh20/gated_attention MIT | May 2025; NeurIPS 2025 Best Paper | 3 | S | CPU-minutes | A (module); B (TransformerNN option) |
| 3 | Gated DeltaNet / Kimi Delta Attention in hybrid stacks | 3 | NVlabs/GatedDeltaNet **NVIDIA Source Code License-NC**; fla (MIT); MoonshotAI/Kimi-Linear MIT | Dec 2024 arXiv / ICLR 2025; KDA Oct 2025 | 2 | M (L with chunked kernels) | CPU-minutes (naive loop); 1 GPU for kernels | A for training; C for generation (recurrent-state cache) |
| 4 | Fine-grained MoE + shared experts + aux-loss-free balancing | 3 | Paper (no training code); DeepSeek inference code; HF port Apache-2.0 | Aug 2024 (older, still dominant 2025–26) | 3 | M | CPU-minutes | B (hook tested today) |
| 5 | Attention stability bundle: QK-norm, logit soft-cap, attention sinks, value residual, z-loss | 3 (QK-norm) / 2 (others) | HF ports Apache-2.0; ResFormer paper code | 2024–2025 (ACL 2025 for value residual) | 2 | S | CPU-minutes | A (module); B (TransformerNN flags) |
| 6 | Warmup-stable-decay schedule + muP / CompleteP transfer | 3 | Schedules need no code; CompleteP code in EleutherAI nanoGPT-mup | Oct 2024 / ICLR 2025; CompleteP NeurIPS 2025 | 3 | S | CPU-minutes | B |
| 7 | Multi-head latent attention (MLA) | 3 | DeepSeek code; HF port Apache-2.0 | May 2024 (older; dominant via V3, Kimi K2, Kimi Linear) | 2 | M | CPU-minutes | A for training; C for compressed-cache generation |
| 8 | Multi-token prediction (sequential MTP modules) | 3 | DeepSeek-V3 code | Dec 2024 (older; V3/V4, GLM-4.5) | 1 | M | CPU-minutes | B for training; C for MTP speculative decoding |
| 9 | Manifold-constrained hyper-connections (mHC) | 2 | No official repo found; HF DeepSeek-V4 port Apache-2.0; community repo | Dec 2025 (rev. Jan 2026) | 2 | M | CPU-minutes | A |
| 10 | Attention Residuals (Block AttnRes) | 2 | MoonshotAI/Attention-Residuals (3.6k stars, license not shown); fla `attnres` MIT | Mar 2026 | 2 | S–M | CPU-minutes | A |
| 11 | DeepSeek Sparse Attention (lightning indexer + top-k), NSA lineage | 3 | DeepSeek-V3.2-Exp MIT; fla `dsa`/`nsa` naive refs MIT | NSA Feb 2025 (ACL 2025 Best Paper); DSA Sep 2025 | 1 | L | 1 GPU (benefit only at long context) | B (two-phase objective); C for efficient kernels |
| 12 | Mamba-2 → Mamba-3 SSM (Nemotron hybrids) | 3 | state-spaces/mamba Apache-2.0 (19k stars) | Mamba-2 2024 (older); Mamba-3 Mar 2026, ICLR 2026 oral | 2 | M (L for kernels) | CPU-minutes naive; CUDA for official kernels | A for training; C for generation |
| 13 | Schedule-Free AdamW | 2 | facebookresearch/schedule_free Apache-2.0 | May 2024; AlgoPerf 2024 winner (results 2025) | 2 | S | CPU-minutes | B (optimizer train/eval mode hook) |
| 14 | SOAP / (Distributed) Shampoo | 2 | nikhilvyas/SOAP MIT | Sep 2024; AlgoPerf (Shampoo) | 2 | M | CPU-minutes | A |
| 15 | AdEMAMix | 1 | apple/ml-ademamix (license not shown on page) | Sep 2024 | 1 | S | CPU-minutes | A |
| 16 | Dynamic Tanh / Dynamic erf (normalization-free) | 1–2 | jiachenzhu/DyT MIT; zlab-princeton/Derf (license unverified) | CVPR 2025; Derf Dec 2025, CVPR 2026 | 2 | S | CPU-minutes | A; B for a `norm=` option |
| 17 | Differential attention (DIFF Transformer) | 1 | aka.ms/Diff-Transformer (Microsoft unilm) | Oct 2024; ICLR 2025 oral | 1 | S | CPU-minutes | A |
| 18 | Titans-style test-time-learning memory | 1 | No official code; fla `titans`/`ttt` naive refs MIT | Dec 2024; NeurIPS 2025 | 1 | M | CPU-minutes | A (inner loop in forward); C/D for updates that persist across inference calls |

#### Per-method facts

**1. Muon family (optimizer).** What: momentum SGD whose update for each 2-D weight is orthogonalised by a quintic Newton–Schulz iteration (approximately UVᵀ). Embeddings, the classifier head and gains/biases stay on AdamW.
- README: Muon is "an optimizer for hidden layers"; use AdamW for embeddings, classifier heads and gains/biases. Defaults: Muon lr 0.02, wd 0.01, momentum 0.95, Nesterov, 5 NS steps. MIT, 3.0k stars. Claims a 1.35x GPT-2-small speedrun improvement — [KellerJordan/Muon](https://github.com/KellerJordan/Muon)
- Moonshot "Muon is Scalable": adds weight decay and a per-parameter update scale. Claims about 2x compute efficiency vs AdamW at compute-optimal settings (about 52% of AdamW's FLOPs). Released Moonlight, a 16B-total/3B-active MoE trained on 5.7T tokens. MIT, 1.6k stars — [MoonshotAI/Moonlight](https://github.com/MoonshotAI/Moonlight); [arXiv 2502.16982 via search](https://arxiv.org/html/2502.16982v1)
- MuonClip: Kimi K2 (1.04T total / 32B active) adds QK-Clip, which rescales query/key projection weights per head after the update when the max attention logit exceeds a threshold. QK-Norm was not usable with MLA — [Kimi K2 report, arXiv 2507.20534](https://arxiv.org/abs/2507.20534); [Fireworks explainer](https://fireworks.ai/research/muonclip-attention-score-explosions)
- GLM-4.5 lists the Muon optimizer among its features — [LMSYS blog](https://www.lmsys.org/blog/2025-07-31-glm4-5)
- DeepSeek-V4 (Apr 2026) uses Muon for most modules. AdamW stays on the embedding, prediction head, mHC static biases/gates and RMSNorm weights. It uses a "hybrid Newton-Schulz" with 10 iterations in two stages — [DeepSeek-V4 report, arXiv 2606.19348 via search](https://arxiv.org/pdf/2606.19348); [secondary write-up](https://jianyuh.github.io/llm/2026/04/26/DeepSeek-V4-Arch-Train.html)
- PyTorch core ships `torch.optim.Muon`. Verified locally in torch 2.15: it rejects non-2-D params, defaults to NS coefficients (3.4445, −4.775, 2.0315), and offers `adjust_lr_fn` ∈ {`original`, `match_rms_adamw` = 0.2·√max(A,B) (Moonshot), `spectral_unclamped`} — local file `/tmp/claude-0/-home-user-NNx/11f05a29-8365-5138-9342-787fd28b7c18/scratchpad/venv/lib/python3.13/site-packages/torch/optim/_muon.py` lines 74–84, 111–135
- "The Polar Express: Optimal Matrix Sign Methods and their Application to the Muon Algorithm" received an ICLR 2026 Honorable Mention. This comes from a community-maintained award list, not checked on the official page — [community list](https://github.com/FeijiangHan/Top-Conference-Best-Papers); [ICLR 2026 awards blog](https://blog.iclr.cc/2026/04/23/announcing-the-iclr-2026-outstanding-papers/)
- Benchmark caution: against well-tuned AdamW, alternative-optimizer speedups do not exceed 1.4x. Matrix-based optimizers fall from 1.4x at 0.1B to 1.1x at 1.2B parameters. Muon leads at 1x Chinchilla; SOAP overtakes it at ≥8x data-to-model ratios — [Wen et al., "Fantastic Pretraining Optimizers", arXiv 2509.02046 / ICLR 2026 poster](https://arxiv.org/abs/2509.02046); [Marin W&B report](https://wandb.ai/marin-community/marin/reports/Fantastic-Optimizers-and-Where-to-Find-Them--VmlldzoxMjgzMzQ2NQ)

**2. Gated attention.** What: a query-dependent sigmoid gate applied to each head's SDPA output before the output projection.
- "Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free" (Qiu et al., Qwen), arXiv 2505.06708 (May 2025). Compares 30 variants of 15B-A2.54B MoE and 1.7B dense models trained on 3.5T tokens. The gate improves performance, stability and LR tolerance, removes attention sinks and massive activations, and improves long-context extrapolation — [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/904e89bb4e632e75fb47f093b620b257-Abstract-Conference.html); [arXiv via search](https://arxiv.org/abs/2505.06708)
- NeurIPS 2025 Best Paper — [NeurIPS blog](https://blog.neurips.cc/2025/11/26/announcing-the-neurips-2025-best-paper-awards/); repo MIT, 994 stars, deployed in Qwen3-Next-80B-A3B (2025-09-10) — [qiuzh20/gated_attention](https://github.com/qiuzh20/gated_attention)
- Qwen3.5 (Feb 2026) keeps gated full-attention layers interleaved about 3:1 with Gated DeltaNet layers (397B: 15 gated-attention + 45 DeltaNet layers) — [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/models/qwen3-5-397b/); [Labonne, HF blog](https://huggingface.co/blog/mlabonne/qwen35); [NVIDIA Megatron Bridge docs](https://docs.nvidia.com/nemo/megatron-bridge/latest/models/qwen/qwen35-vl.html)

**3. Gated DeltaNet and KDA (linear attention with the delta rule) and hybrid stacks.** What: a matrix-valued recurrent state with a data-dependent decay (Mamba-2-style gate) plus a delta-rule write (`S += β k (v − Sᵀk)ᵀ`). Hybrids interleave about three such layers per full-attention layer.
- ICLR 2025 (accepted 2025-01-22). README lists adopters: Qwen3-Next (Sep 2025), Qwen3.5 (Feb 2026), Olmo Hybrid (Mar 2026), and FLA kernels (Feb 2025). **License: NVIDIA Source Code License-NC (non-commercial)**, 698 stars — [NVlabs/GatedDeltaNet](https://github.com/NVlabs/GatedDeltaNet)
- Kimi Linear (arXiv 2510.26692, Oct 30 2025): KDA refines Gated DeltaNet with finer-grained (per-channel) gating, interleaved 3:1 with MLA. 48B total / 3B active; up to 75% less KV cache and up to 6x decoding throughput at 1M context. MIT, 1.6k stars; KDA kernels live in fla — [arXiv via search](https://arxiv.org/abs/2510.26692); [MoonshotAI/Kimi-Linear](https://github.com/MoonshotAI/Kimi-Linear)
- The fla library (MIT) ships layers including `gated_deltanet`, `kda`, `gdn2`, `mamba3`, `rwkv7`, `nsa`, `mla` and `attnres`, plus naive PyTorch references. Verified by reading the `flash-linear-attention 0.6.0` and `fla-core` wheels from PyPI — [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention)

**4. Fine-grained MoE with shared experts and auxiliary-loss-free balancing.** What: many small routed experts plus always-on shared expert(s) and sigmoid affinities. A per-expert bias, used only for top-k selection, is nudged after each step by `b_i += u·sign(mean_load − load_i)`.
- arXiv 2408.15664 (DeepSeek-AI, Aug 2024): u = 0.001 is the chosen rate; 1e-4 converges slowly; 1e-2 makes the bias fluctuate. A multiplicative variant balances equally but gives slightly worse perplexity (9.52 vs 9.50) — [arXiv via search](https://arxiv.org/html/2408.15664v1)
- DeepSeek-V3 "pioneers an auxiliary-loss-free strategy" — [DeepSeek-V3 report](https://arxiv.org/abs/2412.19437). DeepSeek-V4 keeps the `e_score_correction_bias` selection bias, adds a `sqrtsoftplus` scoring option, and uses hash routing (a frozen token-id → expert table) in its first MoE layers. Verified in `transformers 5.25.1` `models/deepseek_v4/modeling_deepseek_v4.py` (`DeepseekV4TopKRouter`, `DeepseekV4HashRouter`, lines 1076–1127) — [transformers on PyPI](https://pypi.org/project/transformers/5.25.1/)

**5. Attention stability bundle.**
- QK-norm: Qwen3-Next applies RMSNorm to q and k per head (`q_norm`, `k_norm`) — verified in `transformers` `models/qwen3_next/modeling_qwen3_next.py` (Qwen3NextAttention). GLM-4.5's architecture table lists QK-Norm "Yes" for GLM-4.5 — [GLM-4.5 report](https://arxiv.org/pdf/2508.06471)
- Logit soft-capping `cap·tanh(s/cap)` — verified in `transformers` `models/gemma2/modeling_gemma2.py` lines 195–198. Learned per-head attention "sink" logit appended before softmax and then dropped — verified in `models/gpt_oss/modeling_gpt_oss.py` lines 241–247 — [transformers](https://pypi.org/project/transformers/5.25.1/)
- Value residual learning (ResFormer), ACL 2025: adds a residual from first-layer values into every layer's values. Equivalent loss with 16.11% fewer parameters and 20.3% less data (v5; v4 reported 13.3% / 15.4%). The SVFormer variant shares first-layer values and nearly halves the KV cache — [ACL Anthology](https://aclanthology.org/2025.acl-long.1375); [arXiv 2410.17897](https://arxiv.org/abs/2410.17897)

**6. Warmup-stable-decay (WSD) and hyperparameter transfer.**
- River-valley view of WSD (ICLR 2025): a high-LR stable phase moves fast along the "river"; the decay reveals progress. Proposes WSD-S for many checkpoints in one run (0.1B–1.2B) — [arXiv 2410.05192](https://arxiv.org/abs/2410.05192); [ICLR poster](https://www.iclr.cc/virtual/2025/poster/28484). "Through the River" (Jul 2025) notes WSD's need to choose the decay start manually and argues for schedule-free methods — [arXiv 2507.09846](https://arxiv.org/abs/2507.09846)
- CompleteP (NeurIPS 2025, Cerebras): a depth-scaling exponent α = 1 gives depth-wise HP transfer. Reports 12–34% compute-efficiency gains over prior SOTA (11.8% FLOP savings over µP at 1.9B; 34.4% for 179-layer models). Minimal code in EleutherAI nanoGPT-mup `completep` branch — [NeurIPS poster](https://neurips.cc/virtual/2025/poster/116289); [arXiv 2505.01618](https://arxiv.org/abs/2505.01618)

**7. Multi-head latent attention (MLA).** What: K and V are reconstructed from a small shared latent `c_kv` plus one decoupled RoPE key per token. The cache stores only those.
- Structure (`q_a_proj`/`q_b_proj` low-rank queries, `kv_a_proj_with_mqa` → `kv_lora_rank + qk_rope_head_dim`, `kv_b_proj` expansion) — verified in `transformers` `models/deepseek_v3/modeling_deepseek_v3.py` lines 333–468 — [transformers](https://pypi.org/project/transformers/5.25.1/)
- Kimi Linear interleaves KDA with MLA layers — [arXiv 2510.26692](https://arxiv.org/abs/2510.26692). Kimi K2 used MLA, hence QK-clip instead of QK-norm — [arXiv 2507.20534](https://arxiv.org/abs/2507.20534)

**8. Multi-token prediction (MTP).**
- DeepSeek-V3: the second-token acceptance rate is 85–90%, giving 1.8x TPS when MTP is used for speculative decoding — [DeepSeek-V3 report](https://arxiv.org/abs/2412.19437)
- GLM-4.5 adds an MoE layer as an MTP layer for speculative decoding — [GLM-4.5 report](https://arxiv.org/pdf/2508.06471). NVIDIA's recipe uses a one-layer MTP with loss scale 0.3 early, then 0.1 — [Megatron Bridge GLM-4.5 docs](https://docs.nvidia.com/nemo/megatron-bridge/latest/models/glm/glm45.html)

**9. mHC (manifold-constrained hyper-connections).** What: the residual stream is widened to n parallel streams. Per token, learned maps give `pre` (collapse), `post` (expand) and `comb` (stream mixing). `comb` is projected onto doubly-stochastic matrices by Sinkhorn–Knopp, which restores the identity-mapping property that unconstrained Hyper-Connections lose.
- arXiv 2512.24880 (DeepSeek-AI; Dec 2025, rev. Jan 2026); PMLR v306 — [arXiv via search](https://arxiv.org/html/2512.24880v2); [PMLR](https://proceedings.mlr.press/v306/xie26aa.html). No official DeepSeek repo surfaced; community implementation at [tokenbender/mHC](https://github.com/tokenbender/mHC-manifold-constrained-hyper-connections)
- DeepSeek-V4-Pro/Flash adopted mHC with four streams — [Raschka gallery](https://www.sebastianraschka.com/llm-architecture-gallery/mhc/); [HF DeepSeek-V4 blog via search](https://huggingface.co/blog/deepseekv4). Verified in code: `DeepseekV4HyperConnection` (`hc_mult`, `hc_sinkhorn_iters`), `transformers` `models/deepseek_v4/modeling_deepseek_v4.py` lines 884–997, 1170–1200

**10. Attention Residuals (AttnRes).** What: each layer's input becomes a softmax-weighted mix over earlier layer (or block) outputs, using a learned per-layer pseudo-query. This replaces the fixed residual sum.
- arXiv 2603.15031 (Kimi Team, Mar 16 2026). On Kimi Linear 48B-A3B trained on 1.4T tokens, Block AttnRes matches a baseline trained with 1.25x more compute. GPQA-Diamond 36.9→44.4, HumanEval 59.1→62.2, MMLU 73.5→74.6. Repo has 3.6k stars; license not shown — [MoonshotAI/Attention-Residuals](https://github.com/MoonshotAI/Attention-Residuals); [arXiv via search](https://arxiv.org/abs/2603.15031)
- Secondary reports: about 4% training and 2% inference overhead; Moonshot's GitHub page says Kimi K3 (2.8T) is built on KDA + AttnRes — [search summary of arXiv/secondary sources](https://sebastianraschka.com/llm-architecture-gallery/attention-residuals/) (not verified on a primary page)

**11. DeepSeek Sparse Attention (DSA) and its NSA lineage.**
- DeepSeek-V3.2-Exp: MIT (code and weights), 1.7k stars. Benchmarks are on par with V3.1-Terminus (e.g., MMLU-Pro 85.0→85.0, AIME 2025 88.4→89.3, SWE Verified 68.4→67.8) with large long-context efficiency gains — [deepseek-ai/DeepSeek-V3.2-Exp](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp)
- V3.2 report: a lightning indexer (ReLU, few heads, FP8-capable) scores preceding tokens and attention runs only over the top-k (k typically 2048). Indexer warm-up uses dense attention with other parameters frozen, aligned to the head-summed main attention (lr 1e-3, 1000 steps × 16 × 128K tokens ≈ 2.1B tokens); then sparse training of all parameters — [arXiv 2512.02556 via search](https://arxiv.org/pdf/2512.02556); [NVIDIA TensorRT-LLM blog](https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog15_Optimizing_DeepSeek_V32_on_NVIDIA_Blackwell_GPUs.html)
- NSA (compression + selection + sliding window, hardware-aligned) won an ACL 2025 Best Paper — [ACL Anthology](https://aclanthology.org/2025.acl-long.1126); [SCMP](https://www.scmp.com/tech/big-tech/article/3320255/deepseek-founder-shares-best-paper-award-top-global-ai-research-conference). DeepSeek-V4 replaces DSA with Compressed Sparse Attention (4x KV compression + top-k over compressed blocks) and Heavily Compressed Attention (128x, no selection) — [HF DeepSeek-V4 blog via search](https://huggingface.co/blog/deepseekv4); layer types verified in `transformers` `models/deepseek_v4/configuration_deepseek_v4.py`

**12. Mamba-2 → Mamba-3.**
- Mamba-3 (arXiv 2603.15569, ICLR 2026 oral) adds exponential-trapezoidal discretization, a complex-valued state (via data-dependent RoPE) and a MIMO formulation. At 1.5B it beats Gated DeltaNet by +0.6 points, and +1.8 with MIMO. MIMO with state 64 matches Mamba-2 with state 128 — [ICLR 2026 oral](https://iclr.cc/virtual/2026/oral/10010353); [arXiv via search](https://arxiv.org/abs/2603.15569)
- state-spaces/mamba: Apache-2.0, 19.0k stars. `modules/mamba3.py`; examples are CUDA/bf16 only — [state-spaces/mamba](https://github.com/state-spaces/mamba)
- NVIDIA Nemotron 3 Nano (Dec 2025), Super (Mar 2026; 120B-A12B, LatentMoE) and Ultra (Jun 2026; 550B-A55B) are Mamba-2 + MoE hybrids with few attention layers — [Nemotron 3 paper](https://arxiv.org/abs/2512.20856); [Super report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Super-Technical-Report.pdf); [Ultra report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Ultra-Technical-Report.pdf)

**13. Schedule-Free AdamW.**
- Apache-2.0, 2.3k stars. Call `optimizer.train()`/`optimizer.eval()` alongside `model.train()`/`model.eval()` and before checkpointing. BatchNorm needs a re-estimation pass; warmup is recommended; no LR scheduler is needed — [facebookresearch/schedule_free](https://github.com/facebookresearch/schedule_free)
- First-place self-tuning entry in AlgoPerf 2024 (about 8% faster than the self-tuning baseline). Distributed Shampoo won the external-tuning ruleset (about 28% faster than its baseline) — [AlgoPerf analysis, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/6bdde0373d53d4a501249547084bed43-Abstract-Conference.html); [arXiv 2502.15015](https://arxiv.org/abs/2502.15015)

**14. SOAP.** Adam run in the eigenbasis of Shampoo's preconditioner, refreshed every `precondition_frequency` steps. MIT, 291 stars; recommended lr 3e-3, betas (0.95, 0.95), wd 0.01, frequency 10; the implementation is "preliminary" — [nikhilvyas/SOAP](https://github.com/nikhilvyas/SOAP); [arXiv 2409.11321](https://arxiv.org/abs/2409.11321). On 300M/520M models SOAP's real speedup is 1.2–1.3x — [Wen et al.](https://arxiv.org/abs/2509.02046)

**15. AdEMAMix.** Adam plus a slow EMA of gradients (β3 ≈ 0.9999) weighted by α, with α/β3 warm-up schedulers. The repo has 73 stars; license file not named on the page; example settings betas (0.9, 0.999, 0.9999), α = 8 — [apple/ml-ademamix](https://github.com/apple/ml-ademamix); [arXiv 2409.03137](https://arxiv.org/abs/2409.03137)

**16. DyT / Derf.** DyT(x) = tanh(αx) with per-channel affine replaces LayerNorm. ImageNet-1K LN vs DyT: ViT-B 82.3/82.5, ViT-L 83.1/83.6, ConvNeXt-B 83.7/83.7; MIT, about 1.0k stars; CVPR 2025 — [jiachenzhu/DyT](https://github.com/jiachenzhu/DyT). Derf = erf(αx + s) with per-channel affine (CVPR 2026, arXiv 2512.10938): ViT 82.8 vs DyT 82.5 vs LN 82.3; DiT FID 43.94 vs 45.66 vs 45.91; code zlab-princeton/Derf — [CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Chen_Stronger_Normalization-Free_Transformers_CVPR_2026_paper.html); [arXiv via search](https://arxiv.org/abs/2512.10938)

**17. Differential attention.** Attention = difference of two softmax maps with a learnable λ (λ_init = 0.8 − 0.6·exp(−0.3·layer)). ICLR 2025 oral. Claims gains in long context, retrieval, hallucination and activation outliers; v1 estimated about 65% of size/tokens for equal LM loss. Code at aka.ms/Diff-Transformer — [ICLR oral](https://iclr.cc/virtual/2025/oral/31859); [arXiv 2410.05258](https://arxiv.org/abs/2410.05258). An HF port `DiffLlama` exists — verified `transformers` `models/diffllama/modeling_diffllama.py` lines 184–309

**18. Titans / test-time-learning memory.** A neural long-term memory updated at test time by gradient steps on an associative loss, with momentum ("surprise") and forgetting. NeurIPS 2025; arXiv 2501.00663 (Dec 31 2024) — [NeurIPS poster](https://neurips.cc/virtual/2025/poster/119639); [arXiv via search](https://arxiv.org/abs/2501.00663). An Oct 2025 independent reimplementation says the lack of public code and ambiguities hinder reproduction — [arXiv 2510.09551](https://www.arxiv.org/abs/2510.09551). fla ships `ops/titans` and `ops/ttt` naive references (MIT) — [fla](https://github.com/fla-org/flash-linear-attention)

#### Award and venue context checked
- ICLR 2026 Outstanding Papers ("Transformers are Inherently Succinct"; "LLMs Get Lost In Multi-Turn Conversation") are not architecture/optimizer methods — [ICLR blog](https://blog.iclr.cc/2026/04/23/announcing-the-iclr-2026-outstanding-papers/)
- ICML 2026 Outstanding Papers are diffusion-focused ("High-Accuracy Sampling for Diffusion Models…", "The Flexibility Trap…") — [ICML blog](https://blog.icml.cc/?p=1347); [aihub](https://aihub.org/?p=20804)
- No NeurIPS 2026 best-paper announcement was found as of 2026-12-03 — [NeurIPS blog index search](https://blog.neurips.cc/2025/11/26/announcing-the-neurips-2025-best-paper-awards/)

### Inferences
- The 2025–26 frontier "default stack" has converged on four elements: a hybrid of about 3 linear-attention (GDN/KDA) or SSM layers per gated full-attention layer (or MLA/sparse attention); fine-grained MoE with bias-based balancing; QK-norm or QK-clip; and Muon for matrices with AdamW for the rest. DeepSeek-V4 and Kimi K3 add a residual-stream redesign (mHC / AttnRes) on top.
- Several frontier ideas pay off only at scale or long context: DSA/CSA, MLA cache savings, MTP speculative decoding. For NNx users on CPU or a single GPU, they matter mostly for teaching and interoperability. Muon, gated attention, QK-norm and WSD, by contrast, show benefits at toy scale.
- Licenses matter for an NNx port. The official Gated DeltaNet repo is non-commercial (NC), so NNx should port from the paper equations or MIT fla code, not from NVlabs code. The cores below are written from the HF/fla references and the equations.
- Dropped or folded candidates (inference, not separately researched this session): Byte Latent Transformer (complex patching and entropy model, little adoption seen in 2025–26 releases; D for now); KANs (no frontier-model adoption found); nGPT (folded under normalization ideas; no release found using it); Lion, MARS and Adam-mini (superseded in adoption by Muon/SOAP per the 2025 benchmark literature; easy A-fit via the factory if wanted); Jamba/Nemotron-H (covered as the Mamba-2 hybrid pattern); RWKV-7 (fla ships `rwkv7`; same family as #3).

### Gaps
- arXiv and Hugging Face pages could not be fetched directly, so abstract-level facts come from search-result summaries. The DeepSeek-V4 report's arXiv id (2606.19348) does not match its April 2026 release date per the search tool. Not resolved.
- Not verified this session: license of Microsoft's Diff-Transformer code, apple/ml-ademamix, zlab-princeton/Derf and MoonshotAI/Attention-Residuals; DeepSeek-V3 repository license; AdEMAMix's headline numbers; SOAP's venue.
- Kimi K3 (KDA + AttnRes) and the Polar Express award rest on secondary or community sources.
- NeurIPS 2026 awards were not yet found (conference in December 2026).

## 2. What is each method's core mechanism as concise PyTorch code?

### Takeaway
Eighteen self-contained PyTorch cores (each with its own imports) follow. All passed a CPU smoke and semantics suite (45/45 checks; one is a redundant duplicate Derf gradient check): causality, gradients, delta-rule retrieval, DSA top-k ≥ T equal to dense, Sinkhorn doubly-stochastic, MoE bias balancing (max/mean load 2.00 → 1.12), Muon matching `torch.optim.Muon` within 7.7e-4 after one step, and every optimizer reducing loss on a toy regression. Script: `/tmp/claude-0/-home-user-NNx/11f05a29-8365-5138-9342-787fd28b7c18/scratchpad/research/arch/test_cores.py`; code: `/tmp/claude-0/-home-user-NNx/11f05a29-8365-5138-9342-787fd28b7c18/scratchpad/research/arch/cores.py`.

### Cited Findings
Provenance key: **[official]** = transcribed from the official or reference-port source cited; **[port]** = from the Hugging Face or fla reference implementation of the official model; **[paper]** = written from the paper's equations; **[adapted]** = simplified, with the deviations listed.

Test results (this session, CPU, torch 2.15): `45/45 passed` — run of `/tmp/claude-0/-home-user-NNx/11f05a29-8365-5138-9342-787fd28b7c18/scratchpad/research/arch/test_cores.py` (7m46s wall on this sandbox's slow CPU). Toy regression final MSE after 150 steps (start 0.9153): Muon 0.0005; Muon with RMS-match lr 3e-3 0.1296; SOAP 0.0275; Schedule-Free 0.0382 (evaluated at x); AdEMAMix 0.0102; AdamW 0.0244. Do not read these as a benchmark: tiny MLP, untuned.

#### Core 1: gated attention (SDPA output gate, Qwen3-Next style) (29 lines)
Provenance: **[port]** Qwen3-Next layout, `transformers 5.25.1` `models/qwen3_next/modeling_qwen3_next.py` (`Qwen3NextAttention`: `q_proj(...).view(..., head_dim*2)` chunked into query/gate, `attn_output * torch.sigmoid(gate)`, per-head `q_norm`/`k_norm`). The headwise variant is **[adapted]**: the official repo exposes `headwise_attn_output_gate`, but its projection layout was not seen. Deviation: `nn.RMSNorm` (weight init 1) vs Qwen's `(1+w)` zero-init form (identical at init).

```python
import torch, torch.nn as nn, torch.nn.functional as F

class GatedAttention(nn.Module):
    """Causal GQA attention with a query-dependent sigmoid gate on the SDPA
    output (Qiu et al., NeurIPS 2025). Layout follows Qwen3-Next: q_proj emits
    [query | gate] per head; QK-RMSNorm on the head dim; out = o_proj(o * sigmoid(g)).
    headwise=True uses one gate scalar per head instead of one per channel."""
    def __init__(self, d_model, n_heads, n_kv_heads=None, headwise=False, qk_norm=True):
        super().__init__()
        self.h, self.hkv, self.dh = n_heads, n_kv_heads or n_heads, d_model // n_heads
        self.g = 1 if headwise else self.dh                      # gate width per head
        self.q_proj = nn.Linear(d_model, n_heads * (self.dh + self.g), bias=False)
        self.k_proj = nn.Linear(d_model, self.hkv * self.dh, bias=False)
        self.v_proj = nn.Linear(d_model, self.hkv * self.dh, bias=False)
        self.o_proj = nn.Linear(n_heads * self.dh, d_model, bias=False)
        self.q_norm = nn.RMSNorm(self.dh) if qk_norm else nn.Identity()
        self.k_norm = nn.RMSNorm(self.dh) if qk_norm else nn.Identity()

    def forward(self, x, rope=None):                             # x: (B, T, D)
        B, T, _ = x.shape
        q, gate = self.q_proj(x).view(B, T, self.h, self.dh + self.g).split([self.dh, self.g], -1)
        q = self.q_norm(q).transpose(1, 2)                       # (B, H, T, dh)
        k = self.k_norm(self.k_proj(x).view(B, T, self.hkv, self.dh)).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.hkv, self.dh).transpose(1, 2)
        if rope is not None:
            q, k = rope(q), rope(k)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=self.hkv != self.h)
        o = o.transpose(1, 2) * torch.sigmoid(gate)              # gate: (B, T, H, dh) or (B, T, H, 1)
        return self.o_proj(o.reshape(B, T, self.h * self.dh))
```

#### Core 2: Gated DeltaNet / Kimi Delta Attention (linear attention, delta rule) (49 lines)
Provenance: **[port]** recurrence from `transformers` Qwen3-Next `torch_recurrent_gated_delta_rule` (lines 567–642); projections from `Qwen3NextGatedDeltaNet` (`beta = b.sigmoid()`, `g = -A_log.exp()*softplus(a+dt_bias)`, gated RMSNorm with `silu(z)`, causal depthwise conv + SiLU, L2-normalised q/k); KDA per-channel decay from fla `ops/kda/naive.py`. **Deviations:** equal key/value head counts (Qwen uses grouped value heads), `A_log` init U(1,16) (HF: U(0,16)), full-rank KDA gate projection (fla uses low-rank), no chunked algorithm.

```python
import torch, torch.nn as nn, torch.nn.functional as F

def gated_delta_rule(q, k, v, g, beta):
    """Token-recurrent reference. q,k: (B,T,H,K); v: (B,T,H,V); beta: (B,T,H);
    g: log-decay, (B,T,H) for Gated DeltaNet or (B,T,H,K) for KDA (per-channel).
    S_t = diag(a_t) S_{t-1};  S_t += beta_t k_t (v_t - S_t^T k_t)^T;  o_t = S_t^T q_t."""
    B, T, H, K = k.shape
    q = q * K ** -0.5
    S = q.new_zeros(B, H, K, v.shape[-1])
    out = []
    for t in range(T):
        a = g[:, t].exp()
        S = S * (a[..., None, None] if a.dim() == 2 else a[..., None])
        kv_mem = (S * k[:, t, ..., None]).sum(-2)                # S^T k: (B, H, V)
        delta = (v[:, t] - kv_mem) * beta[:, t, :, None]
        S = S + k[:, t, ..., None] * delta[..., None, :]
        out.append((S * q[:, t, ..., None]).sum(-2))
    return torch.stack(out, 1)                                   # (B, T, H, V)

class GatedDeltaNet(nn.Module):
    """Qwen3-Next / Qwen3.5 linear-attention layer; channelwise=True gives the
    KDA (Kimi Linear) per-channel decay. Chunked kernels: fla-org/flash-linear-attention."""
    def __init__(self, d_model, n_heads, head_k=64, head_v=64, conv=4, channelwise=False):
        super().__init__()
        self.h, self.dk, self.dv, self.cw = n_heads, head_k, head_v, channelwise
        dq, dvv = n_heads * head_k, n_heads * head_v
        self.in_proj = nn.Linear(d_model, 2 * dq + 2 * dvv, bias=False)   # q, k, v, z(out gate)
        self.ab_proj = nn.Linear(d_model, (dq if channelwise else n_heads) + n_heads, bias=False)
        self.conv = nn.Conv1d(2 * dq + dvv, 2 * dq + dvv, conv, groups=2 * dq + dvv, padding=conv - 1)
        n_a = dq if channelwise else n_heads
        self.A_log = nn.Parameter(torch.empty(n_a).uniform_(1, 16).log())
        self.dt_bias = nn.Parameter(torch.ones(n_a))
        self.norm = nn.RMSNorm(head_v)
        self.out_proj = nn.Linear(dvv, d_model, bias=False)

    def forward(self, x):                                        # x: (B, T, D)
        B, T, _ = x.shape
        qkv, z = self.in_proj(x).split([2 * self.h * self.dk + self.h * self.dv, self.h * self.dv], -1)
        qkv = F.silu(self.conv(qkv.transpose(1, 2))[..., :T].transpose(1, 2))  # causal short conv
        q, k, v = qkv.split([self.h * self.dk, self.h * self.dk, self.h * self.dv], -1)
        q = F.normalize(q.view(B, T, self.h, self.dk), dim=-1)   # L2 q/k norm
        k = F.normalize(k.view(B, T, self.h, self.dk), dim=-1)
        v = v.view(B, T, self.h, self.dv)
        a, b = self.ab_proj(x).split([self.A_log.numel(), self.h], -1)
        g = -self.A_log.exp() * F.softplus(a + self.dt_bias)     # log decay <= 0
        g = g.view(B, T, self.h, self.dk) if self.cw else g
        o = gated_delta_rule(q, k, v, g, b.sigmoid())
        o = self.norm(o) * F.silu(z.view(B, T, self.h, self.dv))  # gated RMSNorm
        return self.out_proj(o.reshape(B, T, -1))
```

#### Core 3: multi-head latent attention (DeepSeek-V2/V3) (35 lines)
Provenance: **[port]** `transformers` `models/deepseek_v3/modeling_deepseek_v3.py` `DeepseekV3Attention` (lines 333–468). **Deviations:** plain RoPE (no YaRN mscale); no cache and no inference-time weight absorption.

```python
import torch, torch.nn as nn, torch.nn.functional as F

def rope(x, base=10000.0):                                       # x: (B, H, T, d), d even
    d, T = x.shape[-1], x.shape[-2]
    inv = base ** (-torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
    ang = torch.outer(torch.arange(T, device=x.device, dtype=torch.float32), inv)
    cos, sin = torch.cat([ang, ang], -1).cos(), torch.cat([ang, ang], -1).sin()
    x1, x2 = x.chunk(2, -1)
    return (x * cos + torch.cat([-x2, x1], -1) * sin).to(x.dtype)

class MLA(nn.Module):
    """Low-rank joint KV compression + decoupled RoPE key. The KV cache holds only
    c_kv (kv_rank) and the shared k_rope (d_rope) per token, not H*(dk+dv)."""
    def __init__(self, d_model, n_heads, q_rank=64, kv_rank=32, d_nope=16, d_rope=8, d_v=16):
        super().__init__()
        self.h, self.dn, self.dr, self.dv, self.r = n_heads, d_nope, d_rope, d_v, kv_rank
        self.q_a, self.q_norm = nn.Linear(d_model, q_rank, bias=False), nn.RMSNorm(q_rank)
        self.q_b = nn.Linear(q_rank, n_heads * (d_nope + d_rope), bias=False)
        self.kv_a = nn.Linear(d_model, kv_rank + d_rope, bias=False)   # "kv_a_proj_with_mqa"
        self.kv_norm = nn.RMSNorm(kv_rank)
        self.kv_b = nn.Linear(kv_rank, n_heads * (d_nope + d_v), bias=False)
        self.o_proj = nn.Linear(n_heads * d_v, d_model, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q_b(self.q_norm(self.q_a(x))).view(B, T, self.h, -1).transpose(1, 2)
        q_nope, q_rot = q.split([self.dn, self.dr], -1)
        c_kv, k_rot = self.kv_a(x).split([self.r, self.dr], -1)       # <- what gets cached
        kv = self.kv_b(self.kv_norm(c_kv)).view(B, T, self.h, -1).transpose(1, 2)
        k_nope, v = kv.split([self.dn, self.dv], -1)
        k_rot = rope(k_rot.view(B, 1, T, self.dr)).expand(B, self.h, T, self.dr)
        q = torch.cat([q_nope, rope(q_rot)], -1)
        k = torch.cat([k_nope, k_rot], -1)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=(self.dn + self.dr) ** -0.5)
        return self.o_proj(o.transpose(1, 2).reshape(B, T, self.h * self.dv))
```

#### Core 4: DeepSeek Sparse Attention (lightning indexer + top-k selection) (35 lines)
Provenance: **[adapted]** indexer as in fla `ops/dsa/naive.py` (`I[t,s] = Σ_j w[t,j]·act(q_idx[t,j]·k_idx[s])`, MQA-shared index key, causal top-k) and the V3.2 report. Selection is applied as a dense boolean mask (reference semantics, no speedup). The warm-up loss follows the report's description (align the indexer to the head-summed, L1-normalised main attention); the KL form is from memory of the report and not re-verified.

```python
import torch, torch.nn as nn, torch.nn.functional as F

class LightningIndexer(nn.Module):
    """I[t,s] = sum_j w[t,j] * ReLU(q_idx[t,j] . k_idx[s]) (DeepSeek-V3.2). Few heads,
    small dim, one shared index key per token (MQA-style)."""
    def __init__(self, d_model, n_heads=4, d_idx=32):
        super().__init__()
        self.h, self.d = n_heads, d_idx
        self.wq, self.wk = nn.Linear(d_model, n_heads * d_idx, bias=False), nn.Linear(d_model, d_idx, bias=False)
        self.ww = nn.Linear(d_model, n_heads, bias=False)

    def forward(self, x):                                        # -> (B, T, T) causal scores
        B, T, _ = x.shape
        q, k = self.wq(x).view(B, T, self.h, self.d), self.wk(x)
        s = F.relu(torch.einsum("bthd,bsd->bths", q, k) * self.d ** -0.5)
        scores = torch.einsum("bths,bth->bts", s, self.ww(x))
        causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        return scores.masked_fill(~causal, float("-inf"))

def dsa_attention(q, k, v, index_scores, topk):
    """Each query attends only to its top-k indexed keys (dense mask reference;
    production kernels gather the selected KV instead). q,k,v: (B,H,T,d)."""
    T = q.shape[-2]
    sel = index_scores.topk(min(topk, T), dim=-1).indices       # (B, T, k)
    keep = torch.zeros_like(index_scores, dtype=torch.bool).scatter_(-1, sel, True)
    keep &= torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
    return F.scaled_dot_product_attention(q, k, v, attn_mask=keep[:, None])

def indexer_kl_loss(attn_probs, index_scores):
    """Warm-up objective: KL(target || softmax(I)), target = main attention summed
    over heads and L1-normalised. attn_probs: (B,H,T,T) detached; index_scores: (B,T,T)."""
    p = attn_probs.detach().sum(1)
    p = p / p.sum(-1, keepdim=True)
    log_q = F.log_softmax(index_scores, -1).masked_fill(index_scores.isinf(), 0.0)
    return (torch.xlogy(p, p) - p * log_q).sum(-1).mean()
```

#### Core 5: fine-grained MoE + shared expert + auxiliary-loss-free balancing (42 lines)
Provenance: **[port]** router from `transformers` `DeepseekV3TopkRouter` (sigmoid scores; `scores + e_score_correction_bias` used only for top-k choice; gate weights from unbiased scores, renormalised) + **[paper]** bias rule `b_i += u·sign(mean_load − load_i)`, u = 1e-3 (arXiv 2408.15664). **Deviations:** no group-limited routing (`n_group`/`topk_group`), no `routed_scaling_factor`, no complementary sequence-wise balance loss.

```python
import torch, torch.nn as nn, torch.nn.functional as F

class SwiGLU(nn.Module):
    def __init__(self, d, f):
        super().__init__()
        self.w13, self.w2 = nn.Linear(d, 2 * f, bias=False), nn.Linear(f, d, bias=False)
    def forward(self, x):
        a, b = self.w13(x).chunk(2, -1)
        return self.w2(F.silu(a) * b)

class DeepSeekMoE(nn.Module):
    """Many small routed experts + always-on shared expert(s); sigmoid affinities;
    a per-expert bias steers top-k *selection* only (not the gate weights) and is
    nudged toward balance after every optimizer step (Wang et al. 2024; DeepSeek-V3)."""
    def __init__(self, d, n_routed=16, n_shared=1, top_k=4, d_expert=32, bias_rate=1e-3):
        super().__init__()
        self.k, self.u = top_k, bias_rate
        self.experts = nn.ModuleList(SwiGLU(d, d_expert) for _ in range(n_routed))
        self.shared = SwiGLU(d, d_expert * n_shared)
        self.router = nn.Linear(d, n_routed, bias=False)
        self.register_buffer("bias", torch.zeros(n_routed))
        self.register_buffer("load", torch.zeros(n_routed))   # tokens per expert since last update

    def forward(self, x):
        flat = x.reshape(-1, x.shape[-1])
        s = torch.sigmoid(self.router(flat).float())
        idx = (s + self.bias).topk(self.k, dim=-1).indices      # bias only affects selection
        w = s.gather(1, idx)
        w = (w / w.sum(-1, keepdim=True)).to(flat.dtype)
        out = self.shared(flat)
        for e, expert in enumerate(self.experts):
            rows, slot = (idx == e).nonzero(as_tuple=True)
            if rows.numel():
                out = out.index_add(0, rows, expert(flat[rows]) * w[rows, slot, None])
        if self.training:
            self.load += torch.bincount(idx.flatten(), minlength=len(self.experts)).float()
        return out.view_as(x)

    @torch.no_grad()
    def update_bias(self):                                      # call once per optimizer step
        self.bias += self.u * torch.sign(self.load.mean() - self.load)
        self.load.zero_()
```

#### Core 6: multi-token prediction (DeepSeek-V3 sequential MTP modules) (25 lines)
Provenance: **[paper]** DeepSeek-V3 sequential MTP (depth-k module combines the RMS-normed previous-depth hidden state with the RMS-normed embedding of token i+k, a linear projection, then a Transformer block; shared embedding and head; loss λ/D·Σ CE_k). λ = 0.3 matches the early-training value in the NVIDIA GLM-4.5 MTP recipe.

```python
import torch, torch.nn as nn, torch.nn.functional as F

class MTPModule(nn.Module):
    """Depth-k module: h^k_i = Block(W [RMSNorm(h^{k-1}_i); RMSNorm(Emb(t_{i+k}))]).
    Embedding and output head are shared with the main model."""
    def __init__(self, d_model, block):
        super().__init__()
        self.norm_h, self.norm_e = nn.RMSNorm(d_model), nn.RMSNorm(d_model)
        self.proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.block = block                                       # any causal (B,T,D)->(B,T,D) block

    def forward(self, h_prev, emb_next):
        return self.block(self.proj(torch.cat([self.norm_h(h_prev), self.norm_e(emb_next)], -1)))

def mtp_loss(h_main, tokens, embed, head, modules, lam=0.3):
    """h_main: (B,T,D) main-model hidden states (position i predicts t_{i+1}).
    Depth k predicts t_{i+k+1}; returns lam/D * sum_k CE_k (add to the main CE)."""
    T, h, losses = tokens.shape[1], h_main, []
    for k, m in enumerate(modules, start=1):
        if T - k - 1 <= 0:
            break
        h = m(h[:, : T - k], embed(tokens[:, k:]))              # length T-k (causal block)
        logits = head(h[:, :-1])                                 # predicts tokens[:, k+1:]
        losses.append(F.cross_entropy(logits.flatten(0, 1), tokens[:, k + 1 :].flatten()))
    return lam * torch.stack(losses).mean()
```

#### Core 7: manifold-constrained hyper-connections (mHC, DeepSeek-V4) (38 lines)
Provenance: **[port]** `transformers` `models/deepseek_v4/modeling_deepseek_v4.py` `DeepseekV4HyperConnection` (lines 936–997) and the decoder-layer mixing `post*f(x) + comb^T @ streams` (lines 1170–1200). **Deviations:** init (fn ~ N(0, 0.02), base 0, scale 1) and Sinkhorn iterations (20) are my choices; V4's learned final `HyperHead` collapse is replaced by a mean in the usage note.

```python
import torch, torch.nn as nn, torch.nn.functional as F

class MHCMix(nn.Module):
    """n parallel residual streams. Per token, a 1-layer map of the (RMS-normed)
    streams gives pre (n), post (n) and comb (n x n); comb is projected onto the
    doubly-stochastic matrices with Sinkhorn-Knopp so the residual stays non-expansive."""
    def __init__(self, d_model, n=4, sinkhorn_iters=20, eps=1e-6):
        super().__init__()
        self.n, self.iters, self.eps = n, sinkhorn_iters, eps
        self.fn = nn.Parameter(torch.randn((2 + n) * n, n * d_model) * 0.02)
        self.base = nn.Parameter(torch.zeros((2 + n) * n))
        self.scale = nn.Parameter(torch.ones(3))

    def forward(self, streams):                                  # (B, T, n, D)
        B, T, n, D = streams.shape
        flat = F.rms_norm(streams.reshape(B, T, n * D).float(), (n * D,))
        pre, post, comb = F.linear(flat, self.fn).split([n, n, n * n], -1)
        pre_b, post_b, comb_b = self.base.split([n, n, n * n])
        pre = torch.sigmoid(pre * self.scale[0] + pre_b) + self.eps
        post = 2 * torch.sigmoid(post * self.scale[1] + post_b)
        comb = torch.softmax(comb.view(B, T, n, n) * self.scale[2] + comb_b.view(n, n), -1) + self.eps
        comb = comb / (comb.sum(-2, keepdim=True) + self.eps)
        for _ in range(self.iters - 1):                          # Sinkhorn-Knopp
            comb = comb / (comb.sum(-1, keepdim=True) + self.eps)
            comb = comb / (comb.sum(-2, keepdim=True) + self.eps)
        collapsed = (pre.unsqueeze(-1) * streams).sum(2).to(streams.dtype)  # layer input
        return post.to(streams.dtype), comb.to(streams.dtype), collapsed

class MHCSublayer(nn.Module):
    """Wraps one sublayer f (attention or MLP): x_out = post * f(norm(x_in)) + comb^T @ streams."""
    def __init__(self, d_model, f, n=4):
        super().__init__()
        self.mix, self.norm, self.f = MHCMix(d_model, n), nn.RMSNorm(d_model), f
    def forward(self, streams):
        post, comb, x = self.mix(streams)
        y = self.f(self.norm(x))                                 # (B, T, D)
        return post.unsqueeze(-1) * y.unsqueeze(-2) + comb.transpose(-1, -2) @ streams
# usage: streams = emb.unsqueeze(2).expand(-1, -1, n, -1); ...; out = streams.mean(2) (V4 uses a learned head mix)
```

#### Core 8: Block Attention Residuals (Kimi, 2026) (32 lines)
Provenance: **[official]** `block_attn_res` and the layer loop are from the MoonshotAI/Attention-Residuals README pseudo-code (also matches fla `ops/attnres/naive.py`). **[adapted]**: block-boundary indexing (`i % layers_per_block`) and zero-initialised pseudo-queries are my choices.

```python
import torch, torch.nn as nn

def block_attn_res(blocks, partial, w, norm):
    """Softmax over depth: the input to a sublayer is a learned mix of earlier
    block summaries (plus the running intra-block sum) instead of a plain sum.
    blocks: list of (B,T,D); partial: (B,T,D) or None; w: (D,) pseudo-query."""
    V = torch.stack(blocks + ([partial] if partial is not None else []))  # (N, B, T, D)
    logits = torch.einsum("d,nbtd->nbt", w, norm(V))
    return torch.einsum("nbt,nbtd->btd", logits.softmax(0), V)

class AttnResLayer(nn.Module):
    """One transformer layer (attn + mlp) under Block AttnRes; `layers_per_block`
    transformer layers share one block summary. Pseudo-queries start at zero
    (uniform mixing at init; our choice, see notes)."""
    def __init__(self, d, attn, mlp, layer_idx, layers_per_block=2):
        super().__init__()
        self.attn, self.mlp, self.i, self.lpb = attn, mlp, layer_idx, layers_per_block
        self.w_attn, self.w_mlp = nn.Parameter(torch.zeros(d)), nn.Parameter(torch.zeros(d))
        self.rn_attn, self.rn_mlp = nn.RMSNorm(d), nn.RMSNorm(d)
        self.attn_norm, self.mlp_norm = nn.RMSNorm(d), nn.RMSNorm(d)

    def forward(self, blocks, partial):
        h = block_attn_res(blocks, partial, self.w_attn, self.rn_attn)
        if self.i > 0 and self.i % self.lpb == 0:                # block boundary
            blocks, partial = blocks + [partial], None
        a = self.attn(self.attn_norm(h))
        partial = a if partial is None else partial + a
        h = block_attn_res(blocks, partial, self.w_mlp, self.rn_mlp)
        partial = partial + self.mlp(self.mlp_norm(h))
        return blocks, partial
# usage: blocks, partial = [embeddings], None; for layer: blocks, partial = layer(blocks, partial)
#        final = block_attn_res(blocks, partial, w_out, rn_out)
```

#### Core 9: Mamba-2 (SSD) selective state-space mixer (36 lines)
Provenance: **[paper]/[adapted]** Mamba-2 SSD recurrence (scalar per-head decay `exp(dt·A)`, input-dependent B/C, D skip, gated RMSNorm, short conv over x/B/C), one B/C group, sequential scan. The official chunked `ssd_minimal.py` was not read. Mamba-3 differs by trapezoidal discretization, complex (RoPE-style) state, MIMO, no conv, and B/C norms + bias (fla `layers/mamba3.py` docstring).

```python
import torch, torch.nn as nn, torch.nn.functional as F

def ssd_scan(x, dt, A, Bm, Cm):
    """h_t = exp(dt_t*A) h_{t-1} + dt_t x_t B_t^T ;  y_t = h_t C_t.
    x: (b,T,H,P); dt: (b,T,H); A: (H,) negative; Bm, Cm: (b,T,N) (one group)."""
    b, T, H, P = x.shape
    h = x.new_zeros(b, H, P, Bm.shape[-1])
    ys = []
    for t in range(T):
        h = h * torch.exp(dt[:, t] * A)[..., None, None] \
            + (dt[:, t, :, None] * x[:, t])[..., None] * Bm[:, t, None, None, :]
        ys.append((h * Cm[:, t, None, None, :]).sum(-1))
    return torch.stack(ys, 1)                                    # (b, T, H, P)

class Mamba2Mixer(nn.Module):
    def __init__(self, d_model, n_heads=4, head_dim=16, d_state=16, conv=4):
        super().__init__()
        self.h, self.p, self.n = n_heads, head_dim, d_state
        d_in = n_heads * head_dim
        self.in_proj = nn.Linear(d_model, 2 * d_in + 2 * d_state + n_heads, bias=False)  # z,x,B,C,dt
        c = d_in + 2 * d_state
        self.conv = nn.Conv1d(c, c, conv, groups=c, padding=conv - 1)
        self.A_log = nn.Parameter(torch.empty(n_heads).uniform_(1, 16).log())
        self.dt_bias = nn.Parameter(torch.zeros(n_heads))
        self.D = nn.Parameter(torch.ones(n_heads))
        self.norm, self.out_proj = nn.RMSNorm(d_in), nn.Linear(d_in, d_model, bias=False)

    def forward(self, u):                                        # (B, T, D)
        Bsz, T, _ = u.shape
        z, xBC, dt = self.in_proj(u).split([self.h * self.p, self.h * self.p + 2 * self.n, self.h], -1)
        xBC = F.silu(self.conv(xBC.transpose(1, 2))[..., :T].transpose(1, 2))
        x, Bm, Cm = xBC.split([self.h * self.p, self.n, self.n], -1)
        x = x.view(Bsz, T, self.h, self.p)
        y = ssd_scan(x, F.softplus(dt + self.dt_bias), -self.A_log.exp(), Bm, Cm)
        y = (y + self.D[:, None] * x).reshape(Bsz, T, -1)
        return self.out_proj(self.norm(y) * F.silu(z))           # gated RMSNorm
```

#### Core 10: Dynamic Tanh / Dynamic erf (normalization-free transformers) (30 lines)
Provenance: DyT **[official-equivalent]**: formula from the DyT README (`tanh(αx)`, learnable scalar α, per-channel affine); default α_init 0.5 from memory of `dynamic_tanh.py` (LLMs need a different, width-dependent α init per the paper; not re-verified). Derf **[paper]**: `erf(αx+s)` with per-channel affine (arXiv 2512.10938); α/s inits are mine.

```python
import torch, torch.nn as nn

class DyT(nn.Module):
    """Drop-in replacement for LayerNorm/RMSNorm: weight * tanh(alpha * x) + bias,
    alpha a learnable scalar (Zhu et al., CVPR 2025)."""
    def __init__(self, dim, alpha_init=0.5):
        super().__init__()
        self.alpha = nn.Parameter(torch.full((1,), alpha_init))
        self.weight, self.bias = nn.Parameter(torch.ones(dim)), nn.Parameter(torch.zeros(dim))
    def forward(self, x):
        return torch.tanh(self.alpha * x) * self.weight + self.bias

class Derf(nn.Module):
    """weight * erf(alpha * x + s) + bias with learnable scalars alpha, s
    (Chen et al., 'Stronger Normalization-Free Transformers', CVPR 2026)."""
    def __init__(self, dim, alpha_init=0.5):
        super().__init__()
        self.alpha, self.s = nn.Parameter(torch.full((1,), alpha_init)), nn.Parameter(torch.zeros(1))
        self.weight, self.bias = nn.Parameter(torch.ones(dim)), nn.Parameter(torch.zeros(dim))
    def forward(self, x):
        return torch.erf(self.alpha * x + self.s) * self.weight + self.bias

def replace_norms(module, make=lambda d: DyT(d)):
    """Swap every LayerNorm/RMSNorm in a model for DyT (or Derf)."""
    for name, child in module.named_children():
        if isinstance(child, (nn.LayerNorm, nn.RMSNorm)):
            setattr(module, name, make(child.normalized_shape[-1]))
        else:
            replace_norms(child, make)
    return module
```

#### Core 11: differential attention (DIFF Transformer) (26 lines)
Provenance: **[port]** `transformers` `models/diffllama/modeling_diffllama.py` (lines 184–309: `lambda_init = 0.8 − 0.6·exp(−0.3·layer_idx)`, `λ = exp(λq1·λk1) − exp(λq2·λk2) + λ_init`, non-affine RMSNorm on 2·head_dim, `(1−λ_init)` scale). **Deviation:** fused qkv; the two sub-head maps are applied to the repeated value via SDPA, which is mathematically identical to `(A1 − λA2)·V`.

```python
import math, torch, torch.nn as nn, torch.nn.functional as F

class DiffAttention(nn.Module):
    """softmax(Q1K1^T) - lambda * softmax(Q2K2^T), per head pair; lambda is
    re-parameterised as exp(lq1.lk1) - exp(lq2.lk2) + lambda_init(layer)."""
    def __init__(self, d_model, n_heads, layer_idx):
        super().__init__()
        self.h, self.dh = n_heads, d_model // n_heads // 2       # n_heads differential heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * layer_idx)
        self.lq1, self.lk1, self.lq2, self.lk2 = (nn.Parameter(torch.randn(self.dh) * 0.1) for _ in range(4))
        self.subln = nn.RMSNorm(2 * self.dh, elementwise_affine=False)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).chunk(3, -1)
        q = q.view(B, T, 2 * self.h, self.dh).transpose(1, 2)    # 2 sub-heads per head
        k = k.view(B, T, 2 * self.h, self.dh).transpose(1, 2)
        v = v.view(B, T, self.h, 2 * self.dh).transpose(1, 2).repeat_interleave(2, dim=1)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)       # (B, 2H, T, 2dh)
        a = a.view(B, self.h, 2, T, 2 * self.dh)
        lam = (torch.exp((self.lq1 * self.lk1).sum()) - torch.exp((self.lq2 * self.lk2).sum())
               + self.lambda_init)
        o = self.subln(a[:, :, 0] - lam * a[:, :, 1]) * (1 - self.lambda_init)
        return self.o_proj(o.transpose(1, 2).reshape(B, T, D))
```

#### Core 12: attention stability bundle (QK-norm, soft-cap, sinks, value residual) (33 lines)
Provenance: **[port]** QK-norm (Qwen3-Next), soft-cap (`transformers` gemma2 lines 195–198), sink logit (`gpt_oss` lines 241–247); **[paper]** value residual (ResFormer, ACL 2025). λ as a learnable scalar initialised at 0.5 is my choice. z-loss (`logsumexp(logits)²`) is shown as an objective term in the NNx test.

```python
import torch, torch.nn as nn, torch.nn.functional as F

class StableAttention(nn.Module):
    """QK-RMSNorm (OLMo 2 / Qwen3), tanh logit soft-capping (Gemma 2: cap 50 attn,
    30 final logits), learned per-head attention-sink logit (gpt-oss) and value
    residual learning (ResFormer: v <- lam*v + (1-lam)*v_first)."""
    def __init__(self, d_model, n_heads, softcap=50.0, sinks=True, value_residual=True):
        super().__init__()
        self.h, self.dh, self.cap = n_heads, d_model // n_heads, softcap
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm, self.k_norm = nn.RMSNorm(self.dh), nn.RMSNorm(self.dh)
        self.sinks = nn.Parameter(torch.zeros(n_heads)) if sinks else None
        self.lam = nn.Parameter(torch.tensor(0.5)) if value_residual else None

    def forward(self, x, v_first=None):                         # returns (out, v for layer 0)
        B, T, D = x.shape
        q, k, v = (t.view(B, T, self.h, self.dh).transpose(1, 2) for t in self.qkv(x).chunk(3, -1))
        q, k = self.q_norm(q), self.k_norm(k)
        if self.lam is not None and v_first is not None:
            v = self.lam * v + (1 - self.lam) * v_first
        s = q @ k.transpose(-1, -2) * self.dh ** -0.5
        if self.cap:
            s = self.cap * torch.tanh(s / self.cap)
        s = s.masked_fill(~torch.ones(T, T, dtype=torch.bool, device=x.device).tril(), float("-inf"))
        if self.sinks is not None:                               # extra logit column, then dropped
            s = torch.cat([s, self.sinks.view(1, -1, 1, 1).expand(B, -1, T, 1)], -1)
        p = s.softmax(-1)[..., :T]
        out = self.o_proj((p @ v).transpose(1, 2).reshape(B, T, D))
        return out, (v if v_first is None else v_first)

def softcap_logits(logits, cap=30.0):                           # final-layer logit soft-cap
    return cap * torch.tanh(logits / cap)
```

#### Core 13: Titans-style neural memory (test-time learning inside forward) (28 lines)
Provenance: **[paper]/[adapted]** linear-memory special case of the Titans update (momentum 'surprise' S, forgetting α, data-dependent gates), token-recurrent. Titans proper uses a deep MLP memory and chunked parallel updates (fla ships `ops/titans` and `ops/ttt`). For an MLP memory, compute the inner gradient with `torch.func.grad` + `vmap` inside `forward`.

```python
import torch, torch.nn as nn, torch.nn.functional as F

class NeuralMemory(nn.Module):
    """Linear associative memory M updated *during the forward pass* by gradient
    descent on l(M) = ||M k_t - v_t||^2 with momentum ('surprise') and forgetting:
      S_t = eta_t S_{t-1} - theta_t grad_t ;  M_t = (1 - alpha_t) M_{t-1} + S_t ;  y_t = M_t q_t.
    eta/theta/alpha are data-dependent gates. Outer training backprops through the loop.
    (Titans uses an MLP memory and chunked parallel updates; this is the linear case.)"""
    def __init__(self, d_model, d_mem=32):
        super().__init__()
        self.q, self.k, self.v = (nn.Linear(d_model, d_mem, bias=False) for _ in range(3))
        self.gates = nn.Linear(d_model, 3)                       # -> eta, theta, alpha
        self.out = nn.Linear(d_mem, d_model, bias=False)

    def forward(self, x):                                        # (B, T, D)
        B, T, _ = x.shape
        q, k, v = F.normalize(self.q(x), dim=-1), F.normalize(self.k(x), dim=-1), self.v(x)
        eta, theta, alpha = torch.sigmoid(self.gates(x)).unbind(-1)
        M = x.new_zeros(B, v.shape[-1], k.shape[-1])
        S = torch.zeros_like(M)
        ys = []
        for t in range(T):
            err = torch.einsum("bvk,bk->bv", M, k[:, t]) - v[:, t]
            grad = 2 * err[:, :, None] * k[:, t, None, :]       # d/dM ||Mk - v||^2
            S = eta[:, t, None, None] * S - theta[:, t, None, None] * grad
            M = (1 - alpha[:, t, None, None]) * M + S
            ys.append(torch.einsum("bvk,bk->bv", M, q[:, t]))
        return self.out(torch.stack(ys, 1))
```

#### Core 14: Muon (+ Moonshot RMS matching, + MuonClip QK-clip) (52 lines)
Provenance: **[official]** Newton–Schulz quintic (coefficients 3.4445, −4.7750, 2.0315; bf16; transpose tall matrices; Frobenius pre-normalisation) and the Nesterov/`max(1,A/B)^0.5` update as in KellerJordan/Muon. One-step parity with `torch.optim.Muon` was checked (max diff 7.7e-4, bf16). The RMS-match scale `0.2·√max(A,B)` is from `torch/optim/_muon.py` (`match_rms_adamw`, Moonshot). **[paper]** QK-clip per Kimi K2 (per-head rescale after the step); τ = 100 is from memory of the K2 report.

```python
import math, torch

def newton_schulz5(G, steps=5, eps=1e-7):
    """Quintic Newton-Schulz iteration ~ U V^T of G = U S V^T (Jordan et al. 2024)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        A = X @ X.mT
        X = a * X + (b * A + c * A @ A) @ X
    if G.size(-2) > G.size(-1):
        X = X.mT
    return X.to(G.dtype)

class MuonWithAuxAdamW(torch.optim.Optimizer):
    """Groups with use_muon=True: momentum -> orthogonalise -> scaled step (2-D hidden
    weights only). Other groups (embeddings, head, norms, biases): AdamW.
    rms_match=True uses Moonshot's 0.2*sqrt(max(A,B)) scale so AdamW lr/wd transfer."""
    def __init__(self, groups, lr=0.02, momentum=0.95, wd=0.01, betas=(0.9, 0.95), eps=1e-8, rms_match=False):
        super().__init__(groups, dict(lr=lr, momentum=momentum, weight_decay=wd, betas=betas,
                                      eps=eps, use_muon=False, rms_match=rms_match))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in (p for p in g["params"] if p.grad is not None):
                st = self.state[p]
                p.mul_(1 - g["lr"] * g["weight_decay"])          # decoupled weight decay
                if g["use_muon"]:
                    buf = st.setdefault("buf", torch.zeros_like(p))
                    buf.lerp_(p.grad, 1 - g["momentum"])
                    u = newton_schulz5(p.grad.lerp(buf, g["momentum"]))  # Nesterov
                    A, B = p.shape
                    scale = 0.2 * math.sqrt(max(A, B)) if g["rms_match"] else max(1, A / B) ** 0.5
                    p.add_(u, alpha=-g["lr"] * scale)
                else:
                    st["t"] = st.get("t", 0) + 1
                    m = st.setdefault("m", torch.zeros_like(p)); v = st.setdefault("v", torch.zeros_like(p))
                    b1, b2 = g["betas"]
                    m.lerp_(p.grad, 1 - b1); v.lerp_(p.grad.square(), 1 - b2)
                    mh, vh = m / (1 - b1 ** st["t"]), v / (1 - b2 ** st["t"])
                    p.addcdiv_(mh, vh.sqrt() + g["eps"], value=-g["lr"])

@torch.no_grad()
def qk_clip(w_q, w_k, max_logit_per_head, n_heads, tau=100.0):
    """MuonClip (Kimi K2): after the step, for heads whose max pre-softmax logit
    exceeded tau, rescale W_q and W_k rows of that head by sqrt(tau / max_logit)."""
    gamma = (tau / max_logit_per_head.clamp(min=tau)).sqrt()    # 1 for heads under tau
    for w in (w_q, w_k):                                         # (H*dh, D) rows grouped by head
        w.view(n_heads, -1, w.shape[-1]).mul_(gamma.view(-1, 1, 1))
```

#### Core 15: SOAP (Adam in Shampoo's eigenbasis) (43 lines)
Provenance: **[adapted]** from the SOAP paper and the official `soap.py` structure (eigh at init, first step only builds the preconditioner, momentum kept in the original space, Adam second moment in the rotated space, bias correction `√(1−β2ᵗ)/(1−β1ᵗ)`, decoupled wd after the step, basis refresh = sort by estimated eigenvalue + one power iteration + QR, `exp_avg_sq` re-indexed). 2-D only (1-D params: Adam); no `merge_dims`/`max_precond_dim`.

```python
import torch

class SOAP(torch.optim.Optimizer):
    """2-D-only SOAP: keep Shampoo factors L=E[GG^T], R=E[G^TG]; run Adam on the
    gradient rotated into their eigenbases; refresh the bases every `freq` steps
    with one power-iteration + QR (as in the official code). 1-D params: plain Adam."""
    def __init__(self, params, lr=3e-3, betas=(0.95, 0.95), shampoo_beta=0.95, eps=1e-8, weight_decay=0.01, freq=10):
        super().__init__(params, dict(lr=lr, betas=betas, sb=shampoo_beta, eps=eps, wd=weight_decay, freq=freq))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            b1, b2 = g["betas"]
            for p in (p for p in g["params"] if p.grad is not None):
                G, st = p.grad.float(), self.state[p]
                two_d = p.dim() == 2
                if not st:
                    st.update(t=0, m=torch.zeros_like(G), v=torch.zeros_like(G))
                    if two_d:
                        st["L"], st["R"] = G @ G.T, G.T @ G      # first step only builds the bases
                        st["QL"] = torch.linalg.eigh(st["L"] + 1e-30 * torch.eye(G.shape[0]))[1]
                        st["QR"] = torch.linalg.eigh(st["R"] + 1e-30 * torch.eye(G.shape[1]))[1]
                        continue
                st["t"] += 1
                rot = (lambda X: st["QL"].T @ X @ st["QR"]) if two_d else (lambda X: X)
                st["m"].lerp_(G, 1 - b1)                         # momentum kept in original space
                Gr = rot(G)
                st["v"].mul_(b2).addcmul_(Gr, Gr, value=1 - b2)
                upd = rot(st["m"]) / (st["v"].sqrt() + g["eps"])
                if two_d:
                    upd = st["QL"] @ upd @ st["QR"].T
                step = g["lr"] * (1 - b2 ** st["t"]) ** 0.5 / (1 - b1 ** st["t"])
                p.add_(upd.to(p.dtype), alpha=-step)
                p.mul_(1 - g["lr"] * g["wd"])
                if two_d:
                    st["L"].lerp_(G @ G.T, 1 - g["sb"]); st["R"].lerp_(G.T @ G, 1 - g["sb"])
                    if st["t"] % g["freq"] == 0:
                        for side, ax in (("L", 0), ("R", 1)):
                            Q = st["Q" + side]
                            order = torch.argsort(torch.diag(Q.T @ st[side] @ Q), descending=True)
                            Q = Q[:, order]
                            st["v"] = st["v"].index_select(ax, order)   # keep v aligned to basis
                            st["Q" + side] = torch.linalg.qr(st[side] @ Q)[0]
```

#### Core 16: Schedule-Free AdamW (43 lines)
Provenance: **[official]** condensed from `schedulefree 1.4.1` `adamw_schedulefree_reference.py` (lines 140–205: `ckp1 = weight/weight_sum`, `weight = (k+1)^r · lr_max^weight_lr_power`, wd at y, `z -= lr·g/√v̂`, `x = (1−c)x + cz`, `y = β1·x + (1−β1)·z`). Defaults match the reference (lr 2.5e-3, r 0, weight_lr_power 2).

```python
import torch

class ScheduleFreeAdamW(torch.optim.Optimizer):
    """Defazio et al. 2024 (reference form). Gradients are taken at y; z takes the
    base step; x is a weighted running average of z (evaluate at x):
      y = (1-b1) z + b1 x;   z <- z - lr * g/sqrt(v);   x <- (1-c) x + c z,  c = w_t / sum w.
    Call opt.eval() before validation/checkpointing and opt.train() after."""
    def __init__(self, params, lr=2.5e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0,
                 warmup_steps=0, r=0.0, weight_lr_power=2.0):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, warmup_steps=warmup_steps,
                                      r=r, weight_lr_power=weight_lr_power, k=0, weight_sum=0.0, lr_max=-1.0))

    @torch.no_grad()
    def _swap(self, key):
        for g in self.param_groups:
            for p in g["params"]:
                if key in self.state[p]:
                    p.copy_(self.state[p][key])
    def eval(self):  self._swap("x")
    def train(self): self._swap("y")

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            k, (b1, b2) = g["k"], g["betas"]
            lr = g["lr"] * min(1.0, (k + 1) / g["warmup_steps"]) if g["warmup_steps"] else g["lr"]
            g["lr_max"] = max(lr, g["lr_max"])
            w = (k + 1) ** g["r"] * g["lr_max"] ** g["weight_lr_power"]
            g["weight_sum"] += w
            c = w / g["weight_sum"] if g["weight_sum"] > 0 else 0.0
            for p in (p for p in g["params"] if p.grad is not None):
                st = self.state[p]
                if not st:
                    st.update(z=p.clone(), x=p.clone(), y=p.clone(), v=torch.zeros_like(p))
                z, x, y, v = st["z"], st["x"], st["y"], st["v"]
                if g["weight_decay"]:
                    z.sub_(y, alpha=lr * g["weight_decay"])
                v.mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                z.addcdiv_(p.grad, (v / (1 - b2 ** (k + 1))).sqrt_().add_(g["eps"]), value=-lr)
                x.mul_(1 - c).add_(z, alpha=c)
                y.copy_(x.mul(b1).add_(z, alpha=1 - b1))
                p.copy_(y)
            g["k"] = k + 1
```

#### Core 17: AdEMAMix (two-EMA Adam) (35 lines)
Provenance: **[paper]** AdEMAMix update (bias-corrected m1 and v, un-corrected slow EMA m2) and the α (linear) / β3 (log-space) warm-up schedulers, from memory of the paper; not checked against apple/ml-ademamix code.

```python
import math, torch

class AdEMAMix(torch.optim.Optimizer):
    """Pagliardini et al. (ICLR 2025): Adam's fast EMA m1 plus a slow, un-bias-corrected
    EMA m2 (beta3 ~ 0.9999) weighted by alpha:  step = (m1_hat + alpha*m2)/(sqrt(v_hat)+eps).
    alpha and beta3 are warmed up over T_alpha_beta3 steps to avoid early instability."""
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999, 0.9999), alpha=8.0, T_alpha_beta3=None,
                 eps=1e-8, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, alpha=alpha, T=T_alpha_beta3, eps=eps, wd=weight_decay))

    @staticmethod
    def _sched(t, T, alpha, b1, b3):
        if not T:
            return alpha, b3
        a = min(t * alpha / T, alpha)
        lb1, lb3 = math.log(b1), math.log(b3)
        b = min(math.exp(lb1 * lb3 / ((1 - t / T) * lb3 + (t / T) * lb1)), b3)
        return a, b

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            b1, b2, b3_final = g["betas"]
            for p in (p for p in g["params"] if p.grad is not None):
                st = self.state[p]
                if not st:
                    st.update(t=0, m1=torch.zeros_like(p), m2=torch.zeros_like(p), v=torch.zeros_like(p))
                st["t"] += 1
                t = st["t"]
                alpha, b3 = self._sched(t, g["T"], g["alpha"], b1, b3_final)
                st["m1"].lerp_(p.grad, 1 - b1); st["m2"].lerp_(p.grad, 1 - b3)
                st["v"].mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                m1h, vh = st["m1"] / (1 - b1 ** t), st["v"] / (1 - b2 ** t)
                p.mul_(1 - g["lr"] * g["wd"])
                p.addcdiv_(m1h + alpha * st["m2"], vh.sqrt() + g["eps"], value=-g["lr"])
```

#### Core 18: warmup-stable-decay schedule + muP-style per-group learning rates (25 lines)
Provenance: **[paper]/[adapted]** WSD (warmup → constant → short cooldown; river-valley paper). The `1-sqrt` cooldown shape follows Hägele et al. 2024 (from memory). The muP-for-Adam rule (hidden-matrix lr ∝ base_width/width; output multiplier base_width/width) is from Tensor Programs V (2022; older). CompleteP's depth rule (α = 1 residual-branch scaling) is not coded here.

```python
import math, torch

def wsd_lambda(warmup, total, decay_frac=0.2, final=0.0, shape="1-sqrt"):
    """LR multiplier: linear warmup, flat plateau, then a short cooldown to `final`.
    The plateau checkpoint can be branched and cooled down at any time."""
    decay_start = int(total * (1 - decay_frac))
    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        if step < decay_start:
            return 1.0
        s = min(1.0, (step - decay_start) / max(1, total - decay_start))
        d = {"linear": 1 - s, "1-sqrt": 1 - math.sqrt(s), "cosine": 0.5 * (1 + math.cos(math.pi * s))}[shape]
        return final + (1 - final) * d
    return f

def mup_adam_groups(model, base_width, width, lr, hidden_filter=lambda n, p: p.dim() == 2 and "embed" not in n and "head" not in n):
    """muP for Adam(W): hidden matrices get lr * base_width/width; embeddings, the
    output head and vectors keep lr (output logits should also be multiplied by
    base_width/width in forward). Tune lr at base_width, reuse it at width."""
    hidden, other = [], []
    for n, p in model.named_parameters():
        (hidden if hidden_filter(n, p) else other).append(p)
    return [dict(params=hidden, lr=lr * base_width / width), dict(params=other, lr=lr)]
# sched = torch.optim.lr_scheduler.LambdaLR(opt, wsd_lambda(warmup=100, total=10_000))  # step per update
```


### Inferences
- All cores use only `torch` (≥2.5 for `enable_gqa` in SDPA; `nn.RMSNorm` needs ≥2.4). None needs Triton/CUDA, so each can be demonstrated on CPU in seconds to minutes at toy size. The recurrent references (GDN/KDA, Mamba-2, Titans) are O(T) Python loops; real use needs chunked kernels (fla, mamba_ssm).
- For the NNx rewrite, the cores split cleanly into **modules** (1–3, 5, 7, 9–13, 16–17: drop into `NNModel(module=...)`), **objectives/hooks** (4 warm-up KL, 6 MTP loss, 5 bias update, 14 QK-clip) and **optimizers/schedules** (14–18: register as optimizer factories / LambdaLR).

### Gaps
- Real chunked/parallel forms (GDN chunk algorithm, SSD chunk scan, NSA/DSA kernels, MLA weight absorption at inference) are not included. They are large and kernel-specific.
- Not verified against official code: the DSA warm-up loss as KL (the search snippet confirmed "alignment to head-summed attention" but not the word KL); QK-clip τ = 100 (recollection of the K2 report); DyT LLM-specific α init and Derf's α/s init; mHC Sinkhorn iteration count (20 here); AdEMAMix's exact code; the 1-sqrt WSD cooldown (recollection of Hägele et al. 2024).

## 3. What would NNx need to express each method (A/B/C/D), judged from NNx's code?

### Takeaway
Most methods are **A today**: NNx trains any `nn.Module` and any `torch.optim.Optimizer` (through registered factories), and its Objective API already takes several weighted loss terms. A live test trained a runtime module combining gated attention, DeepSeekMoE and DyT with a registered Muon factory, a two-term objective and a per-update MoE bias callback. The real gaps are small (B): (i) optimizer factories receive tensors without names, so Muon cannot route embeddings and the head to AdamW by name; (ii) no optimizer train/eval mode hook for Schedule-Free; (iii) no WSD scheduler; (iv) the built-in `TransformerNN` lacks GQA, QK-norm, gating and hybrid layers. Generation-side support for recurrent-state caches, MLA latent caches and MTP speculative decoding is the only C-level work.

### Cited Findings
NNx facts (checkout `nnx-develop`, develop 5235014f):
- Arbitrary modules: `NNModel(module=m, params=NNModelParams(...))` wraps any instance, recording class name and topology fingerprint; reload needs `module=` again — `docs/concepts.md:294-353`
- Optimizer factories: `register_optimizer_factory(id, version, factory)`; `factory(param_groups, config)` must return a `torch.optim.Optimizer` over exactly the resolved groups — `src/nnx/optimizers.py:1-60,165-225`; `docs/concepts.md:224-262`. Resolved groups carry only `params`, `lr`, `weight_decay` overrides — `src/nnx/nn/enum/optims.py:9-45`; `src/nnx/finetune/param_groups.py:31-70,158-190` (`NNParamGroupSpec` fields: `name_pattern`, `lr`, `lr_multiplier`, `weight_decay`; no tag/options field)
- Built-in `Optims`: SGD, Adam, AMSGrad, Nesterov SGD, AdamW only — `src/nnx/nn/enum/optims.py:47-55`. Built-in `Schedulers`: REDUCE_LR_ON_PLATEAU, STEP, COSINE_ANNEALING, ONE_CYCLE, LINEAR_WARMUP_DECAY, with an optional per-update clock — `src/nnx/nn/enum/schedulers.py:21-26`; `src/nnx/nn/params/nn_scheduler_params.py:37-55`
- Multi-optimizer `Trainer` with glob-scoped optimizers — `docs/capabilities.md` §1; `docs/concepts.md:1345-1460`
- Objective API: `ObjectiveResult(terms=[LossTerm(name, numerator, denominator, weight=...)])`, plus `Objective.after_update(events)` once per committed update — `src/nnx/objectives.py:82-241`
- Callback hook `on_optimizer_update(ctx, event)`, called once per committed update of an objective run; `ctx.model` and `ctx.optimizer` available — `src/nnx/nn/callbacks.py:60-66`; `src/nnx/nn/nn_model.py:6893-6902`
- Existing MoE: `MoELinear` (top-k softmax router, Switch aux loss in `.last_aux_loss`, deliberately "tutorial-grade") plus `moe_train_step_factory(aux_loss_weight=...)` — `src/nnx/nn/moe.py:1-60`; `src/nnx/paradigms/moe.py:54-80`
- Built-in transformer: RMSNorm, RoPE, SwiGLU, fused `w_qkv` MHA through SDPA, KV cache (`past_kv`), tied embeddings. No GQA/QK-norm/gating option. `NNTransformerParams` fields: vocab_size, n_layers, d_model, max_seq_len, ffn_mult, rope_base, tie_embeddings, dropouts — `src/nnx/nn/net/transformer_layers.py:1-360`; `src/nnx/nn/params/nn_transformer_params.py:39-57`; `src/nnx/nn/net/transformer_nn.py:98,196`
- No code path calls `optimizer.eval()`/`optimizer.train()`; NNx only toggles `model.net.eval()` — `src/nnx/nn/nn_model.py:2481,3421,3552,4467,5886` (grep)
- Generation: logits processors (temperature, top-k/p, repetition penalty) and an ordered logits pipeline; no speculative-decoding or recurrent-state abstraction — `src/nnx/generation/logits_processors.py`, `src/nnx/generation/pipeline.py`
- `torch.optim.Muon` exists in the bundled torch 2.15 and rejects non-2-D tensors — local `/tmp/claude-0/-home-user-NNx/11f05a29-8365-5138-9342-787fd28b7c18/scratchpad/venv/lib/python3.13/site-packages/torch/optim/_muon.py:134-135`

Live integration test (this session): `/tmp/claude-0/-home-user-NNx/11f05a29-8365-5138-9342-787fd28b7c18/scratchpad/research/arch/test_nnx_fit.py` trained `TinySeqClassifier` (Embedding → DyT → GatedAttention → DyT → DeepSeekMoE → head) via `NNModel(module=...)`. It used `NNOptimFactoryParams(OptimizerFactorySpec("research.muon", 1, {...}))`, an objective returning CE + weighted z-loss `LossTerm`s, and a `Callback.on_optimizer_update` that calls `moe.update_bias()`. Result: the run saved (id `d8ee0e6c…`), 16 optimizer-update callbacks fired, the MoE bias moved, and train loss went 0.701→0.682 in 4 epochs. This is a plumbing test, not an accuracy result; the sandbox CPU ran at about 7 s/iteration.

Per-method fit (justification):

| # | Method | Fit | What NNx needs |
|---|---|---|---|
| 1 | Muon / MuonClip | **A** now, via a factory that splits by `p.ndim` (tested). **B** to do it right | B: (a) pass parameter *names* into factories, or add a free-form `options`/`tag` field to `NNParamGroupSpec` carried into the group dict, so embeddings/head/norms go to AdamW by name (as Keller, Moonshot and DeepSeek-V4 all prescribe); (b) ship `nnx.optimizers` "muon" (hybrid with AdamW, `adjust_lr_fn`) wrapping `torch.optim.Muon`; (c) QK-clip as a callback on `on_optimizer_update` that reads per-head max logits recorded by attention modules (works for objective runs today) |
| 2 | Gated attention | **A** (module) | B: `NNTransformerParams.attn_gate: {none, headwise, elementwise}` in `MultiHeadCausalAttention`; GGUF export must map it to a llama.cpp arch that supports gating (risk; not checked) |
| 3 | Gated DeltaNet / KDA hybrid | **A** to train (slow loop) | B: `nnx.nn` layer + `layer_types` in `NNTransformerParams`; optional fla kernels. **C** for generation: `TransformerNN.generate` assumes a growing KV cache (`past_kv`), and recurrent layers need a fixed-size state cache |
| 4 | DeepSeekMoE + aux-free bias | **B** (mechanism tested today) | Add `DeepSeekMoE`-style layer (shared experts, sigmoid router, selection bias buffer) next to `MoELinear`; a `MoEBiasBalancing` callback or `Objective.after_update` doing `update_bias()`; optional tiny sequence-wise balance `LossTerm` |
| 5 | Stability bundle | **A** (module); z-loss as a `LossTerm` (tested) | B: `qk_norm`, `attn_softcap`, `final_softcap`, `attn_sinks`, `value_residual` flags in `NNTransformerParams` |
| 6 | WSD + muP/CompleteP | **B** | Add `Schedulers.WARMUP_STABLE_DECAY` (warmup, decay_frac, final, shape) on the existing `clock="optimizer_update"`; a `mup_param_groups()` helper emitting `NNParamGroupSpec(lr_multiplier=...)` (already supported). Output-logit multiplier and depth scaling need model-side constants |
| 7 | MLA | **A** to train | **C** for cache-efficient generation: a latent-cache variant of `past_kv` |
| 8 | MTP | **B** for training | Model must return final hidden states plus MTP modules; a `CausalLMObjective` variant adding `LossTerm("mtp_k", ...)` per depth (multi-term objectives already work). **C** to use MTP heads for speculative decoding in `nnx.generation` |
| 9 | mHC | **A** | B only if added as a `TransformerNN` residual option; optimizer routing of mHC biases/gates to AdamW reuses the #1 B change |
| 10 | AttnRes | **A** | Same as #9 |
| 11 | DSA | **B** | Two runs: (1) indexer warm-up, main params frozen (`nnx.finetune.freeze`) with an Objective returning the KL `LossTerm`; (2) sparse training. Modules must expose attention probabilities. **C** for real kernels; small-scale benefit only at long context |
| 12 | Mamba-2/3 | **A** to train (naive) | B: optional extra wrapping `mamba_ssm` kernels (CUDA only). **C** for generation (state cache, as #3) |
| 13 | Schedule-Free AdamW | **B** | A factory works for the update, but NNx must call `optimizer.eval()` before validation, `predict()` and checkpoint writes, then `optimizer.train()` after. A duck-typed hook (`if hasattr(opt, "eval")`). Default scheduler should be none (NNTrainParams defaults to a plateau scheduler) |
| 14 | SOAP / Shampoo | **A** via factory | Nothing required; resume works because state is in `optimizer.state_dict()` (list-valued state is fine) |
| 15 | AdEMAMix | **A** via factory | Nothing required |
| 16 | DyT / Derf | **A** (`replace_norms` on any module) | B: `norm=` option in transformer/ViT params; ONNX handles tanh/erf, GGUF/llama.cpp likely does not (inference) |
| 17 | Differential attention | **A** | — |
| 18 | Titans memory | **A** (inner loop inside `forward`, gradients flow, tested) | **C/D** for memory that persists and keeps learning across separate `predict()`/`generate()` calls: needs stateful inference and in-place parameter updates outside the training loop |

### Inferences
- The one cross-cutting B change that unlocks the most is **name-aware optimizer routing**: either give factories `(name, param)` pairs or let `NNParamGroupSpec` carry an `options` dict. Muon, MuonClip, DeepSeek-V4's routing of mHC biases to AdamW, and muP all need "these parameters by name go to a different update rule". The Trainer's glob-scoped multi-optimizer path is a workaround, but its globs cannot separate a block's 2-D weights from its 1-D norm weights (e.g. `blocks.*.weight` catches both), and `torch.optim.Muon` raises on 1-D tensors.
- A second cheap enabler is an **optimizer-mode protocol** (`train()`/`eval()` if present) for Schedule-Free and any weight-averaging optimizer.
- **Recurrent-state generation** (C) is the main structural gap for the hybrid-attention trend (GDN/KDA/Mamba). Training already works with custom modules.

### Gaps
- I did not check whether NNx's GGUF/ONNX exporters handle gated attention, DyT or hybrid layers; another researcher's inventory may cover export.
- `on_optimizer_update` fires only for objective runs (per its docstring). I did not test the plain supervised loop without `objective=`.

## 4. Which five are the highest-value additions for NNx, and why?

### Takeaway
1) **Muon optimizer family** (B); 2) **gated attention + QK-norm/z-loss stability options in TransformerNN** (B); 3) **Gated DeltaNet/KDA hybrid layers** (training B, generation C); 4) **DeepSeek-style MoE with shared experts and aux-loss-free balancing** (B); 5) **WSD scheduler** (B), with Schedule-Free's optimizer-mode hook as a cheap companion. Runners-up: MTP objective, mHC/AttnRes residual options, Mamba-3 via an optional kernel extra.

### Cited Findings
- Muon has the broadest adoption of any 2025–26 optimizer: Kimi K2 [arXiv 2507.20534](https://arxiv.org/abs/2507.20534), GLM-4.5 [LMSYS](https://www.lmsys.org/blog/2025-07-31-glm4-5), DeepSeek-V4 [report via search](https://arxiv.org/pdf/2606.19348). It is now in PyTorch core (local `/tmp/claude-0/-home-user-NNx/11f05a29-8365-5138-9342-787fd28b7c18/scratchpad/venv/lib/python3.13/site-packages/torch/optim/_muon.py`) and is MIT-licensed upstream [KellerJordan/Muon](https://github.com/KellerJordan/Muon). Realistic gains are 1.1–1.4x over tuned AdamW [Wen et al.](https://arxiv.org/abs/2509.02046)
- Gated attention: NeurIPS 2025 Best Paper, shipped in Qwen3-Next and Qwen3.5 [repo](https://github.com/qiuzh20/gated_attention); [Raschka](https://sebastianraschka.com/llm-architecture-gallery/models/qwen3-5-397b/); about 10 lines on top of NNx's existing `MultiHeadCausalAttention` (`src/nnx/nn/net/transformer_layers.py:231-318`)
- Gated DeltaNet/KDA hybrids: Qwen3-Next, Qwen3.5, Olmo Hybrid [NVlabs README](https://github.com/NVlabs/GatedDeltaNet), Kimi Linear [repo](https://github.com/MoonshotAI/Kimi-Linear); Mamba-3 beats GDN by 0.6–1.8 points at 1.5B [ICLR 2026](https://iclr.cc/virtual/2026/oral/10010353)
- DeepSeek-style MoE balancing: u = 1e-3 bias rule [arXiv 2408.15664](https://arxiv.org/html/2408.15664v1); still present in DeepSeek-V4's router (transformers `modeling_deepseek_v4.py:1076-1096`). NNx already has `MoELinear` + `moe_train_step_factory` (`src/nnx/nn/moe.py`, `src/nnx/paradigms/moe.py`)
- WSD: theory and practice [ICLR 2025](https://arxiv.org/abs/2410.05192); NNx already has the per-update scheduler clock (`src/nnx/nn/params/nn_scheduler_params.py:37-55`)

### Inferences
- **Why Muon first:** it helps every NNx model family (MLPs, CNNs, ViTs, LMs), not just transformers. It costs one optimizer factory plus the name-aware routing change, and it demonstrates in CPU-minutes. Pair it with a documented `adjust_lr_fn="match_rms_adamw"` default so AdamW learning rates transfer, and with a QK-clip callback for transformer users.
- **Why gated attention + QK-norm second:** cheapest stability win for NNx's own `TransformerNN` (TinyStories example), with headline-level evidence. Adding GQA at the same time would make NNx's transformer resemble current open models, which helps GGUF export and interop.
- **Why GDN/KDA third:** it is the clearest 2025–26 architectural shift. Shipping it as a training-time layer (B) is moderate work. Full generation support (C) can come later. Port from equations or MIT fla code, not the NC-licensed NVlabs repo.
- **Why DeepSeekMoE fourth:** NNx's MoE is self-described tutorial-grade with a Switch-style aux loss. The 2025 standard (fine-grained + shared experts + bias balancing) fits the existing paradigm, and the hook was demonstrated working.
- **Why WSD fifth:** S-complexity, broadly used, enables "branch-and-cool-down" checkpoints that suit NNx's checkpoint/resume model. Schedule-Free's optimizer-mode hook is an equally small companion change.
- **Not top-5 despite adoption:** MLA and DSA/CSA (benefits need long contexts and custom caches or kernels); MTP (benefits reported at large scale; generation integration is C); mHC/AttnRes (very recent, promising, A-fit already, so they can be documented as recipes before being built in).

### Gaps
- No head-to-head small-scale experiments were run to rank benefits for typical NNx workloads. The ranking rests on adoption evidence plus fit and complexity judgments.
- The relative value of WSD vs MTP vs mHC for NNx users is a judgment call. Survey data on what NNx users train was not available.
