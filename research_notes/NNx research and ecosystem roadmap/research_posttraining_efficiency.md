# Post-training, alignment and model-efficiency methods (2025 to Dec 2026) with public code, and how NNx could express them

Scope note. Researched 2026-12-03. Web pages were reached only through the server-side WebSearch tool (WebFetch could not resolve thinkingmachines.ai, and arxiv.org / github.com are blocked by the container proxy), so paper facts come from search-result summaries of the primary pages linked below. Reference-library code was read directly from wheels downloaded from PyPI: trl 1.19.0, peft 0.22.0, torchao 0.18.0, verl 0.9.0 (plus license metadata of mergekit, autoawq, gptqmodel, hqq, llmcompressor, bitsandbytes, galore-torch, vllm, sglang). NNx was read at the read-only checkout `nnx-develop` (develop 5235014f). Every PyTorch core below was run on CPU (torch 2.15) in `scratchpad/research/posttrain/cores/` (`test_cores.py`, `test_nnx_fit.py`); the test numbers quoted are from those synthetic tests, not from the papers.

Fit legend (from the assignment): **A** works today with NNx APIs; **B** small NNx addition; **C** major change (online rollout loop, generation inside training, several models per step); **D** out of scope.

## Q1. Which recent post-training and efficiency methods matter, what are their mechanism, headline result, adoption, code, license, date and demo compute?

### Takeaway
The 2025–2026 centre of gravity in post-training is RL with verifiable rewards (GRPO and its fixes DAPO, Dr. GRPO, GSPO, CISPO) and on-policy distillation, with DPO still the cheap preference stage (OLMo 3 runs SFT → DPO → RLVR). On efficiency, calibration-based weight-only PTQ (GPTQ/AWQ), LoRA/QLoRA, speculative decoding (EAGLE-3) and test-time scaling are the dominant, well-tooled methods; FP4 training/inference (NVFP4/MXFP4) is the main 2025 frontier but is hardware-gated. Eighteen methods are scored below; each section carries a tested PyTorch core.

### Cited Findings

#### Scoring table

Rubric: (1) impact & adoption 0–3; (2) code & license; (3) date; (4) relevance to NNx users 0–3; (5) complexity S/M/L; (6) compute for a small demo; (7) NNx fit A/B/C/D.

| # | Method | (1) Impact | (2) Code / license | (3) Date | (4) Rel. | (5) Cx | (6) Demo compute | (7) Fit |
|---|---|---|---|---|---|---|---|---|
| 1 | GRPO / RLVR (with RLOO, REINFORCE++ advantages) | 3 | TRL `GRPOTrainer` (Apache-2.0), verl (Apache-2.0) | DeepSeekMath Feb 2024 (older); DeepSeek-R1 Jan 2025, Nature Sep 2025 | 3 | L | CPU-minutes toy; 1 GPU for a 0.5B model | C |
| 2 | GRPO fixes: DAPO, Dr. GRPO, GSPO, CISPO | 3 | TRL `loss_type`/`importance_sampling_level`; verl policy losses (Apache-2.0) | Mar–Jul 2025 | 3 | S (on top of 1) | as 1 | C (B once 1 exists) |
| 3 | DPO loss family: IPO, cDPO/rDPO, RPO, length-normalised, f-DPO | 2 | TRL `DPOTrainer.loss_type` (Apache-2.0) | 2023–2024 (older) | 3 | S | CPU-minutes | B |
| 4 | Reference-free preference: SimPO, ORPO | 2 | TRL experimental CPO/ORPO trainers; SimPO repo | Mar/May 2024 (older) | 2 | S | CPU-minutes | B |
| 5 | KTO (unpaired binary feedback) | 2 | TRL `KTOTrainer` (main, Apache-2.0) | Feb 2024, ICML 2024 (older) | 2 | S–M | CPU-minutes | B |
| 6 | On-policy distillation (sampled reverse KL; GKD/JSD) | 3 | TRL `DistillationTrainer` (main), TRL GKD; Tinker cookbook | GKD ICLR 2024; Qwen3 May 2025; TML blog Oct 2025 | 3 | M | CPU-minutes toy | C |
| 7 | LoRA recipe upgrades: rsLoRA, PiSSA, LoRA+, "LoRA without regret" | 3 | PEFT 0.22 (Apache-2.0) | 2023–2024 methods; TML recipe Sep 2025 | 3 | S | CPU-seconds | A (LoRA+, rsLoRA) / B (PiSSA) |
| 8 | QLoRA / NF4 frozen base | 3 | bitsandbytes (MIT), torchao `NF4Tensor` (BSD-3), PEFT | May 2023 (older, still dominant) | 2 | M | CPU-minutes | B |
| 9 | GPTQ | 3 | GPTQModel (Apache-2.0), llm-compressor (Apache-2.0), torchao prototype (CUDA-only) | Oct 2022 / ICLR 2023 (older) | 2 | M | CPU-minutes per small LM | B |
| 10 | AWQ (+ SmoothQuant-style scaling) | 3 | AutoAWQ (MIT), llm-compressor, torchao prototype | Jun 2023 / MLSys 2024 best paper (older) | 2 | M | CPU-minutes | B |
| 11 | Rotation PTQ: QuaRot / SpinQuant (Hadamard) | 2 | SpinQuant official repo; torchao prototype `spinquant` | 2024; SpinQuant ICLR 2025 | 1 | M–L | CPU-minutes | B (fusion) / C (W4A4 end-to-end) |
| 12 | BitNet b1.58 ternary QAT | 2 | microsoft/BitNet + bitnet.cpp; HF transformers BitNet | Feb 2024; 2B4T Apr 2025 | 2 | S | CPU-minutes (from scratch, tiny) | B |
| 13 | FP8 / MXFP4 / NVFP4 low-precision formats | 3 | torchao `float8`, `prototype.mx_formats` (BSD-3); TransformerEngine | NVFP4 pretraining Sep 2025 | 1 | M | Fake-quant on CPU; real speed needs Hopper/Blackwell | B |
| 14 | Wanda (+ SparseGPT, N:M) | 2 | locuslab/wanda; torchao `WandaSparsifier`; llm-compressor | Jun 2023 / ICLR 2024 (older) | 2 | S | CPU-minutes | B |
| 15 | Model merging: task arithmetic, TIES, DARE | 2 | mergekit (LGPL-3.0-only), PEFT `merge_utils` (Apache-2.0) | 2022–2024 (older) | 2 | S | CPU-seconds | B |
| 16 | Speculative decoding: draft-verify; EAGLE-3 | 3 | vLLM, SGLang (Apache-2.0); SafeAILab/EAGLE (Apache-2.0 per repo metadata) | EAGLE-3 Mar 2025, NeurIPS 2025 | 2 | M (vanilla) / L (EAGLE-3) | CPU-minutes (vanilla); 1 GPU to train an EAGLE head | B / C |
| 17 | Test-time scaling: self-consistency, best-of-N, s1 budget forcing | 3 | s1 repo (simplescaling) | s1 Jan 2025, EMNLP 2025 | 2 | S | CPU-seconds | A (sequential) / B (batched) |
| 18 | KV-cache quantisation (KIVI) | 2 | jy-yuan/KIVI | Feb 2024 / ICML 2024 (older) | 1 | M | CPU-minutes | B–C |

Dropped or folded in (with reason): PPO with a learned critic (superseded in open recipes by critic-free GRPO/RLOO; TRL 1.19 ships no PPO trainer in either `trl/trainer/` (GRPO, async GRPO, RLOO, DPO, KTO, reward, SFT, distillation) or `trl/experimental/` — [trl 1.19.0 wheel](https://pypi.org/project/trl/1.19.0/)); process reward models (no single dominant public recipe found; not searched in depth — see Gaps); MiniLLM (folded into 6); Medusa (folded into 16); HQQ, SmoothQuant (folded into 9/10); SparseGPT (folded into 14); model soups (folded into 15, uniform averaging is task arithmetic with equal weights); VeRA, DoRA, LoRA-GA (DoRA already ships in NNx; LoRA-GA is now a PEFT init option, folded into 7); GaLore (optimizer-side, ICML 2024; `galore-torch` 1.0 is Apache-2.0 per [PyPI](https://pypi.org/project/galore-torch/1.0/) — left to the optimizer researcher).

#### 1. GRPO / RL with verifiable rewards

- What it is: sample G completions per prompt, score them with a programmatic reward (exact-match answer, unit tests), use the group-normalised reward as the advantage for every token of the completion, and apply a PPO-style clipped importance-ratio loss with an optional KL penalty to a frozen reference; no learned critic.
- Headline: DeepSeek-R1 ("incentivizes reasoning in LLMs through reinforcement learning") was published in Nature 645, 633–638, on 17 Sep 2025, arguing reasoning can be incentivised by pure RL without human-labelled reasoning traces — [Nature (via natureasia/Nature index)](https://www.nature.com/nature-index/article/10.1038/s41586-025-09422-z); [arXiv 2501.12948](https://arxiv.org/abs/2501.12948). A researcher quoted in Nature's coverage said almost all 2025 RL-for-LLM work may have been inspired by R1 — [Scientific American](https://scientificamerican.com/article/secrets-of-chinese-ai-model-deepseek-revealed-in-landmark-paper).
- Adoption: TRL 1.19 `GRPOConfig` defaults to `beta=0.0` (no reference model loaded), `scale_rewards="group"`, `loss_type="dapo"`, and cites DeepSeek-R1's `beta=0.001`; it also supports `num_iterations` (μ), `epsilon`, `epsilon_high`, two-sided clipping (`delta`, INTELLECT-2), TR-DPO reference sync, entropy masks and an entropy bonus — [trl 1.19.0 source, grpo_config.py](https://pypi.org/project/trl/1.19.0/). verl 0.9 registers advantage estimators `gae`, `grpo`, `rloo`, `reinforce_plus_plus`, `reinforce_plus_plus_baseline`, `remax`, `opo`, `gpg`, `grpo_passk`, `gdpo`, `optimal_token_baseline` and policy losses `vanilla` (dual-clip PPO), `gspo`, `sapo`, `cispo`, `clip_cov`, `kl_cov`, `geo_mean`, `dro`, `gpg` — [verl 0.9.0 source, trainer/ppo/core_algos.py](https://pypi.org/project/verl/0.9.0/). OLMo 3's post-training is SFT → DPO → RLVR with an "OlmoRL" infrastructure for long reasoning traces (secondary summaries of the report) — [Olmo 3 report arXiv 2512.13961](https://arxiv.org/abs/2512.13961); [Interconnects](https://interconnects.ai/p/olmo-3-americas-truly-open-reasoning).
- Code / license: TRL (Apache-2.0, [PyPI metadata](https://pypi.org/project/trl/1.19.0/)); verl (Apache-2.0, [PyPI metadata](https://pypi.org/project/verl/0.9.0/)).
- Demo compute: my CPU toy (per-position logits table, vocab 8, length 6, 4 prompts × 8 samples, 40 rollouts × 2 updates) drives the "emit token 3" reward to ≈0.99 for every variant in seconds; a real demo needs an LM that can already solve some prompts (pass@G > 0), e.g. a 0.5B instruct model on 1 GPU (inference).
- Core (shared by methods 1 and 2; from TRL `_compute_loss` and verl `compute_policy_loss_*`):

```python
# GRPO-family policy-gradient core for RL with verifiable rewards (RLVR).
# Follows TRL GRPOTrainer._compute_loss (trl 1.19) and verl core_algos (verl 0.9):
# advantages, clip-higher, GSPO sequence ratio, CISPO, k3 KL, loss aggregation.
import torch


def group_advantages(rewards, group_size, scale="group", estimator="grpo", eps=1e-4):
    """rewards: (N*G,) scalar outcome rewards, G completions per prompt stored contiguously."""
    r = rewards.view(-1, group_size)
    if estimator == "rloo":                          # RLOO: leave-one-out mean baseline
        adv = r - (r.sum(1, keepdim=True) - r) / (group_size - 1)
    else:                                            # GRPO: group-mean baseline
        adv = r - r.mean(1, keepdim=True)
        if scale == "group":                         # GRPO / DAPO divide by group std
            adv = adv / (r.std(1, keepdim=True) + eps)
        elif scale == "batch":                       # REINFORCE++-baseline style whitening
            adv = adv / (r.std() + eps)
        # scale == "none": Dr. GRPO (no std division -> no difficulty bias)
    return adv.reshape(-1)


def dynamic_sampling_keep(rewards, group_size):
    """DAPO dynamic sampling: drop groups whose rewards are all equal (zero advantage)."""
    return (rewards.view(-1, group_size).std(1) > 0).repeat_interleave(group_size)


def overlong_penalty(lengths, max_len, cache_len):
    """DAPO soft overlong punishment added to the task reward."""
    soft = (max_len - cache_len - lengths).float() / cache_len
    return torch.where(lengths <= max_len - cache_len, torch.zeros_like(soft),
                       torch.where(lengths <= max_len, soft, torch.full_like(soft, -1.0)))


def policy_loss(logp, old_logp, adv, mask, *, variant="dapo", eps_low=0.2, eps_high=0.28,
                cispo_max=5.0, ref_logp=None, kl_beta=0.0, max_len=None):
    """logp/old_logp/ref_logp/mask: (B, T) per-token log-probs of the sampled completion
    under the current, behaviour (rollout) and reference policies; adv: (B,)."""
    A = adv.unsqueeze(1)
    log_ratio = logp - old_logp
    if variant == "gspo":                            # sequence-level ratio, token-level grad
        seq = (log_ratio * mask).sum(1) / mask.sum(1).clamp(min=1)
        log_ratio = (logp - logp.detach() + seq.detach().unsqueeze(1)).clamp(max=10.0)
    ratio = torch.exp(log_ratio)
    if variant == "cispo":                           # clip the IS weight, keep every token's grad
        per_tok = -ratio.clamp(max=cispo_max).detach() * A * logp
    else:                                            # PPO clip; DAPO uses eps_high > eps_low
        per_tok = -torch.min(ratio * A, ratio.clamp(1 - eps_low, 1 + eps_high) * A)
    if kl_beta > 0:                                  # k3 estimator of KL(pi || pi_ref)
        d = ref_logp - logp
        per_tok = per_tok + kl_beta * (torch.exp(d) - d - 1)
    m = mask.float()
    if variant in ("grpo", "gspo"):                  # mean over tokens per sequence, then batch
        return ((per_tok * m).sum(1) / m.sum(1).clamp(min=1)).mean()
    if variant == "dr_grpo":                         # constant normaliser: B * max_len
        return (per_tok * m).sum() / (m.size(0) * max_len)
    return (per_tok * m).sum() / m.sum().clamp(min=1)  # dapo / cispo: token-level mean
```

#### 2. GRPO fixes: DAPO, Dr. GRPO, GSPO, CISPO

- DAPO (ByteDance Seed / Tsinghua AIR): Clip-Higher (decoupled `eps_low=0.2`, `eps_high=0.28`), dynamic sampling (drop groups whose accuracy is 0 or 1), token-level policy-gradient loss, overlong reward shaping. Qwen2.5-32B base reaches 50 on AIME 2024 versus 47 for DeepSeek-R1-Zero-Qwen-32B with 50% fewer steps; a naive GRPO run reached 30. Code is built on verl with a released dataset. NeurIPS 2025 poster — [arXiv 2503.14476](https://arxiv.org/abs/2503.14476); [project page](https://dapo-sia.github.io); [NeurIPS 2025](https://neurips.cc/virtual/2025/poster/120129). TRL recommends `epsilon_high=0.28` from DAPO and uses `"dapo"` as its default `loss_type` — [trl 1.19.0 grpo_config.py](https://pypi.org/project/trl/1.19.0/).
- Dr. GRPO (Sea AI Lab et al.): removes GRPO's per-response length normalisation (which inflates the length of wrong answers) and the std normalisation (question-difficulty bias); a minimalist R1-Zero recipe on Qwen2.5-Math-7B reaches 43.3% on AIME 2024; code `sail-sg/understand-r1-zero`, built on the Oat framework — [arXiv 2503.20783](https://arxiv.org/abs/2503.20783); listed at [icml.cc 2025](https://icml.cc/virtual/2025/52393). TRL implements it as `loss_type="dr_grpo"` (normaliser = batch × `max_completion_length`) plus `scale_rewards="none"` — [trl 1.19.0](https://pypi.org/project/trl/1.19.0/).
- GSPO (Qwen, 24 Jul 2025): sequence-likelihood importance ratio (length-normalised) with sequence-level clipping; used for RL of Qwen3 Instruct, Coder and Thinking models; "remarkably higher training efficiency than GRPO" from Qwen3-30B-A3B-Base and more tolerant of precision mismatch (helps MoE RL) — [arXiv 2507.18071](https://arxiv.org/abs/2507.18071); [Qwen blog](https://qwenlm.github.io/blog/gspo). TRL exposes it as `importance_sampling_level="sequence"`; verl as policy loss `gspo` with `seq-mean-token-mean` aggregation — [trl 1.19.0](https://pypi.org/project/trl/1.19.0/), [verl 0.9.0](https://pypi.org/project/verl/0.9.0/).
- CISPO (MiniMax-M1, Jun 2025): clip the (detached) importance weight instead of the update, so every token keeps a gradient; in a Qwen2.5-32B zero-RL study it matched DAPO's AIME 2024 score in about half the steps — [arXiv 2506.13585](https://arxiv.org/abs/2506.13585). TRL `loss_type="cispo"` uses `epsilon_high` as the weight cap, default 5.0 (ScaleRL value) — [trl 1.19.0](https://pypi.org/project/trl/1.19.0/).
- Further 2025–2026 variants present in TRL 1.19 (not scored): SAPO (soft gate, arXiv 2511.20347), LUSPO (2602.05261), VESPO (2602.10693), GDPO multi-reward normalisation (2601.05242), high-entropy-token masking ("Beyond the 80/20 rule", 2506.01939) — [trl 1.19.0 grpo_config.py](https://pypi.org/project/trl/1.19.0/).
- Core: the `variant=` switch, `dynamic_sampling_keep`, `overlong_penalty` and `scale="none"` in the method-1 code above. GSPO's paper-scale clip ranges are tiny (the toy used 3e-4 / 4e-4).

#### 3. DPO loss family (IPO, cDPO, rDPO, RPO, length-normalised, f-DPO)

- What: drop-in replacements for the sigmoid DPO loss on the same four log-probabilities. IPO squares the gap to a margin 1/(2τ) (TRL normalises by completion length, confirmed with the IPO authors); cDPO assumes labels flip with probability ε; rDPO is the unbiased robust variant; RPO adds an NLL term on the chosen response; f-DPO swaps the reverse-KL score for forward KL / JS / α-divergence — [trl 1.19.0 dpo_trainer.py, dpo_config.py](https://pypi.org/project/trl/1.19.0/).
- Adoption: TRL 1.19 `DPOConfig.loss_type` is a list (weighted multi-loss, e.g. MPO) over `sigmoid, hinge, ipo, exo_pair, nca_pair, robust, bco_pair, sppo_hard, aot, aot_unpaired, apo_zero, apo_down, discopop, sft, sigmoid_norm, udpo`; plus `ld_alpha` (LD-DPO), `f_divergence_type`, `use_weighting` (WPO), `precompute_ref_log_probs`, TR-DPO reference sync — [trl 1.19.0](https://pypi.org/project/trl/1.19.0/). OLMo 3 still uses DPO ("delta learning" pairs: chosen from Qwen3-32B, rejected from Qwen3-0.6B) as its preference stage (secondary summaries) — [Interconnects](https://interconnects.ai/p/olmo-3-americas-truly-open-reasoning); [arXiv 2512.13961](https://arxiv.org/abs/2512.13961).
- Demo compute: identical to NNx's existing DPO (two policy + two reference forwards per pair) — CPU-minutes on the docs' 4-layer, d=128 LM.
- Core (methods 3–5; formulas from TRL `DPOTrainer`, experimental `CPOTrainer` and `ORPOTrainer`):

```python
# Offline preference losses on top of the (B,) summed response log-probs NNx's DPO step
# already computes. Formulas follow TRL 1.19 DPOTrainer (sigmoid/ipo/hinge/robust/
# sigmoid_norm), TRL experimental CPOTrainer (cDPO label smoothing, SimPO) and ORPOTrainer.
import torch
import torch.nn.functional as F


def log1mexp(x):                                     # log(1 - exp(x)) for x < 0
    return torch.log(-torch.expm1(x.clamp(max=-1e-7)))


def preference_loss(pc, pr, rc=None, rr=None, *, loss_type="dpo", beta=0.1, eps=0.0,
                    len_c=None, len_r=None, gamma=0.5, nll_c=None, alpha=0.0):
    """pc/pr: policy log p(y_w|x), log p(y_l|x) summed over response tokens, (B,).
    rc/rr: same under the frozen reference. len_c/len_r: response token counts.
    nll_c: mean token NLL of the chosen response (for RPO / ORPO / CPO terms)."""
    if loss_type in ("dpo", "cdpo", "robust", "ipo", "hinge", "dpo_norm"):
        cl, rl = pc - rc, pr - rr                    # implicit-reward log-ratios
        if loss_type in ("ipo", "dpo_norm"):         # per-token average (TRL ipo / sigmoid_norm)
            cl, rl = cl / len_c, rl / len_r
        h = beta * (cl - rl)
        if loss_type in ("dpo", "dpo_norm"):
            loss = -F.logsigmoid(h)
        elif loss_type == "cdpo":                    # conservative DPO: labels flipped w.p. eps
            loss = -(1 - eps) * F.logsigmoid(h) - eps * F.logsigmoid(-h)
        elif loss_type == "robust":                  # rDPO: unbiased under label noise eps
            loss = (-(1 - eps) * F.logsigmoid(h) + eps * F.logsigmoid(-h)) / (1 - 2 * eps)
        elif loss_type == "ipo":                     # squared loss to margin 1/(2*tau), tau=beta
            loss = ((cl - rl) - 1 / (2 * beta)) ** 2
        else:                                        # hinge (SLiC-style)
            loss = torch.relu(1 - h)
    elif loss_type == "simpo":                       # reference-free, length-normalised, margin
        loss = -F.logsigmoid(beta * (pc / len_c - pr / len_r) - gamma)
    elif loss_type == "orpo":                        # odds ratio on average token log-probs
        ac, ar = pc / len_c, pr / len_r
        log_odds = (ac - ar) - (log1mexp(ac) - log1mexp(ar))
        return nll_c.mean() - beta * F.logsigmoid(log_odds).mean()   # beta = lambda
    else:
        raise ValueError(loss_type)
    if alpha and nll_c is not None:                  # RPO / CPO: add chosen-NLL term
        loss = loss + alpha * nll_c
    return loss.mean()


def kto_loss(logp, ref_logp, desirable, kl_logp, kl_ref_logp, beta=0.1, w_d=1.0, w_u=1.0):
    """KTO on unpaired data. logp/ref_logp: (B,) summed response log-probs; desirable: (B,) bool.
    kl_*: log-probs of mismatched (prompt_i, completion_{i+1}) pairs -> batch reference point."""
    z0 = (kl_logp - kl_ref_logp).mean().detach().clamp(min=0)
    lr = logp - ref_logp
    loss = torch.where(desirable, w_d * (1 - torch.sigmoid(beta * (lr - z0))),
                       w_u * (1 - torch.sigmoid(beta * (z0 - lr))))
    return loss.mean()
```

#### 4. Reference-free preference optimisation: SimPO and ORPO

- SimPO (Princeton, NeurIPS 2024): reward = (β/|y|)·log π(y|x), no reference model, target margin γ; Gemma-2-9B-it-SimPO reported 72.4% length-controlled AlpacaEval 2 and 59.1% Arena-Hard (v3 of the paper) — [arXiv 2405.14734](https://arxiv.org/abs/2405.14734). TRL implements it as `CPOTrainer(loss_type="simpo")` with logits shifted by γ/β, under `trl.experimental` in 1.19 — [trl 1.19.0 experimental/cpo](https://pypi.org/project/trl/1.19.0/).
- ORPO (2024): SFT NLL on the chosen response minus λ·log σ(log-odds ratio) of average token log-probs, again reference-free; TRL 1.19 keeps it under `trl.experimental.orpo` (`average_log_prob=True`, `loss = nll - mean(beta * logsigmoid(log_odds))`) — [trl 1.19.0](https://pypi.org/project/trl/1.19.0/).
- Both halve the forward passes of DPO (no reference). Core: `loss_type="simpo"` / `"orpo"` in the method-3 code.

#### 5. KTO

- What: Kahneman–Tversky prospect-theory utility on unpaired (x, y, desirable?) data, with a batch-level reference point estimated from mismatched (prompt, completion) pairs and clamped at 0; claims to match or beat DPO from 1B to 30B and to tolerate extreme imbalance (matching DPO with up to 90% fewer desirable examples) — [arXiv 2402.01306](https://arxiv.org/abs/2402.01306).
- Adoption: `KTOTrainer` is in TRL 1.19's main `trl/trainer/` (not experimental); its collator builds `KL_completion_ids` by cycling completions by +1 in the batch, and the loss is `1 - sigmoid(beta*(logratio - kl))` for desirable and `1 - sigmoid(beta*(kl - logratio))` for undesirable, with `desirable_weight` / `undesirable_weight` — [trl 1.19.0 kto_trainer.py](https://pypi.org/project/trl/1.19.0/).
- Core: `kto_loss` in the method-3 code.

#### 6. On-policy distillation (Thinking Machines / Qwen3; GKD; MiniLLM)

- What: the student samples its own continuation; the teacher scores each sampled token; the student minimises per-token reverse KL to the teacher on its own trajectories ("unhackable", mode-seeking), giving dense per-token reward at RL-like on-policy-ness — [Thinking Machines blog](https://www.thinkingmachines.ai/blog/on-policy-distillation/) (content via search summary).
- Headline: Qwen3 technical report Table 21 (Qwen3-8B, same off-policy-distilled start): RL 67.6 / 55.5 on AIME'24 / AIME'25 for 17,920 GPU-hours versus on-policy distillation 74.4 / 65.5 for 1,800 GPU-hours (~1/10) — [Qwen3 report arXiv 2505.09388](https://arxiv.org/pdf/2505.09388). Thinking Machines reports replicating Qwen3's reasoning results with on-policy distillation via its Tinker API at a fraction of RL cost; a secondary summary says their replication reached about 70% rather than 74.4% — [TML blog](https://www.thinkingmachines.ai/blog/on-policy-distillation/); [rl-llm-wiki summary](https://huggingface.co/datasets/rl-llm-wiki/knowledge-base/discussions/450). Follow-ups in 2026 (e.g. Lightning OPD, 69.9% AIME 2024 in 30 GPU-hours, per search snippet) — [arXiv 2602.15260](https://arxiv.org/pdf/2602.15260).
- Adoption: TRL 1.19 promotes `DistillationTrainer` to the main package: the student generates on-policy (optionally with vLLM) and matches the teacher under a generalized JSD (`beta=0` forward KL, `0.5` JSD, `1.0` reverse KL — default 1.0) — [trl 1.19.0 distillation_trainer.py, distillation_config.py](https://pypi.org/project/trl/1.19.0/). TRL experimental also carries GKD, GOLD (cross-tokenizer), importance-weighted OPD, async/server distillation, self-distillation (SDFT/SDPO) — [trl 1.19.0 experimental/](https://pypi.org/project/trl/1.19.0/).
- Demo compute: my CPU toy (16-way categorical) cut reverse KL to the teacher from 1.159 to 0.001 in 300 sampled steps; an LM demo needs a teacher and student sharing a tokenizer (e.g. two NNx TransformerNN sizes, or Qwen-0.5B ← 1.5B on 1 GPU).
- Core ((a) faithful to the TML blog description, Tinker cookbook source not inspected; (b) TRL GKD `generalized_jsd_loss`):

```python
# On-policy distillation. (a) Thinking Machines / Qwen3 recipe as described in the TML blog:
# the student samples, the teacher scores the *sampled* tokens, and the per-token negative
# reverse KL is the advantage of an importance-sampled policy-gradient step (discount 0).
# (b) GKD generalized JSD over the full vocabulary, copied in substance from TRL
# GKDTrainer.generalized_jsd_loss (beta=0 forward KL, beta=1 reverse KL).
import torch
import torch.nn.functional as F


def opd_sampled_reverse_kl_loss(student_logits, teacher_logits, tokens, mask, old_logp=None):
    """student_logits/teacher_logits: (B, T, V) at the positions that predict `tokens`
    (B, T), which the student sampled. old_logp: sampler log-probs (B, T) if the batch
    is reused off-policy; None for the strictly on-policy case."""
    s_logp = student_logits.log_softmax(-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    with torch.no_grad():
        t_logp = teacher_logits.log_softmax(-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
        adv = -(s_logp - t_logp)                     # per-token -(log pi_s - log pi_t)
    old = s_logp.detach() if old_logp is None else old_logp
    ratio = torch.exp(s_logp - old)                  # == 1 on-policy, gradient = grad log pi_s
    m = mask.float()
    return -(ratio * adv * m).sum() / m.sum().clamp(min=1)


def generalized_jsd_loss(student_logits, teacher_logits, mask, beta=0.5, temperature=1.0):
    s = F.log_softmax(student_logits / temperature, -1)
    t = F.log_softmax(teacher_logits / temperature, -1)
    if beta == 0:                                    # forward KL(teacher || student)
        jsd = F.kl_div(s, t, reduction="none", log_target=True)
    elif beta == 1:                                  # reverse KL(student || teacher)
        jsd = F.kl_div(t, s, reduction="none", log_target=True)
    else:
        b = torch.tensor(beta, dtype=s.dtype)
        mix = torch.logsumexp(torch.stack([s + torch.log1p(-b), t + torch.log(b)]), 0)
        jsd = b * F.kl_div(mix, t, reduction="none", log_target=True) + \
            (1 - b) * F.kl_div(mix, s, reduction="none", log_target=True)
    return jsd.sum(-1)[mask.bool()].mean()           # sum over vocab, mean over valid tokens
```

#### 7. LoRA recipe upgrades: rsLoRA, PiSSA, LoRA+, "LoRA without regret"

- "LoRA Without Regret" (Thinking Machines, 2025): LoRA performs equivalently to full fine-tuning for RL even at small ranks (down to rank 1); for SFT on Tülu 3, high-rank LoRA reaches about the same minimum loss and its optimal LR is ~10× the full-FT LR; optimal LR varies less than 2× between rank 4 and 512; apply LoRA to all layers (including MLP) — [TML blog](https://thinkingmachines.ai/blog/lora/); [TRL "LoRA without regret" guide](https://huggingface.co/docs/trl/main/en/lora_without_regret).
- PEFT 0.22 `LoraConfig`: `use_rslora` (scaling α/√r), `use_dora`, `init_lora_weights` ∈ {gaussian, eva, olora, pissa, pissa_niter_k, corda, astra, loftq, orthogonal, mica, nora}, a `lora_ga_init` path, `use_qalora`, aLoRA, Arrow routing; `create_loraplus_optimizer` puts `lora_B` (and 1-D params) in a group with `lr * loraplus_lr_ratio` — [peft 0.22.0 tuners/lora/config.py, layer.py, optimizers/loraplus.py](https://pypi.org/project/peft/0.22.0/). PiSSA's factors are A = √S_r·Vh_r, B = U_r·√S_r (with S divided by the scaling) and the base becomes the residual — [peft 0.22.0 utils/loftq_utils.py](https://pypi.org/project/peft/0.22.0/).
- Demo: PiSSA init preserved the layer output exactly (allclose 1e-4) in my test; seconds on CPU.
- Core (PEFT-faithful; same parametrisation as `nnx.peft.LoRALinear`):

```python
# LoRA recipe upgrades on a plain LoRA layer (same parametrisation as nnx.peft.LoRALinear:
# y = W x + scaling * B(A(x)), A: (r, in), B: (out, r)).
# PiSSA init follows PEFT 0.22 peft.utils.loftq_utils._pissa_decomposition;
# rsLoRA scaling = alpha / sqrt(r) (PEFT use_rslora); LoRA+ = larger LR on B
# (PEFT peft.optimizers.create_loraplus_optimizer).
import math
import torch
from torch import nn


class LoRA(nn.Module):
    def __init__(self, base: nn.Linear, r=8, alpha=16.0, rslora=False, init="default"):
        super().__init__()
        self.base, self.r = base, r
        for p in base.parameters():
            p.requires_grad_(False)
        self.scaling = alpha / math.sqrt(r) if rslora else alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        if init == "pissa":
            self.pissa_init_()

    @torch.no_grad()
    def pissa_init_(self):
        """Adapter <- top-r singular triplets of W; base <- residual. Output is unchanged."""
        W = self.base.weight.float()
        U, S, Vh = torch.linalg.svd(W, full_matrices=False)
        Sr = S[: self.r] / self.scaling
        self.lora_A.copy_(torch.diag(Sr.sqrt()) @ Vh[: self.r])
        self.lora_B.copy_(U[:, : self.r] @ torch.diag(Sr.sqrt()))
        resid = W - self.scaling * self.lora_B @ self.lora_A
        self.base.weight.copy_(resid.to(self.base.weight.dtype))

    def forward(self, x):
        return self.base(x) + self.scaling * (x @ self.lora_A.T) @ self.lora_B.T


def loraplus_param_groups(model: nn.Module, lr: float, ratio: float = 16.0, wd: float = 0.0):
    """LoRA+: lr_B = ratio * lr_A."""
    a = [p for n, p in model.named_parameters() if p.requires_grad and "lora_B" not in n]
    b = [p for n, p in model.named_parameters() if p.requires_grad and "lora_B" in n]
    return [{"params": a, "lr": lr, "weight_decay": wd},
            {"params": b, "lr": lr * ratio, "weight_decay": wd}]
```

#### 8. QLoRA / NF4 frozen base

- What: store the frozen base in 4-bit NormalFloat (block absmax, 64-element blocks, double-quantised scalers), dequantise per forward, train a LoRA in higher precision. Older (2023) but still the default single-GPU recipe; bitsandbytes 0.50.2 is MIT — [PyPI](https://pypi.org/project/bitsandbytes/0.50.2/); torchao 0.18 ships `NF4Tensor` / `to_nf4(tensor, block_size=64, scaler_block_size=256)` with the 16-level codebook used below — [torchao 0.18.0 quantization/quantize_/workflows/nf4/nf4_tensor.py](https://pypi.org/project/torchao/0.18.0/). PEFT supports `use_qalora` (group-pooled QA-LoRA) — [peft 0.22.0](https://pypi.org/project/peft/0.22.0/).
- Demo: NF4 relative weight error 0.092 and layer-output error 0.085 on random weights in my test.
- Core:

```python
# QLoRA NF4 storage of a frozen base weight: block-wise absmax (block 64) + nearest of 16
# NormalFloat levels. Codebook copied from torchao 0.18 NF4Tensor.from_tensor (4-decimal
# rounding of the bitsandbytes table). Double quantisation of the absmax scalers
# (torchao scaler_block_size=256) is omitted here for brevity.
import torch

NF4 = torch.tensor([-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0,
                    0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0])


def nf4_quantize(w, block=64):
    flat = w.reshape(-1, block).float()
    absmax = flat.abs().amax(1, keepdim=True).clamp(min=1e-12)
    codes = ((flat / absmax).unsqueeze(-1) - NF4).abs().argmin(-1).to(torch.uint8)
    return codes, absmax                             # 4-bit codes (pack 2/byte) + scales


def nf4_dequantize(codes, absmax, shape, dtype=torch.bfloat16):
    return (NF4[codes.long()] * absmax).reshape(shape).to(dtype)


class NF4LoRALinear(torch.nn.Module):
    """QLoRA layer: frozen NF4 base, dequantised per forward, plus bf16/fp32 LoRA."""
    def __init__(self, linear, r=8, alpha=16.0):
        super().__init__()
        self.shape = linear.weight.shape
        codes, absmax = nf4_quantize(linear.weight.detach())
        self.register_buffer("codes", codes)
        self.register_buffer("absmax", absmax)
        self.bias = linear.bias
        self.scaling = alpha / r
        self.lora_A = torch.nn.Parameter(torch.randn(r, self.shape[1]) / self.shape[1] ** 0.5)
        self.lora_B = torch.nn.Parameter(torch.zeros(self.shape[0], r))

    def forward(self, x):
        w = nf4_dequantize(self.codes, self.absmax, self.shape, x.dtype)
        y = torch.nn.functional.linear(x, w, self.bias)
        return y + self.scaling * (x @ self.lora_A.T) @ self.lora_B.T
```

#### 9. GPTQ

- What: quantise columns one by one and push each column's rounding error onto the not-yet-quantised columns through the Cholesky factor of the inverse input Hessian (H = 2XᵀX from calibration data), with lazy block updates. Older (2022) but the most widely used weight-only PTQ.
- Adoption: GPTQModel 7.14.0 (Apache-2.0) and llm-compressor 0.15.0 (Apache-2.0) — [PyPI gptqmodel](https://pypi.org/project/gptqmodel/7.14.0/), [PyPI llmcompressor](https://pypi.org/project/llmcompressor/0.15.0/). torchao 0.18 has a prototype GPTQ (`percdamp=0.01`, dead-column handling, `cholesky → cholesky_inverse → cholesky(upper)`) that asserts `device.type == "cuda"` — [torchao 0.18.0 prototype/gptq/api.py](https://pypi.org/project/torchao/0.18.0/).
- Demo: in my test (256-in × 128-out layer, 2,048 correlated calibration rows, 3-bit, group 128) GPTQ output MSE was 69.9 vs 132.5 for round-to-nearest; ~10 s on this slow 4-thread CPU.
- Core (faithful to the official IST-DASLab/gptq loop and torchao's Hessian preparation):

```python
# GPTQ (Frantar et al., ICLR 2023): column-by-column weight quantisation with second-order
# error feedback through the inverse Hessian H = 2 X^T X of the layer inputs. Structure
# (dead columns, percdamp, Cholesky of H^-1, lazy block updates) follows the official
# IST-DASLab/gptq repo and torchao 0.18 prototype/gptq/api.py (which is CUDA-only).
import torch


def _qparams(w, maxq):                               # asymmetric min-max per output row
    lo, hi = w.amin(1).clamp(max=0), w.amax(1).clamp(min=0)
    scale = ((hi - lo) / maxq).clamp(min=1e-8)
    return scale, torch.round(-lo / scale)


def _q(w, scale, zero, maxq):
    return (torch.clamp(torch.round(w / scale) + zero, 0, maxq) - zero) * scale


@torch.no_grad()
def gptq_quantize(W, X, bits=4, group_size=128, blocksize=128, percdamp=0.01):
    """W: (out, in) weight; X: (n_tokens, in) calibration inputs. Returns dequantised Q."""
    W = W.clone().float()
    n = W.shape[1]
    maxq = 2 ** bits - 1
    H = 2 * X.T.float() @ X.float() / X.shape[0]
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += percdamp * torch.diag(H).mean() * torch.eye(n)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    Q = torch.zeros_like(W)
    for i1 in range(0, n, blocksize):
        i2 = min(i1 + blocksize, n)
        W1, Hinv1 = W[:, i1:i2].clone(), Hinv[i1:i2, i1:i2]
        Err1 = torch.zeros_like(W1)
        for i in range(i2 - i1):
            col = i1 + i
            if col % group_size == 0:                    # fresh params per group, read from
                scale, zero = _qparams(W[:, col:col + group_size], maxq)  # W as in official code
            w = W1[:, i]
            q = _q(w, scale, zero, maxq)
            Q[:, col] = q
            err = (w - q) / Hinv1[i, i]
            W1[:, i:] -= err.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)  # feedback in block
            Err1[:, i] = err
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]                       # lazy update, later blocks
    return Q


def rtn_quantize(W, bits=4, group_size=128):          # round-to-nearest baseline
    maxq, out = 2 ** bits - 1, torch.empty_like(W)
    for c in range(0, W.shape[1], group_size):
        s, z = _qparams(W[:, c:c + group_size], maxq)
        out[:, c:c + group_size] = _q(W[:, c:c + group_size], s.unsqueeze(1), z.unsqueeze(1), maxq)
    return out
```

#### 10. AWQ (activation-aware weight quantisation)

- What: about 1% of weight channels are salient by activation magnitude; instead of mixed precision, scale those input channels by s = mean|x|^α (α grid-searched on calibration data to minimise output error) before uniform low-bit quantisation and fold 1/s into the previous op. MLSys 2024 Best Paper; TinyChat >3× over HF FP16 — [arXiv 2306.00978](https://arxiv.org/abs/2306.00978); [MIT Han Lab](https://hanlab.mit.edu/projects/awq).
- Adoption: AutoAWQ 0.2.9 (MIT) — [PyPI](https://pypi.org/project/autoawq/0.2.9/); llm-compressor; torchao 0.18 `prototype/awq/core.py` (the same `x_max.pow(ratio)…/(max*min).sqrt()` search) — [torchao 0.18.0](https://pypi.org/project/torchao/0.18.0/).
- Demo: with four 30× outlier input channels, 3-bit AWQ output MSE 0.144 vs 0.473 for RTN in my test.
- Core:

```python
# AWQ (Lin et al., MLSys 2024): protect salient input channels by scaling them up before
# weight-only quantisation; s = mean|x|^alpha, alpha grid-searched to minimise output MSE.
# Mirrors torchao 0.18 prototype/awq/core.py calculate_qparams and llm-awq auto_scale.
import torch


def fake_quant_groups(W, bits=4, group_size=128):    # asymmetric per-group RTN
    out_f, in_f = W.shape
    g = W.reshape(out_f, in_f // group_size, group_size)
    lo, hi = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    maxq = 2 ** bits - 1
    scale = ((hi - lo) / maxq).clamp(min=1e-8)
    zero = torch.round(-lo / scale)
    q = (torch.clamp(torch.round(g / scale) + zero, 0, maxq) - zero) * scale
    return q.reshape(out_f, in_f)


@torch.no_grad()
def awq_search_scales(W, X, bits=4, group_size=128, n_grid=20):
    """W: (out, in); X: (n_tokens, in) calibration activations entering this Linear.
    Returns per-input-channel scales s: deploy W' = Q(W * s) and feed x / s (fold 1/s into
    the preceding RMSNorm/LayerNorm weight or previous Linear rows)."""
    x_mean = X.abs().mean(0)                          # get_act_scale
    y_ref = X @ W.T
    best, best_s = float("inf"), torch.ones_like(x_mean)
    for k in range(n_grid):
        s = x_mean.pow(k / n_grid).clamp(min=1e-4)
        s = s / (s.max() * s.min()).sqrt()
        w_q = fake_quant_groups(W * s, bits, group_size)
        err = ((X / s) @ w_q.T - y_ref).pow(2).mean().item()
        if err < best:
            best, best_s = err, s
    return best_s
```

#### 11. Rotation-based quantisation: QuaRot / SpinQuant

- What: fold RMSNorm scales into the following linears, then rotate the residual stream by an orthogonal (random Hadamard or learned) matrix; the network function is unchanged but activation outliers are spread out, enabling W4A4/KV4. SpinQuant learns the rotations with Cayley SGD and notes random rotations can swing accuracy by up to 13 points; ICLR 2025 — [arXiv 2405.16406](https://arxiv.org/abs/2405.16406); [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/e5b1c0d4866f72393c522c8a00eed4eb-Abstract-Conference.html). Meta shipped SpinQuant-quantised Llama 3.2 1B/3B alongside QAT+LoRA versions — [Meta AI blog](https://ai.meta.com/blog/meta-llama-quantized-lightweight-models/). torchao 0.18 has `prototype/spinquant` — [torchao 0.18.0](https://pypi.org/project/torchao/0.18.0/). NVIDIA's NVFP4 recipe uses random Hadamard transforms on weight-gradient GEMM inputs — [arXiv 2509.25149](https://arxiv.org/abs/2509.25149).
- Demo: my test folded RMSNorm, rotated embeddings/readers/writers of a residual block (outputs identical to 1e-3) and cut per-token int4 error of the residual activations from 0.19 to 0.07.
- Core (function-preserving residual rotation; online Hadamards inside attention/FFN and Cayley optimisation omitted):

```python
# Rotation-based outlier removal (QuaRot, NeurIPS 2024; SpinQuant learns the rotation,
# ICLR 2025). Computational invariance: with RMSNorm scales folded into the next Linear,
# an orthogonal Q on the residual stream leaves the network function unchanged while
# spreading activation outliers across channels, which makes 4-bit W/A/KV quantisation work.
import torch


def random_hadamard(n, seed=0):
    """Orthogonal (H_n * diag(+-1)) / sqrt(n); n must be a power of two (Sylvester)."""
    H = torch.ones(1, 1)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    g = torch.Generator().manual_seed(seed)
    signs = torch.randint(0, 2, (n,), generator=g).float() * 2 - 1
    return H * signs / n ** 0.5


@torch.no_grad()
def fold_rmsnorm_(norm_weight, readers):
    """RMSNorm(x)*g feeding Linear W  ==  RMSNorm(x) feeding W*diag(g)."""
    for lin in readers:
        lin.weight.mul_(norm_weight.unsqueeze(0))
    norm_weight.fill_(1.0)


@torch.no_grad()
def rotate_residual_(Q, readers=(), writers=(), embeddings=()):
    """readers consume the residual stream (q/k/v/up/gate, lm_head): W <- W Q.
    writers produce it (o_proj, down_proj): W <- Q^T W (bias b <- Q^T b).
    embeddings: rows are residual vectors: E <- E Q."""
    for lin in readers:
        lin.weight.copy_(lin.weight @ Q)
    for lin in writers:
        lin.weight.copy_(Q.T @ lin.weight)
        if lin.bias is not None:
            lin.bias.copy_(Q.T @ lin.bias)
    for emb in embeddings:
        emb.weight.copy_(emb.weight @ Q)
```

#### 12. BitNet b1.58 (ternary weights, trained from scratch)

- What: every linear uses absmean ternary weights {−1, 0, +1} and per-token absmax int8 activations with a straight-through estimator; BitNet b1.58 2B4T is a 2B model trained on 4T tokens (pre-training, SFT, DPO), squared-ReLU FFN, subln; weights released as packed 1.58-bit, bf16 master and GGUF for bitnet.cpp, and the speed benefits need bitnet.cpp kernels — [arXiv 2504.12285](https://arxiv.org/abs/2504.12285); [HF model card](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T); [transformers BitNet docs](https://huggingface.co/docs/transformers/model_doc/bitnet).
- Demo: my BitLinear trains a toy regression (MSE 10.3 → 2.0 in 200 steps, ternary-limited) on CPU.
- Core (faithful to Microsoft's "Training Tips, Code and FAQ" reference code as I recall it; that PDF was not re-fetched):

```python
# BitNet b1.58 BitLinear (ternary weights, 8-bit activations) trained from scratch with a
# straight-through estimator. Follows Microsoft's "The Era of 1-bit LLMs: Training Tips,
# Code and FAQ" reference code and the b1.58 2B4T report (absmean weights, per-token absmax
# int8 activations, SubLN/RMSNorm before the quantised matmul).
import torch
import torch.nn.functional as F
from torch import nn


def activation_quant(x):                             # per-token absmax -> int8 grid
    scale = 127.0 / x.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-5)
    return (x * scale).round().clamp(-128, 127) / scale


def weight_quant(w):                                 # per-tensor absmean -> {-1, 0, +1}
    scale = 1.0 / w.abs().mean().clamp(min=1e-5)
    return (w * scale).round().clamp(-1, 1) / scale


class BitLinear(nn.Linear):
    def __init__(self, in_features, out_features, bias=False, eps=1e-6):
        super().__init__(in_features, out_features, bias=bias)
        self.norm = nn.RMSNorm(in_features, eps=eps)

    def forward(self, x):
        x = self.norm(x)
        x_q = x + (activation_quant(x) - x).detach()          # STE: forward quantised,
        w_q = self.weight + (weight_quant(self.weight) - self.weight).detach()  # backward id
        return F.linear(x_q, w_q, self.bias)


def swap_to_bitlinear_(module: nn.Module, skip=("lm_head",)):
    """Replace every nn.Linear (except names in `skip`) by a BitLinear with copied weights."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and name not in skip:
            bl = BitLinear(child.in_features, child.out_features, bias=child.bias is not None)
            bl.weight.data.copy_(child.weight.data)
            if child.bias is not None:
                bl.bias.data.copy_(child.bias.data)
            setattr(module, name, bl)
        else:
            swap_to_bitlinear_(child, skip)
```

#### 13. FP8 / MXFP4 / NVFP4 low-precision training and inference

- What: block-scaled floating formats. MXFP4 = E2M1 elements, 32-element blocks, power-of-two scale; NVFP4 = E2M1, 16-element blocks, FP8 E4M3 block scale plus FP32 tensor scale. NVIDIA trained a 12B hybrid Mamba-Transformer on 10T tokens in NVFP4 with loss/accuracy close to FP8 (random Hadamard on WGRAD inputs, 2D weight scaling, stochastic rounding on gradients, some layers in higher precision); MXFP4 needed ~36% more tokens to match NVFP4 in an 8B/1T experiment; NVIDIA still calls NVFP4 training research-phase — [arXiv 2509.25149](https://arxiv.org/abs/2509.25149); [NVIDIA blog](https://developer.nvidia.com/blog/nvfp4-trains-with-precision-of-16-bit-and-speed-and-efficiency-of-4-bit).
- Adoption: torchao 0.18 ships `Float8LinearConfig` / `convert_to_float8_training`, `Float8DynamicActivationFloat8WeightConfig`, `prototype.mx_formats` with `MXDynamicActivationMXWeightConfig`, `NVFP4DynamicActivationNVFP4WeightConfig`, `NVFP4WeightOnlyConfig`, plus prototype blockwise-FP8 and MoE training — [torchao 0.18.0](https://pypi.org/project/torchao/0.18.0/). License: BSD 3-clause text in the wheel's LICENSE.
- Demo: fake-quant simulation runs on CPU (relative error on Gaussian data: MXFP4 0.115, NVFP4 0.095 in my test); real throughput needs Hopper (FP8) or Blackwell (MX/NVFP4) GPUs.
- Core (simulation; faithful to the format descriptions, not checked against TransformerEngine source):

```python
# Block-scaled 4-bit float fake quantisation (simulation on any device).
# MXFP4 (OCP MX v1.0): FP4 E2M1 elements, 32-element blocks, power-of-two E8M0 scale.
# NVFP4 (NVIDIA, arXiv 2509.25149): 16-element blocks, FP8 E4M3 block scale and an FP32
# per-tensor scale. Real kernels: torchao.prototype.mx_formats (Blackwell GPUs).
import torch

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def round_e2m1(x, stochastic=False):
    """Round |x| (already scaled to <= 6) to the E2M1 grid; optional stochastic rounding
    (the NVFP4 recipe uses it for gradients only)."""
    mag = x.abs().clamp(max=6.0)
    hi_idx = torch.searchsorted(E2M1, mag.contiguous()).clamp(max=7)
    lo_idx = (hi_idx - 1).clamp(min=0)
    lo, hi = E2M1[lo_idx], E2M1[hi_idx]
    frac = (mag - lo) / (hi - lo).clamp(min=1e-12)
    up = torch.rand_like(mag) < frac if stochastic else frac > 0.5   # ties -> down (approx RNE)
    return torch.where(up, hi, lo) * x.sign()


def mxfp4_fake_quant(x, block=32):
    xb = x.reshape(-1, block)
    amax = xb.abs().amax(-1, keepdim=True).clamp(min=2.0 ** -126)
    scale = torch.pow(2.0, torch.floor(torch.log2(amax)) - 2)      # emax(E2M1) = 2
    return (round_e2m1(xb / scale) * scale).reshape(x.shape)


def nvfp4_fake_quant(x, block=16, stochastic=False):
    xb = x.reshape(-1, block).float()
    g = 448.0 * 6.0 / x.abs().max().clamp(min=1e-12)               # FP32 per-tensor encode
    s_blk = (xb.abs().amax(-1, keepdim=True) / 6.0 * g)            # block decode scale ...
    s_blk = s_blk.to(torch.float8_e4m3fn).float()                  # ... stored as E4M3
    scale = (s_blk / g).clamp(min=1e-12)
    return (round_e2m1(xb / scale, stochastic) * scale).reshape(x.shape).to(x.dtype)
```

#### 14. Wanda (with SparseGPT and N:M)

- What: score = |W_ij|·‖X_j‖₂ from one calibration pass, compared within each output row, no weight update; outperforms magnitude pruning by a large margin and competes with SparseGPT (which needs a Hessian-based weight update) at lower cost — [arXiv 2306.11695](https://arxiv.org/abs/2306.11695); [ICLR 2024](https://iclr.cc/virtual/2024/poster/18687).
- Adoption: torchao 0.18 `torchao.sparsity.wanda.WandaSparsifier` (metric `|W| * activation_norm_per_channel`) — [torchao 0.18.0 sparsity/wanda.py](https://pypi.org/project/torchao/0.18.0/); llm-compressor (Apache-2.0).
- Demo: 50% sparsity with three outlier input channels — Wanda output MSE 0.049 vs 0.814 for per-row magnitude pruning in my test; the 2:4 variant produced exact 2-of-4 masks.
- Core (mirrors locuslab/wanda `prune_wanda`):

```python
# Wanda (Sun et al., ICLR 2024): prune by |W_ij| * ||X_j||_2, compared within each output
# row, from one calibration pass, no weight update. Mirrors locuslab/wanda prune_wanda
# (scaler_row = running mean of ||x_j||^2; per-row sort; N:M variant via topk in groups).
import torch
from torch import nn


class InputNormStat:
    """Forward hook accumulating the mean squared L2 norm of each input feature."""
    def __init__(self, linear: nn.Linear):
        self.sq, self.n = torch.zeros(linear.in_features), 0
        self.h = linear.register_forward_hook(self)

    def __call__(self, mod, inp, out):
        x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
        b = inp[0].shape[0]
        self.sq = self.sq * self.n / (self.n + b) + x.pow(2).sum(0) / (self.n + b)
        self.n += b


@torch.no_grad()
def wanda_prune_(linear: nn.Linear, scaler_row, sparsity=0.5, n_m=None):
    W = linear.weight
    score = W.abs() * scaler_row.sqrt().unsqueeze(0)
    mask = torch.zeros_like(W, dtype=torch.bool)                 # True = prune
    if n_m is not None:                                          # e.g. (2, 4) -> 2:4
        n, m = n_m
        for c in range(0, W.shape[1], m):
            idx = torch.topk(score[:, c:c + m], n, dim=1, largest=False).indices
            mask.scatter_(1, c + idx, True)
    else:
        k = int(W.shape[1] * sparsity)
        idx = torch.sort(score, dim=-1, stable=True).indices[:, :k]
        mask.scatter_(1, idx, True)
    W[mask] = 0
    return mask
```

#### 15. Model merging: task arithmetic, TIES, DARE

- What: operate on task vectors τ = θ_ft − θ_base: weighted sum (task arithmetic), TIES (trim to top-k magnitude, elect a sign per parameter, average only agreeing entries), DARE (random drop with 1/p rescale, optionally followed by TIES sign election).
- Adoption: MergeKit merges frequently placed at or near the top of the (now retired) Open LLM Leaderboard and the toolkit "facilitated the merging of thousands of models"; TIES is described as the most popular community method — [MergeKit paper](https://arxiv.org/html/2403.13257v3); [HF blog](https://huggingface.co/blog/mlabonne/merge-models). mergekit 0.1.5 is LGPL-3.0-only — [PyPI](https://pypi.org/project/mergekit/0.1.5/). PEFT 0.22 `merge_utils` implements `task_arithmetic`, `magnitude_prune`, `ties`, `dare_linear`, `dare_ties` — [peft 0.22.0](https://pypi.org/project/peft/0.22.0/).
- Demo: CPU-seconds; TIES of three identical fine-tunes with weight 1 returns that fine-tune exactly (test).
- Core (same math as PEFT `merge_utils`; note PEFT applies weights before the disjoint mean, so TIES weights of 1/n shrink the result by n):

```python
# Model merging on task vectors tau_t = theta_t - theta_base (state-dict level).
# Task arithmetic (Ilharco et al., ICLR 2023), TIES (Yadav et al., NeurIPS 2023),
# DARE (Yu et al., ICML 2024). Same math as PEFT 0.22 peft/utils/merge_utils.py.
import torch


def _trim_topk(t, density):                         # TIES "trim": keep top-k |values|
    k = int(density * t.numel())
    mask = torch.zeros(t.numel(), dtype=t.dtype)
    mask[t.abs().reshape(-1).topk(k).indices] = 1
    return t * mask.reshape(t.shape)


def _dare(t, density, generator=None):              # DARE: random drop + rescale 1/p
    keep = torch.bernoulli(torch.full_like(t, density), generator=generator)
    return t * keep / density


def merge_tensor(base, finetuned, weights, method="ties", density=0.5, generator=None):
    taus = [ft - base for ft in finetuned]
    if method in ("ties", "magnitude"):
        taus = [_trim_topk(t, density) for t in taus]
    elif method in ("dare_linear", "dare_ties"):
        taus = [_dare(t, density, generator) for t in taus]
    T = torch.stack(taus) * torch.tensor(weights, dtype=base.dtype).view(-1, *[1] * base.dim())
    if method in ("ties", "dare_ties"):              # elect sign by total mass, disjoint mean
        sign = torch.where(T.sum(0) >= 0, 1.0, -1.0)
        agree = (T.sign() == sign).to(T.dtype)
        merged = (T * agree).sum(0) / agree.sum(0).clamp(min=1.0)
    else:                                            # task_arithmetic / magnitude / dare_linear
        merged = T.sum(0)
    return base + merged


def merge_state_dicts(base_sd, finetuned_sds, weights, **kw):
    return {k: merge_tensor(v, [sd[k] for sd in finetuned_sds], weights, **kw)
            if v.is_floating_point() else v for k, v in base_sd.items()}
```

#### 16. Speculative decoding (draft-verify; EAGLE-3)

- What: a cheap drafter proposes k tokens; the target checks them in one forward; acceptance min(1, p/q) plus residual resampling keeps the output distribution exactly the target's. EAGLE-3 drops feature prediction for direct token prediction from fused low/mid/high-layer features trained with "training-time test"; up to 6.5× speedup (temperature 0), ~1.4× over EAGLE-2; NeurIPS 2025 — [arXiv 2503.01840](https://arxiv.org/abs/2503.01840); [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/c7b5a35ea98b62512a869c19ea7b03cb-Abstract-Conference.html). Framework numbers are lower: vLLM up to 2.5× with EAGLE-3 — [Red Hat](https://developers.redhat.com/articles/2025/07/01/fly-eagle3-fly-faster-inference-vllm-speculative-decoding); 2–3× decode latency on Llama 4 Scout with SGLang on Vertex — [LMSYS](https://lmsys.org/blog/2025-12-01-eagle3-vertex/).
- Code / license: SafeAILab/EAGLE is Apache-2.0 per repository metadata and includes EAGLE-3 training code; maintainers point to SpecForge for SGLang-ready training — [ecosyste.ms metadata](https://repos.ecosyste.ms/hosts/GitHub/repositories/SafeAILab%2FEAGLE); [README](https://raw.githubusercontent.com/SafeAILab/EAGLE/HEAD/README.md). vLLM 0.34.0 and SGLang 1.0.0 are Apache-2.0 — [PyPI vllm](https://pypi.org/project/vllm/0.34.0/), [PyPI sglang](https://pypi.org/project/sglang/1.0.0/).
- Demo: my exactness check (bigram target and different bigram draft, 6,000 trials) gave total-variation 0.012 between the first emitted token and the target distribution (sampling noise level).
- Core (lossless verification rule shared by vanilla, Medusa and EAGLE drafters; EAGLE-3 head and tree attention not included):

```python
# Lossless speculative sampling (Leviathan et al. ICML 2023; Chen et al. 2023): a cheap
# draft proposes k tokens, the target scores all k+1 positions in ONE forward, tokens are
# accepted with prob min(1, p/q), the first rejection resamples from norm(max(p - q, 0)).
# EAGLE-3 / Medusa keep this verification rule but replace the draft model by a light
# head on the target's hidden states (EAGLE-3: fused low/mid/high features, trained with
# "training-time test"), usually with tree-shaped drafts.
import torch


@torch.no_grad()
def speculative_step(target, draft, ids, k=4, temperature=1.0, generator=None):
    """target/draft: callables (1, T) token ids -> (1, T, V) logits. Returns ids extended by
    1..k+1 tokens, distributed exactly as sampling from `target` alone."""
    n, cur, qs = ids.shape[1], ids, []
    for _ in range(k):                                         # 1) draft k tokens
        q = (draft(cur)[:, -1] / temperature).softmax(-1)
        tok = torch.multinomial(q, 1, generator=generator)
        qs.append(q[0])
        cur = torch.cat([cur, tok], 1)
    p = (target(cur)[0, n - 1:] / temperature).softmax(-1)     # 2) k+1 target dists
    for i in range(k):                                         # 3) accept / reject
        tok = cur[0, n + i]
        u = torch.rand((), generator=generator)
        if u < (p[i, tok] / qs[i][tok]).clamp(max=1.0):
            continue
        resid = (p[i] - qs[i]).clamp(min=0)
        new = torch.multinomial(resid / resid.sum(), 1, generator=generator)
        return torch.cat([cur[:, : n + i], new.view(1, 1)], 1)
    bonus = torch.multinomial(p[k], 1, generator=generator)    # all accepted: free token
    return torch.cat([cur, bonus.view(1, 1)], 1)
```

#### 17. Test-time scaling: self-consistency, best-of-N, budget forcing (s1)

- What: spend more inference compute per query. s1: SFT Qwen2.5-32B-Instruct on 1,000 curated reasoning traces (s1K), then "budget forcing" — end thinking early by forcing the delimiter, or extend it by appending "Wait" when the model tries to stop; s1-32B beats o1-preview by up to 27% on MATH/AIME24; EMNLP 2025 — [arXiv 2501.19393](https://arxiv.org/abs/2501.19393); [ACL Anthology](https://aclanthology.org/2025.emnlp-main.1025). s1.1 reuses the questions with DeepSeek-R1 traces — [s1 repo mirror](https://github.com/Betswish/s1).
- Demo: CPU-seconds with any generator; verified against a real (untrained) NNx `GenerativeNNModel.generate` using `seed`, `stop`, `max_new_tokens`.
- Core:

```python
# Test-time scaling over any `generate(prompt, **kw) -> str` that returns prompt+continuation
# (nnx.GenerativeNNModel.generate does). Self-consistency (Wang et al., ICLR 2023), best-of-N
# with a verifier/reward, and s1 budget forcing (Muennighoff et al., arXiv 2501.19393):
# suppress the end-of-thinking delimiter by appending "Wait" (extend), or cut thinking at
# a token budget and force the answer (cap).
from collections import Counter


def self_consistency(generate, prompt, extract_answer, n=8, **kw):
    answers = [extract_answer(generate(prompt, seed=s, **kw)[len(prompt):]) for s in range(n)]
    answers = [a for a in answers if a is not None]
    return Counter(answers).most_common(1)[0][0] if answers else None


def best_of_n(generate, prompt, score, n=8, **kw):
    outs = [generate(prompt, seed=s, **kw)[len(prompt):] for s in range(n)]
    return max(outs, key=lambda o: score(prompt, o))


def budget_forcing(generate, prompt, count_tokens, *, max_think=1024, min_extend=1,
                   end_think="</think>", wait="Wait", answer_cue="\nFinal Answer:",
                   answer_tokens=64, **kw):
    """Thinking phase stops at `end_think`; it is suppressed `min_extend` times by
    appending `wait`; the phase is cut at `max_think` tokens; then the answer is forced."""
    text, used = prompt, 0
    for attempt in range(min_extend + 1):
        budget = max_think - used
        if budget <= 0:
            break
        out = generate(text, max_new_tokens=budget, stop=[end_think], **kw)[len(text):]
        out = out.split(end_think)[0]               # drop the delimiter if it was emitted
        used += count_tokens(out)
        text += out
        if attempt < min_extend and used < max_think:
            text += wait                            # "Wait" -> keep reasoning
    text += end_think + answer_cue
    return generate(text, max_new_tokens=answer_tokens, **kw)
```

#### 18. KV-cache quantisation (KIVI)

- What: keys quantised per channel (outliers live in a few channels), values per token; the newest tokens stay full-precision until a group fills; 2-bit KV with 2.6× lower peak memory on Llama-2-7B and little accuracy loss; ICML 2024 — [arXiv 2402.02750](https://arxiv.org/abs/2402.02750); [PMLR](https://proceedings.mlr.press/v235/liu24bz.html).
- Demo: my reference cache gave relative reconstruction error 0.25/0.29 (K/V) at 2 bits and 0.05/0.06 at 4 bits on Gaussian data with one 10× key channel.
- Core (dequantise-on-read reference; the official kernels fuse dequantisation into attention):

```python
# KIVI (Liu et al., ICML 2024): tuning-free asymmetric 2-bit KV cache. Keys are quantised
# per-channel (statistics over a group of tokens), values per-token (statistics over
# channels); the most recent `residual` tokens stay in full precision until a group fills.
# Dequantise-on-read reference (the official repo fuses dequant into attention kernels).
import torch


def _quant(x, bits, dim):                            # asymmetric min-max along `dim`
    mn, mx = x.amin(dim, keepdim=True), x.amax(dim, keepdim=True)
    scale = ((mx - mn) / (2 ** bits - 1)).clamp(min=1e-8)
    return ((x - mn) / scale).round().clamp(0, 2 ** bits - 1).to(torch.uint8), scale, mn


def _dequant(q, scale, mn):
    return q.float() * scale + mn


class KIVICache:
    """Per-layer cache for k, v of shape (B, H, T, D)."""
    def __init__(self, bits=2, group=32):
        self.bits, self.group = bits, group
        self.kq, self.vq = [], []                    # quantised chunks
        self.k_res = self.v_res = None               # full-precision residual

    def append(self, k, v):
        cat = lambda a, b: b if a is None else torch.cat([a, b], dim=-2)
        self.k_res, self.v_res = cat(self.k_res, k), cat(self.v_res, v)
        while self.k_res.shape[-2] >= self.group:    # flush a full group of tokens
            kc, self.k_res = self.k_res[..., : self.group, :], self.k_res[..., self.group:, :]
            vc, self.v_res = self.v_res[..., : self.group, :], self.v_res[..., self.group:, :]
            self.kq.append(_quant(kc, self.bits, dim=-2))   # per-channel over tokens
            self.vq.append(_quant(vc, self.bits, dim=-1))   # per-token over channels

    def get(self):
        ks = [_dequant(*c) for c in self.kq] + [self.k_res]
        vs = [_dequant(*c) for c in self.vq] + [self.v_res]
        return torch.cat(ks, dim=-2), torch.cat(vs, dim=-2)
```

### Inferences
- The single most consequential 2025 change in reference tooling is that TRL's GRPO defaults moved to DAPO-style token-level aggregation with no reference model (`beta=0`), i.e. the "standard" GRPO objective users meet in 2026 is not the DeepSeekMath one; an NNx implementation should expose `variant` and `scale` switches rather than hard-code GRPO.
- On-policy distillation is the cheapest route to RL-quality reasoning in a small student when a teacher exists (Qwen3's ~10× GPU-hour saving), and it reuses exactly the rollout machinery GRPO needs, so the two should be built together.
- Several "classic" efficiency methods (GPTQ, AWQ, Wanda, merging, NF4) are older than 2025 but remain the deployed defaults; they are cheap to implement in pure PyTorch and are the ones NNx users can actually run on CPU.
- FP4/FP8 methods have high industry impact but low value for NNx users on CPU or a single consumer GPU; a fake-quant simulator is educational, not a speed feature.

### Gaps
- Exact publication dates for the Thinking Machines posts (LoRA Without Regret, On-Policy Distillation) and the Tinker cookbook's exact loss code could not be read (host unreachable); the OPD core is faithful to the blog's description, not to the cookbook source.
- Licenses not verified from a primary LICENSE file: DAPO repo, sail-sg/understand-r1-zero, princeton-nlp/SimPO, ORPO repo, locuslab/wanda, facebookresearch/SpinQuant, spcl/QuaRot, jy-yuan/KIVI, simplescaling/s1, microsoft/BitNet (the HF search hit showing "license: mit" was a third-party checkpoint card, not Microsoft's repo). EAGLE's Apache-2.0 comes from repository metadata, not the LICENSE file.
- Dr. GRPO's venue: search showed an icml.cc 2025 listing but not whether it was main track or workshop.
- A replication of "rank-1 LoRA matches full RL" on Qwen3-0.6B reportedly found full fine-tuning pulls ahead later in training; the search summary did not make clear which write-up reported it, so it is not cited above.
- Process reward models and PPO-with-critic were not researched in depth; I found no evidence either way on their 2026 adoption beyond TRL no longer shipping a PPO trainer in its main package.
- Paper-level numbers for Wanda vs SparseGPT at 50% sparsity, SpinQuant W4A8 deltas and KIVI throughput were not retrieved.

## Q2. What is the core algorithm of each method as PyTorch code, and how trustworthy is each core?

### Takeaway
Fifteen self-contained cores (30–56 lines each, 605 lines total) are embedded in the method sections above; they cover all 18 rows (methods 1–2 share one core, 3–5 share one). Eleven are transcribed in substance from reference library source read in this session (TRL, verl, PEFT, torchao); four are written from the paper or official description and are marked as such. All run on CPU and pass sanity checks.

### Cited Findings
- Provenance by core: `c01_rl` ← TRL 1.19 `GRPOTrainer._compute_loss` and advantage code, verl 0.9 `compute_policy_loss_vanilla` / `compute_policy_loss_gspo` / `compute_rloo_outcome_advantage` — [trl 1.19.0](https://pypi.org/project/trl/1.19.0/), [verl 0.9.0](https://pypi.org/project/verl/0.9.0/); `c02_pref` ← TRL `DPOTrainer` loss branch, experimental `CPOTrainer` (cDPO/SimPO form), `ORPOTrainer.odds_ratio_loss`, `KTOTrainer` loss — [trl 1.19.0](https://pypi.org/project/trl/1.19.0/); `c03_opd` (b) ← TRL `GKDTrainer.generalized_jsd_loss`, (a) ← TML blog description; `c04_lora` ← PEFT `_pissa_decomposition`, `use_rslora` scaling, `create_loraplus_optimizer` — [peft 0.22.0](https://pypi.org/project/peft/0.22.0/); `c05_nf4` ← torchao `NF4Tensor.from_tensor` codebook and block sizes; `c06_gptq` ← torchao prototype GPTQ Hessian prep + official GPTQ loop structure; `c07_awq` ← torchao `prototype/awq/core.py` scale search; `c11_wanda` ← torchao `WandaSparsifier` metric + locuslab/wanda structure (from memory of the repo); `c12_merge` ← PEFT `merge_utils` — [torchao 0.18.0](https://pypi.org/project/torchao/0.18.0/), [peft 0.22.0](https://pypi.org/project/peft/0.22.0/).
- Paper-faithful cores (no reference source read): `c08_rotate` (QuaRot/SpinQuant invariance), `c09_bitnet` (BitNet training-tips code from memory), `c10_fp4` (MX/NVFP4 format descriptions — [arXiv 2509.25149](https://arxiv.org/abs/2509.25149)), `c13_specdec` (Leviathan/Chen rule), `c14_tts` (s1 description — [arXiv 2501.19393](https://arxiv.org/abs/2501.19393)), `c15_kivi` (KIVI description — [arXiv 2402.02750](https://arxiv.org/abs/2402.02750)).
- Local verification results (synthetic CPU tests, `scratchpad/research/posttrain/cores/test_cores.py`): all five RL variants learn the toy reward to 0.986–0.994; `preference_loss(loss_type="dpo")` equals NNx's DPO expression exactly; all preference variants finite; OPD gradient is exactly 0 when student = teacher and the GJSD β=0/β=1 branches equal hand-computed forward/reverse KL; PiSSA preserves outputs; GPTQ < RTN; AWQ < RTN; rotation is function-preserving; BitNet trains; Wanda < magnitude; 2:4 masks exact; TIES identity holds with unit weights; speculative sampling TV 0.012; KIVI shapes and error scale as expected. The whole suite took ~5 min on this 4-thread container CPU (speculative 6,000-trial check dominates).

### Inferences
- `c01_rl`, `c02_pref` and `c03_opd` take per-token or per-sequence log-probabilities as inputs, which is exactly what NNx's private `_response_logprobs` / `_packed_response_logprob` already compute, so the NNx rewrite of these is mostly plumbing.
- The GSPO core uses verl's stop-gradient construction; TRL's `importance_sampling_level="sequence"` gives the same ratio but its default `dapo` aggregation weights sequences by length, so the two libraries' GSPO gradients differ by a per-sequence weight — pick one deliberately.

### Gaps
- No core was run on a real pretrained LLM; numbers are synthetic and only show that each core behaves as its method intends.
- The Wanda and BitNet cores rely on my memory of official repo code for structure (metric and STE form are corroborated by torchao and the 2B4T report respectively).

## Q3. What would NNx need to express each method (A / B / C / D)?

### Takeaway
NNx can already run test-time scaling recipes, LoRA+ and rsLoRA (A). Most preference-loss variants, PEFT inits, calibration PTQ/pruning, merging, BitNet and FP4 simulation are small additions (B) because NNx's `TrainStepFn` hook, LoRA wrapper and glob-based layer selection are the right extension points. Online RL and on-policy distillation are C, mainly because `GenerativeNNModel.generate` is single-prompt, unbatched and returns a string; a batched sampler that returns token ids and log-probs is the shared enabler.

### Cited Findings
NNx facts (read in the checkout `nnx-develop`, develop 5235014f):
- DPO: `dpo_train_step_factory(ref_model, *, beta=0.1, pad_token_id=None, prompt_packing=True)` implements only the sigmoid DPO loss; it requires an `NNModel` reference with a `.net` (raises `TypeError` otherwise), freezes it each step via `freeze_apart`, computes summed response log-probs with `_response_logprobs` (padded or packed layout), reports `reward_chosen/rejected/accuracy`, and is wrapped in `full_precision_only(imperative_step(...))` — [src/nnx/paradigms/dpo.py](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/paradigms/dpo.py). The docs list as out of scope "no IPO / cDPO / RPO variant, no offline reference log-prob cache and no PEFT integration (no LoRA-DPO)", no mixed precision or gradient accumulation, no multi-GPU — [docs/dpo.md §6](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/docs/dpo.md).
- Training-step contract: a `TrainStepFn` receives `TrainStepContext(model, batch, optimizer, scaler, grad_clip_norm, extra_metrics, accumulate_grad_batches, batch_idx, epoch_idx, …)` and is "fully responsible for forward, backward, optimizer.step…" — [src/nnx/nn/nn_model.py](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/nn/nn_model.py). Distillation already runs a second (teacher) model inside a step: `kd_train_step_factory(alpha=0.5, temperature=4.0)` (Hinton forward KL) and `feature_kd_train_step_factory` — [src/nnx/paradigms/distillation.py](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/paradigms/distillation.py).
- Generation: `GenerativeNNModel.generate(prompt: str, max_new_tokens=64, temperature, top_k, top_p, repetition_penalty, stop, seed, use_cache=True, logits_chain, on_token, logits_pipeline) -> str` returns prompt + continuation; processors receive `(logits, token_history)` for a single sequence; KV cache on by default — [src/nnx/nn/generative_nn_model.py](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/nn/generative_nn_model.py), [src/nnx/generation/logits_processors.py](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/generation/logits_processors.py), [docs/lm.md §7](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/docs/lm.md). The attention cache is a plain `past_kv=(k, v)` tensor tuple concatenated per step — [src/nnx/nn/net/transformer_layers.py](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/nn/net/transformer_layers.py). docs/lm.md lists "Production-scale RLHF / PPO" as out of scope — [docs/lm.md](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/docs/lm.md).
- PEFT: `LoRALinear(base, r=8, alpha=16.0, dropout=0.0)` with `scaling = alpha / r`, Kaiming-uniform A, zero B; `apply_lora_to(module, *patterns, r, alpha, dropout)`; DoRA, IA3, prefix, prompt, adapters; no merge/unmerge, no adapter disable, no init variants — [src/nnx/peft/lora.py](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/peft/lora.py), [src/nnx/peft/__init__.py](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/peft/__init__.py). Per-parameter-group LR via `NNParamGroupSpec(name_pattern, lr | lr_multiplier, weight_decay)` in `NNOptimParams.param_groups` — [src/nnx/finetune/param_groups.py](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/finetune/param_groups.py).
- Quantisation: `quantize_int8(model)` (torchao `Int8WeightOnlyConfig`, no calibration) and QAT 8da4w via torchao `Int8DynActInt4WeightQATQuantizer`; "INT4 weight-only PTQ and per-tensor activation quantization land here as future PRs" — [src/nnx/quantize/__init__.py, ptq.py, qat.py](https://github.com/thekaveh/NNx/tree/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/quantize). In torchao 0.18 that quantizer subclasses `_LegacyQATQuantizer` and its enable/disable helpers are marked "(deprecated)"; the documented API is `QATConfig(base_config, step="prepare"|"convert")` — [torchao 0.18.0 quantization/qat/linear.py, api.py](https://pypi.org/project/torchao/0.18.0/).
- Pruning: `magnitude_prune(net, sparsity, *patterns, bake=True)` (per-layer L1 unstructured via `torch.nn.utils.prune`) and `semi_structured_24` (torchao 2:4, CUDA Ampere+ only); structured pruning deferred — [src/nnx/prune/](https://github.com/thekaveh/NNx/tree/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/prune).
- Verified by running (`test_nnx_fit.py`): SimPO computed from NNx's `_response_logprobs` on a tiny `GenerativeNNModel` back-propagates; `apply_lora_to(net, "*")` wrapped 6 linears; `NNParamGroupSpec(name_pattern="*lora_B", lr_multiplier=16.0)` constructs (LoRA+); `budget_forcing` and `self_consistency` ran against the real `generate(prompt, seed=, stop=, max_new_tokens=)`.

Per-method fit:

| # | Method | Fit | What NNx needs (justification) |
|---|---|---|---|
| 1 | GRPO / RLVR | C | Rollouts inside training: G samples per prompt with token ids + behaviour log-probs, a reward-function API, group advantages, optional reference and μ>1 reuse. A `TrainStepFn` *can* call `generate` (it toggles eval and restores), so a slow prototype needs no core change, but single-prompt string generation makes it O(B·G) sequential decodes and forces re-tokenisation. Needs a batched `sample(ids, n, …) -> (tokens, logp, mask)` primitive. |
| 2 | DAPO / Dr. GRPO / GSPO / CISPO | C → B | Pure loss/advantage switches once method 1 exists (`c01_rl`). |
| 3 | DPO family | B | Add `loss_type`, `label_smoothing`, `rpo_alpha` to `dpo_train_step_factory`; IPO/length-normalised need response token counts, which the pad mask already gives. Precomputed reference log-probs (B) would remove the reference forward. |
| 4 | SimPO / ORPO | B | New factory or `ref_model=None` path (today a reference with `.net` is mandatory); ORPO also needs the chosen-NLL term. |
| 5 | KTO | B | New `(prompt, completion, label)` dataset (NNPreferenceDataset is paired) and a KL-pair construction in the step. |
| 6 | On-policy distillation | C | Same sampler as 1; the teacher-in-step pattern already exists in `kd_train_step_factory`. An offline/"sequence-KD" or GKD-on-fixed-data version is B (reuse `_response_logprobs`-style per-token logits). |
| 7 | LoRA upgrades | A / B | LoRA+: A via `NNParamGroupSpec("*lora_B", lr_multiplier=…)`. rsLoRA: A by passing `alpha·√r` (or B: `rslora=True`). PiSSA/OLoRA/LoRA-GA inits: B (`init=` option; mutates the base weight, so `save_lora_weights` must also record the residual or the init seed). Adapter merge/unmerge and adapter-disable (to use the base as DPO reference): B. |
| 8 | QLoRA / NF4 | B | A `LoRALinear` over a torchao `NF4Tensor` base or an `NF4LoRALinear`; LoRA already allocates from the base's dtype/device and notes torchao int8 subclasses. |
| 9 | GPTQ | B | A calibration-capture utility (forward hooks over matched Linears, the same glob selection as `prune`), then per-layer GPTQ; pure-PyTorch keeps CPU support (torchao GPTQ is CUDA-only). Export of real packed int4 is a separate concern (GGUF writer is NNx-tagged). |
| 10 | AWQ | B | Same calibration capture plus folding 1/s into the preceding RMSNorm weight (TransformerNN uses RMSNorm). |
| 11 | QuaRot / SpinQuant | B / C | Offline fusion on TransformerNN is B (surgery-style edit like `nnx.surgery`); end-to-end W4A4 needs online Hadamards inside attention and low-bit matmul kernels (C). |
| 12 | BitNet b1.58 | B | `BitLinear` + a swap helper alongside `apply_lora_to`-style selection; train from scratch with the normal loop. |
| 13 | FP8 / MXFP4 / NVFP4 | B | Thin wrappers over torchao configs, hardware-gated like `semi_structured_24`; `nnx.precision` today has only fp32/fp16/bf16. CPU fake-quant is B for teaching/QAT. |
| 14 | Wanda | B | `nnx.prune.wanda_prune(net, calib_loader, sparsity, *patterns, n_m=None)` reusing calibration capture; mask output composes with `semi_structured_24`. |
| 15 | Merging | B | State-dict utilities on `NNModel.net` (or on LoRA deltas B·A), returning a sibling model like `quantize_int8` does. |
| 16 | Speculative decoding | B / C | Vanilla draft-model decoding: B (a `generate(..., draft_model=, k=)` path needing KV-cache truncation on rejection). EAGLE-3: C (hidden-state taps, a trained draft head, tree attention). |
| 17 | Test-time scaling | A / B | Works today (verified) with sequential `generate` calls; batched sampling and a per-token log-prob return would make it efficient (B). |
| 18 | KIVI | B / C | Replace the `(k, v)` tensor tuple in `transformer_layers.py` attention with a cache object; dequantise-on-read is B, fused kernels C. |

No method was judged D: none needs multi-node training to demonstrate, which NNx excludes.

### Inferences
- One missing primitive — batched sampling that returns token ids, per-token log-probs and masks — gates methods 1, 2, 6 and the efficient form of 17; building it first turns RL and on-policy distillation from "major change" into a set of new `TrainStepFn` factories.
- One shared calibration-capture utility (hooks recording `X` or `‖X_j‖²` per matched Linear) gates 9, 10, 14 and the SmoothQuant/rotation variants; it fits NNx's existing glob-selection idiom.
- NNx's QAT path is built on an API torchao now treats as legacy; migrating to `QATConfig` is a low-risk maintenance item that also unlocks int4-weight-only QAT/PTQ through `Int4WeightOnlyConfig`.

### Gaps
- I did not read NNx's `_step_helpers.finalize_step` / `imperative_step` internals, so whether a step that calls `generate` (eval/no-grad toggling) interacts cleanly with AMP refusal and accumulation is unverified.
- Whether NNx's GGUF / ONNX exporters can carry GPTQ/AWQ int4 or ternary weights was not checked (another researcher covers export).

## Q4. Which five methods are the highest-value additions for NNx, and why?

### Takeaway
(1) DPO-family + reference-free + KTO losses, (2) a GRPO-family RLVR step with DAPO/Dr. GRPO/GSPO/CISPO switches, (3) on-policy distillation, (4) calibration-based PTQ and pruning (GPTQ, AWQ, Wanda) on a shared calibration utility, and (5) LoRA/QLoRA upgrades (PiSSA, rsLoRA flag, NF4 base, merge/disable) — chosen for impact × relevance ÷ cost, and because (2)+(3) and (4) each share one enabling primitive.

### Cited Findings
- (1) Preference-loss family — B, S, CPU-minutes. NNx already ships DPO and its own docs name IPO/cDPO/RPO as missing — [docs/dpo.md](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/docs/dpo.md); TRL treats these as `loss_type` switches on one trainer — [trl 1.19.0](https://pypi.org/project/trl/1.19.0/); DPO remains the preference stage of OLMo 3 — [Interconnects](https://interconnects.ai/p/olmo-3-americas-truly-open-reasoning). Highest value per line of code.
- (2) GRPO-family RLVR — C, L, CPU-minutes toy. The defining 2025 post-training method (DeepSeek-R1 in Nature — [Nature](https://www.nature.com/nature-index/article/10.1038/s41586-025-09422-z); DAPO 30 → 50 AIME — [arXiv 2503.14476](https://arxiv.org/abs/2503.14476); GSPO in Qwen3 — [Qwen blog](https://qwenlm.github.io/blog/gspo)). NNx's "honest scope" positioning (small-LM experimentation) is a natural home for a readable RLVR loop on toy verifiable tasks (arithmetic, string transforms) where TinyStories-scale models can get non-zero pass@G.
- (3) On-policy distillation — C, M. ~10× fewer GPU-hours than RL with better AIME scores in Qwen3's ablation — [Qwen3 report](https://arxiv.org/pdf/2505.09388); TRL promoted it to the main package — [trl 1.19.0](https://pypi.org/project/trl/1.19.0/); NNx already has teacher-in-step distillation (`kd_train_step_factory`) and shares the sampler with (2).
- (4) GPTQ + AWQ + Wanda — B, M, CPU-minutes. NNx quantisation stops at calibration-free int8 weight-only and 8da4w QAT — [src/nnx/quantize](https://github.com/thekaveh/NNx/tree/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/quantize); torchao's GPTQ is CUDA-only — [torchao 0.18.0](https://pypi.org/project/torchao/0.18.0/); my tests show the expected large gains over RTN/magnitude baselines with ~50-line cores.
- (5) LoRA/QLoRA upgrades — A/B, S. LoRA is the most used PEFT method and NNx's LoRA lacks init variants, rsLoRA, NF4 bases and merge/disable — [src/nnx/peft/lora.py](https://github.com/thekaveh/NNx/blob/5235014f7a67d0d8b619aee0638b55e1bc4348ef/src/nnx/peft/lora.py); PEFT 0.22 ships all of them — [peft 0.22.0](https://pypi.org/project/peft/0.22.0/); "LoRA without regret" gives concrete defaults (all layers, ~10× LR) NNx docs could adopt — [TML blog](https://thinkingmachines.ai/blog/lora/).
- Runners-up: model merging (B, S, CPU-seconds; very cheap, but lower novelty); vanilla speculative decoding (B; useful once NNx models are big enough to be memory-bound); test-time scaling helpers (already A — document as a recipe).

### Inferences
- Suggested build order: (1) preference losses → (5) LoRA upgrades (adapter-disable gives a free DPO reference) → (4) calibration utility + GPTQ/AWQ/Wanda → batched sampler → (2) RLVR → (3) on-policy distillation. This front-loads B items and lets the C items share one new primitive.
- Each of the five can be demonstrated on CPU within minutes at NNx's documented scale (4-layer, d=128 LM), which matches NNx's positioning better than FP4 training or EAGLE-3.

### Gaps
- No user-demand data (issues, downloads) for NNx was available to weight "relevance"; the relevance scores are my judgement from NNx's docs and scope statements.
