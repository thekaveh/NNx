# Generative modelling, representation learning, scientific/structured-data ML and reliability: a scored shortlist for NNx (2025 to December 2026)

Scope note: research done on 2026-12-03. Evidence comes from official repositories (read via raw.githubusercontent.com, which this container can reach), PyPI metadata and wheels (read as untrusted text, never imported), conference and arXiv pages surfaced by web search, and the NNx checkout at develop 5235014f. arxiv.org and lambertae.github.io could not be fetched directly (both refused as outside the session's allowed network), so paper numbers come from search-result abstracts, conference pages or official READMEs. Every core code block below was run on CPU with torch 2.15 in /tmp/claude-0/-home-user-NNx/11f05a29-8365-5138-9342-787fd28b7c18/scratchpad/research/genrep/cores/ (the files carry the same names); the measured outputs are quoted with each block. "Verified" means read in a primary source given in the citation; "inference" is marked as such.

Rubric (shared with other researchers): (1) impact and adoption 0-3; (2) code availability and licence; (3) recency; (4) relevance to NNx users 0-3; (5) implementation complexity S/M/L; (6) compute for a small demonstration; (7) NNx fit: A works today with NNx APIs, B small NNx addition, C major change, D out of scope.

## Q1. Which recent methods matter most, and how do they score?

### Takeaway
Sixteen methods survive verification. The strongest combination of impact, open permissive code and cheap demonstration is flow matching (now the default training objective behind most diffusers pipelines), split/risk-controlling conformal prediction, the SigLIP sigmoid loss and LeJEPA's SIGReg; the newest generative work (MeanFlow, NeurIPS 2025 oral; Drifting Models, NeurIPS 2026 oral) builds directly on flow-matching machinery and also runs as CPU-minute toys. Licences matter: several headline 2025-2026 codebases or weights are non-commercial (LeJEPA code, the PyTorch MeanFlow repo, Meta's flow_matching library, DINOv3, TabPFN 2.5 and later weights, TimesFM 3.0 weights), so NNx should implement those from the papers rather than copy code.

### Cited Findings

#### Scoring table

Compute column: measured wall time of the tested toy in this container (4 vCPU shared with other jobs, mostly one thread per demo), then the scale the papers used.

| # | Method (family) | Date and venue | (1) Impact and adoption 0-3 | (2) Official code and licence | (4) Relevance to NNx users 0-3 | (5) Complexity | (6) Compute to demonstrate | (7) NNx fit |
|---|---|---|---|---|---|---|---|---|
| 1 | Flow matching / rectified flow (CFM, OT-CFM, logit-normal t, JiT x-prediction) | Core 2022-2023 (older, still dominant); JiT 2025; torchcfm 1.0.7 Mar 2025 | 3 | torchcfm MIT; Meta flow_matching CC BY-NC; JiT MIT | 3 | S | CPU minutes (three 1,500-step 2-D toys: 7.5 min total) | B |
| 2 | MeanFlow one-step generation (alternatives: sCM, shortcut models, iMF/pMF) | May 2025; NeurIPS 2025 oral | 2 | JAX repo MIT; PyTorch repo CC BY-NC-SA 4.0 | 2 | S (on top of 1) | CPU, 26 s toy; ImageNet runs need multi-accelerator | B |
| 3 | Drifting Models (one-step, kernel drift field) | Feb 2026; NeurIPS 2026 oral | 2 (new; strong results, follow-ups at ICML 2026) | JAX repo and weights MIT; official PyTorch toy notebook | 2 | S | CPU, 54 s toy; SOTA runs used 128 TPU v6e | B |
| 4 | Representation-aligned latent diffusion (REPA, REPA-E, RAE on SiT/DiT) | REPA 2024-25; REPA-E Apr 2025 (ICCV 2025); RAE Oct 2025 (ICLR 2026) | 3 | All MIT | 1 | M-L | toy in seconds; real use needs single to multi GPU plus a VAE and a frozen DINOv2 | C |
| 5 | Masked diffusion language models (MDLM, LLaDA) | MDLM 2024 (older); LLaDA Feb 2025, NeurIPS 2025 oral; iLLaDA Jun 2026 | 3 | MDLM Apache-2.0; LLaDA models MIT (repo licence file not found) | 2 | M | CPU, about 2-3 min toy (300 steps took 22 s) | B (leaning C) |
| 6 | LeJEPA / SIGReg | Nov 2025 (arXiv) | 2 | CC BY-NC 4.0 (code) | 3 | S | CPU, 31 s toy; about 2 h on one GPU for ViT-S on Imagenette | B |
| 7 | DINOv2 / DINOv3 self-distillation (DINO loss, KoLeo, Gram anchoring) | DINOv2 2023 (older); DINOv3 Aug 2025 | 3 | DINOv2 Apache-2.0; DINOv3 custom "DINOv3 License" | 2 (mostly as frozen backbones) | L to train, S to use | toy in seconds; 7B run about 61,440 H100 hours | C (train) / B (use) |
| 8 | SigLIP / SigLIP 2 sigmoid pairwise loss | SigLIP 2023 (older); SigLIP 2 Feb 2025 | 3 | big_vision Apache-2.0; open_clip MIT | 3 | S | CPU, 20 s toy | B |
| 9 | V-JEPA 2 / 2.1 (video JEPA world model) | Jun 2025; 2.1 Mar 2026 | 2 | MIT | 1 | L | multi-GPU | C |
| 10 | Graph transformers (GraphGPS) and E(n)-equivariant GNNs (EGNN) | 2022 / 2021 (older, still standard) | 2 | GraphGPS MIT; PyG GPSConv MIT | 2 | S-M | CPU seconds | B (GPS) / C (EGNN) |
| 11 | Neural operators (FNO) and physics-informed losses | 2020 / 2019 (older); neuraloperator 2.0 Oct 2025 | 2 | neuraloperator MIT | 2 | S | CPU seconds to a minute | A with custom code / B first-class |
| 12 | Time-series foundation models (Chronos-2, TimesFM 2.5/3.0, Moirai) | Chronos-2 Oct 2025; TimesFM 3.0 Aug 2026 | 3 | Chronos Apache-2.0; TimesFM code Apache-2.0, 3.0 weights non-commercial; uni2ts Apache-2.0 | 2 | S (adapter) / L (pretrain) | inference on CPU; pretraining multi-GPU | B (adapter, quantile head) / D (pretraining) |
| 13 | Tabular foundation models (TabPFN v2 to 3.5, TabICL / TabICLv2) | Nature Jan 2025; TabPFN-3.5 Sep 2026; TabICLv2 ICML 2026 | 3 | TabPFN code Apache-2.0, weights 2.5+ non-commercial; TabICL BSD-3 | 3 | S (adapter) / L (pretrain) | CPU inference on small tables; PFN toy 600 steps on CPU | B (adapter) / D (pretraining) |
| 14 | Very deep residual networks for self-supervised (contrastive) RL | Mar 2025; NeurIPS 2025 best paper | 2 | Apache-2.0 (JAX/Brax) | 1 | S (network) / L (RL stack) | network toy on CPU; RL needs GPU JAX | B (network) / D (RL) |
| 15 | Conformal prediction and conformal risk control (incl. LLM factuality) | split CP classic; CRC ICLR 2024; MAPIE 1.0 May 2025; SAFER ICLR 2026 | 3 | MAPIE BSD-3; CRC MIT; TorchCP LGPL-3.0 | 3 | S | CPU seconds | B |
| 16 | Sparse autoencoders, transcoders, attribution graphs | TopK SAE ICLR 2025; circuit-tracer May 2025 | 3 | SAELens MIT; circuit-tracer MIT | 2 | S (SAE) / L (graphs) | CPU minutes toy; GPU for real LMs | B (SAE, transcoder) / D (attribution graphs) |

Dropped after checking: VAR and MAR (NeurIPS 2024; image tokenizers and multi-GPU training, not 2025-26 work); sCM and shortcut models as separate rows (folded into row 2 as alternatives); test-time adaptation (I found no dominant 2025-26 method with code in the time available, see Gaps); a separate "calibration methods" row (NNx already has temperature scaling; the missing piece is conformal, row 15).

#### Award and venue context
- NeurIPS 2025 best papers include "1000 Layer Networks for Self-Supervised RL" and "Why Diffusion Models Don't Memorize" (theory) — [NeurIPS blog](https://blog.neurips.cc/2025/11/26/announcing-the-neurips-2025-best-paper-awards/)
- ICLR 2026 outstanding papers ("Transformers are Inherently Succinct", "LLMs Get Lost In Multi-Turn Conversation") are outside this scope — [ICLR blog](https://blog.iclr.cc/2026/04/23/announcing-the-iclr-2026-outstanding-papers/)
- ICML 2026 Outstanding Papers: "High-Accuracy Sampling for Diffusion Models and Log-Concave Distributions" (theory) and "The Flexibility Trap: Rethinking the Value of Arbitrary Order in Diffusion Language Models" — [ICML blog](https://blog.icml.cc/?p=1347); [PMLR](https://proceedings.mlr.press/v306/ni26e.html)
- No NeurIPS 2026 best-paper announcement was found as of 2026-12-03 — [search result listing](https://nstarx.github.io/NeurIPS/)

#### Per-method facts (mechanism, headline, adoption, code, licence, date)

**1. Flow matching / rectified flow.**
- Mechanism: regress a velocity field on a fixed interpolation path between noise and data. torchcfm's path is x_t = t·x1 + (1−t)·x0 (+σε) with target u_t = x1 − x0; the OT variant re-pairs a minibatch with an exact optimal-transport plan (POT `emd`) before building the path — [torchcfm source, conditional_flow_matching.py in the 1.0.7 wheel](https://pypi.org/project/torchcfm/)
- Adoption: in diffusers 0.43.0 (2026-11-12) 117 pipeline files across about 45 pipeline families (Flux, Flux2, SD3, Wan, HunyuanVideo, QwenImage, LTX, Cosmos, Sana-video and others) use `FlowMatchEulerDiscreteScheduler`; diffusers also ships flow-match Heun and LCM schedulers — [diffusers 0.43.0 wheel](https://pypi.org/project/diffusers/)
- Libraries: torchcfm (MIT, 1.0.7, 2025-03-11) — [PyPI](https://pypi.org/project/torchcfm/); Meta's flow_matching library accompanying "Flow Matching Guide and Code" (arXiv 2412.06264, Dec 2024) is CC BY-NC — [GitHub](https://github.com/facebookresearch/flow_matching); [PyPI](https://pypi.org/project/flow-matching/)
- JiT ("Back to Basics", Li and He; title and date from my background knowledge, not verified here) uses the same t=1-is-data convention: z = t·x + (1−t)·e, the net predicts clean x, and the loss is on v = (x_pred − z)/(1−t) with logit-normal t (P_mean, P_std) and Euler/Heun sampling with CFG interval; repo MIT — [JiT denoiser.py](https://raw.githubusercontent.com/LTH14/JiT/main/denoiser.py); [LICENSE](https://raw.githubusercontent.com/LTH14/JiT/main/LICENSE)

**2. MeanFlow (and one-step alternatives).**
- Mechanism: model the average velocity u(z, r, t) over [r, t]; train with the identity u = v − (t − r)·du/dt, where du/dt is a JVP along (v, 1, 0); no pre-training, distillation or curriculum — [NeurIPS 2025 oral page](https://neurips.cc/virtual/2025/oral/115488); [arXiv 2505.13447](https://arxiv.org/abs/2505.13447)
- Headline: FID 3.43 with 1 NFE on ImageNet 256×256 from scratch — [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/6d13e085b79d454da5910e4ca82a3d9d-Abstract-Conference.html)
- Code: official JAX repo, MIT, 629 stars — [GitHub](https://github.com/Gsunshine/meanflow); official PyTorch CIFAR-10 repo (about 2.80-2.9 FID), 370 stars, licence CC BY-NC-SA 4.0 — [GitHub](https://github.com/Gsunshine/py-meanflow); [LICENSE](https://raw.githubusercontent.com/Gsunshine/py-meanflow/main/LICENSE)
- JAX defaults read from source: logit-normal P_mean −0.4, P_std 1.0, data_proportion 0.75 (r = t for 75% of the batch), norm_p 1.0, norm_eps 0.01 — [meanflow.py](https://raw.githubusercontent.com/Gsunshine/meanflow/main/meanflow.py)
- Follow-ups: pixel MeanFlow (pMF) reaches 2.22 FID at 256 and 2.48 at 512 with one step, latent-free, ICML 2026 — [ICML 2026 poster](https://icml.cc/virtual/2026/poster/63515); improved MeanFlow code is linked from the MeanFlow README — [GitHub](https://github.com/Gsunshine/meanflow)
- Alternative sCM (Lu and Song, ICLR 2025 oral): 1.5B-parameter continuous-time consistency model, 2-step FID 1.88 on ImageNet 512 (v1 abstract) — [ICLR](https://www.iclr.cc/virtual/2025/oral/31868); [OpenAI](https://openai.com/index/simplifying-stabilizing-and-scaling-continuous-time-consistency-models/). diffusers ships `scheduling_scm.py` and SANA-Sprint pipelines — [diffusers 0.43.0 wheel](https://pypi.org/project/diffusers/). I found no official OpenAI training code.
- Alternative shortcut models (Frans et al.): JAX, MIT; bootstrap targets average two half-steps of size d/2 to train a step of size d — [targets_shortcut.py](https://raw.githubusercontent.com/kvfrans/shortcut-models/main/targets_shortcut.py); [LICENSE](https://raw.githubusercontent.com/kvfrans/shortcut-models/main/LICENSE)

**3. Drifting Models.**
- Mechanism: a one-step generator is trained so its output distribution "drifts" toward data: a kernel field V attracts generated samples to data samples and repels them from each other; loss = MSE(gen, stopgrad(gen + V)) — [official toy notebook](https://raw.githubusercontent.com/lambertae/lambertae.github.io/main/projects/drifting/notebooks/drifting_model_demo.ipynb)
- Headline: ImageNet 256×256 one-step FID 1.54 (latent) and 1.61 (pixel) — [arXiv 2602.04770 via search](https://arxiv.org/abs/2602.04770); official README confirms 1 NFE, CFG 1.0, FID 1.54 — [README](https://raw.githubusercontent.com/lambertae/drifting/main/README.md)
- Venue: NeurIPS 2026 oral — [NeurIPS 2026](https://neurips.cc/virtual/2026/oral/154241); follow-ups DualDrift (ICML 2026) — [ICML](https://icml.cc/virtual/2026/74349)
- Code and licence: official JAX code and Hugging Face weights under MIT; SOTA runs used 128 TPU v6e (ablation 64), with a per-host memory bank — [README](https://raw.githubusercontent.com/lambertae/drifting/main/README.md)

**4. REPA, REPA-E, RAE (representation-aligned latent diffusion).**
- REPA mechanism (official loss): SiT-style linear interpolant (α_t = 1 − t, σ_t = t), v-prediction MSE, plus a projection loss = mean negative cosine similarity between an MLP projection of an intermediate transformer state and frozen encoder features of the clean image — [REPA loss.py](https://raw.githubusercontent.com/sihyun-yu/REPA/main/loss.py); MIT — [LICENSE](https://raw.githubusercontent.com/sihyun-yu/REPA/main/LICENSE)
- REPA-E: end-to-end tuning of the VAE with the diffusion transformer; FID 1.26 with CFG and 1.83 without in v1/v2 (v3: 1.12 / 1.69); training speed-up over 17× vs REPA and 45× vs vanilla; ICCV 2025 — [arXiv 2504.10483](https://arxiv.org/abs/2504.10483v2); [ICCV supplemental](https://openaccess.thecvf.com/content/ICCV2025/supplemental/Leng_REPA-E_Unlocking_VAE_ICCV_2025_supplemental.pdf); MIT — [LICENSE](https://raw.githubusercontent.com/End2End-Diffusion/REPA-E/main/LICENSE)
- RAE: replace the VAE with a frozen pretrained representation encoder plus a trained decoder; 1.51 FID at 256 without guidance, 1.13 with guidance (a later revision reports 1.18 @256); ICLR 2026 — [ICLR 2026 poster](https://iclr.cc/virtual/2026/poster/10011890); [arXiv 2510.11690](https://arxiv.org/abs/2510.11690); MIT — [LICENSE](https://raw.githubusercontent.com/bytetriper/RAE/main/LICENSE)

**5. Masked diffusion language models.**
- LLaDA pre-training loss (official): per-sequence t ~ U(0,1), mask ratio p = (1 − ε)t + ε, mask token id 126336, cross-entropy on masked positions divided by p, summed and normalised by B·L; 1% of batches use a random length; SFT masks only the response — [GUIDELINES.md](https://raw.githubusercontent.com/ML-GSAI/LLaDA/main/GUIDELINES.md)
- LLaDA sampler (official): semi-autoregressive blocks, a fixed number of tokens committed per step, low-confidence remasking, Gumbel-max in float64, optional unsupervised CFG — [generate.py](https://raw.githubusercontent.com/ML-GSAI/LLaDA/main/generate.py)
- Venue and results: NeurIPS 2025 oral; LLaDA 8B competitive with LLaMA3 8B in in-context learning — [NeurIPS](https://neurips.cc/virtual/2025/oral/118609); [proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/48b383b24230e0e6e649d9c98dae4d8c-Abstract-Conference.html)
- Adoption: LLaDA repo 4.0k stars; LLaDA 1.5 (May 2025), LLaDA-V, LLaDA-MoE-7B-A1B (Sep 2025), iLLaDA-8B (Jun 2026); LLaDA-8B models MIT, iLLaDA Apache-2.0 — [GitHub](https://github.com/ML-GSAI/LLaDA)
- MDLM (official, Apache-2.0): SUBS parameterisation (mask logit −∞, unmasked tokens copied) and the continuous-time loss −log p_θ(x0|x_t)·dσ/expm1(σ) — [diffusion.py](https://raw.githubusercontent.com/kuleshov-group/mdlm/master/diffusion.py); [LICENSE](https://raw.githubusercontent.com/kuleshov-group/mdlm/master/LICENSE)
- Caveat: the ICML 2026 Outstanding Paper argues arbitrary-order generation "narrows rather than expands the reasoning boundary" of diffusion LMs and proposes JustGRPO (GSM8K 89.1%, MATH-500 45.1%) — [PMLR](https://proceedings.mlr.press/v306/ni26e.html); [arXiv 2601.15165](https://arxiv.org/abs/2601.15165v1)

**6. LeJEPA / SIGReg.**
- Mechanism: no teacher-student, no stop-gradient; loss = λ·SIGReg + (1 − λ)·invariance, where SIGReg compares the empirical characteristic function of random 1-D projections of embeddings with a standard Gaussian (Epps-Pulley), and invariance pulls each view's projection toward the mean over views — [MINIMAL.md](https://raw.githubusercontent.com/rbalestr-lab/lejepa/main/MINIMAL.md)
- Results: recommended λ = 0.02, V = 4 views, proj_dim 16, lr 2e-3, batch 256, 800 epochs; ViT-S/8 on Imagenette reaches 90.7% linear-probe top-1 in about 200 min on one GPU; README claims SOTA across 10+ datasets and 60+ architectures, linear time and memory; LeJEPA ViT-L (304M) averages 79.48 in the README's "all" few-shot setting vs 78.50 for I-JEPA ViT-H — [MINIMAL.md](https://raw.githubusercontent.com/rbalestr-lab/lejepa/main/MINIMAL.md); [GitHub README](https://github.com/rbalestr-lab/lejepa)
- Date and licence: arXiv 2511.08544 (Nov 2025); repository licence is CC BY-NC 4.0 (Attribution-NonCommercial); 1.4k stars — [LICENSE](https://raw.githubusercontent.com/rbalestr-lab/lejepa/main/LICENSE); [GitHub](https://github.com/rbalestr-lab/lejepa)

**7. DINOv2 / DINOv3.**
- DINOv3 (arXiv 2508.10104, 13 Aug 2025) introduces Gram anchoring to stop dense-feature degradation in long schedules, trains a 7B DINO model and distils ViT-S to ViT-H+ and ConvNeXt variants; about 61,440 H100 hours for the 7B run (model card) — [arXiv](https://arxiv.org/abs/2508.10104); [OpenCV summary](https://opencv.org/dinov3/)
- Gram loss (official): MSE between patch-patch cosine-similarity matrices of student and an earlier "Gram teacher", negatives clipped to 0 — [gram_loss.py](https://raw.githubusercontent.com/facebookresearch/dinov3/main/dinov3/loss/gram_loss.py)
- Licences: DINOv3 uses a custom "DINOv3 License" (last updated 19 Aug 2025); DINOv2 is Apache-2.0 — [DINOv3 LICENSE.md](https://raw.githubusercontent.com/facebookresearch/dinov3/main/LICENSE.md); [DINOv2 LICENSE](https://raw.githubusercontent.com/facebookresearch/dinov2/main/LICENSE)
- DINOv2 DINO loss (centering and sharpening, cross-entropy teacher→student) and KoLeo regulariser (official) — [dino_clstoken_loss.py](https://raw.githubusercontent.com/facebookresearch/dinov2/main/dinov2/loss/dino_clstoken_loss.py); [koleo_loss.py](https://raw.githubusercontent.com/facebookresearch/dinov2/main/dinov2/loss/koleo_loss.py)

**8. SigLIP / SigLIP 2.**
- SigLIP 2 (arXiv 2502.14786, 20 Feb 2025): ViT-B (86M), L (303M), So400m (400M), g (1B); NaFlex variable-resolution, aspect-preserving variant; multilingual (90% English, 10% other web data) — [arXiv](https://arxiv.org/abs/2502.14786); [HF papers](https://huggingface.co/papers/2502.14786)
- Loss (official reimplementation in open_clip): logits = exp(t')·⟨img, txt⟩ + b, labels +1 on the diagonal and −1 elsewhere, loss = −Σ log σ(label·logit)/B, reduction kept in fp32; open_clip SigLIP configs initialise logit_bias = −10 — [open_clip 4.2.2 wheel, loss.py and model_configs](https://pypi.org/project/open-clip-torch/)
- Licences: big_vision Apache-2.0; open_clip MIT; open_clip 4.2.2 ships SigLIP 2 configs (B/16 256-512, NaFlex, L/16, So400m, gopt) — [big_vision LICENSE](https://raw.githubusercontent.com/google-research/big_vision/main/LICENSE); [PyPI](https://pypi.org/project/open-clip-torch/)

**9. V-JEPA 2 / 2.1.**
- Released 11 Jun 2025: 77.3 top-1 on Something-Something v2, 39.7 recall@5 on Epic-Kitchens-100 anticipation; V-JEPA 2-AC, post-trained on under 62 hours of unlabelled Droid robot video, does zero-shot pick-and-place on Franka arms in two labs — [arXiv 2506.09985](https://arxiv.org/abs/2506.09985); [Meta blog](https://ai.meta.com/blog/v-jepa-2-world-model-benchmarks/)
- V-JEPA 2.1 (Mar 2026) reports 10× faster planning for navigation — [arXiv 2603.14482](https://arxiv.org/html/2603.14482)
- Licence MIT — [LICENSE](https://raw.githubusercontent.com/facebookresearch/vjepa2/main/LICENSE)

**10. Graph transformers and equivariant GNNs (older work, still standard).**
- PyG's `GPSConv` (MIT) combines a local MPNN, global multi-head (or Performer) attention over each graph via `to_dense_batch(x, batch)`, and an MLP, each with residuals and norms; PyG 2.8.1 (2026-10-12) also ships Polynormer — [torch-geometric 2.8.1 wheel](https://pypi.org/project/torch-geometric/)
- GraphGPS reference code is MIT — [LICENSE](https://raw.githubusercontent.com/rampasek/GraphGPS/main/LICENSE)
- EGNN (Satorras et al., ICML 2021) is written here from the paper's equations; I did not fetch its repository.

**11. Neural operators and PINNs (older work).**
- neuraloperator 2.0.0 released 2025-10-22, MIT; its `SpectralConv` uses rfftn over the last `order` dims, keeps `n_modes` and mixes channels with a learned complex tensor — [PyPI](https://pypi.org/project/neuraloperator/); [neuraloperator 2.0.0 wheel, layers/spectral_convolution.py](https://pypi.org/project/neuraloperator/)

**12. Time-series foundation models.**
- Chronos-2 (released 20 Oct 2025, 120M parameters; 28M small variant) supports zero-shot univariate, multivariate and covariate-informed forecasting, reports the best results among pretrained models on fev-bench, GIFT-Eval and Chronos Benchmark II, and over 90% win rate vs Chronos-Bolt; Chronos-Bolt was up to 250× faster and 20× more memory-efficient than original Chronos — [README](https://raw.githubusercontent.com/amazon-science/chronos-forecasting/main/README.md); [arXiv 2510.15821](https://arxiv.org/abs/2510.15821)
- chronos-forecasting code: Apache-2.0, 2.0.0 on 2025-10-20, 2.3.2 on 2026-09-08; Chronos-2 adds group self-attention across related series (`GroupSelfAttention`, time and batch axes swapped) — [PyPI](https://pypi.org/project/chronos-forecasting/)
- TimesFM 3.0 (Aug 2026): native multivariate forecasting with covariates, rank 1 among foundation models on GIFT-Eval per Google; source Apache-2.0, weights up to 2.5 Apache-2.0, 3.0 weights under a non-commercial licence (commercial use via Google Cloud only); TimesFM 2.5 is 200M parameters with 16k context — [README](https://raw.githubusercontent.com/google-research/timesfm/master/README.md); [PyPI](https://pypi.org/project/timesfm/)
- Moirai's uni2ts code is Apache-2.0 — [LICENSE](https://raw.githubusercontent.com/SalesforceAIResearch/uni2ts/main/LICENSE.txt)

**13. Tabular foundation models.**
- TabPFN v2 (Nature 637, online 8 Jan 2025): in 2.8 s it outperforms an ensemble of the strongest baselines tuned for 4 h (classification), dominant up to 10,000 samples and 500 features; pretrained on synthetic data — [PubMed](https://pubmed.ncbi.nlm.nih.gov/39780007/); [Freiburg press release](https://uni-freiburg.de/en/new-ai-model-tabpfn-enables-faster-and-more-accurate-predictions-on-small-tabular-data-sets/)
- tabpfn 10.3.0 (2026-11-26) defaults to TabPFN-3.5 (up to 1,000,000 rows and 20,000 features); reports for TabPFN-2.5 (arXiv 2511.08667), TabPFN-3 (arXiv 2605.13986) and TabPFN-3.5 (arXiv 2609.17895); code Apache-2.0, TabPFN-2.5/2.6/3/3.5 weights non-commercial and gated by a licence-acceptance login; TabPFN-2 weights under the Prior Labs License (Apache-2.0 plus attribution) — [PyPI README](https://pypi.org/project/tabpfn/)
- TabICLv2 (ICML 2026, arXiv 2602.11139) and TabICL (ICML 2025, arXiv 2502.05564): classification and regression, scikit-learn API, "permissive license" (BSD-3 code), KV caching, default checkpoints dated 2026-02-12 — [README](https://raw.githubusercontent.com/soda-inria/tabicl/main/README.md); [PyPI](https://pypi.org/project/tabicl/)

**14. Very deep networks for self-supervised RL.**
- Scaling depth up to 1024 layers in contrastive RL improves performance 2× to 50× on locomotion and manipulation tasks, with jumps at critical depths (8 layers on Ant Big Maze, 64 on Humanoid U-Maze); NeurIPS 2025 best paper — [arXiv 2503.14858](https://arxiv.org/abs/2503.14858); [NeurIPS blog](https://blog.neurips.cc/2025/11/26/announcing-the-neurips-2025-best-paper-awards/)
- Official code is JAX/Brax on top of JaxGCRL, Apache-2.0; residual block = four (Dense, LayerNorm, Swish) units plus identity skip; depth // 4 blocks; LeCun-uniform init; critic logits = −L2 distance, InfoNCE plus 0.1·logsumexp² penalty — [train.py](https://raw.githubusercontent.com/wang-kevin3290/scaling-crl/main/train.py); [README](https://raw.githubusercontent.com/wang-kevin3290/scaling-crl/main/README.md)

**15. Conformal prediction and risk control.**
- Conformal risk control picks λ̂ so that E[L_{n+1}(λ̂)] ≤ α for any monotone loss; the official algorithm is a 5-line function; MIT — [README](https://raw.githubusercontent.com/aangelopoulos/conformal-risk/main/README.md); [get_lhat.py](https://raw.githubusercontent.com/aangelopoulos/conformal-risk/main/core/get_lhat.py)
- TorchCP's conformal quantile uses level ceil((n + 1)(1 − α))/n; its licence file is LGPL-3.0 — [TorchCP 1.2.1 wheel](https://pypi.org/project/torchcp/)
- Adoption: MAPIE 1.0.0 (2025-05-22) to 1.6.0 (2026-10-19), BSD-3 — [PyPI](https://pypi.org/project/mapie/)
- LLM direction: conformal factuality filters claims so output stays correct with a chosen probability — [arXiv 2402.10978](https://arxiv.org/abs/2402.10978); SAFER (ICLR 2026) combines abstention-aware sampling with conformal filtering — [arXiv 2510.10193](https://arxiv.org/pdf/2510.10193v3)

**16. Sparse autoencoders, transcoders, attribution graphs.**
- TopK SAEs (Gao et al., ICLR 2025 oral) fix the number of active latents with TopK instead of an L1 penalty and report cleaner scaling; a 16M-latent SAE on GPT-4 activations — [arXiv 2406.04093](https://arxiv.org/abs/2406.04093); [ICLR](https://iclr.cc/virtual/2025/oral/31752)
- SAELens (MIT) 6.56.6 released 2026-12-02 and ships TopK, BatchTopK, Matryoshka BatchTopK, JumpReLU, gated, temporal SAEs and transcoders; TopK AuxK loss: dead latents reconstruct the detached residual with k_aux = d_in // 2, scaled by min(n_dead/k_aux, 1) — [PyPI](https://pypi.org/project/sae-lens/); [sae_lens 6.56.6 wheel, saes/topk_sae.py](https://pypi.org/project/sae-lens/)
- circuit-tracer: Anthropic's open-source attribution-graph library (announced 29 May 2025), MIT, 3.0k stars, transcoders for Gemma-2 2B, Llama-3.2 1B, Qwen-3 (0.6B-14B), GPT-OSS 20B, Gemma-3 and Llama 3.1 8B Instruct; PyPI 0.5.5 on 2026-11-25 — [Anthropic](https://anthropic.com/research/open-source-circuit-tracing); [GitHub](https://github.com/safety-research/circuit-tracer); [LICENSE](https://raw.githubusercontent.com/safety-research/circuit-tracer/main/LICENSE); [PyPI](https://pypi.org/project/circuit-tracer/)
- Limitation: on a probing task, Gemma Scope SAEs significantly underperform linear probes, partly due to "feature absorption" — [arXiv 2409.14507](https://arxiv.org/pdf/2409.14507v4)

### Inferences
- Impact scores weigh adoption in widely used libraries (diffusers, PyG, SAELens, MAPIE, open_clip) more than paper novelty; that is why older but dominant methods (flow matching, GraphGPS, FNO) keep high impact scores while marked as older.
- Rows 1, 2 and 3 share one data contract (a batch of samples, a noise source, a velocity or generator network), so one NNx "continuous-time generative" objective family covers all three with small increments.
- Non-commercial licences on LeJEPA code, py-meanflow, flow_matching, DINOv3 and the newest TabPFN/TimesFM weights mean NNx should write clean-room implementations from the papers (the algorithms are short) and treat non-commercial weights only as optional, user-supplied baselines.

### Gaps
- Star counts were read from GitHub pages via WebFetch for a few repos only (lejepa 1.4k, MeanFlow 629, py-meanflow 370, circuit-tracer 3.0k, LLaDA 4.0k); download statistics (pypistats) were not reachable.
- REPA's venue (ICLR 2025 oral in my background knowledge) and JiT's title and date were not verified in this session.
- No NeurIPS 2026 award list existed in search results on 2026-12-03.
- Test-time adaptation was not researched in depth; I found no dominant 2025-26 TTA method with code during this pass.
- Moirai 2.0 details and Chronos-2 weight licence were not verified (Hugging Face API unreachable from the container).

## Q2. What is each method's core mechanism as PyTorch code?

### Takeaway
Fifteen of the sixteen methods have a core of 27-70 lines of self-contained PyTorch or NumPy, each run on CPU here (V-JEPA 2 reuses NNx's existing JEPA objective, so it gets no separate block). Most are condensed from official code (torchcfm, py-meanflow and meanflow, the drifting notebook, REPA, LLaDA and MDLM, LeJEPA, DINOv2/v3, open_clip, Chronos, scaling-crl, conformal-risk, SAELens logic); the EGNN layer, the classic FNO layer, the PINN loss, the PFN prior and the APS and CQR scores are written from the papers, as each header says. The later NNx rewrite should keep the provenance comments, because three official sources are non-commercial.

### Cited Findings
Provenance for every block is in its header comment and in the Q1 citations. "Measured" lines report the block's own `__main__` demo run in this container.

#### 1. Flow matching (CFM / OT-CFM / x-prediction) + Euler/Heun sampler — official-derived (torchcfm path, JiT x-prediction)
Measured: after 1,500 steps on a 4-mode 2-D mixture (mode std 0.1, so perfect samples give a median nearest-mode distance of about 0.118), median distance 0.112 (v-pred), 0.142 (OT-CFM), 0.136 (x-pred, logit-normal t), sampled with 20 Heun steps.
```python
# Flow matching / rectified flow (CFM, OT-CFM, JiT-style x-prediction) + Euler/Heun sampler with CFG.
# Path and target follow torchcfm (MIT): x_t = t*x1 + (1-t)*x0 (+ sigma*eps), u_t = x1 - x0  (t=0 noise, t=1 data).
# Logit-normal t follows SD3 (Esser et al. 2024); x-prediction follows JiT (Li & He 2025, MIT): v = (x_pred - z)/(1-t).
import torch, torch.nn as nn

def sample_t(n, mode="uniform", m=0.0, s=1.0, device=None):
    if mode == "uniform":
        return torch.rand(n, device=device)
    return torch.sigmoid(m + s * torch.randn(n, device=device))          # logit-normal

def ot_pair(x0, x1):
    """Exact minibatch OT coupling (torchcfm uses POT's emd and samples the plan; for equal uniform
    batches the optimal plan is a permutation, found here with the Hungarian algorithm)."""
    from scipy.optimize import linear_sum_assignment
    cost = torch.cdist(x0.flatten(1), x1.flatten(1)).pow(2).detach().cpu().numpy()
    r, c = linear_sum_assignment(cost)
    return x0[torch.as_tensor(r, device=x0.device)], x1[torch.as_tensor(c, device=x1.device)]

def fm_loss(net, x1, *, pred="v", sigma=0.0, t_mode="uniform", ot=False, t_eps=0.05):
    x0 = torch.randn_like(x1)
    if ot:
        x0, x1 = ot_pair(x0, x1)
    t = sample_t(x1.shape[0], t_mode, device=x1.device)
    tt = t.view(-1, *([1] * (x1.dim() - 1)))
    xt = tt * x1 + (1 - tt) * x0 + sigma * torch.randn_like(x1)
    ut = x1 - x0
    out = net(xt, t)
    if pred == "x":                                                     # JiT: net predicts clean x, loss on v
        out = (out - xt) / (1 - tt).clamp_min(t_eps)
        ut = (x1 - xt) / (1 - tt).clamp_min(t_eps)
    return (out - ut).pow(2).mean()

@torch.no_grad()
def fm_sample(net, shape, steps=50, method="euler", pred="v", t_eps=0.05, guide=None, generator=None):
    """guide(x, t) -> velocity overrides net (e.g. CFG: v_u + w*(v_c - v_u))."""
    x = torch.randn(shape, generator=generator)
    ts = torch.linspace(0.0, 1.0, steps + 1)
    def vel(x, t):
        tb = t.expand(x.shape[0])
        if guide is not None:
            return guide(x, tb)
        out = net(x, tb)
        return out if pred == "v" else (out - x) / (1 - t).clamp_min(t_eps)
    for i in range(steps):
        t, tn = ts[i], ts[i + 1]
        d = vel(x, t)
        if method == "heun" and i < steps - 1:
            d = 0.5 * (d + vel(x + (tn - t) * d, tn))
        x = x + (tn - t) * d
    return x

class VNet(nn.Module):                     # same forward(x, t) contract as nnx.diffusion.DiffusionMLP
    def __init__(self, d=2, h=128):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d + 1, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, d))
    def forward(self, x, t):
        return self.f(torch.cat([x, t[:, None]], 1))

if __name__ == "__main__":
    torch.manual_seed(0)
    centers = torch.tensor([[2., 0], [-2, 0], [0, 2], [0, -2]])
    data = lambda n: centers[torch.randint(0, 4, (n,))] + 0.1 * torch.randn(n, 2)
    for pred, ot in [("v", False), ("v", True), ("x", False)]:
        net = VNet(); opt = torch.optim.Adam(net.parameters(), 2e-3)
        for step in range(1500):
            loss = fm_loss(net, data(256), pred=pred, ot=ot, t_mode="logit_normal" if pred == "x" else "uniform")
            opt.zero_grad(); loss.backward(); opt.step()
        xs = fm_sample(net, (2000, 2), steps=20, method="heun", pred=pred)
        dist = torch.cdist(xs, centers).min(1).values
        print(f"pred={pred} ot={ot} loss={loss.item():.3f} median dist to nearest mode={dist.median():.3f}")
```

#### 2. MeanFlow — official-derived (py-meanflow loss, CC BY-NC-SA; JAX (t, r) sampler, MIT)
Measured: 1,500 steps, batch 256, 26 s single-thread; median nearest-mode distance 0.110 at 1 NFE and 0.042 at 2 NFE (below the 0.118 of true samples, so the 2-step toy is under-dispersed; this is a smoke test, not a quality claim). Parameter gradients flow through the primal output of `torch.func.jvp`, as the official repo relies on.
```python
# MeanFlow (Geng et al., NeurIPS 2025 oral). Loss follows the official PyTorch repo
# (Gsunshine/py-meanflow, meanflow/models/meanflow.py, CC BY-NC-SA 4.0) and the (t, r) sampler follows the
# official JAX repo (Gsunshine/meanflow, MIT): logit-normal(P_mean=-0.4, P_std=1.0), r=t for 75% of the batch,
# adaptive weight (loss + 0.01)^1.0. Convention: t=0 data, t=1 noise; the net predicts the AVERAGE velocity
# u(z, t, h) over [r, t] with h = t - r.
import torch, torch.nn as nn

def sample_tr(n, P_mean=-0.4, P_std=1.0, data_proportion=0.75, device=None):
    t = torch.sigmoid(torch.randn(n, device=device) * P_std + P_mean)
    r = torch.sigmoid(torch.randn(n, device=device) * P_std + P_mean)
    t, r = torch.maximum(t, r), torch.minimum(t, r)
    r = torch.where(torch.arange(n, device=device) < int(n * data_proportion), t, r)   # r = t: plain FM
    return t, r

def meanflow_loss(net, x, norm_p=1.0, norm_eps=0.01):
    shape = (-1,) + (1,) * (x.dim() - 1)
    e = torch.randn_like(x)
    t, r = sample_tr(x.shape[0], device=x.device)
    z = (1 - t.view(shape)) * x + t.view(shape) * e
    v = e - x                                                    # instantaneous velocity of the linear path
    u_fn = lambda z, t, r: net(z, t, t - r)
    # forward-mode JVP along (dz/dt, dt/dt, dr/dt) = (v, 1, 0) gives u and d/dt u(z_t, t, r) in one pass
    u, dudt = torch.func.jvp(u_fn, (z, t, r), (v, torch.ones_like(t), torch.zeros_like(r)))
    u_tgt = (v - (t - r).view(shape) * dudt).detach()           # MeanFlow identity, stop-gradient target
    loss = (u - u_tgt).pow(2).flatten(1).sum(1)
    w = (loss.detach() + norm_eps).pow(norm_p)                   # adaptive loss weighting
    return (loss / w).mean()

@torch.no_grad()
def meanflow_sample(net, shape, steps=1, generator=None):
    z = torch.randn(shape, generator=generator)
    ts = torch.linspace(1.0, 0.0, steps + 1)
    for i in range(steps):                                       # z_r = z_t - (t - r) * u(z_t, t, t - r)
        t, r = ts[i].expand(shape[0]), ts[i + 1].expand(shape[0])
        z = z - (t - r).view((-1,) + (1,) * (len(shape) - 1)) * net(z, t, t - r)
    return z

class UNet(nn.Module):                      # toy u(z, t, h): conditioning on (t, h) as py-meanflow does
    def __init__(self, d=2, h=256):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d + 2, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                               nn.Linear(h, h), nn.SiLU(), nn.Linear(h, d))
    def forward(self, z, t, h):
        return self.f(torch.cat([z, t[:, None], h[:, None]], 1))

if __name__ == "__main__":
    torch.manual_seed(0)
    centers = torch.tensor([[2., 0], [-2, 0], [0, 2], [0, -2]])
    data = lambda n: centers[torch.randint(0, 4, (n,))] + 0.1 * torch.randn(n, 2)
    net = UNet(); opt = torch.optim.Adam(net.parameters(), 1e-3)
    for step in range(1500):
        loss = meanflow_loss(net, data(256)); opt.zero_grad(); loss.backward(); opt.step()
    assert all(p.grad is not None for p in net.parameters())
    for k in (1, 2):
        xs = meanflow_sample(net, (2000, 2), steps=k)
        print(f"MeanFlow {k}-NFE: median dist to nearest mode = {torch.cdist(xs, centers).min(1).values.median():.3f}")
```

#### 3. Drifting Models — official code (toy notebook, verbatim functions)
Measured: 1,000 steps, batch 1,024, 54 s; median nearest-mode distance 0.060 (data noise 0.05, so about 0.059 ideal) and balanced mode counts [452, 480, 508, 560] from a single forward pass.
```python
# Drifting Models (Deng, Li, Li, Du, He; arXiv 2602.04770, NeurIPS 2026 oral). Verbatim core of the
# official PyTorch toy notebook (lambertae/lambertae.github.io .../drifting_model_demo.ipynb; repo MIT).
# A one-step generator f(noise) is trained so its samples follow a drift field V that attracts them to data
# (positives) and repels them from each other (negatives); loss = MSE(gen, stopgrad(gen + V)).
import torch, torch.nn as nn, torch.nn.functional as F

def compute_drift(gen, pos, temp=0.05):
    targets = torch.cat([gen, pos], dim=0)
    G = gen.shape[0]
    dist = torch.cdist(gen, targets)
    dist[:, :G].fill_diagonal_(1e6)                       # mask self
    kernel = (-dist / temp).exp()                         # unnormalized kernel
    normalizer = kernel.sum(dim=-1, keepdim=True) * kernel.sum(dim=-2, keepdim=True)
    normalizer = normalizer.clamp_min(1e-12).sqrt()       # normalize along both dimensions
    normalized_kernel = kernel / normalizer
    pos_coeff = normalized_kernel[:, G:] * normalized_kernel[:, :G].sum(dim=-1, keepdim=True)
    pos_V = pos_coeff @ targets[G:]
    neg_coeff = normalized_kernel[:, :G] * normalized_kernel[:, G:].sum(dim=-1, keepdim=True)
    neg_V = neg_coeff @ targets[:G]
    return pos_V - neg_V

def drifting_loss(gen, pos, temp=0.05):
    with torch.no_grad():
        target = (gen + compute_drift(gen, pos, temp)).detach()
    return F.mse_loss(gen, target)

if __name__ == "__main__":
    torch.manual_seed(42)
    centers = torch.tensor([[-0.5, -0.5], [-0.5, 0.5], [0.5, -0.5], [0.5, 0.5]])
    data = lambda n: centers[torch.randint(0, 4, (n,))] + 0.05 * torch.randn(n, 2)
    gen_net = nn.Sequential(nn.Linear(32, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(),
                            nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 2))
    opt = torch.optim.Adam(gen_net.parameters(), 1e-3)
    for step in range(1000):                               # notebook: 2000 steps, batch 2048
        loss = drifting_loss(gen_net(torch.randn(1024, 32)), data(1024))
        opt.zero_grad(); loss.backward(); opt.step()
    xs = gen_net(torch.randn(2000, 32)).detach()
    d = torch.cdist(xs, centers).min(1).values
    counts = torch.bincount(torch.cdist(xs, centers).argmin(1), minlength=4)
    print(f"drifting 1-NFE median dist={d.median():.3f} mode counts={counts.tolist()} loss={loss.item():.2e}")
```

#### 4. REPA — official-derived (SILoss)
Measured: runs; projection loss falls from 0 toward −1 as the tapped layer aligns with the target features (−0.12 after 30 steps on random stand-in features). REPA-E additionally back-propagates the alignment loss into the VAE (with stop-gradient on the diffusion loss to the VAE); RAE swaps the VAE for a frozen representation encoder plus decoder. Neither change alters this core.
```python
# REPA (Yu et al., "Representation Alignment for Generation"). Condensed from the official SILoss
# (sihyun-yu/REPA loss.py, MIT): linear interpolant (t=0 data, t=1 noise), v-prediction, plus a projection loss
# = negative cosine similarity between an MLP projection of an intermediate DiT/SiT hidden state and frozen
# encoder (DINOv2) patch features of the clean image. The model must return (v_pred, [projected tokens]).
import torch, torch.nn as nn, torch.nn.functional as F

def repa_losses(model, x, zs, lam=0.5, weighting="uniform", **model_kwargs):
    """x: clean latents (B, C, H, W); zs: list of frozen-encoder features, each (B, N, D_enc)."""
    B = x.shape[0]
    if weighting == "uniform":
        t = torch.rand(B, 1, 1, 1, device=x.device)
    else:                                          # "lognormal" (EDM-style sigma -> t for the linear path)
        sigma = torch.randn(B, 1, 1, 1, device=x.device).exp(); t = sigma / (1 + sigma)
    noise = torch.randn_like(x)
    x_t = (1 - t) * x + t * noise                  # alpha_t = 1 - t, sigma_t = t
    target = noise - x                             # d_alpha * x + d_sigma * noise
    v_pred, zs_tilde = model(x_t, t.flatten(), **model_kwargs)
    denoise = (v_pred - target).pow(2).mean(dim=(1, 2, 3)).mean()
    proj = 0.0
    for z, z_tilde in zip(zs, zs_tilde):           # mean over tokens of -cos(z, z_tilde)
        proj = proj + (-(F.normalize(z, dim=-1) * F.normalize(z_tilde, dim=-1)).sum(-1)).mean()
    proj = proj / len(zs)
    return denoise + lam * proj, denoise, proj

class TinySiT(nn.Module):                          # patchify -> transformer; projector taps block `align_depth`
    def __init__(self, C=4, H=8, p=2, d=64, depth=4, align_depth=2, enc_dim=32):
        super().__init__()
        self.p, self.align_depth, n = p, align_depth, (H // p) ** 2
        self.inp, self.t_emb = nn.Linear(C * p * p, d), nn.Linear(1, d)
        self.pos = nn.Parameter(torch.zeros(1, n, d))
        self.blocks = nn.ModuleList(nn.TransformerEncoderLayer(d, 4, 4 * d, batch_first=True) for _ in range(depth))
        self.proj = nn.Sequential(nn.Linear(d, 128), nn.SiLU(), nn.Linear(128, enc_dim))
        self.out = nn.Linear(d, C * p * p)
    def forward(self, x, t):
        B, C, H, W = x.shape; p = self.p
        tok = x.unfold(2, p, p).unfold(3, p, p).permute(0, 2, 3, 1, 4, 5).reshape(B, -1, C * p * p)
        h = self.inp(tok) + self.pos + self.t_emb(t[:, None])[:, None]
        for i, blk in enumerate(self.blocks):
            h = blk(h)
            if i + 1 == self.align_depth: z_tilde = self.proj(h)
        out = self.out(h).reshape(B, H // p, W // p, C, p, p).permute(0, 3, 1, 4, 2, 5).reshape(B, C, H, W)
        return out, [z_tilde]

if __name__ == "__main__":
    torch.manual_seed(0)
    m = TinySiT(); opt = torch.optim.AdamW(m.parameters(), 1e-3)
    x = torch.randn(16, 4, 8, 8); zs = [torch.randn(16, 16, 32)]   # stand-in for frozen DINOv2 tokens
    for s in range(30):
        loss, d, pj = repa_losses(m, x, zs); opt.zero_grad(); loss.backward(); opt.step()
    print(f"REPA total={loss.item():.3f} denoise={d.item():.3f} proj={pj.item():.3f} (proj -> -1 when aligned)")
```

#### 5. Masked diffusion LM (LLaDA loss, MDLM-equivalent; LLaDA low-confidence sampler) — official-derived
Measured: 2,000 steps on a toy "successor" language; samples have 100% correct successor pairs (300 steps gave 28%).
```python
# Masked diffusion language modelling. Training loss = LLaDA's official pre-training recipe
# (ML-GSAI/LLaDA GUIDELINES.md); it equals MDLM's continuous-time SUBS NELBO for the linear schedule
# alpha_t = 1 - t (kuleshov-group/mdlm, Apache-2.0). Sampler = LLaDA generate.py low-confidence remasking
# (semi-autoregressive blocks), condensed (no CFG / EOS tweaks). The model is a BIDIRECTIONAL transformer.
import torch, torch.nn as nn, torch.nn.functional as F

def forward_process(input_ids, mask_id, eps=1e-3):
    b, l = input_ids.shape
    t = torch.rand(b, device=input_ids.device)
    p_mask = ((1 - eps) * t + eps)[:, None].expand(b, l)                 # per-sequence mask ratio
    masked = torch.rand((b, l), device=input_ids.device) < p_mask
    return torch.where(masked, mask_id, input_ids), masked, p_mask

def masked_diffusion_loss(model, input_ids, mask_id):
    noisy, masked, p_mask = forward_process(input_ids, mask_id)
    logits = model(noisy)                                                 # (B, L, V)
    token_loss = F.cross_entropy(logits[masked], input_ids[masked], reduction="none") / p_mask[masked]
    return token_loss.sum() / (input_ids.shape[0] * input_ids.shape[1])

@torch.no_grad()
def generate(model, prompt, mask_id, gen_length=32, steps=32, block_length=32, temperature=0.0):
    x = torch.full((prompt.shape[0], prompt.shape[1] + gen_length), mask_id, dtype=torch.long)
    x[:, :prompt.shape[1]] = prompt
    n_blocks = gen_length // block_length; steps //= n_blocks
    for blk in range(n_blocks):
        lo, hi = prompt.shape[1] + blk * block_length, prompt.shape[1] + (blk + 1) * block_length
        n_masked = (x[:, lo:hi] == mask_id).sum(1)
        per_step = (n_masked // steps)[:, None].repeat(1, steps)          # tokens to unmask per step
        for j in range(x.shape[0]):
            per_step[j, : int(n_masked[j] % steps)] += 1
        for i in range(steps):
            mask_index = x == mask_id
            logits = model(x).double()
            noisy = logits if temperature == 0 else logits.exp() / (-torch.log(torch.rand_like(logits))) ** temperature
            x0 = noisy.argmax(-1)                                         # Gumbel-max sample (argmax at T=0)
            conf = torch.gather(F.softmax(logits, -1), -1, x0[..., None]).squeeze(-1)
            conf[:, hi:] = -float("inf")                                  # only the current block
            x0 = torch.where(mask_index, x0, x)
            conf = torch.where(mask_index, conf, -float("inf"))
            for j in range(x.shape[0]):                                   # commit the most confident tokens
                idx = conf[j].topk(int(per_step[j, i])).indices
                x[j, idx] = x0[j, idx]
    return x

class BiTransformer(nn.Module):                                           # no causal mask
    def __init__(self, vocab, d=64, L=2, max_len=64):
        super().__init__()
        self.emb, self.pos = nn.Embedding(vocab, d), nn.Parameter(torch.zeros(1, max_len, d))
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 4 * d, batch_first=True), L)
        self.out = nn.Linear(d, vocab)
    def forward(self, ids):
        return self.out(self.enc(self.emb(ids) + self.pos[:, : ids.shape[1]]))

if __name__ == "__main__":
    torch.manual_seed(0)
    V, MASK, L = 11, 10, 16                       # tokens 0..9, MASK=10; data: ascending runs a, a+1, ... mod 10
    data = lambda n: (torch.randint(0, 10, (n, 1)) + torch.arange(L)) % 10
    m = BiTransformer(V); opt = torch.optim.AdamW(m.parameters(), 1e-3)
    for s in range(2000):
        loss = masked_diffusion_loss(m, data(64), MASK); opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    out = generate(m, data(8)[:, :4], MASK, gen_length=12, steps=12, block_length=12)
    ok = ((out[:, 1:] - out[:, :-1]) % 10 == 1).float().mean()
    print(f"MDLM loss={loss.item():.3f}; fraction of correct successor pairs in samples={ok:.2f}")
```

#### 6. LeJEPA / SIGReg — official code (MINIMAL.md; CC BY-NC 4.0, reimplement for NNx)
Measured: SIGReg statistic 1.05 for Gaussian embeddings vs 79.95 for collapsed ones; 200 steps with 4 views in 31 s keep every embedding dimension's std ≥ 0.58 (no collapse) without EMA or stop-gradient.
```python
# LeJEPA / SIGReg (Balestriero & LeCun, arXiv 2511.08544). SIGReg + loss lines are the official MINIMAL.md
# code (rbalestr-lab/lejepa, CC BY-NC 4.0 -- reimplement from the paper for a permissively licensed library),
# with the hard-coded device="cuda" replaced by proj.device and a seedable generator added.
import torch, torch.nn as nn

class SIGReg(nn.Module):
    """Sketched Isotropic Gaussian Regularizer: Epps-Pulley test of N(0,1) on random 1-D projections,
    integrated over [0, 3] with the CF symmetry (weights doubled)."""
    def __init__(self, knots=17, num_slices=256):
        super().__init__()
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.num_slices = num_slices
        self.register_buffer("t", t); self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)
    def forward(self, proj, generator=None):                  # proj: (..., N, D)
        A = torch.randn(proj.size(-1), self.num_slices, device=proj.device, generator=generator)
        A = A.div_(A.norm(p=2, dim=0))
        x_t = (proj @ A).unsqueeze(-1) * self.t                # (..., N, S, K)
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights) * proj.size(-2)
        return statistic.mean()

def lejepa_loss(proj, sigreg, lamb=0.02):
    """proj: (V, N, K) projector outputs for V augmented views of N images (MINIMAL.md layout)."""
    inv_loss = (proj.mean(0) - proj).square().mean()          # views predict the mean view embedding
    sigreg_loss = sigreg(proj)                                 # per-view SIGReg, averaged
    return sigreg_loss * lamb + inv_loss * (1 - lamb), inv_loss, sigreg_loss

if __name__ == "__main__":
    torch.manual_seed(0)
    sig = SIGReg()
    g = torch.randn(4, 512, 16); c = torch.randn(4, 512, 1).expand(4, 512, 16)   # gaussian vs collapsed
    print(f"SIGReg gaussian={sig(g):.3f} collapsed={sig(c):.3f}")
    enc = nn.Sequential(nn.Linear(20, 128), nn.ReLU(), nn.Linear(128, 16))
    opt = torch.optim.AdamW(enc.parameters(), 1e-3)
    base = torch.randn(256, 20)
    for s in range(200):
        views = torch.stack([base + 0.3 * torch.randn_like(base) for _ in range(4)])    # V=4 views
        loss, inv, sr = lejepa_loss(enc(views), sig)
        opt.zero_grad(); loss.backward(); opt.step()
    z = enc(base).detach()
    print(f"after 200 steps: inv={inv:.4f} sigreg={sr:.3f}; embedding std per dim (min)={z.std(0).min():.3f}")
```

#### 7. DINOv2/DINOv3 losses (DINO centering/sharpening, KoLeo, Gram anchoring) — official-derived
Measured: runs; Gram loss is 0 for identical features and positive otherwise. The full recipe adds multi-crop, iBOT masked-token loss, Sinkhorn-Knopp centering (in the official file) and an EMA teacher.
```python
# DINOv2/DINOv3 self-distillation core. DINOLoss (centering + sharpening) and KoLeo are condensed from
# facebookresearch/dinov2 (Apache-2.0; distributed reductions removed); GramLoss is verbatim in logic from
# facebookresearch/dinov3 dinov3/loss/gram_loss.py (DINOv3 License, custom; reimplement from the paper).
import torch, torch.nn as nn, torch.nn.functional as F

class DINOLoss(nn.Module):
    def __init__(self, out_dim, student_temp=0.1, center_momentum=0.9):
        super().__init__()
        self.student_temp, self.center_momentum = student_temp, center_momentum
        self.register_buffer("center", torch.zeros(1, out_dim))
    @torch.no_grad()
    def softmax_center_teacher(self, teacher_logits, teacher_temp):          # centering + sharpening
        return F.softmax((teacher_logits - self.center) / teacher_temp, dim=-1)
    @torch.no_grad()
    def update_center(self, teacher_logits):                                 # EMA of the batch mean
        self.center.mul_(self.center_momentum).add_(teacher_logits.mean(0, keepdim=True), alpha=1 - self.center_momentum)
    def forward(self, student_logits_list, teacher_probs_list):
        total = 0.0
        for s in student_logits_list:
            lsm = F.log_softmax(s / self.student_temp, dim=-1)
            for t in teacher_probs_list:
                total = total - (t * lsm).sum(-1).mean()
        return total

def koleo_loss(x, eps=1e-8):                                                 # spreads features uniformly
    x = F.normalize(x.float(), eps=eps, p=2, dim=-1)
    dots = x @ x.t()
    dots.view(-1)[:: x.shape[0] + 1].fill_(-1)                               # exclude self
    nn_idx = dots.argmax(1)
    return -torch.log(F.pairwise_distance(x, x[nn_idx], eps=1e-8) + eps).mean()

def gram_loss(student_patches, gram_teacher_patches, remove_neg=True):     # DINOv3 Gram anchoring
    s = F.normalize(student_patches.float(), dim=-1)                         # (B, N, D)
    t = F.normalize(gram_teacher_patches.float(), dim=-1)
    s_sim, t_sim = s @ s.transpose(-1, -2), t @ t.transpose(-1, -2)          # patch-patch similarity
    if remove_neg:
        s_sim, t_sim = s_sim.clamp_min(0.0), t_sim.clamp_min(0.0)
    return F.mse_loss(s_sim, t_sim)

if __name__ == "__main__":
    torch.manual_seed(0)
    K, B = 64, 32
    loss_fn = DINOLoss(K)
    student, teacher = nn.Linear(16, K), nn.Linear(16, K)
    teacher.load_state_dict(student.state_dict()); [p.requires_grad_(False) for p in teacher.parameters()]
    opt = torch.optim.SGD(student.parameters(), 0.1)
    x = torch.randn(256, 16)
    for step in range(100):
        idx = torch.randint(0, 256, (B,)); v1, v2 = x[idx] + 0.1 * torch.randn(B, 16), x[idx] + 0.1 * torch.randn(B, 16)
        t_logits = torch.cat([teacher(v1), teacher(v2)])
        t_probs = loss_fn.softmax_center_teacher(t_logits, 0.04).chunk(2)
        loss = loss_fn([student(v2), student(v1)], list(t_probs)) + 0.1 * koleo_loss(student(v1))
        opt.zero_grad(); loss.backward(); opt.step(); loss_fn.update_center(t_logits)
        with torch.no_grad():                                                # EMA teacher (NNx update_ema)
            for pt, ps in zip(teacher.parameters(), student.parameters()): pt.mul_(0.99).add_(ps, alpha=0.01)
    v = torch.randn(2, 9, 8)
    print(f"DINO loss={loss.item():.3f}; gram(same feats)={gram_loss(v, v):.1e} gram(random)={gram_loss(v, torch.randn(2, 9, 8)):.3f}")
```

#### 8. SigLIP sigmoid pairwise loss — official-derived (open_clip)
Measured: 300 steps in 20 s; retrieval@1 = 1.00 on 512 paired items; learned t ≈ 11.7, b ≈ −11.0.
```python
# SigLIP / SigLIP 2 pairwise sigmoid loss. Condensed from open_clip's SigLipLoss (MIT; single device);
# init logit_scale = log(10), logit_bias = -10 as in open_clip's SigLIP configs and the SigLIP paper.
import math, torch, torch.nn as nn, torch.nn.functional as F

class SigmoidPairLoss(nn.Module):
    def __init__(self, init_scale=math.log(10.0), init_bias=-10.0):
        super().__init__()
        self.logit_scale = nn.Parameter(torch.tensor(init_scale))   # t' with temperature t = exp(t')
        self.logit_bias = nn.Parameter(torch.tensor(init_bias))
    def forward(self, img, txt):                                   # (B, D) each, L2-normalized inside
        img, txt = F.normalize(img, dim=-1), F.normalize(txt, dim=-1)
        logits = (self.logit_scale.exp() * img @ txt.T + self.logit_bias).float()
        labels = 2 * torch.eye(len(img), device=img.device, dtype=logits.dtype) - 1   # +1 diag, -1 off-diag
        return -F.logsigmoid(labels * logits).sum() / img.shape[0]

if __name__ == "__main__":
    torch.manual_seed(0)
    lat = torch.randn(512, 8)
    fi, ft, crit = nn.Linear(8, 32), nn.Linear(8, 32), SigmoidPairLoss()
    opt = torch.optim.Adam([*fi.parameters(), *ft.parameters(), *crit.parameters()], 1e-2)
    for s in range(300):
        idx = torch.randint(0, 512, (128,))
        loss = crit(fi(lat[idx] + 0.1 * torch.randn(128, 8)), ft(lat[idx] + 0.1 * torch.randn(128, 8)))
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        acc = (F.normalize(fi(lat), dim=-1) @ F.normalize(ft(lat), dim=-1).T).argmax(1).eq(torch.arange(512)).float().mean()
    print(f"SigLIP loss={loss.item():.3f} t={crit.logit_scale.exp().item():.1f} b={crit.logit_bias.item():.2f} retrieval@1={acc:.2f}")
```

#### 9. V-JEPA 2 — no separate code
The V-JEPA objective is the I-JEPA objective NNx already has (latent prediction against an EMA target) applied to 3-D tubelet tokens with multi-block spatio-temporal masks; the paper's differences are architectural and data-scale. I did not extract its official loss file, so no block is given.

#### 10. GraphGPS (PyG `GPSConv`) and EGNN — PyG usage + EGNN from the paper
Measured: GPS forward on a batch of 4 ring graphs with RWSE gives one output per graph; EGNN feature invariance error 6e-8 and coordinate equivariance error 2.4e-7 under a random rotation plus translation.
```python
# (a) GraphGPS layer via PyG's GPSConv (Rampasek et al. 2022; PyG MIT): local MPNN + global attention +
#     MLP per layer, with random-walk structural encodings (RWSE). Note GPSConv needs the PyG `batch`
#     vector for its per-graph attention.
# (b) EGNN layer (Satorras, Hoogeboom & Welling, ICML 2021), written from the paper's equations 3-6:
#     E(n)-equivariant coordinate updates + invariant feature updates.
import torch, torch.nn as nn
from torch_geometric.nn import GPSConv, GINEConv, global_add_pool
from torch_geometric.transforms import AddRandomWalkPE

class GPS(nn.Module):
    def __init__(self, in_dim, edge_dim, hidden=64, pe_dim=8, walk_length=16, layers=3, heads=4, out_dim=1):
        super().__init__()
        self.node = nn.Linear(in_dim, hidden - pe_dim)
        self.pe = nn.Sequential(nn.BatchNorm1d(walk_length), nn.Linear(walk_length, pe_dim))
        self.edge = nn.Linear(edge_dim, hidden)
        mlp = lambda: nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.convs = nn.ModuleList(GPSConv(hidden, GINEConv(mlp()), heads=heads, attn_type="multihead")
                                   for _ in range(layers))
        self.head = nn.Linear(hidden, out_dim)
    def forward(self, x, rwse, edge_index, edge_attr, batch):
        h = torch.cat([self.node(x), self.pe(rwse)], dim=-1)
        e = self.edge(edge_attr)
        for conv in self.convs:
            h = conv(h, edge_index, batch, edge_attr=e)
        return self.head(global_add_pool(h, batch))

class EGNNLayer(nn.Module):
    def __init__(self, d, m=64):
        super().__init__()
        self.phi_e = nn.Sequential(nn.Linear(2 * d + 1, m), nn.SiLU(), nn.Linear(m, m), nn.SiLU())
        self.phi_x = nn.Sequential(nn.Linear(m, m), nn.SiLU(), nn.Linear(m, 1))
        self.phi_h = nn.Sequential(nn.Linear(d + m, m), nn.SiLU(), nn.Linear(m, d))
    def forward(self, h, pos, edge_index):
        src, dst = edge_index                                   # message j=src -> i=dst
        rel = pos[dst] - pos[src]
        m_ij = self.phi_e(torch.cat([h[dst], h[src], rel.pow(2).sum(-1, keepdim=True)], -1))   # eq. 3
        deg = torch.zeros(h.shape[0], 1).index_add_(0, dst, torch.ones(dst.shape[0], 1)).clamp_min(1)
        pos = pos + torch.zeros_like(pos).index_add_(0, dst, rel * self.phi_x(m_ij)) / deg      # eq. 4 (C = 1/deg)
        m_i = torch.zeros(h.shape[0], m_ij.shape[1]).index_add_(0, dst, m_ij)                   # eq. 5
        return h + self.phi_h(torch.cat([h, m_i], -1)), pos                                       # eq. 6 (residual)

if __name__ == "__main__":
    torch.manual_seed(0)
    from torch_geometric.data import Data, Batch
    graphs = []
    for g in range(4):
        n = 6 + g; ei = torch.stack([torch.arange(n), (torch.arange(n) + 1) % n]); ei = torch.cat([ei, ei.flip(0)], 1)
        d = AddRandomWalkPE(walk_length=16, attr_name="rwse")(Data(x=torch.randn(n, 5), edge_index=ei, edge_attr=torch.randn(ei.shape[1], 3), num_nodes=n))
        graphs.append(d)
    b = Batch.from_data_list(graphs)
    print("GPS out", GPS(5, 3)(b.x, b.rwse, b.edge_index, b.edge_attr, b.batch).shape)
    layer = EGNNLayer(5); h, pos, ei = torch.randn(7, 5), torch.randn(7, 3), graphs[1].edge_index
    Q, _ = torch.linalg.qr(torch.randn(3, 3)); tr = torch.randn(3)
    h1, p1 = layer(h, pos, ei); h2, p2 = layer(h, pos @ Q.T + tr, ei)
    print(f"EGNN invariance |dh|={(h1-h2).abs().max():.1e} equivariance |dpos|={(p1 @ Q.T + tr - p2).abs().max():.1e}")
```

#### 11. FNO layer and PINN loss — paper-faithful (classic SpectralConv2d) and paper-derived
Measured: the same FNO weights run at 32×32 and 64×64 (resolution-independent); the PINN reaches max error 0.015 against sin(πx) after 1,500 steps.
```python
# (a) Fourier Neural Operator layer (Li et al., ICLR 2021), following the original SpectralConv2d
#     (neuraloperator, MIT): FFT -> keep the lowest `modes` frequencies (two corners of the rfft grid) ->
#     complex channel mixing -> iFFT, plus a pointwise 1x1 path. Resolution-independent weights.
# (b) Physics-informed loss (Raissi et al. 2019) for u'' = f on [0,1], u(0)=u(1)=0, via input autograd.
import torch, torch.nn as nn, torch.nn.functional as F

class SpectralConv2d(nn.Module):
    def __init__(self, cin, cout, modes1, modes2):
        super().__init__()
        self.cout, self.m1, self.m2 = cout, modes1, modes2
        scale = 1 / (cin * cout)
        self.w1 = nn.Parameter(scale * torch.rand(cin, cout, modes1, modes2, dtype=torch.cfloat))
        self.w2 = nn.Parameter(scale * torch.rand(cin, cout, modes1, modes2, dtype=torch.cfloat))
    def forward(self, x):                                          # x: (B, C, H, W)
        B, _, H, W = x.shape
        x_ft = torch.fft.rfft2(x)
        out = torch.zeros(B, self.cout, H, W // 2 + 1, dtype=torch.cfloat, device=x.device)
        out[:, :, : self.m1, : self.m2] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, : self.m1, : self.m2], self.w1)
        out[:, :, -self.m1 :, : self.m2] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, -self.m1 :, : self.m2], self.w2)
        return torch.fft.irfft2(out, s=(H, W))

class FNO2d(nn.Module):
    def __init__(self, cin=1, cout=1, width=32, modes=12, layers=4):
        super().__init__()
        self.lift = nn.Conv2d(cin + 2, width, 1)                    # + (x, y) grid coordinates
        self.spec = nn.ModuleList(SpectralConv2d(width, width, modes, modes) for _ in range(layers))
        self.skip = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in range(layers))
        self.proj = nn.Sequential(nn.Conv2d(width, 128, 1), nn.GELU(), nn.Conv2d(128, cout, 1))
    def forward(self, a):
        B, _, H, W = a.shape
        gy, gx = torch.meshgrid(torch.linspace(0, 1, H), torch.linspace(0, 1, W), indexing="ij")
        h = self.lift(torch.cat([a, gx.expand(B, 1, H, W), gy.expand(B, 1, H, W)], 1))
        for i, (s, w) in enumerate(zip(self.spec, self.skip)):
            h = s(h) + w(h)
            h = F.gelu(h) if i < len(self.spec) - 1 else h
        return self.proj(h)

def pinn_loss(u_net, f, n_col=128, bc_weight=10.0):
    x = torch.rand(n_col, 1, requires_grad=True)
    u = u_net(x)
    du = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
    d2u = torch.autograd.grad(du.sum(), x, create_graph=True)[0]
    residual = d2u - f(x)
    xb = torch.tensor([[0.0], [1.0]])
    return residual.pow(2).mean() + bc_weight * u_net(xb).pow(2).mean()

if __name__ == "__main__":
    torch.manual_seed(0)
    fno = FNO2d(modes=6, width=16)
    print("FNO out at 32x32", fno(torch.randn(2, 1, 32, 32)).shape, "and at 64x64", fno(torch.randn(2, 1, 64, 64)).shape)
    import math
    net = nn.Sequential(nn.Linear(1, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 1))
    opt = torch.optim.Adam(net.parameters(), 1e-2)
    f = lambda x: -(math.pi ** 2) * torch.sin(math.pi * x)          # exact u = sin(pi x)
    for s in range(1500):
        loss = pinn_loss(net, f); opt.zero_grad(); loss.backward(); opt.step()
    xs = torch.linspace(0, 1, 101)[:, None]
    print(f"PINN max error vs sin(pi x) = {(net(xs) - torch.sin(math.pi * xs)).abs().max():.3f}")
```

#### 12. Patch + instance-norm + quantile-loss forecaster (Chronos-Bolt/Chronos-2 core) — official-derived
Measured: 800 steps; empirical coverage of the [q10, q90] band = 0.79 (nominal 0.80).
```python
# Patch-based quantile forecaster core shared by Chronos-Bolt / Chronos-2 (amazon-science/chronos-forecasting,
# Apache-2.0): Patch (left NaN padding, unfold) and InstanceNorm (nan-aware loc/scale, optional arcsinh) are
# condensed from chronos_bolt.py; the quantile loss is the official 2*|(y - q)(1{y<=q} - tau)| summed over
# quantiles, mean over horizon and batch. The tiny MLP "encoder" stands in for the T5 / group-attention stack.
import torch, torch.nn as nn

class Patch(nn.Module):
    def __init__(self, size, stride): super().__init__(); self.size, self.stride = size, stride
    def forward(self, x):
        if x.shape[-1] % self.size:
            pad = torch.full((*x.shape[:-1], self.size - x.shape[-1] % self.size), torch.nan, dtype=x.dtype)
            x = torch.cat([pad, x], -1)
        return x.unfold(-1, self.size, self.stride)

class InstanceNorm(nn.Module):
    def __init__(self, eps=1e-5, use_arcsinh=False): super().__init__(); self.eps, self.asinh = eps, use_arcsinh
    def forward(self, x, loc_scale=None):
        if loc_scale is None:
            loc = torch.nan_to_num(torch.nanmean(x, -1, keepdim=True), nan=0.0)
            scale = torch.nan_to_num((x - loc).square().nanmean(-1, keepdim=True).sqrt(), nan=1.0)
            scale = torch.where(scale == 0, self.eps, scale)
        else:
            loc, scale = loc_scale
        y = (x - loc) / scale
        return (torch.arcsinh(y) if self.asinh else y), (loc, scale)
    def inverse(self, y, loc_scale):
        loc, scale = loc_scale
        return (torch.sinh(y) if self.asinh else y) * scale + loc

def quantile_loss(q_pred, target, quantiles, mask=None):        # q_pred (B, Q, H), target (B, H)
    target = target[:, None]
    mask = (~torch.isnan(target)).float() if mask is None else mask[:, None].float()
    target = torch.nan_to_num(target)
    loss = 2 * torch.abs((target - q_pred) * ((target <= q_pred).float() - quantiles.view(1, -1, 1))) * mask
    return loss.mean(-1).sum(-1).mean()

class TinyQuantileForecaster(nn.Module):
    def __init__(self, context=64, horizon=16, patch=8, d=64, quantiles=(0.1, 0.5, 0.9)):
        super().__init__()
        self.register_buffer("q", torch.tensor(quantiles)); self.h = horizon
        self.patch, self.norm = Patch(patch, patch), InstanceNorm()
        self.embed = nn.Linear(2 * patch, d)                     # values + observed-mask per patch (as Chronos-Bolt)
        self.body = nn.Sequential(nn.Flatten(), nn.Linear(d * (context // patch), 256), nn.GELU(), nn.Linear(256, len(quantiles) * horizon))
    def forward(self, context, target=None):
        z, ls = self.norm(context)
        p = self.patch(z); m = (~torch.isnan(p)).float()
        q = self.body(self.embed(torch.cat([torch.nan_to_num(p), m], -1))).view(-1, len(self.q), self.h)
        loss = None if target is None else quantile_loss(q, self.norm(target, ls)[0], self.q)
        return self.norm.inverse(q, (ls[0][:, None], ls[1][:, None])), loss

if __name__ == "__main__":
    torch.manual_seed(0)
    def batch(n):
        t = torch.arange(80).float(); ph = torch.rand(n, 1) * 6.28; amp = 1 + 5 * torch.rand(n, 1)
        y = 10 * torch.rand(n, 1) + amp * torch.sin(t / 4 + ph) + 0.3 * torch.randn(n, 80)
        return y[:, :64], y[:, 64:]
    m = TinyQuantileForecaster(); opt = torch.optim.Adam(m.parameters(), 1e-3)
    for s in range(800):
        c, f = batch(128); _, loss = m(c, f); opt.zero_grad(); loss.backward(); opt.step()
    c, f = batch(512); q, _ = m(c)
    print(f"quantile loss={loss.item():.3f}; coverage of [q10,q90]={((f >= q[:,0]) & (f <= q[:,2])).float().mean():.2f}")
```

#### 13. Prior-data fitted network (TabPFN training objective) — from the papers, not official code
Measured: 600 steps; in-context accuracy 0.82 on a fresh dataset from the prior with 200 labelled context rows.
```python
# Prior-data fitted network (PFN) training objective behind TabPFN (Muller et al. ICLR 2022; Hollmann et al.
# ICLR 2023 / Nature 2025). Written from the papers, NOT from PriorLabs code: sample a synthetic dataset from a
# prior (here a random-MLP structural prior), split it into context ("train") rows and query rows, and train a
# transformer to predict query labels given the labelled context in one forward pass. Query rows attend to
# context rows only. TabPFN v2 additionally tokenizes each cell and alternates attention over features and rows.
import torch, torch.nn as nn, torch.nn.functional as F

def sample_prior_dataset(n=128, d=5, n_classes=2):
    W1, W2 = torch.randn(d, 16) / d ** 0.5, torch.randn(16, 1) / 4
    x = torch.randn(n, d)
    logit = torch.tanh(x @ W1) @ W2 + 0.1 * torch.randn(n, 1)
    edges = torch.quantile(logit, torch.linspace(0, 1, n_classes + 1)[1:-1])   # balanced class thresholds
    y = torch.bucketize(logit.squeeze(1), edges)
    return x, y

class PFN(nn.Module):
    def __init__(self, d_in=5, n_classes=2, d=64, layers=3):
        super().__init__()
        self.x_enc, self.y_enc = nn.Linear(d_in, d), nn.Embedding(n_classes, d)
        self.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 4 * d, batch_first=True), layers)
        self.head = nn.Linear(d, n_classes)
    def forward(self, x_ctx, y_ctx, x_qry):                     # (B, Nc, d), (B, Nc), (B, Nq, d)
        tokens = torch.cat([self.x_enc(x_ctx) + self.y_enc(y_ctx), self.x_enc(x_qry)], 1)
        Nc, N = x_ctx.shape[1], tokens.shape[1]
        mask = torch.ones(N, N, dtype=torch.bool); mask[:, :Nc] = False   # True = blocked: all rows see context only
        return self.head(self.tf(tokens, mask=mask)[:, Nc:])

def pfn_step(model, batch_size=16, n=128, d=5, n_classes=2):
    data = [sample_prior_dataset(n, d, n_classes) for _ in range(batch_size)]
    x, y = torch.stack([a for a, _ in data]), torch.stack([b for _, b in data])
    nc = int(torch.randint(16, n - 16, (1,)))                    # random context / query split
    logits = model(x[:, :nc], y[:, :nc], x[:, nc:])
    return F.cross_entropy(logits.reshape(-1, n_classes), y[:, nc:].reshape(-1))

if __name__ == "__main__":
    torch.manual_seed(0)
    m = PFN(); opt = torch.optim.AdamW(m.parameters(), 3e-4)
    for s in range(600):
        loss = pfn_step(m); opt.zero_grad(); loss.backward(); opt.step()
    x, y = sample_prior_dataset(256)                             # unseen dataset: in-context prediction
    with torch.no_grad(): acc = m(x[None, :200], y[None, :200], x[None, 200:]).argmax(-1).eq(y[200:]).float().mean()
    print(f"PFN loss={loss.item():.3f}; in-context accuracy on a fresh prior dataset={acc:.2f}")
```

#### 14. Deep residual encoders and contrastive RL critic — PyTorch port of official JAX
Measured: 64-layer encoders (66 Linear layers each) train stably; InfoNCE loss falls to 2.9 vs log B = 4.16 at chance after 60 steps.
```python
# Depth-scaled contrastive RL critic (Wang et al., "1000 Layer Networks for Self-Supervised RL", NeurIPS 2025
# best paper). PyTorch port of the official JAX/Flax code (wang-kevin3290/scaling-crl train.py, Apache-2.0):
# residual block = 4 x (Dense -> LayerNorm -> Swish) + identity skip; depth counts Dense layers (depth // 4 blocks);
# LeCun-uniform init (variance_scaling(1/3, fan_in, uniform)), zero bias; 64-d output embeddings.
# Critic loss = InfoNCE over the batch with logits = -||phi(s,a) - psi(g)||_2, plus 0.1 * logsumexp^2 penalty.
import math, torch, torch.nn as nn, torch.nn.functional as F

def lecun_uniform_(lin):
    bound = math.sqrt(3 * (1 / 3) / lin.in_features)          # variance_scaling(1/3, "fan_in", "uniform")
    nn.init.uniform_(lin.weight, -bound, bound); nn.init.zeros_(lin.bias); return lin

class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.ModuleList(lecun_uniform_(nn.Linear(width, width)) for _ in range(4))
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(4))
    def forward(self, x):
        identity = x
        for lin, ln in zip(self.layers, self.norms):
            x = F.silu(ln(lin(x)))                              # Flax nn.swish == SiLU
        return x + identity

class DeepEncoder(nn.Module):
    def __init__(self, in_dim, width=256, depth=64, out_dim=64):
        super().__init__()
        self.inp, self.ln = lecun_uniform_(nn.Linear(in_dim, width)), nn.LayerNorm(width)
        self.blocks = nn.Sequential(*[ResidualBlock(width) for _ in range(depth // 4)])
        self.out = lecun_uniform_(nn.Linear(width, out_dim))
    def forward(self, x):
        return self.out(self.blocks(F.silu(self.ln(self.inp(x)))))

def crl_critic_loss(sa_encoder, g_encoder, s, a, g, logsumexp_penalty=0.1):
    """(s, a, g) rows: g is a future state from the SAME trajectory (positive); other rows are negatives."""
    sa_repr, g_repr = sa_encoder(torch.cat([s, a], -1)), g_encoder(g)
    logits = -torch.cdist(sa_repr, g_repr)                     # (B, B), L2-distance critic
    loss = -(logits.diag() - torch.logsumexp(logits, dim=1)).mean()
    lse = torch.logsumexp(logits + 1e-6, dim=1)
    return loss + logsumexp_penalty * lse.pow(2).mean()

if __name__ == "__main__":
    torch.manual_seed(0)
    S, A, G, B = 10, 4, 10, 64
    phi, psi = DeepEncoder(S + A, width=64, depth=64), DeepEncoder(G, width=64, depth=64)   # 64 layers each
    opt = torch.optim.Adam([*phi.parameters(), *psi.parameters()], 3e-4)
    for step in range(60):
        s, a = torch.randn(B, S), torch.randn(B, A)
        g = s + 0.1 * torch.randn(B, S)                         # toy "future state" correlated with s
        loss = crl_critic_loss(phi, psi, s, a, g); opt.zero_grad(); loss.backward(); opt.step()
    n_lin = sum(isinstance(m, nn.Linear) for m in phi.modules())
    print(f"CRL critic loss={loss.item():.3f} (log B={math.log(B):.2f}); Linear layers in phi={n_lin}")
```

#### 15. Conformal prediction (split CP with LAC/APS, CQR, conformal risk control) — official CRC, others from the papers
Measured (α = 0.1): LAC coverage 0.911 (average set size 3.60), APS 0.907 (3.74), CQR 0.900, CRC false-negative rate 0.080 ≤ 0.1.
```python
# Split conformal prediction (classification: LAC/THR and APS scores; regression: CQR) and conformal risk
# control. Quantile rule ceil((n+1)(1-alpha))/n as in Angelopoulos & Bates' tutorial (and TorchCP);
# APS randomized score as in Romano et al. 2020; CQR as in Romano, Patterson & Candes 2019;
# conformal risk control = official get_lhat (aangelopoulos/conformal-risk, MIT). NumPy only, like nnx.calibration.
import numpy as np

def conformal_quantile(scores, alpha):
    n = len(scores)
    level = np.ceil((n + 1) * (1 - alpha)) / n
    return np.inf if level > 1 else np.quantile(scores, level, method="higher")

def lac_scores(probs, labels=None):                       # 1 - p_y ("THR"/"LAC")
    s = 1.0 - probs
    return s if labels is None else s[np.arange(len(labels)), labels]

def aps_scores(probs, labels=None, rng=None):             # randomized Adaptive Prediction Sets
    rng = rng or np.random.default_rng(0)
    order = np.argsort(-probs, axis=1)
    sorted_p = np.take_along_axis(probs, order, axis=1)
    cum = np.cumsum(sorted_p, axis=1)
    u = rng.random(probs.shape[0])[:, None]
    s_sorted = cum - u * sorted_p                         # mass strictly above + U * own mass
    s = np.empty_like(probs); np.put_along_axis(s, order, s_sorted, axis=1)
    return s if labels is None else s[np.arange(len(labels)), labels]

def fit_split_conformal(cal_probs, cal_labels, alpha=0.1, score=lac_scores):
    return conformal_quantile(score(cal_probs, cal_labels), alpha)

def predict_sets(test_probs, qhat, score=lac_scores):
    return score(test_probs) <= qhat                      # (N, C) boolean prediction sets

def fit_cqr(cal_lo, cal_hi, cal_y, alpha=0.1):            # conformalized quantile regression
    return conformal_quantile(np.maximum(cal_lo - cal_y, cal_y - cal_hi), alpha)  # interval [lo-q, hi+q]

def get_lhat(calib_loss_table, lambdas, alpha, B=1):      # conformal risk control (losses monotone in lambda)
    n = calib_loss_table.shape[0]
    rhat = calib_loss_table.mean(axis=0)
    lhat_idx = max(np.argmax(((n / (n + 1)) * rhat + B / (n + 1)) >= alpha) - 1, 0)
    return lambdas[lhat_idx]

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    N, C, alpha = 6000, 10, 0.1
    logits = rng.normal(size=(N, C)) * 2.0; y = np.array([rng.choice(C, p=np.exp(l) / np.exp(l).sum()) for l in logits])
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    cal, te = slice(0, 2000), slice(2000, None)
    for name, sc in [("LAC", lac_scores), ("APS", aps_scores)]:
        q = fit_split_conformal(p[cal], y[cal], alpha, sc); sets = predict_sets(p[te], q, sc)
        print(f"{name}: coverage={sets[np.arange(len(y[te])), y[te]].mean():.3f} (target {1-alpha}) avg size={sets.sum(1).mean():.2f}")
    x = rng.uniform(0, 5, N); yr = np.sin(x) + rng.normal(0, 0.1 + 0.2 * x)        # heteroscedastic
    lo, hi = np.sin(x) - 0.3, np.sin(x) + 0.3                                       # mis-specified quantiles
    q = fit_cqr(lo[cal], hi[cal], yr[cal], alpha)
    print(f"CQR coverage={np.mean((yr[te] >= lo[te] - q) & (yr[te] <= hi[te] + q)):.3f}")
    lambdas = np.linspace(0, 1, 101)       # CRC: false-negative rate of the set {k : p_k >= 1 - lambda}
    loss = np.stack([1.0 - (p[cal, :][np.arange(2000), y[cal]] >= 1 - l) for l in lambdas], 1).astype(float)
    lh = get_lhat(loss[:, ::-1], lambdas[::-1], alpha)          # table ordered from small to large loss
    fnr = 1.0 - (p[te][np.arange(N - 2000), y[te]] >= 1 - lh).mean()
    print(f"CRC lambda_hat={lh:.2f} test FNR={fnr:.3f} (target <= {alpha})")
```

#### 16. TopK SAE with AuxK, and transcoder — SAELens-logic, written for clarity
Measured: on synthetic superposition (128 sparse directions in 32-d), fraction of variance unexplained 0.134 with k = 8 and no dead latents; the transcoder variant trains against an MLP's output.
```python
# TopK sparse autoencoder with AuxK dead-latent loss (Gao et al., ICLR 2025; logic as in SAELens TopKTrainingSAE,
# MIT) and the transcoder variant (reconstruct an MLP's OUTPUT from its INPUT; Dunefsky et al. 2024; the
# replacement-model building block used by circuit-tracer / attribution graphs).
import torch, torch.nn as nn, torch.nn.functional as F

class TopKSAE(nn.Module):
    def __init__(self, d_in, d_sae, k, d_out=None):              # d_out given -> transcoder
        super().__init__()
        self.k, self.transcoder = k, d_out is not None
        self.W_enc = nn.Parameter(torch.randn(d_in, d_sae) / d_in ** 0.5)
        self.b_enc = nn.Parameter(torch.zeros(d_sae))
        W_dec = torch.randn(d_sae, d_out) / d_sae ** 0.5 if self.transcoder else self.W_enc.detach().t().clone()
        self.W_dec = nn.Parameter(W_dec)                           # SAE: decoder initialised as encoder transpose
        self.b_dec = nn.Parameter(torch.zeros(d_out if self.transcoder else d_in))
        self.register_buffer("steps_since_fired", torch.zeros(d_sae))
    def encode(self, x):
        pre = (x if self.transcoder else x - self.b_dec) @ self.W_enc + self.b_enc   # SAE: centre by b_dec
        vals, idx = pre.topk(self.k, dim=-1)
        return torch.zeros_like(pre).scatter(-1, idx, vals.relu()), pre
    def forward(self, x):
        acts, pre = self.encode(x)
        return acts @ self.W_dec + self.b_dec, acts, pre

def topk_sae_loss(sae, x_in, x_target=None, aux_coef=1 / 32, dead_after=1000):
    x_target = x_in if x_target is None else x_target
    recon, acts, pre = sae(x_in)
    mse = (recon - x_target).pow(2).sum(-1).mean()
    with torch.no_grad():                                          # dead-latent bookkeeping
        fired = (acts > 0).any(0)
        sae.steps_since_fired.add_(1).masked_fill_(fired, 0)
    dead = sae.steps_since_fired >= dead_after
    aux = recon.new_zeros(())
    if dead.any():                                                 # AuxK: dead latents model the residual
        k_aux = min(x_target.shape[-1] // 2, int(dead.sum()))
        scale = min(int(dead.sum()) / (x_target.shape[-1] // 2), 1.0)
        aux_pre = torch.where(dead[None], pre, -torch.inf)
        v, i = aux_pre.topk(k_aux, dim=-1)
        aux_recon = torch.zeros_like(pre).scatter(-1, i, v) @ sae.W_dec
        aux = scale * (aux_recon - (x_target - recon).detach()).pow(2).sum(-1).mean()
    return mse + aux_coef * aux, mse

@torch.no_grad()
def normalize_decoder(sae):                                        # unit-norm decoder rows (common practice)
    sae.W_dec.div_(sae.W_dec.norm(dim=1, keepdim=True).clamp_min(1e-8))

if __name__ == "__main__":
    torch.manual_seed(0)
    d, n_feat = 32, 128                                            # synthetic superposition: 128 sparse features in 32-d
    dirs = F.normalize(torch.randn(n_feat, d), dim=-1)
    def acts(n): return (torch.rand(n, n_feat) < 0.03).float() * torch.rand(n, n_feat) @ dirs
    sae = TopKSAE(d, 256, k=8); opt = torch.optim.Adam(sae.parameters(), 1e-3)
    for s in range(1500):
        x = acts(512); loss, mse = topk_sae_loss(sae, x, dead_after=200)
        opt.zero_grad(); loss.backward(); opt.step(); normalize_decoder(sae)
    x = acts(2048); fvu = (sae(x)[0] - x).pow(2).sum() / (x - x.mean(0)).pow(2).sum()
    mlp = nn.Sequential(nn.Linear(d, 64), nn.GELU(), nn.Linear(64, d))
    tc = TopKSAE(d, 256, k=8, d_out=d); y_in = acts(64)
    l_tc, _ = topk_sae_loss(tc, y_in, mlp(y_in).detach())
    print(f"TopK SAE FVU={fvu:.3f}; dead latents={(sae.steps_since_fired >= 200).sum().item()}; transcoder loss ok={torch.isfinite(l_tc).item()}")
```

### Inferences
- Rows 1-3 need only a `forward(x, t[, h])` network and per-sample noise; MeanFlow additionally needs a JVP-friendly network (no in-place ops on inputs; run the JVP in float32, as py-meanflow disables autocast around it).
- The conformal, PFN, SigLIP, SIGReg, Gram and SAE cores are model-agnostic losses or post-hoc procedures, so they port to NNx without new network types.
- Time conventions differ: torchcfm and JiT use t = 1 for data, while MeanFlow, REPA and SD3-style code use t = 0 for data. An NNx implementation should fix one convention and document it.

### Gaps
- V-JEPA 2's official loss file and DINOv3's full training loop were not extracted.
- The EGNN and FNO blocks were written from the papers and memory of the original FNO code, not copied from the current repositories (neuraloperator 2.0's SpectralConv is more general: n-D, factorised weights, mixed precision).
- The toy demos test that each core trains and behaves as described; they are not benchmarks.

## Q3. What does NNx support today, and what would it need for each method?

### Takeaway
NNx's generative support is DDPM only (ε-prediction with integer timesteps, LINEAR/COSINE schedules, a T-step ancestral sampler), with no flow matching, DDIM, conditioning or classifier-free guidance; its representation learning is SimCLR NT-Xent, text in-batch contrastive and I-JEPA with an EMA target; its reliability tooling is temperature scaling plus empirical-threshold abstention, with no conformal guarantees. Its Objective API (loss terms plus check_run/after_update hooks and checkpointed component state) is the right extension point, so most shortlisted methods are B: a new objective or artifact, not an engine change.

### Cited Findings
- `nnx.diffusion` exports NoiseSchedulers (LINEAR, COSINE), NoiseSchedule, DiffusionMLP, diffusion_train_step_factory, sample, diffusion_objective/DiffusionObjective and sinusoidal_time_embed — [src/nnx/diffusion/__init__.py@5235014f](src/nnx/diffusion/__init__.py)
- DiffusionObjective draws t ~ Uniform{0..T−1} as int64 and ε ~ N(0, I) from its own checkpointed CPU generator, builds x_t = √ᾱ·x0 + √(1−ᾱ)·ε and returns one "noise_mse" LossTerm (sum of squared errors with element-count denominator); a custom `noise_fn` must return int64/int32 timesteps in [0, T) — [src/nnx/diffusion/objective.py@5235014f](src/nnx/diffusion/objective.py)
- `sample()` runs T steps of DDPM ancestral sampling (posterior mean plus √posterior_variance noise) through `model._net_forward((x, t), {})`; it has no deterministic/ODE sampler, step skipping, conditioning or guidance — [src/nnx/diffusion/sampling.py@5235014f](src/nnx/diffusion/sampling.py)
- `sinusoidal_time_embed` accepts integer or float t; DiffusionMLP documents `t` as integer timesteps — [src/nnx/diffusion/nets.py@5235014f](src/nnx/diffusion/nets.py)
- The Objective API: LossTerm numerators with explicit denominators, `check_run(model, optimizers, callbacks)` to refuse bad runs, `after_update(events)` once per committed update; the shared engine owns backward, accumulation, autocast, clipping and stepping — [src/nnx/objectives.py@5235014f](src/nnx/objectives.py)
- JEPAObjective: I-JEPA latent L2 prediction; requires a ViT patch contract (`n_patches`, `patch_positions()`), a predictor registered under `model.net`, an EMA target encoder outside the net advanced in `after_update`; masks from `mask_fn` (default `random_block_mask`) — [src/nnx/paradigms/jepa_objective.py@5235014f](src/nnx/paradigms/jepa_objective.py); [src/nnx/paradigms/jepa.py@5235014f](src/nnx/paradigms/jepa.py)
- Contrastive: `nt_xent_loss` (SimCLR, temperature may be a learnable one-element tensor) and an imperative `simclr_train_step_factory` reading `(view1, view2)` batches — [src/nnx/paradigms/contrastive.py@5235014f](src/nnx/paradigms/contrastive.py); text embeddings: ContrastiveTextDataset, pair_collate, embed_texts, text_contrastive_train_step_factory(temperature), train_contrastive, export_to_faiss, export_to_safetensors — [src/nnx/embeddings/contrastive_trainer.py@5235014f](src/nnx/embeddings/contrastive_trainer.py)
- Calibration: temperature scaling only (`fit_temperature`, `TemperatureCalibrator` as a JSON artifact `nnx.calibration/1` with split ids and model id), plus NLL, Brier, reliability bins and ECE; NumPy-only — [src/nnx/calibration.py@5235014f](src/nnx/calibration.py)
- Abstention: `max_probability` and `margin` scores, thresholds tuned on a named validation split against an **empirical** risk ceiling ("not guaranteed elsewhere"), risk-coverage curves — [src/nnx/abstention.py@5235014f](src/nnx/abstention.py)
- Decisions: typed questions (Choice, Boolean, Score) answered with labelled probability distributions by providers (FixedHeadProvider, NLIProvider, JevProvider) — [src/nnx/decisions/__init__.py@5235014f](src/nnx/decisions/__init__.py)
- Graphs: GraphClassifier = encoder `(x, edge_index) -> node rows` + mean/sum GraphPool + head; registered encoders are only graph_conv, graph_sage and graph_att; batches are validated to (x, edge_index, batch, ptr) — [src/nnx/graph_tasks.py@5235014f](src/nnx/graph_tasks.py); link prediction has split_links, LinkPredictor, LinkObjective and link_metrics — [src/nnx/link_tasks.py@5235014f](src/nnx/link_tasks.py)
- TransformerNN is causal-only: every block uses `multi_head_causal_attention` with `build_causal_mask`; ViTNN blocks are bidirectional — [src/nnx/nn/net/transformer_layers.py@5235014f](src/nnx/nn/net/transformer_layers.py); [src/nnx/nn/net/vit_nn.py@5235014f](src/nnx/nn/net/vit_nn.py)
- `NNModelParams.net` accepts a Nets member, a registered ModelSpec or a RuntimeModule, so custom `nn.Module`s can be trained — [src/nnx/nn/params/nn_model_params.py@5235014f](src/nnx/nn/params/nn_model_params.py)
- Interpretability today: Captum attribution wrappers (IG, GradientSHAP, DeepLift, Saliency, InputXGradient, Occlusion) and a single-layer forward-hook activation map for plotting — [src/nnx/viz/attribute.py@5235014f](src/nnx/viz/attribute.py); [src/nnx/viz/activation.py@5235014f](src/nnx/viz/activation.py)
- A case-insensitive search of src/nnx for conformal, flow match, rectified, siglip, sparse autoencoder, transcoder, neural operator, fourier, forecast, time series, tabpfn, physics, consistency, ddim, classifier-free, vicreg, dino, GPSConv/TransformerConv, equivariant, ensemble, MC dropout, test-time, isotonic/platt/vector scaling found no matches — [src/nnx@5235014f](src/nnx)

### Inferences
Per-method fit (A works today, B small addition, C major change, D out of scope):
1. **Flow matching — B.** A `FlowMatchingObjective` mirrors DiffusionObjective (own generator, component state, one "velocity_mse" LossTerm) but draws float t and pairs; add `ode_sample` (Euler/Heun, optional guidance callable) next to `sample`. DiffusionMLP can serve as the velocity net if t is scaled (for example 1000·t), because its sinusoidal frequencies assume step-scale values. Optional OT pairing needs SciPy or POT.
2. **MeanFlow — B.** Same objective family; the objective must call `torch.func.jvp` on `model.net` with a `forward(z, t, h)` contract, bypassing or making JVP-safe the batch adapter path `_net_forward`, and must run the JVP outside autocast (NNx's engine applies autocast around objectives). The 1-to-k-step sampler is a few lines.
3. **Drifting — B.** An objective that samples generator noise from its own generator, uses the data batch as positives and returns MSE(gen, sg(gen + V)); sampling is one forward pass. The ImageNet recipe (feature-space kernels from a pretrained encoder, per-host memory banks) would be C.
4. **REPA / REPA-E / RAE — C.** NNx has no DiT/SiT with time conditioning, no VAE or latent pipeline and no frozen-encoder feature cache; ViTNN has no timestep input. The loss itself would be a small objective once those exist.
5. **Masked diffusion LM — B leaning C.** Needs a `causal=False` option for TransformerNN (or a bidirectional token model built from ViT blocks), a MaskedDiffusionLMTask objective reusing CausalLMTask's valid-token normalisation, and an iterative-unmasking sampler in `nnx.generation` (KV cache does not apply).
6. **LeJEPA / SIGReg — B.** A new objective in `nnx.paradigms`: no EMA target, no predictor and no ViT patch contract, so it is simpler than JEPAObjective; it needs V-view batches (the contrastive unpacker handles two views) and SIGReg's random projections drawn from the objective's generator for reproducible resumes. Implement from the paper because the code is CC BY-NC.
7. **DINOv2/v3 — C to train, B to use.** `build_target_encoder`/`update_ema` cover the EMA teacher, but multi-crop data, DINO/iBOT heads, centering, KoLeo and Gram snapshots are a large recipe; using released backbones needs a ViT architecture matching DINOv2 weights (ViTNN is a small ViT) plus `finetune.loading` key remapping. DINOv3 weights carry a custom licence.
8. **SigLIP — B.** Add `sigmoid_pair_loss` beside `nt_xent_loss` and a sigmoid option for the text contrastive trainer; the learnable scale and bias must be parameters owned by the run's optimizer (for example inside `model.net`), which NNx's objective checks already enforce for JEPA predictors.
9. **V-JEPA 2 — C.** Needs video tubelet patching, 3-D positions and spatio-temporal mask sampling on top of the existing JEPA objective.
10. **GraphGPS — B; EGNN — C.** GPS needs the encoder contract widened to pass `batch` (and optionally `edge_attr` and positional encodings) plus a "gps" entry in ENCODERS; EGNN needs node coordinates in the batch and an equivariant regression task, which graph_tasks does not model.
11. **FNO / PINN — A with custom code, B for first-class support.** A RuntimeModule wrapping FNO2d and a user Objective computing input-gradient residuals should work today; first-class support would add a spectral-conv net, grid datasets and relative-L2 metrics.
12. **Time-series FMs — B (adapter, quantile head) / D (pretraining).** A zero-shot baseline adapter (Chronos-2, TimesFM 2.5) for NNx's comparison and benchmarking reports, plus a quantile loss and windowing dataset for small NNx forecasters; foundation-model pretraining is out of scope.
13. **Tabular FMs — B (adapter) / D (pretraining).** A scikit-learn-style baseline adapter fits next to NNTabularDataset workflows; licence gating (TabPFN 2.5+ non-commercial, login) argues for TabICL (BSD-3) as the default baseline.
14. **Deep CRL — B (network) / D (RL).** A residual MLP net (FeedFwdNN has no residual or LayerNorm option) is small; the RL loop, environments and JAX/Brax stack are out of scope.
15. **Conformal — B.** A NumPy `nnx.conformal` module can follow calibration.py's conventions (held-out split ids, model id, label schema, JSON artifacts, refusal on mismatches) and consume PredictionResult/CalibratedPrediction as abstention.py does; conformal risk control is the finite-sample-guaranteed counterpart of `select_threshold`; prediction sets also fit decisions' ChoiceResult distributions.
16. **SAE / transcoder — B; attribution graphs — D.** TopKSAE trains as a RuntimeModule with an objective that keeps dead-latent counters (component state) and renormalises the decoder in `after_update`; NNx needs an activation-caching dataset builder for its TransformerNN (viz's hook captures one layer for plotting only). Attribution graphs depend on circuit-tracer's supported Hugging Face models.

### Gaps
- I read only the NNx files named in the brief plus objectives.py, nn_model_params.py, transformer_layers.py and viz; another researcher owns the full inventory, so precision-policy details (how an objective opts out of autocast) were not checked line by line.
- I did not confirm whether a Losses member and TaskSpec exist for multi-output regression on grids (relevant to FNO's "A" grade).

## Q4. Which 5 are the highest-value additions for NNx, and why?

### Takeaway
Add, in order: (1) a flow-matching objective with an ODE sampler, (2) a conformal prediction and risk-control module, (3) the SigLIP sigmoid loss, (4) a LeJEPA/SIGReg objective and (5) a TopK SAE/transcoder trainer. Each is a B-grade addition with permissively reimplementable math, a CPU-minute demo and a direct hook into an existing NNx module; MeanFlow and Drifting are the natural next increments once (1) lands.

### Cited Findings
- Flow matching is the scheduler behind 117 pipeline files in diffusers 0.43.0, while NNx diffusion offers DDPM ε-prediction with a T-step ancestral sampler only — [diffusers 0.43.0 wheel](https://pypi.org/project/diffusers/); [src/nnx/diffusion/sampling.py@5235014f](src/nnx/diffusion/sampling.py)
- NNx abstention thresholds are tuned against an empirical ceiling "not guaranteed elsewhere"; conformal risk control guarantees E[L_{n+1}(λ̂)] ≤ α for monotone losses — [src/nnx/abstention.py@5235014f](src/nnx/abstention.py); [conformal-risk README](https://raw.githubusercontent.com/aangelopoulos/conformal-risk/main/README.md)
- SigLIP 2 is a widely used 2025 vision-language encoder family whose training loss is a 10-line change from NT-Xent — [arXiv 2502.14786](https://arxiv.org/abs/2502.14786); [open_clip](https://pypi.org/project/open-clip-torch/)
- LeJEPA removes teacher-student and stop-gradient machinery, has a single hyperparameter and trains stably in bf16 — [MINIMAL.md](https://raw.githubusercontent.com/rbalestr-lab/lejepa/main/MINIMAL.md)
- SAELens and circuit-tracer are both MIT and actively released (2026-12-02 and 2026-11-25) — [PyPI sae-lens](https://pypi.org/project/sae-lens/); [PyPI circuit-tracer](https://pypi.org/project/circuit-tracer/)

### Inferences
1. **Flow-matching objective + ODE sampler (B, S).** Highest leverage: it modernises NNx's generative module to the field's default, reuses DiffusionMLP and the objective/generator/checkpoint pattern, and is the base on which MeanFlow (one-step), Drifting-style one-step training, JiT x-prediction and later REPA build. CPU-minute demos on 2-D and tabular data match NNx's current diffusion scope.
2. **Conformal prediction and risk control (B, S).** It turns NNx's calibration and abstention stack from empirical to distribution-free guarantees (prediction sets with 1 − α coverage, CQR intervals, risk-controlled thresholds), fits the existing NumPy JSON-artifact design and split-hygiene checks, and also serves LLM-style decisions (conformal sets over ChoiceResult). Implement from the papers: TorchCP is LGPL-3.0.
3. **SigLIP sigmoid loss (B, S).** Smallest change with broad reach: it upgrades both the SimCLR-style paradigm and the text embedding trainer, works at small batch sizes and needs only a learnable scale and bias.
4. **LeJEPA / SIGReg objective (B, S).** It complements NNx's I-JEPA with a heuristic-free, architecture-agnostic objective (no EMA, no ViT patch contract), and its training loss tracks downstream accuracy, which suits NNx's provenance and model-selection tooling. Clean-room implementation is required by the CC BY-NC licence.
5. **TopK SAE + transcoder trainer (B, S-M).** It gives NNx LM users the standard 2025-26 interpretability primitive on top of its own TransformerNN, complementing Captum attributions; attribution graphs stay with circuit-tracer.

Runners-up: MeanFlow (bundle with 1; NeurIPS 2025 oral, S once 1 exists); masked diffusion LM (high interest, but the ICML 2026 award paper questions its reasoning benefits and NNx needs a bidirectional transformer); Drifting Models (newest, very small core, NeurIPS 2026 oral); a TabICL/TabPFN and Chronos-2/TimesFM baseline adapter for comparison reports (high user value, interop rather than research).

### Gaps
- The ranking is a judgement from the rubric scores and NNx's current modules; it was not validated against NNx user requests or usage data, which I did not have.
