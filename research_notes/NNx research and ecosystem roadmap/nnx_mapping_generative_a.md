# NNx mapping, generative and self-supervised methods (group A): nine methods rewritten end to end in NNx (develop 5235014f)

Scope: flow matching, MeanFlow, Drifting Models, REPA, masked diffusion LM, LeJEPA/SIGReg, DINOv2/v3 losses, SigLIP, V-JEPA 2. Every script below was run on CPU in this container (torch 2.15.0, one thread, `PYTHONPATH=<nnx-develop>/src`, working directory `scratchpad/research/map/gen_a/`). Scripts and their exact outputs are in `code/gen_a/` next to this file. "NNx today" code uses only NNx's public API at 5235014f plus raw PyTorch marked `# not in NNx yet: <why>`. Anything labelled PROPOSED does not exist in NNx.

Grades: **A** first-class today; **B** expressible today through the Objective API with some raw PyTorch, and a small NNx addition makes it first-class; **C** needs a new architecture or engine feature; **D** out of scope. Sizes: S (≤ ~300 lines incl. tests), M (≤ ~1,000), L (more, or touches the engine).

## Q1. For each method: does a complete NNx-today script replace the research code end to end, does it learn, and does its loss match the reference core?

### Takeaway
All nine methods run end to end in NNx today as `Objective` subclasses trained by `NNModel.train(objective=...)`, and every checkable loss matches the round-1 reference core on identical inputs and random draws (|diff| ≤ 6e-8; MeanFlow's gradients match too). Each one learns on toy data: flow matching, MeanFlow and Drifting reach near-floor mode distances, MDLM infills perfectly, and LeJEPA's linear probe edges out raw pixels and NNx's own SimCLR (0.923 vs 0.912 and 0.909, one seed). The weak spots are DINO, which learns but drifts to a near-uniform teacher at toy scale, and REPA, whose quality gain is within single-seed noise. Samplers, conditioning, the DiT, the bidirectional LM and every SSL loss are still raw PyTorch.

### Cited Findings

**Common method.** Each script defines (1) the model as a plain `nn.Module` wrapped with `NNModel(module=...)` (or a registered `ModelSpec`), (2) an `Objective` subclass returning `LossTerm`s with explicit denominators, (3) training through `NNModel.train(params=NNTrainParams(...), objective=...)`, (4) sampling or a downstream evaluation, (5) a numeric check that calls the objective directly through the public `ObjectiveContext` dataclass with the same random draws as the reference core, and (6) timing. The reference cores are loaded at run time from `genrep/cores/` (not copied), so the non-commercially licensed MeanFlow and LeJEPA code never enters this folder. The NNx API used: `Objective`, `ObjectiveContext`, `ObjectiveResult`, `LossTerm` — [src/nnx/objectives.py:81-239@5235014f](src/nnx/objectives.py); `NNModel(module=m)` keeps `model.net is m` — [nnx_inventory.md idiom 2](nnx_inventory.md); objectives that implement `component_spec/component_state/...` are discovered as checkpointed components — [src/nnx/nn/nn_model.py:5510-5515@5235014f](src/nnx/nn/nn_model.py).

**Two gotchas met while writing the scripts:**
- An objective that draws from its own generator with `seed=None` takes one draw from the global RNG at first use, as `DiffusionObjective` does — [src/nnx/diffusion/objective.py:127-135@5235014f](src/nnx/diffusion/objective.py). My first numeric check therefore disagreed with the reference (2.948 vs 3.089) until the check objective got `seed=0`; after that the match was exact — [code/gen_a/01_flow_matching.out](code/gen_a/01_flow_matching.out).
- The engine clears gradients after the window (an `assert p.grad is not None` after `train()` fails), so gradient-flow checks must call the objective directly — [code/gen_a/02_meanflow.py](code/gen_a/02_meanflow.py) (the check is on a direct `ObjectiveContext` call).

---

#### 1. Flow matching / rectified flow (CFM, OT-CFM, JiT x-prediction) + Euler/Heun + CFG — grade **B** today → **A** with P-FLOW

(a) **Research code.** Q2 block 1 of research_generative_representation_science.md, tested core `genrep/cores/fm.py` (torchcfm path x_t = t·x1 + (1−t)·x0, u_t = x1 − x0, MIT; JiT x-prediction v = (x̂ − z)/(1 − t), MIT) — [research_generative_representation_science.md Q2 §1](research_generative_representation_science.md).

(b) **NNx today** — [code/gen_a/01_flow_matching.py](code/gen_a/01_flow_matching.py). The velocity net is NNx's own `DiffusionMLP`, with t scaled ×1000 because its sinusoidal embedding assumes step-scale t — [src/nnx/diffusion/nets.py:25-47,107-134@5235014f](src/nnx/diffusion/nets.py). The objective mirrors `DiffusionObjective` (own checkpointed CPU generator, one LossTerm over the element count):
```python
class FlowMLP(DiffusionMLP):                       # NNx's DDPM MLP reused as a velocity net
    def forward(self, x, t):
        return super().forward(x, 1000.0 * t)

class FlowMatchingObjective(Objective):            # (excerpt: draw/OT/x-pred/CFG dropout + component state in the file)
    def __call__(self, ctx):
        model = ctx.model; model.net.train()
        x1, y = ctx.batch[0].to(model.device), ctx.batch[1].to(model.device)
        x0, t = (v.to(model.device) for v in self.draw(x1))           # own generator, checkpointed
        if self.ot:
            x0, x1 = ot_pair(x0, x1)                                  # not in NNx yet (SciPy Hungarian)
        tt = t.view(-1, *([1] * (x1.dim() - 1)))
        xt, target = tt * x1 + (1 - tt) * x0, x1 - x0
        out = model.net(xt, t) if self.null_label is None else model.net(xt, t, y_with_cfg_dropout)
        ...                                                           # JiT: convert x-prediction to v
        err = ctx.full_precision(out) - target
        term = LossTerm("velocity_mse", err.pow(2).sum(), err.numel())
        return ObjectiveResult((term,), NNEvaluationDataPoint(loss=term.value, metrics={"velocity_mse": term.value}))

run = model.train(params=NNTrainParams(n_epochs=10, train_loader=loader, optim=optim, seed=0), objective=FlowMatchingObjective(seed=0))
xs = ode_sample(model, (2000, 2), steps=20, solver="heun")   # not in NNx yet: nnx.diffusion.sample is DDPM-only
```
Exact output ([code/gen_a/01_flow_matching.out](code/gen_a/01_flow_matching.out)):
```
== (b) NNx today: train 1,500 steps each (batch 256), sample with 20 Heun steps (39 NFE)
true samples (noise floor)   median-dist=0.114 MMD2=0.0008 |mean err|=0.075 max|cov err|=0.047
CFM v-pred                   median-dist=0.132 MMD2=0.0043 |mean err|=0.046 max|cov err|=0.266  loss 2.752->1.613
OT-CFM v-pred                median-dist=0.124 MMD2=0.0010 |mean err|=0.033 max|cov err|=0.121  loss 0.503->0.026
x-pred logit-normal          median-dist=0.083 MMD2=0.0086 |mean err|=0.099 max|cov err|=0.230  loss 11.310->1.701
CFM v-pred, reference VNet   median-dist=0.120 MMD2=0.0044 |mean err|=0.021 max|cov err|=0.283
NNx DDPM (shipped) 50 NFE    median-dist=0.112 MMD2=0.0152 |mean err|=0.372 max|cov err|=0.132
== class-conditional FM + classifier-free guidance (label dropout 0.1, 1,050 steps)
guidance w=0: fraction of samples in the requested mode = 0.251
guidance w=1: fraction of samples in the requested mode = 1.000
guidance w=3: fraction of samples in the requested mode = 1.000
== numeric match vs the reference core (same net, same draws from the global RNG)
pred=v t=uniform      ot=False: reference 2.948272  NNx objective 2.948272  |diff|=0.0e+00
pred=x t=logit_normal ot=False: reference 22.765135  NNx objective 22.765135  |diff|=0.0e+00
pred=v t=uniform      ot=True : reference 0.696751  NNx objective 0.696751  |diff|=0.0e+00
== GPU-efficiency evidence: objective form vs NNx's imperative diffusion step
FlowMatchingObjective + bf16 autocast + accumulate_grad(2): ran, 16 microbatches, last loss 2.738
  precision record: effective=bf16 autocast_dtype=bfloat16 not_covered=['Trainer.train(objective=...)', 'nnx.lr_finder', 'nnx.diffusion.sampling', 'generation']
FlowMatchingObjective + compile=CompileSpec(): REFUSED ValueError: compile= covers the built-in train step only; drop train_step_fn / objective, or compile inside your own step
diffusion_train_step_factory + bf16: REFUSED PrecisionUnsupportedError: diffusion_train_step_factory.<locals>.step runs in full precision only (an imperative paradigm step built on finalize_step does not apply the bf16 pol
diffusion_train_step_factory + accumulate_grad(2): REFUSED ValueError: diffusion train_step_fn does not support gradient accumulation (NNOptimParams.accumulate_grad_batches=2). Set accumulate_grad_batches=1, or write a cu
== efficiency (CPU process time, 1 thread, min of 5)
train step (batch 256, same net): NNx objective 2.43 ms/step (+0.07 s fixed per train() call) | raw reference loop 2.23 ms/step | ratio 1.09x
sampling 2,000 points: NNx-today ode_sample 20 Heun 47.1 ms | reference fm_sample 45.4 ms | shipped DDPM sample() T=50 64.8 ms
[exit=0 wall=50s]
```
It learns: all three variants approach the noise floor (true samples: median distance 0.114, MMD² 0.0008). OT-CFM is best (MMD² 0.0010). Class-conditional FM with label dropout plus CFG puts 100% of samples in the requested mode (25.1% without guidance). With the same net and 1,500 updates, NNx's shipped DDPM (cosine T=50, 50 NFE) has 3.5× the MMD² of CFM v-pred (0.0152 vs 0.0043) and a 0.37 mean error. The loss matches the reference exactly for v-prediction, x-prediction with logit-normal t, and OT coupling.

(c) **PROPOSED** (P-FLOW + P-DIFF-COND):
```python
from nnx.diffusion import DiffusionMLP, flow_matching_objective, TimeSampler, ode_sample        # PROPOSED names
model = NNModel(module=DiffusionMLP(input_dim=2, hidden_dims=[128, 128], time_scale=1000.0),       # PROPOSED time_scale=
                params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))
model.train(params=NNTrainParams(n_epochs=10, train_loader=loader, optim=optim, seed=0),
            objective=flow_matching_objective(prediction="velocity", time_sampler=TimeSampler.uniform(),
                                              coupling="ot", seed=0))
xs = ode_sample(model, (2000, 2), steps=20, solver="heun", generator=torch.Generator().manual_seed(3))
# class-conditional + classifier-free guidance
cm = NNModel(module=DiffusionMLP(input_dim=2, num_classes=4, time_scale=1000.0), params=...)        # PROPOSED num_classes=
cm.train(params=..., objective=flow_matching_objective(cond_dropout=0.1, seed=0))                  # null label = num_classes
xs = ode_sample(cm, (2000, 2), steps=20, solver="heun", cond=labels, guidance_scale=3.0)
```
Change list: P-FLOW items F1 (objective + `TimeSampler`), F2 (`ode_sample` with CFG), and P-DIFF-COND item C1 (`DiffusionMLP(num_classes=, time_scale=)`) — see Q5.

(d) **Efficiency.** Per step (batch 256, same net): 2.43 vs 2.23 ms (1.09×). Two earlier runs of the same script gave 2.60 vs 2.59 ms and 2.91 vs 2.35 ms, so the ratio ranges 1.00-1.24× on this shared box. Sampling: `ode_sample` matches the reference sampler (47.1 vs 45.4 ms for 20 Heun steps); NNx's DDPM `sample()` at T=50 takes 64.8 ms. LOC: research method 49 / file 61; NNx-today method 110 / driver 44 (see Q6).

(e) **Grade B → A.** The objective path is fully expressive today; only the ODE sampler, CFG conditioning, the OT coupling and the time-scaling are raw. P-FLOW (M) makes it first-class.

---

#### 2. MeanFlow one-step generation — grade **B** today → **A** with P-FLOW (meanflow variant)

(a) **Research code.** Q2 block 2, core `genrep/cores/meanflow.py`, derived from py-meanflow (CC BY-NC-SA 4.0); the (t, r) sampler defaults come from the MIT JAX repo — [research_generative_representation_science.md Q2 §2](research_generative_representation_science.md). The NNx script is **written from the paper's equations** (average velocity u, identity u = v − (t − r)·du/dt, JVP tangent (v, 1, 0), adaptive weight 1/sg(‖Δ‖² + c)^p) — [arXiv 2505.13447](https://arxiv.org/abs/2505.13447) — with hyper-parameters and the (t, h = t − r) conditioning from the MIT JAX repo — [Gsunshine/meanflow](https://github.com/Gsunshine/meanflow).

(b) **NNx today** — [code/gen_a/02_meanflow.py](code/gen_a/02_meanflow.py). The JVP calls `model.net` directly, because the batch-adapter path `model._net_forward` is private and is not a `torch.func`-friendly function of (z, t, r):
```python
class MeanFlowObjective(Objective):          # (excerpt; generator, draw and component state in the file)
    def __call__(self, ctx):
        model = ctx.model; net = model.net; net.train()
        x = ctx.batch[0].to(model.device)
        e, t, r = (v.to(model.device) for v in self.draw(x))       # logit-normal t, r; r = t on 75% of rows
        col = (-1,) + (1,) * (x.dim() - 1)
        z, v = (1 - t.view(col)) * x + t.view(col) * e, e - x
        fn = lambda z_, t_, r_: net(z_, t_, t_ - r_)
        reduced = ctx.precision is not None and ctx.precision.reduced
        guard = torch.autocast(ctx.precision.device_type, enabled=False) if (reduced and self.jvp_fp32) else contextlib.nullcontext()
        with guard:
            u, du_dt = torch.func.jvp(fn, (z, t, r), (v, torch.ones_like(t), torch.zeros_like(r)))
        u, du_dt = ctx.full_precision(u), ctx.full_precision(du_dt)
        u_tgt = (v - (t - r).view(col) * du_dt).detach()
        per_sample = (u - u_tgt).pow(2).flatten(1).sum(1)
        weighted = per_sample / (per_sample.detach() + self.eps).pow(self.power)
        term = LossTerm("meanflow", weighted.sum(), x.shape[0])      # per-sample weights: accumulation-exact
        return ObjectiveResult((term,), NNEvaluationDataPoint(loss=term.value, metrics={"unweighted_mse": ...}))
```
Exact output ([code/gen_a/02_meanflow.out](code/gen_a/02_meanflow.out)):
```
== (b) NNx today: 1,500 steps (batch 256); 1- and 2-NFE sampling
true samples (noise floor) median-dist=0.114 MMD2=0.0008 std/axis=1.418 mode counts=[476, 517, 502, 505]
weighted loss 0.992->0.854; unweighted mse 6.508->12.455
MeanFlow 1-NFE             median-dist=0.084 MMD2=0.0061 std/axis=1.395 mode counts=[432, 553, 464, 551]
MeanFlow 2-NFE             median-dist=0.052 MMD2=0.0051 std/axis=1.434 mode counts=[442, 534, 481, 543]
MeanFlow 4-NFE             median-dist=0.055 MMD2=0.0047 std/axis=1.437 mode counts=[458, 526, 483, 533]
== precision: torch.func.jvp inside NNx's bf16 autocast (objective runs under the engine's autocast)
bf16 policy, accumulate_grad(2), JVP under bf16 autocast: ran, last loss 0.991
bf16 policy, accumulate_grad(2), JVP in fp32 (autocast disabled): ran, last loss 0.992
== numeric match vs the round-1 reference core (same net, same global-RNG draws)
loss: reference 0.994816  NNx objective 0.994816  |diff|=0.0e+00; max |grad diff|=0.0e+00
== efficiency (CPU process time, 1 thread, min of 5)
train step (batch 256): NNx objective 7.08 ms/step (+0.09 s fixed per train()) | raw reference loop 6.36 ms/step | ratio 1.11x
1-NFE sampling of 2,000 points: NNx-today 4.85 ms | reference 4.79 ms
[exit=0 wall=28s]
```
It learns: at 1 NFE the median distance is 0.084 and MMD² 0.0061; at 2 NFE they are 0.052 and 0.0051. The round-1 core reported 0.110 at 1 NFE and 0.042 at 2 NFE. Mode counts are balanced. The unweighted MSE rises while the weighted loss falls: the target contains du/dt, which grows as the net sharpens. Loss and all parameter gradients match the reference exactly. `torch.func.jvp` runs inside NNx's bf16 CPU autocast both with and without an fp32 guard, with `accumulate_grad(2)`.

(c) **PROPOSED** (P-FLOW item F3):
```python
from nnx.diffusion import meanflow_objective, meanflow_sample, TimeSampler                  # PROPOSED
model.train(params=..., objective=meanflow_objective(time_sampler=TimeSampler.logit_normal(-0.4, 1.0),
                                                     equal_fraction=0.75, adaptive_power=1.0, adaptive_eps=0.01, seed=0))
xs = meanflow_sample(model, (2000, 2), steps=1)            # net contract: forward(z, t, h)
```

(d) **Efficiency.** 7.08 vs 6.36 ms/step (1.11×); 1-NFE sampling of 2,000 points 4.85 ms vs 4.79 ms. LOC: research 35 / 46; NNx-today method 89 / driver 21.

(e) **Grade B → A.** The hard part, a JVP through the user's net inside the engine's autocast and accumulation, already works through the Objective API. A P-FLOW variant only removes boilerplate and adds the sampler.

---

#### 3. Drifting Models — grade **B** today → **A** with P-FLOW (drifting variant)

(a) **Research code.** Q2 block 3, core `genrep/cores/drifting.py`, verbatim functions of the official toy notebook (MIT) — [research_generative_representation_science.md Q2 §3](research_generative_representation_science.md); [notebook](https://raw.githubusercontent.com/lambertae/lambertae.github.io/main/projects/drifting/notebooks/drifting_model_demo.ipynb).

(b) **NNx today** — [code/gen_a/03_drifting.py](code/gen_a/03_drifting.py). The objective draws generator noise from its own generator, uses the loader batch as positives, and refuses accumulation through the existing `check_accumulation` hook, because the drift field couples every row of the batch:
```python
class DriftingObjective(Objective):          # (excerpt)
    def check_accumulation(self, accumulate_grad_batches):
        if accumulate_grad_batches != 1 and not self.allow_accumulation:
            raise ValueError("the drift field couples all rows of a batch; ...")
    def __call__(self, ctx):
        model = ctx.model; model.net.train()
        pos = ctx.batch[0].to(model.device)
        noise = torch.randn(n, self.noise_dim, generator=self.generator)
        gen = ctx.full_precision(model.net(noise.to(model.device)))
        target = (gen.detach() + drift_field(gen.detach().float(), pos.float(), self.temp)).to(gen.dtype)
        err = gen - target
        term = LossTerm("drift_mse", err.pow(2).sum(), err.numel())
        return ObjectiveResult((term,), NNEvaluationDataPoint(loss=term.value))
```
Exact output ([code/gen_a/03_drifting.out](code/gen_a/03_drifting.out)):
```
== (b) NNx today: 1,000 steps, batch 1,024 positives + 1,024 generated; 1-NFE sampling
true samples (floor)     median-dist=0.057 MMD2=0.0008 mode counts=[476, 517, 502, 505]
untrained generator      median-dist=0.691 MMD2=1.1420 mode counts=[1059, 98, 726, 117]
drift-MSE 4.86e-04 -> 1.70e-05 (it is |V|^2: falls as the field vanishes)
Drifting 1-NFE           median-dist=0.062 MMD2=0.0036 mode counts=[447, 468, 520, 565]
accumulate_grad(2): REFUSED before the run by Objective.check_accumulation: the drift field couples all rows of a batch; accumulating microbatches changes the method (smaller kernel sets
== numeric match vs the reference core (same net, same noise, same positives)
reference 2.04962518e-08  NNx objective 2.04962518e-08  rel diff 0.0e+00
== efficiency (CPU process time, 1 thread, min of 5)
train step (B=1024): NNx objective 37.30 ms/step (+0.10 s fixed per train()) | raw reference loop 43.00 ms/step | ratio 0.87x
1-NFE sampling of 2,000 points: 5.25 ms (identical code path in the reference: one net forward)
[exit=0 wall=67s]
```
It learns: from an untrained generator (median distance 0.691, mode counts [1059, 98, 726, 117]) to median distance 0.062 against a data floor of 0.057, with balanced modes, in one forward pass. The match is exact, but it was checked at initialisation where the loss is tiny (2.05e-08). The loss is |V|², so its absolute value is small throughout.

(c) **PROPOSED** (P-FLOW item F4):
```python
from nnx.diffusion import drifting_objective, one_step_sample                              # PROPOSED
gen.train(params=NNTrainParams(train_loader=DataLoader(data, batch_size=1024), ...),
          objective=drifting_objective(noise_dim=32, temperature=0.05, seed=0))         # refuses accumulation
xs = one_step_sample(gen, 2000, noise_dim=32)
```

(d) **Efficiency.** Per step at B=1,024: 37.3 vs 43.0 ms (0.87×); an earlier run gave 39.8 vs 40.8 ms (0.98×). The cost is dominated by the 1024×2048 kernel. 1-NFE sampling of 2,000 points: 5.25 ms. LOC: research 19 / 33; NNx-today method 63 / driver 19.

(e) **Grade B → A.** The ImageNet recipe (feature-space kernels from a frozen encoder, multi-host memory bank) would be C.

---

#### 4. REPA (representation alignment) — grade **C** today (works with a hand-built DiT) → **B** with P-DIFF-COND + a REPA objective

(a) **Research code.** Q2 block 4, core `genrep/cores/repa.py`, condensed from the official SILoss (MIT) — [research_generative_representation_science.md Q2 §4](research_generative_representation_science.md); [REPA loss.py](https://raw.githubusercontent.com/sihyun-yu/REPA/main/loss.py).

(b) **NNx today** — [code/gen_a/04_repa.py](code/gen_a/04_repa.py), on 8×8 sklearn digits. The frozen "DINOv2" stand-in is an NNx `ViTNN` pre-trained in the same script with NNx's own `jepa_objective`; its EMA target's patch tokens are the alignment targets. The SiT is assembled from NNx parts (`nnx.ViTBlock`, `nnx.diffusion.sinusoidal_time_embed`), because NNx has no time-conditioned patch transformer: `ViTNN` has no timestep input and returns tokens, not images — [src/nnx/nn/net/vit_nn.py:122-135,232-280@5235014f](src/nnx/nn/net/vit_nn.py). The objective returns two accumulation-exact terms and refuses an encoder that is inside the net or optimizer-owned:
```python
class REPAObjective(Objective):              # (excerpt)
    def check_run(self, model, *, optimizers, callbacks):    # hand-written placement checks (as KD/JEPA do privately)
        ...; nnx.freeze(self.encoder, "*"); self.encoder.eval()
    def __call__(self, ctx):
        x = ctx.batch[0].to(model.device); t, noise = <own generator>
        x_t, target = (1 - tt) * x + tt * noise, noise - x
        v_pred, zs_tilde = model.net(x_t, t)                   # DiT returns (v, [projected hidden tokens])
        with torch.no_grad():
            zs = self.feature_fn(self.encoder, x)              # frozen encoder patch tokens
        err = ctx.full_precision(v_pred) - target
        neg_cos = sum((-(F.normalize(z, dim=-1) * F.normalize(zt, dim=-1)).sum(-1)).sum() for z, zt in zip(zs, zs_tilde))
        terms = (LossTerm("denoise_mse", err.pow(2).sum(), err.numel()),
                 LossTerm("repa_proj", neg_cos, n_tokens, weight=self.lam))
```
Exact output ([code/gen_a/04_repa.out](code/gen_a/04_repa.out)):
```
== step 0: frozen encoder = NNx ViTNN pre-trained with NNx's I-JEPA objective (stand-in for DINOv2)
I-JEPA latent MSE 1.0209->0.4130; linear probe on mean tokens: random init 0.424 -> EMA target 0.495
== (b) NNx today: TinySiT (4 ViTBlocks, d=64), 1,500 steps batch 64, with and without REPA (lam=0.5)
lam=0.0: denoise 1.130->0.550  proj(-cos) -0.064->-0.052  pixel-FD(297 samples vs 297 test) 3.57
lam=0.5: denoise 1.130->0.547  proj(-cos) -0.669->-0.884  pixel-FD(297 samples vs 297 test) 3.29
pixel-FD of the 1,500 train images vs the 297 test images (floor): 1.96
== numeric match vs the reference core (same TinySiT, same frozen features, same global-RNG draws)
total: reference 0.085494 NNx 0.085494 | denoise 0.537446 vs 0.537447 | proj -0.903906 vs -0.903906 | max |diff| 6.0e-08
== efficiency (CPU process time, 1 thread, min of 5)
train step (B=64, 16 tokens, d=64, depth 4 + frozen encoder): NNx objective 27.29 ms/step (+0.14 s fixed per train()) | raw reference loop 25.66 ms/step | ratio 1.06x
sampling 297 images, 50 Euler steps: 1461.7 ms
[exit=0 wall=151s]
```
It runs and aligns: the projection loss reaches about −0.88 with λ=0.5, against about −0.05 without REPA. Denoising losses are equal. Pixel-space Fréchet distance improves from 3.57 to 3.29 (floor 1.96), but that is one seed at toy scale and not evidence of REPA's convergence speed-up. The I-JEPA stand-in encoder is weak (probe 0.42 → 0.50). The REPA loss matches the reference to 6e-8.

(c) **PROPOSED** (P-DIFF-COND items C2-C3 + P-FLOW item F2):
```python
from nnx.diffusion import DiT, AlignSpec, repa_objective, ode_sample                          # PROPOSED
sit = NNModel(module=DiT(image_size=8, patch_size=2, in_channels=1, d_model=64, n_layers=4, n_heads=4,
                         align=AlignSpec(layer=2, hidden=128, out_dim=32)), params=...)     # returns (v, [proj])
sit.train(params=..., objective=repa_objective(encoder=jepa_target, features="patch_tokens", lam=0.5, data_at=0, seed=0))
xs = ode_sample(sit, (297, 1, 8, 8), steps=50, solver="euler", data_at=0)
```

(d) **Efficiency.** 27.3 vs 25.7 ms/step (1.06×; an earlier run gave 1.05×). Sampling 297 images with 50 Euler steps takes 1.46 s (raw code in both). LOC: research 37 / 44; NNx-today method 93 / driver 41.

(e) **Grade C → B.** The loss is a small objective. The missing piece is architectural: a DiT/SiT with adaLN time and class conditioning, patchify/unpatchify and hidden-state taps. REPA-E (back-propagating into a VAE) and RAE need a latent pipeline NNx does not have.

---

#### 5. Masked diffusion LM (LLaDA loss = MDLM NELBO; low-confidence sampler) — grade **B−** today → **A** with P-TFM-OPTS + an MDLM task and sampler

(a) **Research code.** Q2 block 5, core `genrep/cores/mdlm.py` (LLaDA GUIDELINES.md loss; MDLM Apache-2.0; LLaDA generate.py sampler) — [research_generative_representation_science.md Q2 §5](research_generative_representation_science.md).

(b) **NNx today** — [code/gen_a/05_masked_diffusion_lm.py](code/gen_a/05_masked_diffusion_lm.py). The net is a bidirectional token model built from `nnx.ViTBlock` and registered as a portable `ModelSpec` factory (workaround A). The objective uses LLaDA's B·L normalisation, which is accumulation-exact:
```python
class BidirectionalTokenNet(nn.Module):       # not in NNx yet (P-TFM-OPTS causal=False)
    def __init__(self, vocab=11, d=64, layers=2, heads=4, max_len=64):
        super().__init__()
        self.emb = nn.Embedding(vocab, d); self.pos = nn.Parameter(torch.zeros(1, max_len, d))
        self.blocks = nn.ModuleList(ViTBlock(d_model=d, n_heads=heads) for _ in range(layers))   # bidirectional
        self.norm, self.head = RMSNorm(d), nn.Linear(d, vocab, bias=False)
    def forward(self, ids):
        h = self.emb(ids) + self.pos[:, : ids.shape[1]]
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.norm(h))
register_model_factory("study.bidirectional_token_net", 1, lambda cfg: BidirectionalTokenNet(**cfg))

class MaskedDiffusionObjective(Objective):    # (excerpt)
    def __call__(self, ctx):
        ids = ctx.batch[0].to(model.device); b, l = ids.shape
        t, u = torch.rand(b, generator=self.generator), torch.rand(b, l, generator=self.generator)
        p_mask = ((1 - self.eps) * t + self.eps)[:, None].expand(b, l)
        masked = u < p_mask
        logits = ctx.full_precision(model.net(torch.where(masked, self.mask_id, ids)))
        nll = F.cross_entropy(logits[masked], ids[masked], reduction="none") / p_mask[masked]
        term = LossTerm("masked_nelbo", nll.sum(), b * l)

spec = ModelSpec("study.bidirectional_token_net", 1, {"vocab": 11, "d": 64, "layers": 2, "heads": 4})
m = NNModel(params=NNModelParams(net=spec, loss=Losses.CROSS_ENTROPY))
run = m.train(params=NNTrainParams(n_epochs=10, train_loader=loader, optim=optim), objective=MaskedDiffusionObjective(MASK, seed=0))
out = low_confidence_generate(m, prompts, MASK)     # not in NNx yet: nnx.generation is autoregressive
```
Exact output ([code/gen_a/05_masked_diffusion_lm.out](code/gen_a/05_masked_diffusion_lm.out)):
```
== (b) NNx today, workaround A: bidirectional net from nnx.ViTBlock via a registered ModelSpec
 300 steps: correct successor pairs in 64 samples (4-token prompt + 12 generated) = 1.000; suffix-conditioned infilling token accuracy = 1.000
2000 steps: correct successor pairs in 64 samples (4-token prompt + 12 generated) = 1.000; suffix-conditioned infilling token accuracy = 1.000
masked NELBO 2.111->0.136; masked-token acc (last 50) 0.899
sample: [5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0]
rebuilt from the LAST checkpoint through the registered factory: BidirectionalTokenNet, identical samples=True
== TransformerNN (Nets.TRANSFORMER) as the denoiser
as shipped: refused by the objective's check_run: TransformerNN is causal-only: a masked diffusion LM needs a bidirectional net
workaround B (mask patched, RoPE kept), 2,000 steps: successor pairs 1.000, infilling acc 1.000; after the patch is lifted (e.g. a reloaded checkpoint) the same weights give successor pairs 1.000, infilling acc 0.300 (silently causal)
== numeric match vs the reference core (same net, same global-RNG draws)
reference 0.153860  NNx objective 0.153860  |diff|=0.0e+00
sampler: NNx-today vs reference generate() identical tokens = True
== efficiency (CPU process time, 1 thread, min of 5)
train step (B=64, L=16, d=64, 2 layers): NNx objective 14.30 ms/step (+0.09 s fixed per train(), phase checkpoints on) | raw reference loop 14.58 ms/step | ratio 0.98x
sampling 64 x 12 tokens (12 denoising steps): NNx-today 50.7 ms | reference 53.3 ms
[exit=0 wall=87s]
```
It learns: 100% correct continuations and 100% suffix-conditioned infilling. The infilling eval masks the first 12 tokens, so only a bidirectional net can use the 4-token suffix. The ViTBlock net already reaches 1.000 after 300 steps; the round-1 core (`nn.TransformerEncoder`) gave 28% correct successor pairs at 300 steps — [research_generative_representation_science.md:394](research_generative_representation_science.md). The model rebuilds from its LAST checkpoint through the registered factory and samples identically. Loss and sampler output match the reference exactly.

(c) **PROPOSED** (P-TFM-OPTS items T1-T3):
```python
tp = NNTransformerParams(input_dim=V, output_dim=V, vocab_size=V, n_layers=2, d_model=64, n_heads=4, max_seq_len=32,
                         hidden_dims=None, dropout_prob=0.0, causal=False)                          # PROPOSED causal=
lm = NNModel(net_params=tp, params=NNModelParams(net=Nets.TRANSFORMER, loss=Losses.CROSS_ENTROPY))
task = MaskedDiffusionLMTask(vocab_size=V, mask_token_id=MASK)                                      # PROPOSED nnx.lm_tasks
lm.train(params=NNTrainParams(...), objective=task.objective(seed=0), eval_step_fn=task.eval_step())
out = masked_diffusion_generate(lm, prompt_ids, mask_token_id=MASK, gen_length=12, steps=12, block_length=12)  # PROPOSED nnx.generation
```

(d) **Efficiency.** 14.30 vs 14.58 ms/step (0.98×), with phase checkpoints on. Sampling 64×12 tokens in 12 steps: 50.7 vs 53.3 ms. LOC: research 45 / 56; NNx-today method 93 / driver 28.

(e) **Grade B− → A.** Workaround A is clean and portable, but the user must write the transformer. The `TransformerNN` route is unsafe today (Q3).

---

#### 6. LeJEPA / SIGReg — grade **B** today → **A** with P-SSL-LOSSES

(a) **Research code.** Q2 block 6, core `genrep/cores/lejepa.py`, from the official MINIMAL.md (CC BY-NC 4.0) — [research_generative_representation_science.md Q2 §6](research_generative_representation_science.md). The NNx script is a **clean-room implementation from the paper's definitions**: Epps-Pulley statistic N·∫|ECF(t) − e^{−t²/2}|² w(t) dt on random unit directions, trapezoid quadrature on [0, 3] doubled by symmetry, and loss (1 − λ)·invariance + λ·SIGReg — [arXiv 2511.08544](https://arxiv.org/abs/2511.08544). The core is loaded at run time only for the numeric check.

(b) **NNx today** — [code/gen_a/06_lejepa_sigreg.py](code/gen_a/06_lejepa_sigreg.py), on sklearn digits with V=4 augmented views per image:
```python
class SIGReg(nn.Module):                     # not in NNx yet (P-SSL-LOSSES)
    def __init__(self, n_points=17, t_max=3.0, n_directions=256):
        super().__init__()
        t = torch.linspace(0.0, t_max, n_points); h = t_max / (n_points - 1)
        trapezoid = torch.full((n_points,), h); trapezoid[0] = trapezoid[-1] = h / 2
        gauss = torch.exp(-0.5 * t * t)
        self.n_directions = n_directions
        self.register_buffer("t", t); self.register_buffer("target_cf", gauss)
        self.register_buffer("quad", 2.0 * trapezoid * gauss)
    def forward(self, z, generator=None):    # z: (..., N, K)
        dirs = torch.randn(z.shape[-1], self.n_directions, generator=generator).to(z)
        dirs = dirs / dirs.norm(dim=0, keepdim=True)
        arg = (z @ dirs).unsqueeze(-1) * self.t
        real, imag = arg.cos().mean(-3) - self.target_cf, arg.sin().mean(-3)
        return (((real * real + imag * imag) * self.quad).sum(-1) * z.shape[-2]).mean()

class LeJEPAObjective(Objective):            # (excerpt) batches: (views (B, V, ...), labels-ignored)
    def check_accumulation(self, k):
        if k != 1: raise ValueError("SIGReg is a whole-batch statistic: ...")
    def __call__(self, ctx):
        views = ctx.batch[0].to(model.device); B, V = views.shape[:2]
        z = ctx.full_precision(model.net(views.transpose(0, 1).reshape(V * B, *views.shape[2:]))).view(V, B, -1)
        dev = z - z.mean(0, keepdim=True)
        stat = self.sigreg.to(z.device)(z, generator=self.generator)        # directions from the checkpointed generator
        terms = (LossTerm("invariance", dev.pow(2).sum(), dev.numel(), weight=1 - self.lam),
                 LossTerm("sigreg", stat, 1, weight=self.lam))
```
Exact output ([code/gen_a/06_lejepa_sigreg.out](code/gen_a/06_lejepa_sigreg.out)):
```
SIGReg sanity: gaussian embeddings 1.124, collapsed 87.658
linear probe on raw pixels: 0.912
linear probe, random-init backbone: 0.869
== (b) NNx today: LeJEPA, V=4 views, batch 250 images, 600 steps (100 epochs)
invariance 0.0787->0.0503  sigreg 75.35->5.11  min per-dim std of embeddings 0.569 (no collapse)
linear probe, LeJEPA backbone: 0.923
== NNx's shipped SSL baseline, same data/net/steps: SimCLR (simclr_train_step_factory, 2 views, T=0.5)
NT-Xent 6.123->4.578; linear probe, SimCLR backbone: 0.909
accumulate_grad(2): REFUSED by check_accumulation: SIGReg is a whole-batch statistic: microbatch accumulation changes it; raise the batch size
== numeric match vs the round-1 reference core (loaded, not copied)
SIGReg statistic: reference 1.083138  clean-room 1.083138  |diff|=0.0e+00
LeJEPA total: reference 1.602935  NNx objective 1.602935  |diff|=3.7e-08 (inv 0.077835 vs 0.077835; sigreg 76.332855 vs 76.332855)
== efficiency (CPU process time, 1 thread, min of 5)
train step (250 images x 4 views, 32-d proj, 256 slices): NNx objective 81.43 ms/step (+0.11 s fixed per train()) | raw reference loop 81.16 ms/step | ratio 1.00x
[exit=0 wall=145s]
```
It learns without collapse (min per-dimension std 0.57). Its linear probe (0.923) is above the random-init backbone (0.869), raw pixels (0.912) and NNx's shipped SimCLR step on the same net, data and steps (0.909). The margins over pixels and SimCLR are about one point on one seed. The clean-room SIGReg equals the reference statistic exactly, and the full LeJEPA loss matches to 3.7e-8.

(c) **PROPOSED** (P-SSL-LOSSES items S2, S5):
```python
from nnx.paradigms import lejepa_objective, MultiViewDataset                                   # PROPOSED
loader = DataLoader(MultiViewDataset(images, transform=augment, n_views=4), batch_size=250, shuffle=True)
m.train(params=..., objective=lejepa_objective(lam=0.02, n_directions=256, seed=0))
```

(d) **Efficiency.** 81.4 vs 81.2 ms/step (1.00×; an earlier run gave 83.2 vs 87.2 ms, 0.95×). The cost is dominated by the (1000×32)·(32×256)·17 cos/sin. LOC: research 27 / 41; NNx-today method 71 / driver 39.

(e) **Grade B → A (S).** It is simpler than NNx's I-JEPA: no EMA, no predictor and no ViT patch contract.

---

#### 7. DINOv2/DINOv3 losses (centering + sharpening with an EMA teacher, KoLeo, Gram anchoring) — grade **B** (losses) / **C** (full recipe) today → **B+** with P-EMA + P-SSL-LOSSES

(a) **Research code.** Q2 block 7, core `genrep/cores/dino.py` (DINOLoss and KoLeo from dinov2, Apache-2.0; GramLoss from dinov3, custom DINOv3 licence) — [research_generative_representation_science.md Q2 §7](research_generative_representation_science.md). The NNx versions are written from the definitions (DINO cross-view CE with centering and sharpening, KoLeo nearest-neighbour log-distance, Gram MSE of ReLU'd patch similarities).

(b) **NNx today** — [code/gen_a/07_dino.py](code/gen_a/07_dino.py). The backbone is NNx `ViTNN`, the teacher is `nnx.build_target_encoder(model.net)`, and the EMA uses `nnx.update_ema` — [src/nnx/paradigms/jepa.py:56-115@5235014f](src/nnx/paradigms/jepa.py). The objective keeps the center and teacher as component state, updates the center from the whole window's teacher logits in `after_update` (accumulation-exact), applies a cosine momentum schedule (raw: `update_ema` takes a fixed momentum), and snapshots a Gram teacher half-way:
```python
class DINOObjective(Objective):              # (excerpt)
    def __call__(self, ctx):
        views = ctx.batch[0].to(model.device); B = views.shape[0]
        x = views.transpose(0, 1).reshape(2 * B, *views.shape[2:])
        s_logits, s_cls, s_patch = model.net(x)
        with torch.no_grad():
            t_logits, _, t_patch = self.teacher(x)
            t_probs = F.softmax((t_logits.float() - self.center) / self.tt, dim=-1)
            self._sum += t_logits.sum(0, keepdim=True); self._rows += t_logits.shape[0]
        s1, s2 = ctx.full_precision(s_logits).chunk(2); p1, p2 = t_probs.chunk(2)
        terms = [LossTerm("dino", dino_ce(s1, p2, self.st).sum() + dino_ce(s2, p1, self.st).sum(), B),
                 LossTerm("koleo", koleo(s_cls[:B]).sum(), B, weight=self.kw)]
        if self.gram_teacher is not None:
            num, cnt = gram_sq_error(s_patch, self.gram_teacher(x)[2]); terms.append(LossTerm("gram", num, cnt, weight=self.gw))
    def after_update(self, events):
        update_ema(self._online, self.teacher, self.momentum())          # cosine schedule: not in NNx yet
        self.center.mul_(self.cm).add_(self._sum / self._rows, alpha=1 - self.cm); ...
        if self.updates == self.gram_start: self.gram_teacher = build_target_encoder(self.teacher).eval()
```
Exact output ([code/gen_a/07_dino.out](code/gen_a/07_dino.out)):
```
linear probe on CLS, random-init ViTNN: 0.306
== (b) NNx today: DINO + KoLeo, Gram anchoring from update 360; 720 updates, batch 125 x 2 views
dino 5.090->min 0.046 (update 98)->7.615  koleo 3.440->0.280  gram (after start) 0.0058->0.0066; final EMA momentum 0.9950
teacher output: mean row entropy 3.39 nats (log K = 4.16); prototypes used by argmax 33/64 (near-uniform teacher at the end: DINO's uniform-collapse mode at toy scale)
linear probe on CLS: student 0.680, EMA teacher 0.630
== numeric match vs the reference core (same inputs)
DINO CE (ref's all-pairs layout): ref 91.316696 NNx 91.316696 |diff|=0.0e+00; KoLeo ref -0.005759 NNx -0.005759; Gram ref 0.084230 NNx 0.084230
center EMA update: max |diff| 1.9e-09
== efficiency (CPU process time, 1 thread, min of 5)
train step (125 x 2 views, ViTNN d=32, DINO+KoLeo+EMA, no Gram): NNx objective 31.94 ms/step (+0.08 s fixed per train()) | raw reference loop 30.30 ms/step | ratio 1.05x
[exit=0 wall=56s]
```
It learns partly. The DINO loss falls from 5.09 to 0.046 by update 98, so self-distillation works. The CLS linear probe rises from 0.306 (random ViTNN) to 0.680 for the student and 0.630 for the teacher. Later the teacher drifts towards uniform (row entropy 3.39 of a possible 4.16 nats) and the DINO loss climbs back. This is DINO's known uniform-collapse mode with 2 views, K=64 and no multi-crop or teacher-temperature warm-up. Before choosing EMA 0.95→0.995 and lr 3e-3, I ran DINO's default cosine EMA 0.996→1.0 (the loss never fell below its first-window 5.09; minimum 5.005 at update 1, final 8.305) and a 4-setting scratch sweep over teacher temperature (0.02/0.04), lr (1e-3/3e-3) and EMA ((0.95, 0.995)/(0.99, 0.999)). Every setting ended with the loss back above 6.7 and a near-uniform teacher (row entropy 2.7-4.1 nats); best probe in the sweep 0.623. Every loss piece matches the reference exactly, and the center update matches to 1.9e-9.

(c) **PROPOSED** (P-EMA E1-E2 + P-SSL-LOSSES S3-S5):
```python
from nnx.ema import EMATeacher, MomentumSchedule                                                    # PROPOSED
from nnx.paradigms import DINOHead, dino_objective, MultiViewDataset                                # PROPOSED
vit.net.add_module("_dino_head", DINOHead(in_dim=32, n_prototypes=64))                              # optimizer-owned, like the JEPA predictor
teacher = EMATeacher(vit.net, schedule=MomentumSchedule.cosine(0.996, 1.0))
vit.train(params=NNTrainParams(train_loader=DataLoader(MultiViewDataset(imgs, augment, n_views=2), batch_size=125), ...),
          objective=dino_objective(teacher, head="_dino_head", student_temp=0.1, teacher_temp=(0.04, 0.07, 30),
                                   koleo_weight=0.1, gram_start_update=360, gram_weight=1.0))
```

(d) **Efficiency.** 31.9 vs 30.3 ms/step (1.05×; an earlier run gave 1.03×). LOC: research 33 / 51; NNx-today method 92 / driver 34.

(e) **Grade B / C → B+.** The losses and EMA teacher fit the Objective API. The full DINOv2/v3 recipe adds multi-crop at two resolutions (ViTNN has a fixed `image_size`), the iBOT masked-token head, Sinkhorn-Knopp centering and Gram-teacher refresh schedules, and remains C.

---

#### 8. SigLIP sigmoid pairwise loss — grade **B** today → **A** with P-SSL-LOSSES

(a) **Research code.** Q2 block 8, core `genrep/cores/siglip.py`, condensed from open_clip's SigLipLoss (MIT) — [research_generative_representation_science.md Q2 §8](research_generative_representation_science.md).

(b) **NNx today** — [code/gen_a/08_siglip.py](code/gen_a/08_siglip.py). Two towers and the learnable `logit_scale`/`logit_bias` live in `model.net`, so the run's optimizer owns them; `check_run` refuses otherwise, mirroring the JEPA predictor ownership check — [src/nnx/paradigms/jepa_objective.py:194-209@5235014f](src/nnx/paradigms/jepa_objective.py):
```python
def sigmoid_pair_loss_sum(img, txt, logit_scale, logit_bias):            # not in NNx yet (P-SSL-LOSSES)
    img, txt = F.normalize(img, dim=-1), F.normalize(txt, dim=-1)
    logits = logit_scale.exp() * img @ txt.T + logit_bias
    labels = 2 * torch.eye(img.shape[0], device=img.device, dtype=logits.dtype) - 1
    return -F.logsigmoid(labels * logits).sum()

class SigLIPObjective(Objective):            # (excerpt)
    def check_accumulation(self, k):
        if k != 1: raise ValueError("SigLIP's negatives span the batch: ...")
    def __call__(self, ctx):
        net = ctx.model.net; net.train()
        zi, zt = net(*ctx.batch[:2])
        total = sigmoid_pair_loss_sum(ctx.full_precision(zi), ctx.full_precision(zt), net.logit_scale, net.logit_bias)
        term = LossTerm("sigmoid_pair", total, zi.shape[0])
```
Exact output ([code/gen_a/08_siglip.out](code/gen_a/08_siglip.out)):
```
== (b) NNx today: 300 steps, batch 128, retrieval@1 over the 512 pairs
SigLIP sigmoid                 loss 11.387->1.004  retrieval@1 0.000->0.996  t=12.2 b=-10.97
InfoNCE via nnx.nt_xent_loss   loss 11.329->0.071  retrieval@1 0.000->1.000  t=24.0 b=-10.00
== batch coupling: full-batch gradient vs two accumulated half-batches (what engine accumulation would compute)
relative gradient difference |g_acc - g_full| / |g_full| = 6.279 (0 for per-sample-decomposable losses such as the flow-matching or masked-diffusion terms)
SigLIPObjective + accumulate_grad(2): REFUSED by check_accumulation: SigLIP's negatives span the batch: accumulation would drop cross-microbatch pairs
== GPU-efficiency evidence: objective form vs NNx's imperative contrastive step
SigLIPObjective + bf16 autocast: ran, last loss 5.844
simclr_train_step_factory + bf16: REFUSED PrecisionUnsupportedError: simclr_train_step_factory.<locals>.step runs in full precision only (an imperative paradigm step built on finalize_step does not apply the b
simclr_train_step_factory + accumulate_grad(2): REFUSED ValueError: simclr train_step_fn does not support gradient accumulation (NNOptimParams.accumulate_grad_batches=2). Set accumulate_grad_batches=1, or wri
== numeric match vs the reference core (same embeddings, same scale/bias)
reference 9.900376  NNx 9.900376  |diff|=0.0e+00
== efficiency (CPU process time, 1 thread, min of 5)
train step (B=128, d=32): NNx objective 1.134 ms/step (+0.05 s fixed per train()) | raw reference loop 0.791 ms/step | ratio 1.43x
[exit=0 wall=13s]
```
It learns: retrieval@1 goes from 0.000 to 0.996, with t ≈ 12.2 and b ≈ −10.97 (the round-1 core reported 1.00, t ≈ 11.7, b ≈ −11.0 — [research_generative_representation_science.md:576](research_generative_representation_science.md)). NNx's own `nt_xent_loss`, given a learnable temperature tensor, reaches 1.000 on this easy task. The loss matches open_clip's exactly. Two half-batches give a gradient 6.3× (relative norm) away from the full-batch one, which is why `check_accumulation` refuses accumulation.

(c) **PROPOSED** (P-SSL-LOSSES S1 + P-AMP-PARADIGMS A1):
```python
from nnx.paradigms import LogitScaleBias, siglip_objective                                      # PROPOSED
towers.add_module("scale_bias", LogitScaleBias(init_scale=math.log(10.0), init_bias=-10.0))     # optimizer-owned
m.train(params=..., objective=siglip_objective(scale_bias="scale_bias"))
# text embeddings: nnx.embeddings.train_contrastive(..., loss="sigmoid")                         # PROPOSED loss=
```

(d) **Efficiency.** 1.134 vs 0.791 ms/step (1.43×). This tiny step exposes NNx's per-step floor of about 0.34 ms (Q6). LOC: research 11 / 23; NNx-today method 45 / driver 19.

(e) **Grade B → A (S).**

---

#### 9. V-JEPA 2 (brief) — grade **B** (objective reuse) / **C** (video architecture) today → **B** with `loss="l1"`, P-EMA and video ViT params

(a) **Research code.** No round-1 block. Facts are from the official MIT repo: L1 loss `mean(|z − h|^loss_exp)/loss_exp` with `loss_exp: 1.0`; tubelets via `PatchEmbed3D` (Conv3d, `tubelet_size: 2`); two mask generators (8 blocks at spatial scale 0.15, 2 blocks at 0.7, `temporal_scale: 1.0`); EMA `[0.99925, 0.99925]` through a linear schedule; bf16; `use_rope: true`; activation checkpointing — [vjepa2 train.py](https://raw.githubusercontent.com/facebookresearch/vjepa2/main/app/vjepa/train.py); [pretrain-256px-16f.yaml](https://raw.githubusercontent.com/facebookresearch/vjepa2/main/configs/train/vitl16/pretrain-256px-16f.yaml); [patch_embed.py](https://raw.githubusercontent.com/facebookresearch/vjepa2/main/src/models/utils/patch_embed.py); [LICENSE (MIT)](https://raw.githubusercontent.com/facebookresearch/vjepa2/main/LICENSE).

(b) **NNx today** — [code/gen_a/09_vjepa2.py](code/gen_a/09_vjepa2.py). This is the key reuse result: `jepa_objective` trains a **video** ViT unchanged once the net satisfies the contract `JEPAObjective.check_run` checks (`n_patches`, `patch_positions()`, `forward(x, mask=None) -> (B, 1+kept, d)` with CLS at 0) — [src/nnx/paradigms/jepa_objective.py:176-237,241-275@5235014f](src/nnx/paradigms/jepa_objective.py). `JEPAPredictor`'s 1-D learned positions also work on flattened tubelets — [src/nnx/paradigms/jepa.py:222-333@5235014f](src/nnx/paradigms/jepa.py). Tube masks reuse `nnx.random_block_mask` on the spatial grid, repeated over time. The L1 loss needs a subclass that rewrites `__call__`; it inherits `check_run`, the EMA in `after_update` and component state:
```python
class VideoViT(nn.Module):                   # not in NNx yet: tubelet Conv3d + CLS + learned pos + nnx.ViTBlock x L
    n_patches = T' * H' * W';  def patch_positions(self): return torch.arange(1, self.n_patches + 1)
    def forward(self, x, mask=None): ...      # same contract as nnx.ViTNN.forward(x, mask)

def tube_mask_fn(grid):                      # not in NNx yet: spatio-temporal tube masks
    def mask_fn(n_patches, device):
        _, target_2d = random_block_mask(n_patches=gh * gw, grid_size=gh, block_scale=(0.15, 0.3), device=device)
        target = target_2d.repeat(t_slots); return ~target, target
    return mask_fn

obj = jepa_objective(target, pred, tube_mask_fn(m.net.grid), ema_momentum=0.99)   # NNx's I-JEPA objective, unchanged
```
Exact output ([code/gen_a/09_vjepa2.out](code/gen_a/09_vjepa2.out)):
```
linear probe (mean tokens) direction/digit, random-init VideoViT: 0.913 / 0.300
== (b) NNx today: VideoViT + tube masks through NNx's jepa_objective (L2) and an L1 subclass, 600 updates
jepa_objective (L2, as shipped)  loss 0.8833->0.1110; EMA updates 600; probe direction/digit (EMA target): 0.800 / 0.233
L1JEPAObjective (V-JEPA loss)    loss 0.7686->0.2844; EMA updates 600; probe direction/digit (EMA target): 0.967 / 0.287
== efficiency (CPU process time, 1 thread, min of 5): NNx jepa_objective vs an equivalent raw loop
train step (B=64, 32 tubelets, d=32): NNx jepa_objective 18.82 ms/step (+0.11 s fixed per train()) | raw loop 19.73 ms/step | ratio 0.95x
[exit=0 wall=41s]
```
The machinery runs and both losses fall, but the probe is not a clean win at this scale. A random-init tubelet Conv3d already encodes motion linearly (direction probe 0.913). The shipped L2 objective lowers the direction probe to 0.800; the L1 variant raises it to 0.967. That is one seed and one toy, so it is evidence that the L1 path works, not that L1 is better.

(c) **PROPOSED** (P-EMA E1 + P-SSL-LOSSES S6):
```python
vid = NNModel(net_params=NNViTParams(input_dim=64*4, output_dim=32, dropout_prob=0.0, image_size=8, patch_size=2, in_channels=1,
                                     frames=4, tubelet_size=2, d_model=32, n_layers=2, n_heads=2),        # PROPOSED frames=, tubelet_size=
              params=NNModelParams(net=Nets.VIT, loss=Losses.CROSS_ENTROPY))
obj = jepa_objective(EMATeacher(vid.net, schedule=MomentumSchedule.linear(0.99925, 0.99925)), pred,     # PROPOSED ema=EMATeacher
                     tube_block_mask(grid=vid.net.grid, block_scales=(0.15, 0.7), n_blocks=(8, 2)), loss="l1")  # PROPOSED
```

(d) **Efficiency.** 18.8 vs 19.7 ms/step (0.95×; an earlier run gave 18.2 vs 17.2 ms, 1.06×), NNx `jepa_objective` against an equivalent raw loop. LOC: NNx-today method 51 / driver 32 (no reference core).

(e) **Grade B / C → B.** Objective reuse is complete. Video ViT params, 3-D RoPE, multiple mask sets per sample, the L1 option and an EMA schedule are the additions.

### Inferences
- The Objective API is the right extension seam for all nine methods. No script needed `train_step_fn`, a private engine hook, or anything other than public `Objective`/`LossTerm`/`ObjectiveContext` plus `model.net` calls. The one private-looking dependency the built-ins have, `model._net_forward`, was avoidable by calling `model.net(...)` directly.
- Exact numeric agreement means the NNx versions are drop-in replacements for the research losses. Calling objectives through `ObjectiveContext` makes them unit-testable without a run, which the proposed tests should copy.
- The objective-form code is 2-4× the research core's line count, and most of the excess is repeated boilerplate: generator property, `check_run` reset, component spec/state/check/load (about 17-25 lines per objective), and placement and ownership checks. A shared base class (P-OBJ-BASE, Q5) and the P-* method objectives remove it.

### Gaps
- All quality checks are single-seed toy smoke tests (2-D mixtures, 8×8 digits, a successor language, a latent pairing). They show the objectives learn, not that they reproduce published gains; REPA's speed-up and V-JEPA's L1-vs-L2 effect in particular are not established here.
- DINO's late uniform drift was not tuned away (no multi-crop, no teacher-temperature warm-up). It is reported as observed.
- No GPU was available, so CUDA behaviour (fp16 + GradScaler, real AMP speed, host-sync costs) is inferred from code (Q6), not measured.

## Q2. What do nnx.diffusion, the JEPA paradigm, the contrastive paradigms and the Objective API support today, and how far does each method get through them?

### Takeaway
`nnx.diffusion` is DDPM-only (integer-timestep ε-prediction, LINEAR/COSINE, a T-step ancestral sampler, no conditioning). The JEPA paradigm is a well-checked I-JEPA objective with a fixed-momentum EMA target and a ViT patch contract that video nets can satisfy. Contrastive support is two-view NT-Xent in imperative steps only. The Objective API (loss terms with explicit denominators, `check_run`, `check_accumulation`, `after_update`, component state) carried all nine methods. What is missing is method content (objectives, samplers, nets, losses), plus three API gaps: no objective identity in the run id, per-objective RNG/state boilerplate, and objective runs refused by `compile=`.

### Cited Findings
**nnx.diffusion**
- Exports: `NoiseSchedulers`, `NoiseSchedule`, `DiffusionMLP`, `diffusion_train_step_factory`, `sample`, `diffusion_objective`/`DiffusionObjective`, `sinusoidal_time_embed` — [src/nnx/diffusion/__init__.py:31-46@5235014f](src/nnx/diffusion/__init__.py). Schedules are LINEAR and COSINE only — [src/nnx/diffusion/schedules.py:102-108@5235014f](src/nnx/diffusion/schedules.py).
- `DiffusionObjective`: t ~ U{0..T−1} and ε from its own CPU generator, with a host-to-device copy per microbatch; a custom `noise_fn` must return int64/int32 timesteps in [0, T); one `"noise_mse"` term; spec plus generator saved as component state — [src/nnx/diffusion/objective.py:20-36,69-225@5235014f](src/nnx/diffusion/objective.py).
- `sample()`: T ancestral steps through `model._net_forward((x, t), {})`, no step count, ODE solver, conditioning or guidance — [src/nnx/diffusion/sampling.py:22-108@5235014f](src/nnx/diffusion/sampling.py).
- `DiffusionMLP.forward(x, t)` documents integer timesteps, has no label input, and uses ReLU — [src/nnx/diffusion/nets.py:50-134@5235014f](src/nnx/diffusion/nets.py).
- The imperative `diffusion_train_step_factory` is marked full-precision-only and imperative — [src/nnx/diffusion/training.py:116-125@5235014f](src/nnx/diffusion/training.py). Run: it refuses bf16 and accumulation, while a flow objective accepts both — [code/gen_a/01_flow_matching.out](code/gen_a/01_flow_matching.out).
- NNx documents diffusion as "teaching/research-scoped" — [docs/comparison.md:101@5235014f](docs/comparison.md).
- How far: FM, MeanFlow, Drifting and REPA losses all fit the `DiffusionObjective` pattern, and none fits `DiffusionObjective` itself (integer t, ε target). `DiffusionMLP` serves as a FM velocity net with a ×1000 time scale. Every sampler is raw.

**JEPA paradigm**
- `JEPAObjective.check_run` refuses: a net without `n_patches`/`patch_positions()`; a predictor not under `model.net` or not owned exactly once; a target inside or sharing the net, or optimizer-owned; name/shape/device/dtype mismatches; topology-changing callbacks — [src/nnx/paradigms/jepa_objective.py:176-237@5235014f](src/nnx/paradigms/jepa_objective.py).
- The loss is hard-coded L2 `"latent_mse"` with one mask pair per microbatch — [src/nnx/paradigms/jepa_objective.py:241-275@5235014f](src/nnx/paradigms/jepa_objective.py). EMA advances once per committed update with a fixed `ema_momentum` — [src/nnx/paradigms/jepa_objective.py:279-285@5235014f](src/nnx/paradigms/jepa_objective.py); [src/nnx/paradigms/jepa.py:70-115@5235014f](src/nnx/paradigms/jepa.py).
- How far: V-JEPA trains through it unchanged with a contract-satisfying video net (09). DINO reuses `build_target_encoder`/`update_ema` but needs its own objective. LeJEPA needs none of it.

**Contrastive paradigms**
- `nt_xent_loss` accepts a learnable one-element temperature tensor — [src/nnx/paradigms/contrastive.py:27-83@5235014f](src/nnx/paradigms/contrastive.py). `_unpack_views` accepts exactly two views — [src/nnx/paradigms/contrastive.py:86-99@5235014f](src/nnx/paradigms/contrastive.py). `simclr_train_step_factory` is imperative and full-precision-only — [src/nnx/paradigms/contrastive.py:102-152@5235014f](src/nnx/paradigms/contrastive.py). `text_contrastive_train_step_factory(temperature)` also calls `nt_xent_loss` in an imperative step — [src/nnx/embeddings/contrastive_trainer.py:257-313@5235014f](src/nnx/embeddings/contrastive_trainer.py).
- How far: SigLIP and the CLIP-style comparator ran as objectives; NNx's SimCLR step ran as the LeJEPA baseline. Two-tower contrastive is not served by `simclr_train_step_factory`, which calls the same `m.net` on both views — [src/nnx/paradigms/contrastive.py:138-139@5235014f](src/nnx/paradigms/contrastive.py).

**Objective API**
- LossTerm numerators with explicit denominators, exact over uneven microbatches; `check_run`, `check_accumulation`, `after_update` hooks; autocast → unscale → clip → step owned by the engine — [src/nnx/objectives.py:1-45,81-239@5235014f](src/nnx/objectives.py). `ObjectiveContext.full_precision` widens reduced outputs — [src/nnx/objectives.py:154-175@5235014f](src/nnx/objectives.py).
- `check_accumulation` is the existing hook for batch-coupled losses: the Drifting, LeJEPA and SigLIP objectives used it to refuse accumulation before the run — [src/nnx/objectives.py:227-232@5235014f](src/nnx/objectives.py); [code/gen_a/03_drifting.out](code/gen_a/03_drifting.out); [code/gen_a/06_lejepa_sigreg.out](code/gen_a/06_lejepa_sigreg.out); [code/gen_a/08_siglip.out](code/gen_a/08_siglip.out).
- **The objective is not part of the run id.** `NNRun.state()` hashes model, train, trainer, salt and transforms — [src/nnx/nn/params/nn_run.py:925-940@5235014f](src/nnx/nn/params/nn_run.py). Two different objectives on the same config get the same id and the second overwrites the first (or raises `FileExistsError`); `salt=` is the workaround — [code/gen_a/10_objective_run_id.out](code/gen_a/10_objective_run_id.out); [src/nnx/nn/nn_model.py:5183-5186@5235014f](src/nnx/nn/nn_model.py). By the same rule, 04's λ=0 and λ=0.5 runs (same net and train config, `overwrite_existing=True`) map to one run directory, so the second replaces the first on disk.
- No objective registry exists; NNx registries cover model factories, optimizers, metrics and logits-stage codecs only (grep of `def register_` in src/nnx: [src/nnx/models.py:689@5235014f](src/nnx/models.py), [src/nnx/optimizers.py:165@5235014f](src/nnx/optimizers.py), [src/nnx/monitors.py:142@5235014f](src/nnx/monitors.py), [src/nnx/generation/pipeline.py:204@5235014f](src/nnx/generation/pipeline.py)). Objectives are identified only by their `ComponentSpec` id in checkpoint state.

### Inferences
- "Registered objectives/losses" in P-SSL-LOSSES should mean exported objective classes with stable `ComponentSpec` ids plus a spec recorded in run.yaml (P-OBJ-SPEC), not a new registry. A registry is only needed if run.yaml must rebuild the objective from config, which no built-in objective does today.
- The JEPA contract is general enough that "V-JEPA support" is mostly a net and mask library, not a new paradigm.

### Gaps
- I did not test `Trainer.train(objective=...)` with these objectives; all runs used `NNModel.train`.

## Q3. TransformerNN is causal-only: what is the cleanest NNx-today workaround for the masked diffusion LM, and what change is needed?

### Takeaway
The cleanest workaround is a bidirectional token model built from `nnx.ViTBlock` (bidirectional attention, RMSNorm, SwiGLU) and registered with `register_model_factory`, so checkpoints rebuild it portably. Patching `build_causal_mask` lets `TransformerNN` (with RoPE) train bidirectionally, but the patch is process-global, and a reloaded model is silently causal: infilling accuracy drops from 1.000 to 0.300. The fix is a `causal: bool = True` field on `NNTransformerParams`, threaded to attention and recorded in checkpoints, with refusals for KV-cache generation and causal-LM tasks.

### Cited Findings
- `TransformerNN` is "Decoder-only"; `forward(tokens)` takes no mask argument — [src/nnx/nn/net/transformer_nn.py:29-32,86-102@5235014f](src/nnx/nn/net/transformer_nn.py). Every block builds `build_causal_mask(kv_len)` and adds it unconditionally — [src/nnx/nn/net/transformer_layers.py:159-169,225,304-311@5235014f](src/nnx/nn/net/transformer_layers.py).
- `ViTBlock` is a pre-norm block with bidirectional attention and is a public top-level export — [src/nnx/nn/net/vit_nn.py:40-78,81-119@5235014f](src/nnx/nn/net/vit_nn.py).
- Workaround A ran end to end: 100% continuation and infilling; LAST-checkpoint rebuild through the factory gives identical samples — [code/gen_a/05_masked_diffusion_lm.out](code/gen_a/05_masked_diffusion_lm.out).
- Workaround B (temporarily replacing `transformer_layers.build_causal_mask` with zeros) trained `Nets.TRANSFORMER` to 1.000/1.000. With the patch lifted, as after `from_checkpoint`, the same weights infill at 0.300 — [code/gen_a/05_masked_diffusion_lm.out](code/gen_a/05_masked_diffusion_lm.out).
- `GenerativeNNModel.generate` takes one `str` prompt and runs the autoregressive KV-cache path — [src/nnx/nn/generative_nn_model.py:89-104@5235014f](src/nnx/nn/generative_nn_model.py). So the masked-diffusion sampler has to be separate code.

### Inferences
- The `causal=False` change is small (P-TFM-OPTS T1, S). Its risk is in the refusals: `forward_with_cache`, `GenerativeNNModel.generate`, `CausalLMTask` and GGUF export all assume causality and must refuse a non-causal net.
- `causal` must enter `NNTransformerParams.state()` only when False, so existing run ids and checkpoints are byte-identical (the omit-when-default pattern `NNRun` uses for `salt` — [src/nnx/nn/params/nn_run.py:928-933@5235014f](src/nnx/nn/params/nn_run.py)).

### Gaps
- I did not check whether the GGUF exporter or the HF interop path reads `TransformerNN` attention structure in a way `causal=False` would break; the refusal list above comes from reading signatures.

## Q4. Which parts must stay raw PyTorch today?

### Takeaway
Losses and training loops are NNx today, through the Objective API. Everything around them is raw PyTorch: samplers, conditioning, the DiT, the bidirectional LM, SSL losses and heads, multi-view data, EMA schedules and video nets. Each piece is marked `# not in NNx yet: <why>` in the scripts.

### Cited Findings
Marked raw pieces (grep of the scripts):

| Script | Raw PyTorch piece | Why it is not NNx |
|---|---|---|
| 01 | `CondFlowMLP`; `ot_pair`; `ode_sample` (Euler/Heun, CFG) | `DiffusionMLP` has no label input; no OT coupling; `sample()` is DDPM ancestral only |
| 02 | `meanflow_sample` | no few-step / average-velocity sampler |
| 03 | `drift_field`, one-step sampler | no drift-field objective |
| 04 | `TinySiT` (from `nnx.ViTBlock`); `euler_sample`; encoder placement checks | no DiT/SiT (ViTNN has no t input or unpatchify); DDPM-only sampler; placement helpers are private |
| 05 | `BidirectionalTokenNet` (from `nnx.ViTBlock`); `unmask_region` / `low_confidence_generate` / `infill` | TransformerNN causal-only; `nnx.generation` is autoregressive |
| 06 | `SIGReg`; `MultiView` dataset | no SIGReg; `nnx.paradigms.augmentation` has Mixup/CutMix only |
| 07 | `dino_ce`, `koleo`, `gram_sq_error`, `DINOHead`; cosine EMA schedule | no DINO/KoLeo/Gram losses; `update_ema`/`JEPAObjective` take a fixed momentum |
| 08 | `sigmoid_pair_loss_sum`; scale/bias module | no sigmoid loss; contrastive steps are NT-Xent and imperative |
| 09 | `VideoViT`; `tube_mask_fn`; `L1JEPAObjective.__call__` | ViTNN is 2-D; masks are 2-D blocks; JEPAObjective is L2-only |

Sources: [code/gen_a/](code/gen_a/) (`grep -n "not in NNx yet" *.py`); the NNx facts are cited in Q2 and Q3.

### Inferences
- Every objective also re-implements its seeded generator and component state by hand, because `DiffusionObjective`'s generator handling is not reusable — [src/nnx/diffusion/objective.py:119-135,196-225@5235014f](src/nnx/diffusion/objective.py). That code is NNx API usage, not raw PyTorch, but it is the main source of LOC inflation (Q6).

### Gaps
- None beyond Q2/Q3.

## Q5. What exact NNx changes would make each method first-class? (ticket-ready)

### Takeaway
Six shared proposals cover all nine methods, plus two cross-cutting objective-API fixes this study found: P-OBJ-BASE (seeded-generator and state base class) and P-OBJ-SPEC (objective identity in the run id). Build order: P-OBJ-BASE (S) → P-FLOW (M) and P-SSL-LOSSES SigLIP/LeJEPA (S each) → P-EMA (M) → P-TFM-OPTS (S + M) → P-DIFF-COND (M-L) → DINO/V-JEPA objectives (M).

### Cited Findings
Each item lists file path, API, behaviour, refusals, tests, docs and size. The current-behaviour references are cited in Q2-Q4. All names are **PROPOSED**.

**P-OBJ-BASE — shared seeded-objective base (new; refines P-FLOW and P-SSL-LOSSES).** S.
- `src/nnx/objectives.py`: `class StochasticObjective(Objective)` with `__init__(*, seed: Optional[int] = None, generator_device: Literal["cpu", "model"] = "cpu", nonfinite="fail")`, property `generator`, abstract `spec() -> dict`, and default `check_run` (reset the stream), `component_spec()` (from a class attribute `component_id`), `component_state()` / `check_component_state()` / `load_component_state()` saving `{"spec": spec(), "generator": state}`.
- Behaviour: identical to `DiffusionObjective`'s current semantics (seed, else one global-RNG draw at first use; restored on stateful resume) — [src/nnx/diffusion/objective.py:119-135,196-225@5235014f](src/nnx/diffusion/objective.py). `generator_device="model"` draws on the model's device to avoid the per-microbatch H2D copy for image-sized noise.
- Refusals: a spec mismatch on resume ("resume with the same <spec>"); a malformed generator state; `generator_device="model"` with a resume onto another device type.
- Refactor `DiffusionObjective` and `JEPAObjective`'s spec handling onto it with no behaviour change. Tests: `tests/test_objective_resume.py` (stream continues bit-exact across a stateful resume for a toy subclass; spec mismatch refused); the existing `tests/test_diffusion_objective.py` stays green. Docs: `docs/concepts.md` §6.5 (objectives).

**P-OBJ-SPEC — objectives enter the run identity (new).** S-M.
- `src/nnx/nn/params/nn_run.py` `NNRun.state()` (lines 925-940): add `state["objective"] = {"id": component_id, "spec": objective.spec()}` when the objective exposes `spec()`, omitted otherwise so existing ids are unchanged; write it to run.yaml. `src/nnx/nn/nn_model.py` `train()` passes the objective's spec into the run.
- Behaviour: v-pred and x-pred FM runs get different ids (today they collide — [code/gen_a/10_objective_run_id.out](code/gen_a/10_objective_run_id.out)).
- Refusals: a resume whose objective spec differs from run.yaml's fails before restore, with the same wording as component-state mismatches.
- Tests: `tests/test_objective_resume.py` (distinct ids; omit-when-absent keeps the legacy id; run.yaml round-trip). Docs: `docs/quickstart.md:53` (run ids are content-addressed), `docs/concepts.md`.

**P-FLOW — flow matching objectives and ODE samplers in nnx.diffusion; MeanFlow and Drifting as variants.** M total.
- F1 `src/nnx/diffusion/flow.py` (S): `class TimeSampler` (frozen; `uniform()`, `logit_normal(mean=0.0, std=1.0)`, `draw(n, generator) -> Tensor`); `class FlowMatchingObjective(StochasticObjective)` and `flow_matching_objective(*, prediction: Literal["velocity", "x"] = "velocity", time_sampler: TimeSampler = TimeSampler.uniform(), coupling: Literal["independent", "ot"] = "independent", sigma: float = 0.0, t_eps: float = 0.05, data_at: Literal[0, 1] = 1, cond_dropout: float = 0.0, seed=None, noise_fn=None, nonfinite="fail")`.
  - Behaviour: path x_t = t·x1 + (1−t)·x0 (`data_at=1`, torchcfm/JiT) or its mirror (`data_at=0`, SiT/REPA/MeanFlow); one `"velocity_mse"` term (sum / element count); x-prediction converted to v as JiT does. When the batch is `(x, y)` and `cond_dropout > 0`, labels are replaced by the net's `null_label` with that probability from the objective's generator. Metrics: `velocity_mse`. ComponentSpec `"flow_matching.objective"` v1.
  - Refusals: invalid literals or `std <= 0` (ValueError at construction); `coupling="ot"` without SciPy (ImportError naming the extra) and `check_accumulation(k>1)` with OT (the coupling is per microbatch); `cond_dropout` outside [0, 1) or with a net lacking `null_label`; output shape ≠ input shape (as at [src/nnx/diffusion/objective.py:183-186@5235014f](src/nnx/diffusion/objective.py)); empty batch; non-integer labels.
  - Tests `tests/test_diffusion_flow.py`: loss equals the closed form on fixed draws (copy 01's ObjectiveContext check); microbatches [2, 1] equal the full batch of 3 exactly for independent coupling; OT + accumulation refused; resume continues the stream; CFG dropout frequency; 2-D mixture smoke test (MMD² < 0.01 after 1,500 steps, as 01 measured).
- F2 `src/nnx/diffusion/ode.py` (S): `ode_sample(model, shape, *, steps=50, solver: Literal["euler", "heun"] = "euler", prediction="velocity", data_at=1, t_eps=0.05, cond=None, guidance_scale=1.0, guidance_interval=(0.0, 1.0), device=None, generator=None, return_trajectory=False) -> Tensor`.
  - Behaviour: no_grad and eval mode with restore, like `sample()` ([src/nnx/diffusion/sampling.py:58-62,107-108@5235014f](src/nnx/diffusion/sampling.py)); noise in the net's dtype; CFG v_u + w·(v_c − v_u) inside the interval; runs under the model's inference precision policy (today `nnx.diffusion.sampling` is outside it — [src/nnx/precision.py:30-31,68@5235014f](src/nnx/precision.py)). Also add `cond=`/`guidance_scale=` to DDPM `sample()`.
  - Refusals: `steps < 1`; guidance without `cond` or without a net `null_label`; `cond` not integer `(B,)`.
  - Tests `tests/test_diffusion_ode.py`: Euler is exact on a constant field; Heun error is O(h²) on a linear field; `guidance_scale=1` equals the conditional output; train mode restored.
- F3 `src/nnx/diffusion/meanflow.py` (S): `meanflow_objective(*, time_sampler=TimeSampler.logit_normal(-0.4, 1.0), equal_fraction=0.75, adaptive_power=1.0, adaptive_eps=0.01, jvp_precision: Literal["fp32", "run"] = "fp32", seed=None, noise_fn=None, nonfinite="fail")` and `meanflow_sample(model, shape, *, steps=1, generator=None)`. Net contract `forward(z, t, h)`.
  - Behaviour as in 02: the JVP calls `model.net` directly; `jvp_precision="fp32"` disables autocast around it.
  - Refusals: `equal_fraction` outside [0, 1]; a net whose forward fails under `torch.func.jvp` is re-raised with a hint (no in-place ops on inputs, no hooks); `compile=` stays refused for objectives.
  - Must be a clean-room implementation (py-meanflow is CC BY-NC-SA); 02 is that implementation.
  - Tests: the JVP target equals a central finite difference of u along (v, 1, 0); the per-sample weight makes accumulation exact; a bf16 run completes.
- F4 `src/nnx/diffusion/drifting.py` (S): `drift_field(gen, pos, temperature=0.05)`, `drifting_objective(*, noise_dim, temperature=0.05, gen_per_pos=1.0, feature_fn=None, seed=None)`, `one_step_sample(model, n, *, noise_dim, generator=None)`. Refuses accumulation through `check_accumulation`. Tests: the field is antisymmetric under swapping the roles of gen and pos at equal sizes; accumulation refused; 2-D smoke test (median nearest-mode distance < 0.08, as 03 measured).
- Exports: `src/nnx/diffusion/__init__.py`, top-level `src/nnx/__init__.py`. Docs: `docs/capabilities.md` §4 (retitle "Diffusion and flow matching"), `docs/concepts.md` ~line 1209 (paradigm objectives), `docs/api.md`, a `docs/quickstart-recipes.md` recipe, `docs/comparison.md:101`, `docs/feature-composition.yaml` rows (flow objective × bf16 × accumulation: verified; OT/drifting × accumulation: unsupported).

**P-DIFF-COND — conditioning, CFG and non-MLP denoisers.** M-L.
- C1 `src/nnx/diffusion/nets.py` (S): `DiffusionMLP(input_dim, hidden_dims=None, time_embed_dim=32, *, num_classes: Optional[int] = None, time_scale: float = 1.0)` with `forward(x, t, y=None)`. `null_label = num_classes`, created with an extra embedding row; `unpack_batch` returns `(x, y)` when conditional. Refusals: `y` given to an unconditional net; `y` outside [0, num_classes]; `time_scale <= 0`. Default arguments keep today's state and checkpoints identical.
- C2 `src/nnx/diffusion/dit.py` (M-L): `class AdaLNViTBlock` (an nnx `ViTBlock` with adaLN-Zero shift/scale/gate from a conditioning vector) and `class DiT(*, image_size, patch_size, in_channels, d_model, n_layers, n_heads, num_classes=None, align: Optional[AlignSpec] = None)`; `forward(x, t, y=None) -> Tensor | (Tensor, list[Tensor])`; `AlignSpec(layer, hidden, out_dim)` builds the REPA projector inside the net so the optimizer owns it. Register as a `ModelSpec` factory `"nnx.dit"` v1, so checkpoints rebuild without pickled code (the 05 factory pattern). Refusals: `image_size % patch_size`, `d_model % n_heads`, `align.layer` outside [1, n_layers]. Tests `tests/test_diffusion_dit.py`: shape round-trip, adaLN-Zero init gives an identity block, factory rebuild bit-exact.
- C3 `src/nnx/diffusion/repa.py` (S once C2 exists): `repa_objective(encoder, *, features: Callable | Literal["patch_tokens"] = "patch_tokens", lam=0.5, data_at=0, seed=None)`, built on F1 plus a `"repa_proj"` term. Refusals reuse the private placement helper (`placement_in` in `_step_helpers`, as `_check_target_placement` does — [src/nnx/paradigms/jepa_objective.py:72-93@5235014f](src/nnx/paradigms/jepa_objective.py)): encoder inside or sharing `model.net`, optimizer-owned encoder, net not returning projected hidden tokens, token-count mismatch. Tests: the loss equals 04's numeric check; λ=0 equals plain F1.
- Docs: `docs/capabilities.md` §4, `docs/api.md`.

**P-EMA — shared EMA teacher / weight averaging.** M.
- E1 `src/nnx/ema.py` (new): `class MomentumSchedule` (`constant(m)`, `linear(start, end)`, `cosine(start, end)`; `at(update, total) -> float`) and `class EMATeacher(source: nn.Module, *, schedule=MomentumSchedule.constant(0.996), total_updates: Optional[int] = None)` with `.module` (frozen eval-mode copy, via `build_target_encoder`), `.update(source)`, `.momentum`, `check(model, optimizers)`, and component state (weights, update counter, schedule spec; id `"ema.teacher"` v1).
  - Refusals: moved from `JEPAObjective.check_run` — target inside or sharing the net, optimizer-owned, name/shape/device/dtype mismatch, topology-changing callbacks ([src/nnx/paradigms/jepa_objective.py:193-234@5235014f](src/nnx/paradigms/jepa_objective.py)). A non-constant schedule without `total_updates` is refused at `check_run` (NNx knows epochs × batches only for sized loaders).
- E2 `src/nnx/paradigms/jepa_objective.py`: `jepa_objective(target_encoder | EMATeacher, predictor, mask_fn, *, ema_momentum=0.996, loss: Literal["l2", "l1"] = "l2", ...)`. A plain module keeps today's behaviour and component spec.
- E3 `class EMACallback(decay=0.999, *, eval_with_ema=True)` in `src/nnx/ema.py`: weight averaging on `on_optimizer_update`, which fires for objective runs only — [nnx_inventory.md Q3 callbacks row](nnx_inventory.md). It refuses step-function runs, swaps EMA weights in for `evaluate`/`predict`, and checkpoints them.
- Tests `tests/test_ema.py`: schedule values at 0/half/end; update equals the manual formula; resume restores counter and weights bit-exact; JEPA back-compat (existing `tests/test_jepa_objective.py` green). Docs: `docs/jepa.md` (momentum schedules, L1), `docs/capabilities.md` §4.

**P-SSL-LOSSES — SigLIP, SIGReg/LeJEPA, DINO/KoLeo/Gram as exported losses and objectives.** S + S + M.
- S1 `src/nnx/paradigms/losses.py` (new): `sigmoid_pair_loss(z1, z2, *, logit_scale: Tensor, logit_bias: Tensor, reduction: Literal["mean", "sum"] = "mean")` (open_clip's value: sum / B); `class LogitScaleBias(nn.Module)`; `siglip_objective(*, scale_bias: str = "scale_bias")` in `src/nnx/paradigms/siglip.py`. Refusals: shape mismatch, B < 2, scale/bias not optimizer-owned (the 08 `check_run`), accumulation. `src/nnx/embeddings/contrastive_trainer.py`: `text_contrastive_train_step_factory(*, temperature=0.5, loss: Literal["nt_xent", "sigmoid"] = "nt_xent")` (line 257) and `train_contrastive(..., loss=...)` (line 324). Tests: equals open_clip on fixed tensors (08's check); refusals.
- S2 `src/nnx/paradigms/lejepa.py` (new): `class SIGReg(n_points=17, t_max=3.0, n_directions=256)`; `lejepa_objective(*, lam=0.02, sigreg=None, seed=None)` on P-OBJ-BASE. Batch contract `(views (B, V, ...), ignored)` with V ≥ 2. Refusals: lam outside (0, 1), V < 2, accumulation. Clean-room only (CC BY-NC upstream). Tests: Gaussian ≈ 1 vs collapsed ≫ 1 (06 sanity line); the slice stream continues across resume.
- S3 `losses.py`: `dino_cross_entropy(student_logits, teacher_probs, student_temp)`, `koleo_loss(features)`, `gram_anchor_loss(student_patches, gram_patches, remove_negative=True)`. Tests: equal to 07's numeric checks.
- S4 `src/nnx/paradigms/dino.py` (M, needs P-EMA): `class DINOHead(in_dim, hidden=2048, bottleneck=256, n_prototypes=65536)` and `dino_objective(teacher: EMATeacher, *, head: str, student_temp=0.1, teacher_temp: float | tuple[float, float, int] = 0.04, center_momentum=0.9, koleo_weight=0.1, gram_start_update=None, gram_weight=1.0)`. The center is updated in `after_update` from the window's teacher logits (accumulation-exact for the center); the Gram teacher is snapshotted at `gram_start_update`. Refusals: head not under `model.net`; teacher not an `EMATeacher`; fewer than 2 global views. Tests: center update equals the manual EMA; component resume restores the Gram teacher.
- S5 `src/nnx/paradigms/augmentation.py`: `class MultiViewDataset(base, *, transform, n_views)` and a generalised `_unpack_views` for V views ([src/nnx/paradigms/contrastive.py:86-99@5235014f](src/nnx/paradigms/contrastive.py)).
- S6 (V-JEPA, with E2): `tube_block_mask(*, grid: tuple[int, int, int], block_scales=(0.15, 0.7), n_blocks=(8, 2), generator=None)` in `src/nnx/paradigms/jepa.py`, and `NNViTParams(frames=1, tubelet_size=1)` for a Conv3d patch embed in `src/nnx/nn/net/vit_nn.py` (default arguments keep the 2-D path identical). 3-D RoPE is a separate M item.
- Docs: `docs/capabilities.md` §4, `docs/jepa.md`, `docs/embeddings.md`, `docs/api.md`.

**P-TFM-OPTS — TransformerNN options.** T1 S; T2-T3 M.
- T1 `src/nnx/nn/params/nn_transformer_params.py`: `causal: bool = True`, emitted in `state()` only when False, as the class already does for `ffn_mult`, `rope_base` and the dropouts — [src/nnx/nn/params/nn_transformer_params.py:48-57,115-135@5235014f](src/nnx/nn/params/nn_transformer_params.py). `src/nnx/nn/net/transformer_layers.py`: `MultiHeadCausalAttention(..., causal=True)` and `TransformerBlock(..., causal=True)`; with `causal=False`, skip `build_causal_mask` (lines 304-311) and pass `mask=None`, with `multi_head_causal_attention` accepting `None` (line 225). `src/nnx/nn/net/transformer_nn.py` threads `params.causal` (lines 53-66).
  - Refusals: `forward_with_cache`, `GenerativeNNModel.generate`, `CausalLMTask` and GGUF export refuse `causal=False` with a message naming the masked-diffusion path.
  - Tests `tests/test_transformer_nn.py`: perturbing a future token changes earlier logits only when `causal=False`; default state and run id unchanged; `from_checkpoint` keeps `causal=False` (the 05 regression: infilling 0.300 after reload).
- T2 `src/nnx/lm_tasks.py`, next to `CausalLMTask` and its objective form `CausalLMObjective` ([src/nnx/lm_tasks.py:160,533@5235014f](src/nnx/lm_tasks.py)): `class MaskedDiffusionLMTask(vocab_size, mask_token_id, *, eps=1e-3)` with `.objective(seed=None)` (05's `"masked_nelbo"` term, B·L normalisation, response-only masking via an optional prompt-length column for SFT) and `.eval_step()` (masked NELBO and masked-token accuracy). Refusals: causal net; `mask_token_id` ≥ vocab; pad handling mirrors `CausalLMTask`'s valid-token mask.
- T3 `src/nnx/generation/masked_diffusion.py`: `masked_diffusion_generate(model, prompt_ids: LongTensor, *, mask_token_id, gen_length, steps, block_length, temperature=0.0, remasking: Literal["low_confidence", "random"] = "low_confidence", generator=None)` plus `infill(model, template, *, mask_token_id, steps)`. Tests: equal to the LLaDA reference on a fixed net (05: identical tokens); `gen_length % block_length` refused.
- Docs: `docs/lm.md`, `docs/capabilities.md` §6, `docs/api.md`.

**P-AMP-PARADIGMS — objective-form paradigms with accumulation and mixed precision.** M-L.
- A1 (S each): `simclr_objective(temperature)` in `src/nnx/paradigms/contrastive.py` and `text_contrastive_objective(temperature, loss)` in `src/nnx/embeddings/contrastive_trainer.py`, with the imperative factories kept as thin wrappers. The factories refuse bf16 and accumulation today ([src/nnx/_step_helpers.py:375-389@5235014f](src/nnx/_step_helpers.py); [src/nnx/nn/nn_model.py:2018-2030@5235014f](src/nnx/nn/nn_model.py); run evidence [code/gen_a/08_siglip.out](code/gen_a/08_siglip.out)).
- A2 (S): `Objective.batch_coupled: ClassVar[bool] = False`. The engine refuses `accumulate_grad_batches > 1` for batch-coupled objectives with one message (today each objective hand-writes `check_accumulation`). Mark NT-Xent, SigLIP, SIGReg, drifting, KoLeo and OT-FM as coupled; document which built-in terms are per-sample decomposable. Test: a coupled toy objective + accumulate 2 is refused.
- A3 (L): exact accumulation for contrastive losses via embedding caching (GradCache: forward all microbatches without grad, compute the full-batch loss on cached embeddings, then backward per microbatch). The 2×64 vs 128 SigLIP gradient differs by 6.3× relative norm today — [code/gen_a/08_siglip.out](code/gen_a/08_siglip.out).
- A4 (M): allow `compile=` with objectives by compiling `model.net`'s forward only; today it is refused — [src/nnx/nn/nn_model.py:2240@5235014f](src/nnx/nn/nn_model.py); [code/gen_a/01_flow_matching.out](code/gen_a/01_flow_matching.out).
- A5 (M): defer `LossTerm` value reads to the window end. Each term's value is read with `float(numerator.detach())` per microbatch — [src/nnx/objectives.py:139-151@5235014f](src/nnx/objectives.py) — a host-device sync per term (DINO has 3). Keep the detached tensors and read once per window.

### Inferences
- Shared-name refinements: P-FLOW absorbs MeanFlow and Drifting as F3/F4 and depends on P-OBJ-BASE. REPA is split between P-DIFF-COND (C2 DiT, C3 objective) and P-FLOW (F1 path with `data_at=0`). P-SSL-LOSSES S6 holds the V-JEPA mask and video-ViT items because they extend the JEPA paradigm. P-EMA E2 adds `loss="l1"` to `jepa_objective`.
- Highest leverage per line of NNx code: P-OBJ-BASE + F1/F2 (FM end to end with CFG), S1 (SigLIP), S2 (LeJEPA), T1 (`causal=False`). Each is S, and each turns a 45-110-line NNx-today method section into a 3-10-line call (Q6).

### Gaps
- Sizes are estimates from the NNx-today implementations plus NNx's validation and test conventions; they are not measured from patches.
- The DiT (C2) design is not validated against DiT/SiT checkpoints; loading released REPA/SiT weights would also need `finetune.loading` key maps, which I did not examine.

## Q6. Efficiency: per-step CPU time NNx vs raw, sampling time, lines of code, GPU efficiency gained or lost

### Takeaway
On CPU at identical shapes, an NNx objective step costs the same as the raw reference loop to within this box's run-to-run noise (0.87-1.11×, about ±10% between runs) whenever a step takes more than about 2 ms. NNx adds about 0.3 ms per step plus 0.05-0.14 s per `train()` call, so only the sub-millisecond SigLIP toy shows 1.43×. Samplers are raw code, so their times equal the reference. NNx-today method code is 2-4× the research core's lines; the PROPOSED APIs bring user code down to 3-10 lines. On GPU, objective forms gain AMP, accumulation and clipping that imperative paradigm steps refuse. They lose `torch.compile`, add a host sync per loss term per microbatch, and draw noise on the CPU.

### Cited Findings
**CPU time.** `time.process_time`, one thread, min of 5 repeats. Per-step cost is the marginal (T(k2) − T(k1))/(k2 − k1) of fresh `train()` calls, which separates out the fixed per-call cost:

| Method | shapes | NNx objective ms/step | raw reference ms/step | ratio | fixed per train() | sampling (NNx-today vs ref) |
|---|---|---|---|---|---|---|
| 01 flow matching (CFM) | 2-D, batch 256, MLP 2×128 | 2.43 | 2.23 | 1.09× | 0.07 s | 20 Heun steps, 2,000 pts: 47.1 vs 45.4 ms (shipped DDPM `sample()` T=50: 64.8 ms) |
| 02 MeanFlow | 2-D, batch 256, MLP 3×256, JVP | 7.08 | 6.36 | 1.11× | 0.09 s | 1 NFE, 2,000 pts: 4.85 vs 4.79 ms |
| 03 Drifting | B=1,024 pos + 1,024 gen, MLP 3×256 | 37.30 | 43.00 | 0.87× | 0.10 s | 1 NFE, 2,000 pts: 5.25 ms (same code path) |
| 04 REPA | B=64, 16 tokens, d=64, depth 4 + frozen ViTNN | 27.29 | 25.66 | 1.06× | 0.14 s | 297 images, 50 Euler steps: 1,461.7 ms (raw in both) |
| 05 masked diffusion LM | B=64, L=16, d=64, 2 layers (phase checkpoints on) | 14.30 | 14.58 | 0.98× | 0.09 s | 64×12 tokens, 12 steps: 50.7 vs 53.3 ms |
| 06 LeJEPA | 250 images × 4 views, 256 slices | 81.43 | 81.16 | 1.00× | 0.11 s | – |
| 07 DINO (+KoLeo, EMA) | 125 × 2 views, ViTNN d=32 | 31.94 | 30.30 | 1.05× | 0.08 s | – |
| 08 SigLIP | B=128, d=32 two towers | 1.134 | 0.791 | 1.43× | 0.05 s | – |
| 09 V-JEPA (NNx `jepa_objective`) | B=64, 32 tubelets, d=32 | 18.82 | 19.73 | 0.95× | 0.11 s | – |

Sources: the `.out` files in [code/gen_a/](code/gen_a/) (latest runs). Run-to-run variance on this shared 4-CPU box: 01 gave 1.24×, 1.00× and 1.09× over three runs; 03 0.98× then 0.87×; 06 0.95× then 1.00×; 09 1.06× then 0.95×.

The NNx objective path avoids the per-batch sklearn metric cost that dominates the default supervised step: the inventory measured 12.58 vs 0.81 ms/step for a small MLP classifier, about 89% of it in `classification_edp` — [nnx_inventory.md, "Measured loop overhead" (b01_overhead.py, b02_profile.py)](nnx_inventory.md). Objectives that return only a loss record skip it, which is why every ratio above is near 1 instead of ~15×.

**Lines of code.** Non-blank, non-comment, non-docstring lines; research "method" is the core file before `__main__`, NNx-today "method" and "driver" are the marked sections, and PROPOSED is the user code in the Q1 (c) snippets:

| Method | research method / file | NNx-today method / driver / whole file | PROPOSED user lines |
|---|---|---|---|
| 01 flow matching | 49 / 61 | 110 / 44 / 251 | ~8 (incl. CFG) |
| 02 MeanFlow | 35 / 46 | 89 / 21 / 179 | ~3 |
| 03 Drifting | 19 / 33 | 63 / 19 / 148 | ~3 |
| 04 REPA | 37 / 44 | 93 / 41 / 202 | ~5 |
| 05 masked diffusion LM | 45 / 56 | 93 / 28 / 208 | ~6 |
| 06 LeJEPA | 27 / 41 | 71 / 39 / 193 | ~3 |
| 07 DINO | 33 / 51 | 92 / 34 / 208 | ~6 |
| 08 SigLIP | 11 / 23 | 45 / 19 / 147 | ~3 |
| 09 V-JEPA 2 | – | 51 / 32 / 130 | ~5 |

Source: the counter run over [code/gen_a/](code/gen_a/) and `genrep/cores/` (the whole-file count includes the numeric-check and timing harness).

**GPU efficiency (from code and CPU runs; no GPU here).**
- Gained by objective forms: the engine runs autocast → unscale → clip → step, with exact accumulation for per-sample terms — [src/nnx/objectives.py:16-30@5235014f](src/nnx/objectives.py). Every objective here ran under `PrecisionPolicy("bf16")`, with `accumulate_grad(2)` where the loss allows it, and the run record shows `effective=bf16 autocast_dtype=bfloat16` — [code/gen_a/01_flow_matching.out](code/gen_a/01_flow_matching.out); [code/gen_a/02_meanflow.out](code/gen_a/02_meanflow.out); [code/gen_a/08_siglip.out](code/gen_a/08_siglip.out). The imperative `diffusion_train_step_factory` and `simclr_train_step_factory` refuse both bf16 and accumulation (same outputs).
- Lost or limited:
  - `compile=` is refused for objective runs — [src/nnx/nn/nn_model.py:2240@5235014f](src/nnx/nn/nn_model.py).
  - Each `LossTerm` value is read with `float()` per microbatch, a device sync per term — [src/nnx/objectives.py:139-151@5235014f](src/nnx/objectives.py). The scripts' extra metric `float()`s add more; P-* objectives should keep metrics as tensors.
  - Stochastic objectives draw noise on a CPU generator and copy it to the device every microbatch — [src/nnx/diffusion/objective.py:20-36@5235014f](src/nnx/diffusion/objective.py).
  - Samplers sit outside the precision policy (`not_covered` includes `nnx.diffusion.sampling`) — [code/gen_a/01_flow_matching.out](code/gen_a/01_flow_matching.out); [src/nnx/precision.py:68@5235014f](src/nnx/precision.py).
  - Batch-coupled losses (NT-Xent, SigLIP, SIGReg, drifting, KoLeo, OT coupling) cannot use accumulation faithfully: the SigLIP 2×64 gradient is 6.3× (relative) away from the 128 one — [code/gen_a/08_siglip.out](code/gen_a/08_siglip.out).

### Inferences
- NNx's framework overhead is not a reason to avoid it for these methods on CPU. The cost that matters is the boilerplate (LOC), and P-OBJ-BASE plus the method APIs remove it.
- On GPU, the objective path is strictly better than the imperative paradigm steps today, because it gets AMP and accumulation. P-AMP-PARADIGMS A4 (compile) and A5 (deferred syncs) are what would make it competitive with a hand-written fused loop for small fast models. A3 (GradCache) is what would make large-effective-batch contrastive training possible on small GPUs.

### Gaps
- No CUDA hardware: AMP speed-ups, fp16 GradScaler behaviour with JVP (MeanFlow), and the real cost of per-term syncs were not measured.
- Timings are from a shared 4-CPU box with five other agents. The min-of-5 marginal method reduces but does not remove interference (01's ratio varied from 1.00 to 1.24× across runs).
