# NNx mapping, scientific, structured-data and reliability methods (Q2 blocks 10–16): NNx code that replaces each method's research code, measured on NNx develop @ 5235014f

Scope: seven methods from `research_generative_representation_science.md` Q2 blocks 10–16 (GraphGPS + EGNN, FNO + PINN, quantile forecaster, PFN, deep contrastive RL, conformal prediction, TopK SAE + transcoder). For each one: (a) the research reference, (b) a complete runnable "NNx today" script, (c) a PROPOSED NNx version with an exact change list, (d) efficiency, (e) an NNx-fit grade.

Citation conventions:
- `src/nnx/...:line` is a line in the read-only NNx worktree `scratchpad/nnx-develop` at commit `5235014f7a67d0d8b619aee0638b55e1bc4348ef`. `tests/...` and `docs/...` are in the same worktree.
- `code/gen_b/...` is a script, or its `.out` file, saved next to these notes.
- `cores/...` is a tested research core in `/tmp/claude-0/-home-user-NNx/11f05a29-8365-5138-9342-787fd28b7c18/scratchpad/research/genrep/cores/`.
- `research_gen.md:N` is a line of `research_generative_representation_science.md` next to these notes.

Every number below was copied from a `.out` file produced in this session, or from a scratch profiling run named where it is used. Anything labelled **PROPOSED** does not exist in NNx at 5235014f.

## 1. What harness do the seven scripts share, and how should the numbers be read?

### Takeaway
All seven methods run end to end in NNx today, and all of them learn. NNx replaces the training loop through one of three routes:
- a custom module with NNx's batch contract plus the default step;
- `objective=` plus `eval_step_fn=`;
- `Trainer` with name-scoped optimizers.

Three methods reproduce the raw-PyTorch reference exactly (forecaster, deep CRL, SAE). The others match it closely.

The objective path costs 0.98–1.39× raw per step on CPU. The default categorical step costs 2.3× (GPS) to 11.8–13.4× (tiny MLP), because it builds sklearn metrics on every batch. Read all timings as single-thread CPU at toy scale. No GPU was available.

### Cited Findings
**Files.** Scripts and outputs are `code/gen_b/10_graph_gps_egnn.py`, `11_fno_pinn.py`, `12_quantile_forecaster.py`, `13_pfn_tabular.py`, `14_deep_crl.py`, `15_conformal.py` and `16_sae_transcoder.py`. Each has a matching `.out`, and every `.out` ends in `exit=0`. Wall times: 37, 50, 16, 187, 68, 20 and 41 s — `code/gen_b/*.out`. `14_deep_crl.py` and `15_conformal.py` received comment-only edits (`# not in NNx yet` markers) after their final runs.

**Each script contains:**
- a toy data generator shared by the NNx path and the raw reference;
- the method core, kept verbatim or with an explicit generator (for example `13_pfn_tabular.py:26-31` adds a `g` argument to the core's prior);
- an "NNx today" section;
- a raw PyTorch reference loop that uses the core;
- a benchmark.

**Run conditions:**
- `torch.set_num_threads(1)`; `NNX_TQDM_DISABLE=1`.
- NNx's per-`train()` config table is redirected away from stdout by a `quiet()` helper.
- Working directory: `scratchpad/research/map/gen_b/`, so `runs/` lands there — `scratchpad/research/map/gen_b/run.sh`.

**Timing method.** Each benchmark runs one epoch over K1 and then K2 pre-collated batches. It reports:
- **marginal** = (T(K2) − T(K1)) / (K2 − K1), the per-optimizer-step cost;
- **fixed** = T(K1) − K1 × marginal, the per-`train()` cost.

T is the `time.process_time()` minimum of 5 repeats — `code/gen_b/10_graph_gps_egnn.py:178-189`, and the same in every script. Per-epoch persistence falls into "fixed" because both K values run one epoch.

**Environment:**
- torch 2.15.0, torch_geometric 2.8.1, scikit-learn 1.9.1, numpy 2.5.5 (venv `dist-info` directories).
- 4 CPUs, shared with five other agents; `/dev/nvidia*` does not exist.

**Grade rubric.** Same as the sibling notes, for comparability — `nnx_mapping_architecture_b.md:46-53`:
- **A**: expressible end to end with NNx's public API, with only the method's own module, loss or data generator in raw PyTorch.
- **B**: works, but needs a workaround that a small NNx change removes.
- **C**: needs a significant NNx feature.
- **D**: cannot be done.

### Inferences
- In the tables, "custom" means the method's own `nn.Module` or loss. Every grade separates what the method needs (its module) from what NNx should own (batch contract, losses, metrics, artifacts).
- Timing noise: five scripts were re-run after edits that do not change their computation (a `set_epoch` hook, a component, comments).
  - Per-step ratios moved: CRL depth 64 went 1.16× → 1.27×; FNO 1.10× → 1.05×; PINN 1.16× → 1.05×; MLP default step 13.4× → 11.8×.
  - The forecaster (≈ 2.5 ms raw steps) gave 1.36×, 1.39× and 1.05× over three runs.
  - Treat any ratio within ±0.1 of 1.0 as parity. For steps under ≈ 3 ms, trust the amortized figure more than the marginal/fixed split.
  - The earlier values come from the first `.out` files in this session, which are now overwritten.

### Gaps
- No GPU, no DDP. Toy scale only: the largest model is the depth-64 CRL agent with 689,893 parameters (`scratchpad/research/map/gen_b/prof14.py` profile).
- Chronos-2, TimesFM, TabPFN and TabICL were not run: none is installed, and huggingface.co is unreachable for weights. Stand-ins sit behind the same contracts (seasonal-naive forecaster, `LogisticRegression`) — `code/gen_b/12_quantile_forecaster.py:119-125`, `code/gen_b/13_pfn_tabular.py:8-9`.

## 2. Method 10, GraphGPS and EGNN: how does NNx express them end to end, and what do graph_tasks / link_tasks support today?

### Takeaway
Both models train end to end today as custom modules that implement NNx's batch contract (`unpack_batch` + `sample_ids`). They reuse NNx's `check_graph_batch` and `GraphPool`, and NNx's categorical and regression tasks score them. GPS reaches 0.938 test accuracy (raw reference: 0.922). EGNN's val MSE falls from 2.42 to 0.0096, and its test MAE is 0.0756 against a 1.599 predict-the-mean baseline, with E(3) invariance at 1.9e-6.

The registered graph path (`GraphCollection` + `graph_classifier_spec`) cannot express either model:
- `GraphCollection` drops `edge_attr`, `pos` and any positional encoding;
- its encoders receive only `(x, edge_index)`;
- its targets are integer classes only.

So the best registry model, GCN with RWSE stuffed into `x`, reaches only 0.797. **P-GRAPH-ENC (M)** fixes all three for graph and link tasks.

### Cited Findings
**(a) Research reference**
- Core `cores/graph.py`: `GPS` (:11) on PyG `GPSConv`, and `EGNNLayer` (:28) from the paper's equations 3–6 — `research_gen.md:610-669`.
- Upstream: PyG `GPSConv` (MIT, torch-geometric 2.8.1); GraphGPS reference code (MIT); EGNN, Satorras et al., ICML 2021, written from the paper — `research_gen.md:102-105`.

**(b) NNx today** (`code/gen_b/10_graph_gps_egnn.py`)
```python
class GPSNet(nn.Module):                     # custom: GPSConv(GINEConv) x2 + RWSE PE + NNx GraphPool
    ...
    def forward(self, x, rwse, edge_index, edge_attr, batch, ptr):
        h = torch.cat([self.node(x), self.pe(rwse)], -1); e = self.edge(edge_attr)
        for conv in self.convs:
            h = conv(h, edge_index, batch, edge_attr=e)
        return self.head(self.pool(h, batch, int(ptr.shape[0]) - 1))
    # NNx batch contract: reuse NNx's validator, then pass the attributes it drops
    def unpack_batch(self, b):
        x, ei, vec, ptr = check_graph_batch(b)                         # graph ids, ptr, no cross-graph edges
        return (x, b.rwse, ei, b.edge_attr, vec, ptr), b.y.view(-1)
    def sample_ids(self, b):
        return b.graph_id

gps = NNModel(module=GPSNet(), params=NNModelParams(loss=Losses.CROSS_ENTROPY, task=TaskSpec.categorical(2, labels=LABELS)))
opt = NNOptimParams.builder().adamw(max_lr=3e-3, weight_decay=1e-4).grad_clip(1.0).build()
run = gps.train(params=NNTrainParams(n_epochs=30, seed=0, overwrite_existing=True, optim=opt,
                                     train_loader=PyGLoader(tr_g, batch_size=16, shuffle=True),
                                     val_loader=PyGLoader(va_g, batch_size=32)))
te = gps.evaluate(PyGLoader(te_g, batch_size=32)); pp = gps.predict_proba(PyGLoader(te_g[:4], batch_size=4))
```
- The task: tell one 2k-cycle from two k-cycles. Node features are constant, so the model must see structure. Noisy `edge_attr` and RWSE (walk length 12) are added by PyG's `AddRandomWalkPE` — `10_graph_gps_egnn.py:27-40`.
- EGNN: `EGNNRegressor` (`:93-109`) with the same batch contract. It is trained with `TaskSpec.regression(1)` and `MonitorSpec("loss")` (`:141-147`) on a spring energy that is invariant under rotation and translation (`:42-52`).

Output (`code/gen_b/10_graph_gps_egnn.out`):
```
[GPS/NNx] val acc epoch1=0.594 last=0.922 test acc=0.938 loss=0.237; predict_proba ids=[13000, 13001, 13002, 13003] decoded=[0, 1, 0, 1]
[GraphCollection] keys kept from a Data with edge_attr+rwse: ['edge_index', 'graph_id', 'x', 'y']
[GCN/NNx registry] x only: test acc=0.625
[GCN/NNx registry] x+RWSE: test acc=0.797
[EGNN/NNx] val mse epoch1=2.4222 last=0.0096; test mae=0.0756 (predict-mean baseline 1.5990); E(3) invariance |dy|max=1.9e-06
[GPS/raw ref] test acc=0.922
[bench GPS] NNx default step: 13.34 ms/step marginal, 68 ms fixed per train() | raw loop: 5.78 ms/step | ratio 2.31x | amortized over 40 steps: NNx 15.04 vs raw 5.83 ms/step
[bench GPS] NNx custom objective: 6.25 ms/step marginal, 88 ms fixed per train() | raw loop: 5.78 ms/step | ratio 1.08x | amortized over 40 steps: NNx 8.46 vs raw 5.83 ms/step
[bench EGNN] NNx default step: 5.07 ms/step marginal, 74 ms fixed per train() | raw loop: 4.48 ms/step | ratio 1.13x | amortized over 16 steps: NNx 9.67 vs raw 4.64 ms/step
```

**What NNx's graph support does today**
- **Batch contract for custom modules.** NNx calls the module's own `unpack_batch` (`src/nnx/nn/nn_model.py:6512-6521`; `src/nnx/_step_helpers.py:61-62`) and its `sample_ids` (`src/nnx/nn/nn_model.py:2776, 6464`). That is how `predict_proba` returned graph ids 13000–13003 above.
- **A custom module is a `RuntimeModule`** whose `reconstructible` is always `False`: the weights reload only into a module the caller supplies again — `src/nnx/models.py:183-200`.
- **`GraphCollection`** (`src/nnx/graph_tasks.py:106-121`):
  - It takes `x`, `edge_index`, one integer class target and stable graph ids.
  - It rebuilds each graph as `Data(x=..., edge_index=..., y=..., graph_id=...)` only (`:191-196`), so every other attribute is dropped. Measured: `['edge_index', 'graph_id', 'x', 'y']` above.
  - A target must be one integer class (`_label`, `:98-103`), so graph regression is not possible.
  - `.loader(batch_size, *, shuffle, seed)` is at `:233`.
- **Encoders and pooling.**
  - `ENCODERS = ("graph_conv", "graph_sage", "graph_att")` and `POOLS = ("mean", "sum")` — `src/nnx/graph_tasks.py:69-71`.
  - `GraphClassifier.forward` calls `self.encoder(x, edge_index)` only (`:362-372`).
  - `graph_classifier_spec(*, input_dim, num_classes, hidden_dims, encoder, pool, activation, dropout, seed)` is at `:469-485`.
- **`check_graph_batch`** returns `(x, edge_index, batch_vector, ptr)`. It refuses link batches, duplicate graph ids, empty graphs and cross-graph edges — `src/nnx/graph_tasks.py:251-296`.
- **`GraphPool(mode)`** has `forward(x, batch, num_graphs)` — `src/nnx/graph_tasks.py:314-331`. It is reused as-is by both custom modules.
- **`link_tasks`:**
  - `LinkSplit` manifest `nnx.link-split/1` with leakage-aware edge splits and fixed val/test negatives — `src/nnx/link_tasks.py:1-30, 88-93, 173, 491`.
  - `LinkTask` / `LinkObjective` / `link_metrics` — `:903, :1202, :603`.
  - `LinkPredictor` encodes with the same `(x, edge_index)`-only contract (`:723-727`) and the same three encoders (`:764-771`).
  - Training negatives are redrawn per epoch through the loader's `set_epoch` (`:874`).

**(d) Efficiency**

| Bench | NNx path | NNx ms/step | raw ms/step | ratio | NNx fixed / `train()` |
|---|---|---|---|---|---|
| GPS b16 | default categorical step | 13.34 | 5.78 | 2.31× | 68 ms |
| GPS b16 | objective (same CE, no per-batch record) | 6.25 | 5.78 | 1.08× | 88 ms |
| EGNN b32 | default regression step | 5.07 | 4.48 | 1.13× | 74 ms |

- The GPS objective path still calls `unpack_batch` → `check_graph_batch`, so batch validation costs ≤ 8% on CPU — `code/gen_b/10_graph_gps_egnn.py:191-195`.
- Profile of the default step (`scratchpad/research/map/gen_b/prof10.py`, 60 steps):
  - `default_train_step` took 1.626 s;
  - of that, the categorical accumulator's `result()` → `NNEvaluationDataPoint.of` took 0.92 s (≈ 56%). It runs sklearn `f1_score` / `recall_score` / `precision_score` on every batch — `src/nnx/tasks.py:640-645`, `src/nnx/nn/params/nn_evaluation_data_point.py:170-173`.
- LOC (code lines only): the core is 48 (34 definitions + 14 demo). The script's NNx-today part is 125 lines: 48 core-shared model code, 77 glue and evaluation, of which 7 replace the loop.

### Inferences
**(c) PROPOSED** (P-GRAPH-ENC). Replaces `GPSNet`, the PyG loader and EGNN's hand-written plumbing:
```python
# PROPOSED -- not in NNx at 5235014f
from nnx.graph_tasks import GraphCollection, GraphClassifier, graph_classifier_spec

def coll(graphs, keep, **kw):   # keep= carries named node/edge attributes (validated) into every batch
    return GraphCollection(graphs, [int(g.graph_id) for g in graphs], keep=keep, **kw)          # PROPOSED keep=

gps = NNModel(params=NNModelParams(
    net=graph_classifier_spec(input_dim=1, num_classes=2, hidden_dims=[32, 32], pool="sum",
                              encoder="gps", heads=4, edge_dim=3, pe_attr="rwse", pe_dim=8),     # PROPOSED encoder keys
    loss=Losses.CROSS_ENTROPY, task=TaskSpec.categorical(2, labels=LABELS)))                     # reconstructible from the run
gps.train(params=NNTrainParams(n_epochs=30, seed=0, optim=opt,
                               train_loader=coll(tr_g, ("edge_attr", "rwse")).loader(16, shuffle=True, seed=0),
                               val_loader=coll(va_g, ("edge_attr", "rwse")).loader(32)))

class EGNNEncoder(nn.Module):                         # the method's own module (paper eqs. 3-6) stays custom
    def forward(self, x, edge_index, *, pos): ...      # PROPOSED: kept attributes arrive as keywords the encoder declares
eg = NNModel(module=GraphClassifier(EGNNEncoder(), pool="mean", head=nn.Linear(16, 1), keep=("pos",)),
             params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR, task=TaskSpec.regression(1, labels=("energy",))))
eg.train(params=NNTrainParams(..., train_loader=coll(tr_p, ("pos",), target_kind="regression").loader(32, shuffle=True, seed=0)))
```

**Change list (P-GRAPH-ENC, size M)**
1. **`src/nnx/graph_tasks.py` `GraphCollection.__init__(graphs, ids, *, targets=None, unlabeled=(), num_classes=None, keep: Sequence[str] = (), target_kind: str = "class")`.**
   - `keep` copies the named attributes into each rebuilt `Data` (today `:191-196`).
   - Refuse with `GraphTaskError` naming the graph id and attribute when:
     - a name collides with `x` / `edge_index` / `y` / `graph_id` / `batch` / `ptr`;
     - the attribute is missing on a graph;
     - it is not a floating tensor whose dim 0 equals that graph's node count (node attribute) or edge count (edge attribute);
     - its trailing shape differs across the collection.
   - `target_kind="regression"` accepts a finite float target of shape `(k,)` per graph, stored as `y` of shape `(1, k)`. Refuse `num_classes` together with it. `_label` (`:98-103`) stays for `"class"`.
2. **`GraphClassifier.__init__(encoder, pool, head, *, input_dim=None, keep: Sequence[str] = ())`.**
   - `forward(x, edge_index, batch, ptr, *kept)` calls `self.encoder(x, edge_index, **{name: value}, batch=batch)` with only the keywords the encoder's `forward` declares. Read the signature once, at `__init__`.
   - Refuse at `__init__` a kept attribute the encoder does not declare: no silent drop.
   - `unpack_batch` (`:374-385`) appends the kept attributes in `keep` order after a presence check.
   - `check_graph_batch` stays unchanged.
3. **Add `"gps"` to `ENCODERS` (`:71`).**
   - `_Encoder` (`:393-422`) builds, per layer, `GPSConv(h, GINEConv(MLP(h, h), edge_dim=h), heads=heads, attn_type="multihead", dropout=dropout)`.
   - It adds a `Linear(edge_dim, h)` edge embedding and, when `pe_attr` is set, a `BatchNorm1d(pe_width) → Linear(pe_width, pe_dim)` positional-encoding branch concatenated to the node embedding (as in `10_graph_gps_egnn.py:58-71`).
   - `_check_config` (`:424-458`) refuses for `"gps"`:
     - unequal `hidden_dims` (GPSConv keeps width);
     - `heads` that does not divide the width;
     - `edge_dim` without `"edge_attr"` in the collection's `keep`;
     - `pe_attr` not kept.
   - `graph_classifier_spec` (`:469`) gains `heads=None, edge_dim=None, pe_attr=None, pe_dim=None`. Its config is stored in the run, so a reload rebuilds the module — no longer a `RuntimeModule`.
4. **`src/nnx/link_tasks.py`.** `LinkPredictor.forward` (`:723-727`) passes the same keywords. `link_predictor_spec` (`:814`) and `_check_config` (`:763-801`) accept `"gps"` with the same keys.
5. **Tests.**
   - `tests/test_graph_classification.py`:
     - `keep` round trip, plus every refusal above;
     - `"gps"` separates the cycle task (≥ 0.9 test accuracy, as `10_graph_gps_egnn.out` line 1) while `"graph_conv"` on constant `x` stays near chance (0.625, line 3);
     - a regression target round trip;
     - a reload rebuilds the GPS module from its spec.
   - `tests/test_link_tasks.py`: encoder keywords reach a link encoder.
6. **Docs.** `docs/concepts.md` §25 (`:3449`) and §26 (`:3496`).

**(e) Grade**
- GPS and EGNN training and evaluation: **A** (custom module + NNx batch contract, tasks, `GraphPool`, `check_graph_batch`).
- Registry / `GraphCollection` / reload path: **C** (needs P-GRAPH-ENC).
- An `"egnn"` registry encoder is optional follow-up work (it needs `pos`, which P-GRAPH-ENC provides).

### Gaps
- GPS used `attn_type="multihead"` only; Performer attention was not tried.
- GPS used no `edge_attr` signal (it is noise here): the task is purely structural.
- `GraphCollection` was not tested with more than one PE attribute, because none can be kept today.

## 3. Method 11, FNO and PINN: how does NNx express a neural operator and a physics-informed loss?

### Takeaway
Both train end to end today with `objective=` and `eval_step_fn=`:
- **FNO** learns the periodic Poisson operator to test rel-L2 0.0060 at 32×32. The same weights give 0.0060 at 64×64 zero-shot (raw reference: 0.0049 / 0.0050).
- **PINN** reaches max error 0.0044 vs sin(πx) (raw: 0.0101).

The FNO also trains through the default step with `TaskSpec.regression()` on `(B,1,H,W)` outputs, and under `PrecisionPolicy("bf16")`. There, autocast keeps the FFT in complex64.

The PINN's own collocation RNG is checkpointed today by making the objective an NNx component.

What NNx lacks is a spectral-operator net and a relative-L2 loss/metric (**P-OPERATOR, M**). A reusable "objective with its own generator" base would remove the component boilerplate (**P-SAMPLED-OBJ, S**). Overhead is 1.05× raw.

### Cited Findings
**(a) Research reference**
- Core `cores/fno_pinn.py`: `SpectralConv2d` (:8) and `FNO2d` (:23), the classic neuraloperator layer; `pinn_loss` (:39) — `research_gen.md:670-732`.
- Upstream: neuraloperator 2.0.0, MIT. Its `SpectralConv` runs rfftn over the last `order` dims and keeps `n_modes` — `research_gen.md:107-108`.

**(b) NNx today** (`code/gen_b/11_fno_pinn.py`)
```python
class RelL2Objective(Objective):            # no relative-L2 in Losses -> an objective term
    def __call__(self, ctx):
        a, u = ctx.batch
        pred = ctx.full_precision(ctx.model.net(a))
        return ObjectiveResult(terms=[LossTerm("rel_l2", rel_l2_per_sample(pred, u).sum(), denominator=a.shape[0])])

fno = NNModel(module=FNO2d(), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))
run = fno.train(params=NNTrainParams(n_epochs=10, seed=0, scheduler=sched, optim=NNOptimParams.builder().adam(max_lr=3e-3).build(),
                                     train_loader=DataLoader(TensorDataset(f_tr, u_tr), batch_size=16, shuffle=True),
                                     val_loader=DataLoader(TensorDataset(f_va, u_va), batch_size=64)),
                objective=RelL2Objective(), eval_step_fn=rel_l2_eval)

class PINNObjective(Objective):             # collocation points from the objective's own generator
    def __init__(self, n_col=128, bc_weight=10.0, seed=0):
        super().__init__(); self.n_col, self.bc_weight = n_col, bc_weight
        self.gen = torch.Generator().manual_seed(seed)
    def component_spec(self): return ComponentSpec("gen_b.pinn_collocation_rng", version=1)   # checkpointed with the run
    def component_state(self): return {"rng": self.gen.get_state()}
    def load_component_state(self, state, *, version): self.gen.set_state(state["rng"])
    def __call__(self, ctx):
        net = ctx.model.net
        x = torch.rand(self.n_col, 1, generator=self.gen).requires_grad_(True)
        u = net(x)
        du = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
        d2u = torch.autograd.grad(du.sum(), x, create_graph=True)[0]
        res = (d2u - F_RHS(x)).pow(2); bc = net(torch.tensor([[0.0], [1.0]])).pow(2)
        return ObjectiveResult(terms=[LossTerm("residual", res.sum(), denominator=self.n_col),
                                      LossTerm("boundary", bc.sum(), denominator=2, weight=self.bc_weight)])

pinn.train(params=NNTrainParams(n_epochs=15, seed=0, train_loader=range(100), val_loader=[None], optim=adam_1e2),
           objective=PINNObjective(), eval_step_fn=pinn_eval)    # pinn_eval re-enables grad for the residual
```
- Data: band-limited `f` (k ≤ 4) with the exact FFT solution `u = f̂ / (4π²|k|²)`, so the operator is known at any resolution — `11_fno_pinn.py:4-7, 23-34`.
- The cosine scheduler is `NNSchedulerParams.builder().cosine_annealing(T_max=EPOCHS, ...)` (`:90`).
- `pinn_eval` wraps the residual in `torch.enable_grad()` (`:150-153`).

Output (`code/gen_b/11_fno_pinn.out`):
```
[FNO/NNx] val rel-L2 epoch1=0.0895 last=0.0059; test rel-L2 @32x32=0.0060 @64x64 (zero-shot)=0.0060; trivial u=0 baseline=1.0
[FNO/NNx default step + TaskSpec.regression] 2 epochs val mse=7.95e-07 mae=6.30e-04
[FNO/NNx bf16] trained one step under bf16 autocast; 1x1-conv output torch.bfloat16 -> rfft2 output torch.complex64 (autocast runs FFT in fp32)
[PINN/NNx] 1500 steps; max|u - sin(pi x)| epoch1=0.006 last=0.0044; residual rms last=0.016
[PINN/NNx components] LAST checkpoint holds component state for: ['gen_b.pinn_collocation_rng', 'nnx.update_engine']
[PINN/raw ref] max error vs sin(pi x) = 0.0101
[FNO/raw ref] test rel-L2 @32=0.0049 @64=0.0050
[bench FNO 32x32 b16] NNx objective: 29.68 ms/step marginal, 76 ms fixed per train() | raw loop: 28.28 ms/step | ratio 1.05x | amortized over 20 steps: NNx 33.46 vs raw 28.36 ms/step
[bench PINN n_col=128] NNx objective: 1.49 ms/step marginal, 51 ms fixed per train() | raw loop: 1.43 ms/step | ratio 1.05x | amortized over 200 steps: NNx 1.74 vs raw 1.41 ms/step
```

**What NNx supports today**
- **Nets.** `Nets` has `CONV`, `FEED_FWD`, `FEED_FWD_MOE`, `GRAPH_ATT`, `GRAPH_CONV`, `GRAPH_SAGE`, `TRANSFORMER` and `VIT`. There is no operator net — `src/nnx/nn/enum/nets.py:15-33`.
- **Losses.** `Losses` has `CROSS_ENTROPY`, `MEAN_SQUARED_ERROR`, `BINARY_CROSS_ENTROPY` and `NEGATIVE_LOG_LIKELIHOOD`. There is no relative-L2 — `src/nnx/nn/enum/losses.py:8-29`.
- **Objectives:**
  - `LossTerm(name, numerator, denominator, reduction, weight)` — `src/nnx/objectives.py:82-110`;
  - `ObjectiveContext.full_precision` — `:172`;
  - `Objective` with `check_run` / `check_accumulation` / `after_update` — `:202-240`.
- **`eval_step_fn`** runs once per epoch "under no-grad in eval mode" — `src/nnx/nn/nn_model.py:5477-5480`. That is why the PINN evaluation must re-enable grad.
- **Components.** `NNModel.train` discovers the objective, step functions, callbacks and explicit components as checkpointable — `src/nnx/nn/nn_model.py:5508-5514`. The contract (`component_spec`, `component_state`, `load_component_state`) is `src/nnx/components.py:130-143`. State is written into the same checkpoint generation (`src/nnx/nn/params/nn_checkpoint.py:834-836`). The `.out` line above confirms it is saved.
- **DiffusionObjective already uses this pattern.**
  - It has its own CPU generator, saved as component `"diffusion.objective"` — `src/nnx/diffusion/objective.py:20-30, 199`.
  - It is re-seeded on each new run — `:119-135`.
  - The pattern is not factored out for reuse.
- **Precision.** `PRECISION_MODES = ("fp32", "fp16", "bf16")` and `PrecisionPolicy` — `src/nnx/precision.py:56-61, 113`. Measured on CPU: `rfft2` of a bf16 tensor under autocast returns `complex64` (output line 3).

**(d) Efficiency**
- FNO: 1.05× raw per step, 76 ms fixed. PINN: 1.05×, 51 ms fixed.
- An earlier run in this session gave 1.10× and 1.16× (see §1 noise).
- LOC: the core is 51 (39 definitions + 12 demo). The NNx-today part is 129 lines: 29 core-shared, 100 glue and evaluation (two eval functions, a component, the bf16 check), of which 45 replace the two loops.

### Inferences
**(c) PROPOSED** (P-OPERATOR + P-SAMPLED-OBJ)
```python
# PROPOSED -- not in NNx at 5235014f
fno = NNModel(net_params=NNFNOParams(in_channels=1, out_channels=1, width=16, modes=(6, 6), n_layers=3, append_grid=True),
              params=NNModelParams(net=Nets.FNO, loss=Losses.RELATIVE_L2, task=TaskSpec.regression()))     # PROPOSED
fno.train(params=NNTrainParams(n_epochs=10, seed=0, scheduler=sched, optim=adam,
                               train_loader=DataLoader(TensorDataset(f_tr, u_tr), batch_size=16, shuffle=True),
                               val_loader=DataLoader(TensorDataset(f_va, u_va), batch_size=64)))   # val record gains "rel_l2"
fno.predict(f_te64)            # same weights on a 64x64 grid; reloadable from the run (no module= needed)

class PINNObjective(SampledObjective):                     # PROPOSED base: self.generator + check_run + component trio
    def __call__(self, ctx):
        x = torch.rand(128, 1, generator=self.generator).to(ctx.device).requires_grad_(True)   # PROPOSED ctx.device
        ...                                                # residual + boundary LossTerms exactly as today
pinn.train(params=..., objective=PINNObjective(name="pinn", seed=0), eval_step_fn=pinn_eval)
```

**Change list**

1. **P-OPERATOR (M).**
   - **New `src/nnx/nn/net/fno_nn.py`.**
     - `SpectralConv(in_channels, out_channels, modes: tuple[int, ...])` for 1–3 spatial dims:
       - rfftn over the last `len(modes)` dims, keeping the lowest modes in the 2^(d−1) corners;
       - complex weights `nn.Parameter(dtype=torch.cfloat)`;
       - the FFT always runs in float32 (cast explicitly, so it does not depend on autocast's op lists), and the result is cast back to the input dtype;
       - raise `ValueError` naming the grid when a mode count exceeds the available frequencies (`modes[-1] > n_last // 2 + 1`, `modes[i] > n_i` otherwise).
     - `FNONN(params)`:
       - a lift (1×1 conv, plus two grid channels when `append_grid`);
       - `n_layers` × (SpectralConv + 1×1 skip + activation, none after the last);
       - a projection;
       - `unpack_batch` as `src/nnx/nn/net/conv_nn.py:116`.
   - **New `src/nnx/nn/params/nn_fno_params.py`** with `NNFNOParams(in_channels, out_channels, width=32, modes=(12, 12), n_layers=4, append_grid=True, activation=Activations.GELU)`. Validation: positive ints, and 1 ≤ `len(modes)` ≤ 3.
   - **`src/nnx/nn/enum/nets.py:15-33`.** Add `FNO = "fno"` and its build branch.
   - **`src/nnx/nn/enum/losses.py:8-29`.** Add `RELATIVE_L2 = "relative_l2"`, the per-sample ‖ŷ − y‖₂ / ‖y‖₂ averaged over samples.
     - In `src/nnx/tasks.py` the regression adapter accepts it (`_enum_losses`, `:396`) as numerator = sum of per-sample ratios and denominator = sample count, so microbatch accumulation is exact.
     - Refuse a sample whose target norm is 0 (`ValueError`, not `inf`).
     - The regression record gains a `rel_l2` metric.
   - **Export.** `to_onnx` raises `NotImplementedError` naming `Nets.FNO` until DFT export is verified.
   - **Tests.**
     - `tests/test_nets.py`: shapes at 32² and 64²; mode refusal; bf16 autocast keeps complex64 inside and returns bf16.
     - `tests/test_losses.py`: value vs hand formula; zero-norm refusal; [2, 1] microbatches equal the full batch.
     - `tests/test_task_adapters.py`: the `rel_l2` metric.
   - **Docs.** `docs/concepts.md` §6.3 (`:804`) and `docs/api.md`.
2. **P-SAMPLED-OBJ (S).**
   - **`src/nnx/objectives.py`.** Add `class SampledObjective(Objective)` with `__init__(self, *, name: str, seed: Optional[int] = None, nonfinite: str = "fail")`.
     - Property `generator`: a CPU `torch.Generator`, created at first use from `seed` or one global draw, as `src/nnx/diffusion/objective.py:128-135`.
     - `check_run` resets it (as `:119-123`).
     - `component_spec()` → `ComponentSpec(f"nnx.sampled.{name}", version=1)`; `component_state()` → `{"generator": state}`; `load_component_state` restores it.
     - Refuse an empty `name`, and a seed outside [0, 2⁶⁴ − 1].
   - **`DiffusionObjective`** subclasses it and keeps its component name `"diffusion.objective"` for checkpoint compatibility.
   - **Add `ObjectiveContext.device`**, the model's device. Today a CPU draw inside an objective must be moved by hand.
   - **Tests.**
     - `tests/test_objective_resume.py`: draws after a stateful warm resume equal the uninterrupted run's draws.
     - `tests/test_diffusion_objective.py`: unchanged and passing.
   - **Docs.** `docs/concepts.md` §6.5 (`:1080`) and §14.1 (`:2089`): a recipe for objectives that draw their own data. It must say that `eval_step_fn` runs under no-grad, so input-gradient metrics need `torch.enable_grad()`.

**(e) Grade**
- FNO: **A** (runtime module + objective, or the default regression step). Registry and reload: **C** until P-OPERATOR.
- PINN: **A** (objective + component, resume-safe).

### Gaps
- FNO and PINN were not run on GPU. The measured bf16 FFT behaviour is CPU autocast's; CUDA was not tested.
- The PINN objective draws `x` on the CPU and does not move it to the model's device, so as written it would fail on CUDA. P-SAMPLED-OBJ adds `ctx.device`.
- A resume from the checkpointed collocation RNG was not executed. Only the saved state was confirmed (output line 5).

## 4. Method 12, patch + instance-norm + quantile forecaster: can NNx's loss registry hold a pinball loss, and how would a pretrained TSFM sit next to it?

### Takeaway
The Chronos-Bolt-style forecaster trains end to end through `objective=` and `eval_step_fn=`, with results identical to the raw loop: test WQL 0.0313, [q10, q90] coverage 0.766, median MAE 0.256.

Three things are missing today:
- **No pinball loss in the registry.** `Losses` is a closed four-member enum with no arguments.
- **No quantile-shaped targets.** `TaskSpec.regression` requires target shape equal to output shape, so `(B, Q, H)` quantiles against `(B, H)` targets need an objective.
- **No quantile decoding.** `predict()` takes an argmax over the quantile axis and calls it `classes`.

**P-QUANTILE (M)** adds a quantile task kind, a pinball loss, WQL/coverage metrics and a quantile prediction type.

Pretrained TSFMs fit beside it as baselines behind a callable `(B, ctx) → (B, Q, H)` contract. `nnx.comparison` already pairs and bootstraps them: NNx beats a seasonal-naive baseline by −0.0106 WQL, 95% interval (−0.0107, −0.0104). **P-FM-ADAPTERS (M)** would make Chronos-2 / TimesFM satisfy that contract as optional extras, with licence gating.

### Cited Findings
**(a) Research reference**
- Core `cores/tsfm.py`: `Patch` (:8), `InstanceNorm` (:16), `quantile_loss` (:31), `TinyQuantileForecaster` (:38). Condensed from `chronos_bolt.py` (Apache-2.0) — `research_gen.md:733-798`.
- Context: Chronos-2 is 120M parameters (28M small), Apache-2.0 code. TimesFM 3.0 weights are non-commercial (2.5 and earlier: Apache-2.0). Moirai's uni2ts is Apache-2.0 — `research_gen.md:110-114`.

**(b) NNx today** (`code/gen_b/12_quantile_forecaster.py`)
```python
class QuantileObjective(Objective):          # pinball on instance-normalized targets, as Chronos does
    def __call__(self, ctx):
        c, f = ctx.batch; net = ctx.model.net
        qn, ls = net.normalized(c)
        per_series = quantile_loss_per_series(ctx.full_precision(qn), net.norm(f, ls)[0], net.q)
        return ObjectiveResult(terms=[LossTerm("quantile", per_series.sum(), denominator=c.shape[0])])

fc = NNModel(module=Forecaster(), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))    # loss unused by the objective
run = fc.train(params=NNTrainParams(n_epochs=8, seed=0, train_loader=FreshBatches(50, 128, seed=1), val_loader=val,
                                    optim=NNOptimParams.builder().adam(max_lr=1e-3).build()),
               objective=QuantileObjective(), eval_step_fn=forecast_eval)                    # WQL, coverage80, median_mae
cmp = compare(obs("baseline:seasonal_naive", qb), obs(f"nnx:{run.id[:8]}", q_te), pairing="same test shard, same series",
              bootstrap=Bootstrap(seed=0, resamples=2000))
```
- `FreshBatches` draws fresh series every epoch from `(seed, epoch)`. It implements `set_epoch`, so a resumed run redraws the same stream — `12_quantile_forecaster.py:27-37`. NNx announces each epoch to the loader (`src/nnx/nn/nn_model.py:2677-2685, 5767`) with 0-based indices: probe `scratchpad/research/map/gen_b/probe_epoch.py` printed `set_epoch calls: [0, 1, 2]`.
- The CQR fix of the 80% band, per horizon step, is in NumPy (`:141-148`).

Output (`code/gen_b/12_quantile_forecaster.out`):
```
[Forecaster/NNx] 400 steps; val WQL epoch1=0.0322 last=0.0316; test WQL=0.0313 coverage[q10,q90]=0.766 (nominal 0.80) median MAE=0.256; last train loss=0.258
[Forecaster/NNx predict()] logits shape=(3, 3, 16); 'classes'=(3, 16) (argmax over the quantile axis: meaningless for a quantile head)
[seasonal-naive baseline] test WQL=0.0419 coverage=0.757 median MAE=0.358
[nnx.comparison] WQL delta (NNx - baseline) mean=-0.0106 over n=8 shards, 95% bootstrap interval=(-0.0107, -0.0104)
[CQR on NNx quantiles] test coverage 0.766 -> 0.806 (target 0.80)
[Forecaster/raw ref] test WQL=0.0313 coverage=0.766 median MAE=0.256
[bench forecaster b128] NNx objective: 2.84 ms/step marginal, 82 ms fixed per train() | raw loop: 2.70 ms/step | ratio 1.05x | amortized over 60 steps: NNx 4.21 vs raw 2.65 ms/step
```

**What NNx supports today**
- **Loss registry.** `Losses` is an `Enum` whose `__call__` takes no arguments and returns `nn.CrossEntropyLoss` / `MSELoss` / `BCEWithLogitsLoss` / `NLLLoss` — `src/nnx/nn/enum/losses.py:8-29`. A pinball loss needs its quantile levels, so it cannot be an argument-free member. It needs task-level configuration, as categorical's `ignore_index` does (`src/nnx/tasks.py:129-133`).
- **Task kinds.** `TASK_KINDS = ("categorical", "multilabel", "regression")` — `src/nnx/tasks.py:87`. Regression requires `target.shape == output.shape` (`:830-833`). Categorical shows the needed pattern: the target is the output without its class axis (`:582-586`).
- **Decoding.** `predict()` decodes through `_decode_classes` (`src/nnx/nn/nn_model.py:6197-6210`). For this head that is the argmax over axis 1 (measured: `classes` shape `(3, 16)` above).
- **`nnx.comparison`:**
  - `Observation`, `Bootstrap` and `compare` — `src/nnx/comparison.py:166, 529, 732`;
  - pairing by replicate and a bootstrap interval work for any metric (used above);
  - `attempt_id` must differ between the two sides: "an attempt cannot be on both sides" was raised until ids were made per-system (`12_quantile_forecaster.py:133-134`).
- **Optional dependencies.**
  - The registry `DOMAIN_EXTRAS` maps import names to extras (`src/nnx/_optional.py:25-40`), and `require(module, feature)` names the extra on `ImportError` (`:50-70`).
  - `pyproject.toml:103-111`: `import nnx` loads none of them, and `domains` = vision + graph + plots.

**(d) Efficiency**
- The final run gives 1.05× raw per step and 82 ms fixed. Two earlier runs of the same script gave 1.36× (63 ms fixed) and 1.39× (63 ms fixed).
- At ≈ 2.3–2.7 ms per raw step, the marginal/fixed split is noisy. The amortized cost over 60 steps is steadier: NNx 4.21 ms/step in both final runs, vs raw 2.31–2.65.
- Read this as 1.05–1.4× per step, plus about 1 ms/step of amortized per-`train()` cost at 60 steps.
- LOC: the core is 53 (42 + 11). The NNx-today part is 112 lines: 38 core-shared, 74 glue and evaluation, of which 23 replace the loop.

### Inferences
**(c) PROPOSED** (P-QUANTILE + P-FM-ADAPTERS + P-CONFORMAL's CQR)
```python
# PROPOSED -- not in NNx at 5235014f
from nnx.losses import pinball_parts                                  # PROPOSED functional loss: (numerator, count)
class QuantileObjective(Objective):          # stays the method's own: Chronos scores in instance-normalized space
    def __call__(self, ctx):
        c, f = ctx.batch; net = ctx.model.net; qn, ls = net.normalized(c)
        num, n = pinball_parts(ctx.full_precision(qn), net.norm(f, ls)[0], quantiles=net.q, quantile_axis=1)
        return ObjectiveResult(terms=[LossTerm("pinball", num, denominator=n)])

fc = NNModel(module=Forecaster(),
             params=NNModelParams(loss=Losses.PINBALL, task=TaskSpec.quantile((0.1, 0.5, 0.9), quantile_axis=1)))   # PROPOSED
run = fc.train(params=NNTrainParams(n_epochs=8, train_loader=FreshBatches(50, 128, seed=1), val_loader=val, optim=adam),
               objective=QuantileObjective())          # no eval_step_fn: the quantile task scores wql / coverage / mae_median
qp = fc.predict(c_te)                                   # PROPOSED QuantilePrediction(values (N,Q,H), quantiles, sample_ids)
cqr = fit_cqr(qp_cal, f_ca, alpha=0.2, axis="per_step", split_id=..., test_split_id=...).require()   # PROPOSED (P-CONFORMAL)
lo, hi = cqr.predict(qp)

from nnx.baselines import chronos2_forecaster          # PROPOSED, extra "tsfm"; Apache-2.0 code
base = chronos2_forecaster("amazon/chronos-2", quantiles=(0.1, 0.5, 0.9))   # -> ForecastBaseline: (B, ctx) -> QuantilePrediction
```
A plain quantile regressor, such as the CQR head in `15_conformal.py:173-186`, would need no objective at all: `TaskSpec.quantile((0.05, 0.95))` + `Losses.PINBALL` through the default step.

**Change list**
1. **P-QUANTILE (M).**
   - **`src/nnx/tasks.py`.**
     - Add `"quantile"` to `TASK_KINDS` (`:87`).
     - Add `TaskSpec.quantile(quantiles: Sequence[float], *, quantile_axis: int = 1, labels=None, interval: Optional[tuple[float, float]] = None)`. Refuse levels that are not strictly increasing, outside (0, 1) or more than 99, and `quantile_axis < 1`.
     - The target shape is the output without `quantile_axis`, as `:582-586` does for classes. A NaN target is masked.
     - New `_QuantileAdapter` with `_enum_losses = (Losses.PINBALL,)`. Its loss is numerator = Σ 2·|(y − q)(1{y ≤ q} − τ)| over valid cells, denominator = number of valid target cells (Chronos's convention).
     - The record holds `pinball`; `wql` = Σ pinball / Σ|y| (`12_quantile_forecaster.py:92-95`); `coverage` of `interval` (default: outermost levels); `mae_median` when 0.5 is a level; `crossing_rate`, the share of rows with non-monotone quantiles.
     - The bounded accumulator keeps sums only.
   - **`src/nnx/nn/enum/losses.py:8-29`.** Add `PINBALL = "pinball"`. `Losses.PINBALL()` raises `TypeError` ("needs TaskSpec.quantile") because the levels live on the task.
   - **New `src/nnx/losses.py`** with `pinball_parts(pred, target, *, quantiles, quantile_axis=1, mask=None) -> (Tensor numerator, int count)` for objectives.
   - **`src/nnx/nn/nn_model.py:6197-6210`.**
     - `_decode_classes` returns the median slice for a quantile task when 0.5 is a level, and `None` otherwise.
     - `predict_proba` raises `TypeError` for quantile tasks, naming `predict()`.
   - **`src/nnx/prediction.py`.** Add `QuantilePrediction(values, quantiles, sample_ids, model_id)` with `.interval(lo, hi)`, `.median()`, `state()` / `from_state()` (`ProbabilitySpec` kinds stay `("categorical", "bernoulli")`, `:47`).
   - **Tests.**
     - `tests/test_task_adapters.py`: pinball value vs hand formula; NaN masking; microbatch accumulation equals the full batch; every refusal.
     - `tests/test_losses.py`.
     - `tests/test_prediction_results.py`: median decode; `predict_proba` refusal.
     - `tests/test_task_evaluation_serialization.py`: the record round-trips.
   - **Docs.** `docs/concepts.md` §6.3 (`:804`).
2. **P-FM-ADAPTERS (M), forecasting half.**
   - **New `src/nnx/baselines/forecasting.py`.**
     - `ForecastBaseline(fn: Callable[[np.ndarray], np.ndarray], *, quantiles, model_id, horizon)` with `.predict(context, *, sample_ids) -> QuantilePrediction`. Refuse an output that is not `(B, Q, H)` or not finite.
     - `chronos2_forecaster(model_id="amazon/chronos-2", *, quantiles, device="cpu")` calls `require("chronos", ...)`.
     - `timesfm_forecaster(version)` refuses `"3.0"` unless `accept_weight_licence="timesfm-3-noncommercial"` is passed, because the 3.0 weights are non-commercial (`research_gen.md:112`).
     - Nothing downloads at import. The weight id and licence go into `model_id`.
   - **`src/nnx/_optional.py:25-40`.** Add `"chronos": ("tsfm", "chronos-forecasting")` and `"timesfm": ("tsfm", "timesfm")`.
   - **`pyproject.toml:103-111`.** Add `tsfm = ["chronos-forecasting>=2.0"]`, not part of `domains`.
   - **Tests.** `tests/test_baselines.py`: a seasonal-naive callable, the `require` error naming the extra, the licence refusal.
   - **Docs.** `docs/concepts.md` §23 (`:3168`), on comparing against a baseline.

**(e) Grade**
- Training: **A**. Bit-identical to raw, exactly as the core.
- Evaluation and serving: **B**. Needs `eval_step_fn`, and `predict()` mis-decodes quantiles.
- Pretrained TSFM baselines: **B**. The contract and `nnx.comparison` work today; adapters are missing.

### Gaps
- Chronos-2 / TimesFM were not run (packages and weights unavailable), so the adapter signatures are untested against the real APIs.
- The forecaster's coverage (0.766) is below nominal, and CQR fixes it (0.806). This holds on one synthetic seasonal family only.

## 5. Method 13, prior-data fitted network: how does NNx express the TabPFN objective, and how would TabPFN / TabICL be wrapped?

### Takeaway
The PFN trains end to end: a custom in-context transformer plus an objective, with prior datasets drawn fresh every step by an iterable loader. It reaches in-context accuracy 0.916 on 32 fresh prior datasets (raw: 0.919).

Out of prior, on 20 `make_classification` tasks, it is slightly better than a fitted logistic regression: accuracy 0.834 vs 0.820, NLL 0.407 vs 0.427, ECE 0.037 vs 0.034. Both are scored as NNx `PredictionResult`s with NNx's calibration metrics.

A pretrained TabPFN/TabICL sits beside it through any `fit` / `predict_proba` estimator → `prediction_from_logits`. **P-FM-ADAPTERS (M)** makes that an NNx adapter with optional extras and licence gating:
- TabICL: BSD-3 code.
- TabPFN ≥ 2.5: non-commercial weights; TabPFN-2: Prior Labs licence.

NNx overhead is 0.98–1.01× (parity).

### Cited Findings
**(a) Research reference**
- Core `cores/pfn.py`: `sample_prior_dataset` (:9), `PFN` (:17), `pfn_step` (:29). Written from the papers (Müller et al. ICLR 2022; Hollmann et al.), not PriorLabs code — `research_gen.md:799-845`.
- Upstream licences:
  - tabpfn 10.3.0 is Apache-2.0 code, but its TabPFN-2.5/2.6/3/3.5 weights are non-commercial and gated by login; TabPFN-2 weights use the Prior Labs License (Apache-2.0 + attribution).
  - TabICL / TabICLv2 code is BSD-3, with a scikit-learn API.
  - `research_gen.md:116-119`.

**(b) NNx today** (`code/gen_b/13_pfn_tabular.py`)
```python
class PFNObjective(Objective):   # denominator = query rows: accumulated batches with different context sizes weigh rows equally
    def __call__(self, ctx):
        x, y, nc = ctx.batch
        logits = ctx.full_precision(ctx.model.net(x[:, :nc], y[:, :nc], x[:, nc:]))
        ce = F.cross_entropy(logits.reshape(-1, C), y[:, nc:].reshape(-1), reduction="sum")
        return ObjectiveResult(terms=[LossTerm("query_ce", ce, denominator=y[:, nc:].numel())])

pfn = NNModel(module=PFN(), params=NNModelParams(loss=Losses.CROSS_ENTROPY))
run = pfn.train(params=NNTrainParams(n_epochs=12, seed=0, train_loader=PriorBatches(50, 16, seed=1), val_loader=[None],
                                     optim=NNOptimParams.builder().adamw(max_lr=3e-4).accumulate_grad(1).build()),
                objective=PFNObjective(), eval_step_fn=icl_eval)

def baseline_prediction(estimator, X_ctx, y_ctx, X_qry, row_ids):     # any fit/predict_proba estimator -> PredictionResult
    p = estimator.fit(X_ctx, y_ctx).predict_proba(X_qry)
    return prediction_from_logits(np.log(np.clip(p, 1e-12, 1.0)), spec, sample_ids=row_ids)
```
- `PriorBatches` yields `(x, y, n_context)`, so the objective stays a pure function of the batch. It implements `set_epoch` — `13_pfn_tabular.py:33-45`.
- The PFN's attention mask lets every token attend only to context tokens (`:55-59`).
- Out-of-prior predictions from the PFN go through `prediction_from_logits` with stable row ids (`:97-106`).

Output (`code/gen_b/13_pfn_tabular.out`):
```
[PFN/NNx] 600 steps; in-context acc on 32 fresh prior datasets (200 ctx rows) epoch1=0.652 last=0.916; last train loss=0.235
[out-of-prior, 20 make_classification tasks] pfn   : acc=0.834  NLL=0.407  ECE=0.037
[out-of-prior, 20 make_classification tasks] logreg: acc=0.820  NLL=0.427  ECE=0.034
[PFN/raw ref] in-context acc on the same 32 prior datasets=0.919
[bench PFN b16 x 128 rows] NNx objective: 107.62 ms/step marginal, 114 ms fixed per train() | raw loop: 109.59 ms/step | ratio 0.98x | amortized over 24 steps: NNx 112.38 vs raw 109.18 ms/step
```

**What NNx supports today**
- **Loaders.** A training loader is any re-iterable of batches — `src/nnx/nn/params/nn_train_params.py:257-258`. A class with `__len__`, `__iter__` and `set_epoch` works (above).
- **Predictions.** `ProbabilitySpec` and `prediction_from_logits` turn any `(N, C)` logits into a `PredictionResult` with labels and sample ids — `src/nnx/prediction.py:62, 141, 235`.
- **Scoring.** `negative_log_likelihood`, `reliability_bins` and `expected_calibration_error` score any probabilities — `src/nnx/calibration.py:246, 331, 376`.
- **Transformer.** `TransformerNN` is a causal token LM. Its attention always builds a causal mask (`src/nnx/nn/net/transformer_layers.py:159-172, 304-311`), so it cannot express "every row attends to the context only".

**(d) Efficiency**
- 0.98× raw per step (1.01× in an earlier run), 114 ms fixed. Attention over 128 rows × 16 datasets dominates.
- LOC: the core is 34 (26 + 8). The NNx-today part is 81 lines: 17 core-shared, 64 glue and evaluation (the baseline adapter, out-of-prior scoring), of which 23 replace the loop.

### Inferences
**(c) PROPOSED** (P-FM-ADAPTERS, tabular half)
```python
# PROPOSED -- not in NNx at 5235014f
from nnx.baselines import SklearnProbaBaseline, InContextClassifier, tabicl_classifier
systems = {
    "pfn":    InContextClassifier(pfn, labels=LABELS),        # wraps an NNx module f(x_ctx, y_ctx, x_qry) as fit/predict_proba
    "logreg": SklearnProbaBaseline(LogisticRegression(max_iter=1000), labels=LABELS),
    "tabicl": tabicl_classifier(labels=LABELS),               # extra "tabular-fm" (BSD-3); weights fetched only on first fit
}
preds = {k: s.fit(X[:200], y[:200]).predict_proba(X[200:], sample_ids=ids) for k, s in systems.items()}   # PredictionResults
```

**Change list (P-FM-ADAPTERS tabular half, M together with §4's forecasting half)**
1. **New `src/nnx/baselines/__init__.py` and `src/nnx/baselines/tabular.py`.**
   - **`SklearnProbaBaseline(estimator, *, labels, model_id=None)`.**
     - `.fit(X, y) -> self`.
     - `.predict_proba(X, *, sample_ids=None) -> PredictionResult`, through `prediction_from_logits(log p)` as `13_pfn_tabular.py:91-94`.
     - Refuse: an estimator without `predict_proba`; `estimator.classes_` not matching `labels` in order; probabilities that are non-finite, negative, or whose rows do not sum to 1 within 1e-6.
   - **`InContextClassifier(model: NNModel, *, labels, max_context=None, query_chunk=1024)`.**
     - `fit` stores the context.
     - `predict_proba` runs `model.net(x_ctx, y_ctx, x_qry)` in eval mode under no_grad, in query chunks.
     - Refuse a feature width different from the context, and context labels outside `labels`.
   - **`tabicl_classifier(**kw)`** calls `require("tabicl", ...)`.
   - **`tabpfn_classifier(version, **kw)`** calls `require("tabpfn", ...)`. It refuses versions ≥ 2.5 unless `accept_weight_licence="tabpfn-noncommercial"`, and records the weight version and licence in `model_id`.
   - Nothing downloads at import.
2. **`src/nnx/_optional.py:25-40`.** Add `"tabicl": ("tabular-fm", "tabicl")` and `"tabpfn": ("tabular-fm-nc", "tabpfn")`.
3. **`pyproject.toml:103-111`.** Add `tabular-fm = ["tabicl>=2"]`. Do not add a TabPFN extra to `domains` or any default.
4. **Tests.** `tests/test_baselines.py`: `LogisticRegression` and a dummy in-context module; class-order refusal; licence refusal; missing-package message.
5. **Docs.** A new "Baselines" subsection in `docs/concepts.md` §23 (`:3168`).

An in-context tabular net in `Nets` is **not** proposed: the PFN is the method's own module, and the objective is 6 lines.

**(e) Grade**
- PFN training and in-context evaluation: **A**.
- Wrapping TabPFN/TabICL as baselines: **B** (hand-written adapter today).

### Gaps
- `NNModel.predict` with a `(x_ctx, y_ctx, x_qry)` input was not tested. The script calls `pfn.net` directly for out-of-prior tasks.
- No real TabPFN/TabICL run. Licences are as reported in `research_gen.md:116-119`.

## 6. Method 14, deep residual encoders + contrastive RL critic: how does NNx express it at small depth?

### Takeaway
At depth 16 (two 16-layer critic encoders + a depth-8 actor), the agent trains through `Trainer` with two name-scoped optimizers (`critic.*`, `actor.*`) and one two-term objective. It is bit-identical to the raw two-optimizer loop:
- last loss 6.993 = 6.993;
- goal-reaching success 0.995 = 0.995 (random policy 0.340);
- critic retrieval 0.066 = 0.066.

What NNx lacks:
- a residual MLP net (blocks of Dense–LayerNorm–SiLU, LeCun init): **P-RESMLP, S**;
- a reusable InfoNCE-with-penalty term: **P-CRL-OBJ, S**;
- `eval_step_fn` on `Trainer`: **P-TRAINER-EVAL, S** (sibling proposal).

Per-step overhead is 1.06× at depth 16 and 1.16–1.27× at depth 64. Fixed cost is large: 221–575 ms per `train()`. Most of it is checkpoint serialization, which scales with tensor count (§9).

### Cited Findings
**(a) Research reference**
- Core `cores/crl.py`: `lecun_uniform_` (:9), `ResidualBlock` (:13), `DeepEncoder` (:24), `crl_critic_loss` (:33). A PyTorch port of the official JAX code (Apache-2.0): 4 × (Dense, LayerNorm, Swish) + identity per block, `depth // 4` blocks, LeCun-uniform init, critic logits = −L2, InfoNCE + 0.1 · logsumexp² — `research_gen.md:121-123, 846-900`.
- Paper: NeurIPS 2025 best paper — `research_gen.md:122`.

**(b) NNx today** (`code/gen_b/14_deep_crl.py`)
```python
class CRLObjective(Objective):
    def __call__(self, ctx):
        s, a, g = ctx.batch; agent = ctx.model.net; B = s.shape[0]
        return ObjectiveResult(terms=[LossTerm("critic", crl_critic_loss(agent, s, a, g) * B, denominator=B),
                                      LossTerm("actor", actor_loss(agent, s, g) * B, denominator=B)])

scoped = lambda pat, lr: NNOptimParams.builder().adam(max_lr=lr).param_groups([NNParamGroupSpec(name_pattern=pat)]).build()
agent = NNModel(module=CRLAgent(depth=16), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))
run = Trainer(model=agent).train(params=NNTrainerParams(n_epochs=8, seed=0, train_loader=HindsightBatches(S, A, 50, 256),
                                 optims={"critic": scoped("critic.*", 3e-4), "actor": scoped("actor.*", 3e-4)}),
                                 objective=CRLObjective())
```
- The toy environment is a point in [0,1]² with 5 actions. Offline data come from a random policy, with hindsight goals g = s_{t+k}, k ~ Geometric(0.05) — `14_deep_crl.py:21-43`.
- The actor is discrete-SAC style with the critic held fixed (`:82-89`).
- Evaluation rollouts run after training (`:111-131`).

Output (`code/gen_b/14_deep_crl.out`):
```
[CRL/NNx Trainer] 400 steps, depth 16 (x2 encoders + depth-8 actor); train loss first step=11.126 last step=6.993; Linear layers in phi=18
[CRL/NNx eval] goal-reaching success: actor=0.995 random=0.340 greedy-oracle=1.000; critic top-1 retrieval in a 256 batch=0.066 (chance 0.004)
[CRL/raw ref] last loss=6.993; actor success=0.995; retrieval=0.066
[bench CRL depth 16 b256] NNx Trainer objective: 22.49 ms/step marginal, 221 ms fixed per train() | raw loop: 21.14 ms/step | ratio 1.06x | amortized over 20 steps: NNx 33.56 vs raw 21.71 ms/step
[bench CRL depth 64 b256] NNx Trainer objective: 102.07 ms/step marginal, 575 ms fixed per train() | raw loop: 80.19 ms/step | ratio 1.27x | amortized over 20 steps: NNx 130.85 vs raw 81.60 ms/step
```

**What NNx supports today**
- **Trainer.** `Trainer.train(params, trainer_step_fn=None, callbacks=None, salt=None, components=None, objective=None, provenance=None, history=None)` has no `eval_step_fn` — `src/nnx/trainer/trainer.py:317-327`. The validation remedy string says so: "Trainer: no eval_step_fn" — `src/nnx/nn/nn_model.py:1794`.
- **Name-scoped parameter groups.** `NNParamGroupSpec(name_pattern=...)` — `src/nnx/finetune/param_groups.py:31, 67`. With `objective=`, the shared update engine backprops the terms and "steps every named optimizer that holds gradients once per committed update" — `src/nnx/trainer/trainer.py:342-350`; one combined backward per single-microbatch window — `src/nnx/_update_engine.py:205-222`.
- **Nets.** `FeedFwdNN` is a plain MLP with no residual blocks, LayerNorm or init choice (`src/nnx/nn/net/feed_fwd_nn.py:16`).
- **Contrastive losses.** `nt_xent_loss` (SimCLR, symmetric 2B × 2B cosine similarities) exists at `src/nnx/paradigms/contrastive.py:27-83`. It cannot express CRL's asymmetric (s, a) → g logits with an L2 critic and a logsumexp² penalty.

**(d) Efficiency**
- Depth 16: 1.06× per step (also 1.06× in an earlier run), 221 ms fixed.
- Depth 64: 1.27× (1.16× in an earlier run), 575 ms fixed.
  - The depth-64 NNx marginal varied from 69 to 102 ms/step across four measurements this session: `14_deep_crl.out` ×2 and `scratchpad/research/map/gen_b/prof_fix.py` ×2. Read it as about 1.2× ± 0.1.
- LOC: the core is 40 (29 + 11). The NNx-today part is 99 lines: 22 core-shared, 77 glue and evaluation, of which 27 replace the loop.

### Inferences
**(c) PROPOSED** (P-RESMLP + P-CRL-OBJ + P-TRAINER-EVAL)
```python
# PROPOSED -- not in NNx at 5235014f
from nnx.nn.net.res_mlp_nn import ResMLPNN, NNResMLPParams           # PROPOSED Nets.RES_MLP
from nnx.paradigms.contrastive import info_nce_terms                 # PROPOSED
enc = lambda i, o, d: ResMLPNN(NNResMLPParams(input_dim=i, output_dim=o, width=64, depth=d, block_size=4,
                                              norm="layer", activation=Activations.SILU, init="lecun_uniform"))
class CRLAgent(nn.Module):                                           # the method's wiring stays custom
    def __init__(self, depth=16):
        super().__init__()
        self.critic = nn.ModuleDict({"phi": enc(7, 16, depth), "psi": enc(2, 16, depth)}); self.actor = enc(4, 5, depth // 2)
class CRLObjective(Objective):
    def __call__(self, ctx):
        s, a, g = ctx.batch; agent = ctx.model.net; B = len(s)
        logits = -torch.cdist(agent.critic["phi"](torch.cat([s, a], -1)), agent.critic["psi"](g))
        return ObjectiveResult(terms=[*info_nce_terms(logits, logsumexp_penalty=0.1, name="critic"),
                                      LossTerm("actor", actor_loss(agent, s, g) * B, denominator=B)])
Trainer(model=agent).train(params=NNTrainerParams(..., val_loader=[None]), objective=CRLObjective(),
                           eval_step_fn=lambda ctx: NNEvaluationDataPoint(metrics={"success": rollout_success(actor_policy(ctx.model.net))}))
```

**Change list**
1. **P-RESMLP (S).**
   - **New `src/nnx/nn/net/res_mlp_nn.py`** with `ResMLPNN(params)`: input Linear → norm → activation → `depth // block_size` residual blocks of `block_size` × (Linear → norm → activation) + identity → output Linear.
   - **New `NNResMLPParams(input_dim, output_dim, width, depth, block_size=4, norm="layer" | "rms" | None, activation=Activations.SILU, init="lecun_uniform" | "default")`.** Refuse `depth % block_size != 0` and non-positive sizes.
   - **Add `Nets.RES_MLP = "res_mlp"`** in `src/nnx/nn/enum/nets.py:15-33`.
   - **Tests** (`tests/test_nets.py`):
     - depth 16 gives 18 Linear layers (as `14_deep_crl.out` line 1);
     - LeCun bound √(1/fan_in);
     - finite gradients at depth 64.
   - **Docs.** `docs/api.md`.
2. **P-CRL-OBJ (S).**
   - **`src/nnx/paradigms/contrastive.py`** (beside `nt_xent_loss`, `:27`): `info_nce_terms(logits: Tensor, *, logsumexp_penalty: float = 0.0, name: str = "info_nce") -> tuple[LossTerm, ...]`.
     - Positives are on the diagonal. It returns `LossTerm(name, Σ −(diag − lse), denominator=B)` and, when the penalty is > 0, `LossTerm(f"{name}_lse", Σ lse², denominator=B, weight=penalty)`.
     - Refuse non-square logits and B < 2.
   - **Tests.** Equals `cores/crl.py:33` `crl_critic_loss` to 1e-6.
   - **Docs.** `docs/concepts.md` §6.5 (`:1080`).
3. **P-TRAINER-EVAL (S).** Shared with `nnx_mapping_architecture_b.md:518, 904`.
   - `Trainer.train(..., eval_step_fn: Optional[EvalStepFn] = None)` (`src/nnx/trainer/trainer.py:317-327`) runs it once per epoch, as `NNModel.train` does (`src/nnx/nn/nn_model.py:5456-5480, 5878-5889`).
   - `_TRAINER_VALIDATION_SCORING` (`:1794`) gets the `eval_step_fn` remedy.
   - **Tests.** `tests/test_trainer.py`.

**(e) Grade**
- Training at small depth with two optimizers: **A** (only the method's modules and losses are raw; exact parity).
- Per-epoch policy evaluation under `Trainer`: **B** (needs P-TRAINER-EVAL).
- Online environment interaction (the paper's Brax/JaxGCRL loop): **D** in NNx by design. It stays outside, as here.

### Gaps
- Only offline hindsight data from a random policy; no online collection.
- Depths above 64 were not run.
- The paper's critical-depth jumps (8 on Ant Big Maze, 64 on Humanoid U-Maze, `research_gen.md:122`) cannot be reproduced on this toy task.

## 7. Method 15, conformal prediction: what do calibration, abstention and decisions support today, and how should a conformal module reuse them?

### Takeaway
Split conformal prediction runs today on top of NNx's real artifacts:
- an NNx classifier;
- two `plan_split` manifests;
- `fit_temperature` → `TemperatureCalibrator` → `CalibratedPrediction`;
- `AbstentionPolicy` / `select_threshold`;
- `FixedHeadProvider` + `Choice` → `ChoiceResult` → `decide()`.

The conformal maths itself is about 20 lines of NumPy, and it is valid. Over 300 re-splits, LAC coverage averages 0.9013 against the theory band [0.9000, 0.9008]. CRC's joint risk averages 0.0493 against a target of ≤ 0.05.

NNx itself has no conformal code: calibration's documented scope excludes conformal guarantees. Three concrete mismatches showed up:
1. **Abstention cannot express "abstain unless the conformal set is a singleton".** `POLICY_KINDS` has only `max_probability` and `margin`. With q̂ = 0.779, `max_probability ≥ 1 − q̂` accepts exactly the non-empty sets; 452 of 2000 test rows differ from singleton-only.
2. **`ThresholdSelection.basis` is hard-locked to `"empirical"`.** The empirical selective-risk ceiling 0.1 gives test selective risk 0.106. A CRC-chosen threshold carries a real guarantee: 0.0493 mean joint risk.
3. **`decide()` reads raw probabilities only**, so decision-level conformal sets need a raw-probability q̂ (0.816).

**P-CONFORMAL (L in total)** adds `nnx/conformal.py`, an `nnx.conformal/1` JSON artifact that reuses calibration's ids and split conventions, plus an abstention basis, a `set_size` policy kind, decision option sets and named split roles. Post-hoc costs are below 1 ms, so efficiency is not a concern. The NNx classifier's default step, however, is 11.8–13.4× raw (§9).

### Cited Findings
**(a) Research reference**
- Core `cores/conformal.py`: `conformal_quantile` (:7), `lac_scores` (:12), `aps_scores` (:16), `fit_split_conformal` (:26), `predict_sets` (:29), `fit_cqr` (:32), `get_lhat` (:35) — `research_gen.md:901-963`.
- Upstream:
  - CRC's official 5-line `get_lhat` is MIT.
  - TorchCP uses level ⌈(n+1)(1−α)⌉/n but is **LGPL-3.0**, so it was not used; the code here is written from the papers.
  - MAPIE is BSD-3.
  - `research_gen.md:125-129`.

**(b) NNx today** (`code/gen_b/15_conformal.py`)
```python
outer = plan_split(ids.tolist(), strategy="stratified", labels=y.tolist(), proportions=(0.5, 0.25, 0.25), seed=0)
inner = plan_split(list(outer.validation), strategy="stratified", labels=y[list(outer.validation)].tolist(),
                   proportions=(0.4, 0.6, 0.0), seed=1)          # 3 roles only: split validation again (temperature | conformal)
fit = fit_temperature(logits["temp_calib"], y[S["temp_calib"]], labels=LABELS, model_id=MODEL_ID, split_id=SPLIT_IDS["temp_calib"],
                      train_split_id=SPLIT_IDS["train"], test_split_id=SPLIT_IDS["test"])
cal = fit.require()
cp = {k: cal.transform(logits[k], labels=LABELS, model_id=MODEL_ID, sample_ids=S[k]) for k in ("conformal", "test")}

def conformal_quantile(scores, alpha):                       # ceil((n+1)(1-alpha))/n "higher" quantile (core)
    n = len(scores); level = np.ceil((n + 1) * (1 - alpha)) / n
    return np.inf if level > 1 else np.quantile(scores, level, method="higher")
q = conformal_quantile(lac_scores(P["conformal"])[rows("conformal"), Y["conformal"]], ALPHA); sets = lac_scores(P["test"]) <= q

def crc_lambda(losses, lambdas, alpha, B=1.0):               # smallest lambda with (n/(n+1)) R_hat + B/(n+1) <= alpha
    n = losses.shape[0]; ok = (n / (n + 1)) * losses.mean(0) + B / (n + 1) <= alpha
    return lambdas[np.argmax(ok)] if ok.any() else np.inf
L = ((pmax_c[:, None] >= lam[None]) & wrong_c[:, None]).astype(float)          # 1{accepted and wrong}
pol_crc = AbstentionPolicy(kind="max_probability", threshold=float(crc_lambda(L, lam, 0.05)), labels=LABELS, model_id=MODEL_ID,
                           tuning_split_id=SPLIT_IDS["conformal"], input_field="calibrated_probabilities", calibrator_id=cal.id)
```
- APS / RAPS / Mondrian, the 300-re-split validity checks, a hand-rolled artifact, decisions and CQR are at `15_conformal.py:66-103, 142-192`.
- `SPLIT_IDS` are `f"{role}@{manifest.digest()[7:19]}"` (`:40`), a convention invented here because a manifest has no per-role id.

Output (`code/gen_b/15_conformal.out`):
```
[splits] {'train': 4000, 'temp_calib': 800, 'conformal': 1200, 'test': 2000} ids: {'train': 'train@4c6fd9fbad40', 'temp_calib': 'temp_calib@0e023c3a3155', 'conformal': 'conformal@0e023c3a3155', 'test': 'test@4c6fd9fbad40'}
[NNx classifier] test acc=0.832
[nnx.calibration] T=1.286 calibrator sha256:ecb794457a67... fitted on temp_calib@0e023c3a3155
[LAC ] qhat=0.7787 test coverage=0.901 (target 0.9) avg size=1.23 empty=0 worst-class coverage=0.689
[APS ] qhat=0.8650 test coverage=0.893 (target 0.9) avg size=1.58 empty=65 worst-class coverage=0.731
[RAPS] qhat=0.8672 test coverage=0.893 (target 0.9) avg size=1.53 empty=63 worst-class coverage=0.714
[Mondrian LAC] per-class qhat=[0.551, 0.41, 0.837, 0.975, 0.98, 0.965] test coverage=0.899 avg size=1.94 worst-class coverage=0.824
[LAC validity, 300 re-splits] mean coverage=0.9013 sd=0.0106; theory [0.9000, 0.9008]
[artifact today] 570 bytes of hand-rolled JSON; keys=['alpha', 'calibrator_id', 'format', 'input_field', 'kind', 'labels', 'model_id', 'n_calibration', 'qhat', 'score', 'split']
[abstention (a)] LAC qhat=0.779: max_probability >= 1-qhat accepts exactly the NON-EMPTY sets (identical on all test rows: True), coverage=1.000. Abstaining unless the set is a singleton would need p1 >= 1-qhat > p2, which no POLICY_KINDS member expresses once qhat >= 0.5 (452 rows differ); computed by hand it gives coverage=0.774 selective risk=0.103
[CRC] lambda_hat=0.755 (official get_lhat on the reversed grid: 0.755)
[abstention (b)] CRC policy: test P(accepted & wrong)=0.057 (guarantee <= 0.05) coverage=0.626 selective risk=0.090
                 select_threshold(empirical, selective-risk ceiling 0.1): threshold=0.623 coverage=0.780 selective risk=0.106 P(accepted & wrong)=0.083
[CRC validity, 300 re-splits] mean test P(accepted & wrong)=0.0493 (<= 0.05); sd=0.0084
[CRC FNR (core recipe)] lambda_hat=0.779 (crc_lambda: 0.779; LAC qhat 0.779) test FNR=0.099 (target <= 0.1)
[decisions] raw qhat=0.816; conformal option sets for 3 test rows: [['opt-c2'], ['opt-c0'], ['opt-c0']]; decide() accepted: [True, True, True]; set coverage over 2000 ChoiceResults=0.906; accepted == non-empty set on all rows: True; set sizes histogram=[0, 1532, 437, 31]
[CQR] NNx QR (0.05, 0.95) raw test coverage=0.909 -> conformalized=0.910 (target 0.9); qhat=+0.001; mean width 2.072; width x<1: 0.698 vs x>4: 3.316
[bench classifier b64] NNx default step: 5.68 ms/step marginal, 59 ms fixed | raw loop: 0.48 ms/step | ratio 11.8x
[bench post-hoc, n=1200 cal / 2000 test rows] conformal fit LAC+APS+RAPS 0.47 ms, set prediction 0.63 ms; nnx fit_temperature 1.60 ms; AbstentionPolicy.apply 0.19 ms
```

**What NNx supports today**
- **`nnx.calibration`:**
  - `fit_temperature(logits, targets, *, model_id, split_id, labels=None, train_split_id=None, test_split_id, ...)` — `src/nnx/calibration.py:905-917`. It refuses a calibration split id equal to the train or test id (`:136-152`).
  - `TemperatureCalibrator(JsonArtifact)` stores temperature, labels, model id, split ids, fit config and result — `:555-588`.
  - Format `nnx.calibration/1` (`:91`). The split record always says `"disjointness": "unverified"` (`:155-158`), and loading refuses any other value (`:840`).
  - `transform` refuses mismatched labels or model id before computing, and returns `CalibratedPrediction` with raw and calibrated probabilities kept apart (`:19-24, 452, 646`).
  - `JsonArtifact` gives `state`, `canonical_bytes`, a `sha256:` digest (`_digest`), equality, `to_json` and `save` — `src/nnx/_artifacts.py:165-199`. Each artifact exposes it as `id` — `src/nnx/calibration.py:609`, `src/nnx/abstention.py:519` (`cal.id` printed `sha256:ecb7…` above).
  - **Scope:** "Categorical temperature scaling only. Conformal guarantees, vector / matrix scaling, provider-confidence calibration and online adaptation are out of scope." — `docs/concepts.md:2597-2599`.
- **`nnx.abstention`:**
  - `POLICY_KINDS = ("max_probability", "margin")` — `src/nnx/abstention.py:119`.
  - `INPUT_FIELDS = ("probabilities", "calibrated_probabilities")` — `:130`.
  - `AbstentionPolicy(JsonArtifact)` has `tuning_split_id`, `input_field` and `calibrator_id`. A calibrated input requires its calibrator id (`:191-209, 483-516`). It also has `apply` (`:542`).
  - `select_threshold(source, targets, *, kind, risk_ceiling, split_id, test_split_id, ...)` — `:1340-1354`.
  - `ThresholdSelection.basis` defaults to `"empirical"`, and anything else is refused: "a selection's basis is 'empirical'" — `:1172, 1198, 1219-1220`.
  - `decide(result, policy, *, model_id)` accepts `ChoiceResult` / `ScoreResult` and requires the policy to read raw `"probabilities"` — `:1451-1476`.
- **`nnx.decisions`:** `Choice` (`src/nnx/decisions/schema.py:166`); `ChoiceResult(question_digest, distribution, provider, raw)` (`:323-345`); `FixedHeadProvider` (`src/nnx/decisions/providers.py:249`).
- **`nnx.data_splits`:**
  - `SPLITS = ("train", "validation", "test")` and `SplitIndices(train, validation, test, excluded)` — `src/nnx/data_splits.py:76, 154-161`.
  - `SplitManifest` (`:167`) has `digest()` (`:290`) but no per-role split id.
  - `plan_split(ids, *, strategy, groups, times, labels, proportions, cutoffs, gap, seed, insufficient, source)` — `:596-609`.

**(d) Efficiency**
- Post-hoc steps cost under 2 ms each at n = 1200 / 2000: conformal fit for three scores 0.47 ms, set prediction 0.63 ms, `fit_temperature` 1.60 ms, `AbstentionPolicy.apply` 0.19 ms.
- The classifier's default step is 11.8× raw (13.4× in an earlier run). See §9 for the cause and the fix.
- LOC: the core is 46 (28 + 18). The NNx-today part is 151 lines: 14 core-shared, 137 glue and evaluation (validity studies, abstention, decisions, CQR, artifact), of which 5 are `train()` calls.

### Inferences
**How a conformal module should plug into NNx.** Reuse calibration's conventions verbatim:
- the same `JsonArtifact` base and canonical id;
- the same label / model-id refusal before computing;
- the same split-id fields with explicit disjointness;
- the same `input_field` / `calibrator_id` pair abstention already uses.

A conformal predictor fitted on calibrated probabilities must name the calibrator id, and its split must differ from the calibrator's. Abstention and decisions then consume its id the way they consume `calibrator_id` today.

**(c) PROPOSED** (P-CONFORMAL + P-SPLIT-ROLES)
```python
# PROPOSED -- not in NNx at 5235014f
from nnx.conformal import fit_conformal_sets, fit_risk_control, fit_cqr, choice_set
plan = plan_split(ids, strategy="stratified", labels=y, proportions=(0.5, 0.25, 0.25), seed=0,
                  validation_roles={"temperature": 0.4, "conformal": 0.6})                     # PROPOSED
cal = fit_temperature(logits_of(plan, "temperature"), ..., split_id=plan.split_id("temperature"),
                      test_split_id=plan.split_id("test"), manifest=plan).require()            # PROPOSED split_id()/manifest=
cs = fit_conformal_sets(cal.transform(logits_of(plan, "conformal"), labels=LABELS, model_id=MODEL_ID), y_conf,
                        score="lac", alpha=0.1, input_field="calibrated_probabilities", calibrator_id=cal.id,
                        split_id=plan.split_id("conformal"), test_split_id=plan.split_id("test"), manifest=plan).require()
cs.save("conformal_lac.json")                                    # nnx.conformal/1: qhat, score, alpha, n, labels, model/calibrator/split ids
sets = cs.predict(cal.transform(logits_test, labels=LABELS, model_id=MODEL_ID))   # ConformalSets: bool (N, C), sample_ids, predictor id
single = AbstentionPolicy(kind="set_size", threshold=1, labels=LABELS, model_id=MODEL_ID, conformal_id=cs.id,
                          tuning_split_id=plan.split_id("conformal"))                    # PROPOSED kind + conformal_id
crc = select_threshold(cp_conf, y_conf, kind="max_probability", risk="joint", risk_ceiling=0.05,
                       basis="conformal_risk_control", split_id=plan.split_id("conformal"),
                       test_split_id=plan.split_id("test"), input_field="calibrated_probabilities").require()   # PROPOSED
options = choice_set(answer, cs_raw)                             # PROPOSED: ChoiceResult -> tuple of option ids in the set
```

**Change list**
1. **P-CONFORMAL core (M): new `src/nnx/conformal.py`.** NumPy-only, as `src/nnx/calibration.py:30-37`.
   - `FORMAT = "nnx.conformal/1"`, `SCORES = ("lac", "aps", "raps")`.
   - **`conformal_quantile(scores, alpha) -> float`.** Level ⌈(n+1)(1−α)⌉/n, `method="higher"`, `+inf` when the level is > 1 (`15_conformal.py:62-64`).
   - **`ConformalSetPredictor(JsonArtifact)`.**
     - Fields: `score`, `alpha`, `qhat: float | tuple[float, ...]` (per class when `mondrian`), `labels`, `model_id`, `input_field`, `calibrator_id`, `split_id`, `train_split_id`, `test_split_id`, `n_calibration`, `raps_lambda`, `raps_k_reg`, `seed`.
     - `.predict(source, *, labels, model_id, sample_ids=None) -> ConformalSets(sets, labels, sample_ids, predictor_id)`.
     - `.report(sets, targets)` gives coverage, mean size, empty count and per-class coverage.
   - **`fit_conformal_sets(source, targets, *, score, alpha, split_id, test_split_id, train_split_id=None, labels=None, model_id=None, input_field=None, calibrator_id=None, mondrian=False, raps_lambda=0.0, raps_k_reg=0, seed=0) -> ConformalFit`** with `.require()`, mirroring `CalibrationFit` (`src/nnx/calibration.py:873`).
     - Refusals mirror the calibrator's (`:136-152`, `:19-24`): `alpha ∉ (0, 1)`, label/model mismatch, `"calibrated_probabilities"` without `calibrator_id`.
     - `split_id` must differ from the calibrator's own `split_id`, so temperature and conformal rows are not reused. Check this when given a `CalibratedPrediction`.
     - A failed fit with reason "q̂ = inf: n_calibration < ⌈1/α⌉ − 1" returns a failed result, not an exception.
     - APS randomization uses a seeded `np.random.Generator` stored as `seed`.
   - **`ConformalRegressor(JsonArtifact)` and `fit_cqr(lower, upper, targets, *, alpha, axis=None | "per_step", ...)`.**
     - Accepts arrays or a `QuantilePrediction` (P-QUANTILE).
     - Per-horizon `qhat` as `12_quantile_forecaster.py:145-147`.
     - `.predict(...) -> (lo, hi)`.
   - **`fit_risk_control(loss_table, lambdas, *, alpha, bound=1.0) -> RiskControlFit`.**
     - λ̂ = the smallest λ with (n/(n+1))·R̂(λ) + B/(n+1) ≤ α (`15_conformal.py:117-121`). The official `get_lhat` gives the same λ̂ on the reversed grid (0.755 = 0.755; 0.779 = 0.779 above).
     - Refuse: `lambdas` not ascending; losses outside [0, B]; any row not non-increasing in λ (CRC's assumption), naming the first row.
   - **`choice_set(result: ChoiceResult, predictor) -> tuple[str, ...]`.** Requires `predictor.input_field == "probabilities"`, matching `decide()`'s raw-only contract.
   - **Tests.** New `tests/test_conformal.py`:
     - coverage within [1−α, 1−α+1/(n+1)] averaged over 300 seeded re-splits (as `15_conformal.out` line 8);
     - the `get_lhat` equivalence;
     - JSON round trip and id stability;
     - every refusal.
   - **Docs.** A new `docs/concepts.md` section "Conformal prediction (`nnx.conformal`)" next to §18 (`:2508`). Remove "Conformal guarantees" from calibration's out-of-scope line (`:2597`) and point to it.
2. **P-CONFORMAL abstention (S): `src/nnx/abstention.py`.**
   - **Add `"set_size"` to `POLICY_KINDS` (`:119`).**
     - It accepts when |set| ≤ `threshold` (an integer ≥ 1) and decides the argmax.
     - It requires a new optional field `conformal_id` (validated like `calibrator_id`, `:191-209`) and a `ConformalSets` input to `apply`.
     - Measured need: 452 / 2000 rows differ between "non-empty" and "singleton".
   - **`ThresholdSelection.basis` (`:1198`, refusal `:1219-1220`) also accepts `"conformal_risk_control"`.**
     - `select_threshold(..., basis="conformal_risk_control", risk="joint" | "selective")` calls `fit_risk_control` on the loss 1{accepted ∧ wrong}.
     - It stores `alpha`, `n` and `bound`, and documents the guarantee: E[P(accepted ∧ wrong)] ≤ α, marginal over calibration draws.
     - `"empirical"` stays the default and unchanged.
     - Refuse `risk="selective"` with this basis: selective risk is a ratio and is not monotone in λ.
   - **Tests.** `tests/test_abstention.py`.
   - **Docs.** `docs/concepts.md` §19 (`:2607`).
3. **P-CONFORMAL decisions (S).**
   - `decide()` (`src/nnx/abstention.py:1451`) accepts a `set_size` policy for `ChoiceResult`s through `choice_set`.
   - Optional keyword `calibrator: Optional[TemperatureCalibrator] = None`, so a calibrated policy can be applied to a provider's raw distribution. Today it must read `"probabilities"` (`:1456, 1476`).
   - **Tests.** `tests/test_decision_schema.py` and `tests/test_abstention.py`.
   - **Docs.** `docs/decisions.md`.
4. **P-SPLIT-ROLES (S): `src/nnx/data_splits.py`.**
   - `plan_split(..., validation_roles: Optional[Mapping[str, float]] = None)` partitions the validation role into named sub-roles, stratified like the parent.
   - `SplitManifest.split_id(role) -> str` = `f"{role}@{digest[7:19]}"` (the convention hand-rolled at `15_conformal.py:40`).
   - Refuse sub-role names equal to `train` / `validation` / `test`, proportions that do not sum to 1, and empty sub-roles.
   - `fit_temperature`, `fit_conformal_sets` and `select_threshold` gain an optional `manifest=`. When given, they verify that the named splits' sample ids are disjoint and record `"disjointness": "verified"`.
   - Calibration's loader must accept that value: today it refuses anything but `"unverified"` (`src/nnx/calibration.py:840`). This needs a format note or `nnx.calibration/2`.
   - **Tests.** `tests/test_data_splits.py` and `tests/test_calibration.py`.
   - **Docs.** `docs/concepts.md` §13.3 (`:1894`).

**(e) Grade**
- Split CP / APS / RAPS / Mondrian / CRC / CQR as post-hoc NumPy on NNx predictions: **B**. They work and integrate with calibration, abstention and decisions, but the artifact, the guarantee basis, set-size abstention and split roles are hand-rolled.
- With P-CONFORMAL: **A**.

### Gaps
- One dataset (6 imbalanced classes). APS's 65 empty sets come from its randomization at ≈ 1.5 average size, not a bug: coverage stays 0.893.
- On one split, CRC's test joint risk (0.057) exceeds α = 0.05. The guarantee is in expectation, and the 300-re-split mean 0.0493 confirms it.
- Conformal factuality for LLMs (`research_gen.md:128-129`) was not attempted.

## 8. Method 16, TopK SAE with AuxK and a transcoder, on activations captured from an NNx model: is there an NNx capture path?

### Takeaway
A 2-layer NNx `TransformerNN` LM is trained with `CausalLMTask` on a Markov language: val NLL 0.919 against an entropy floor of 0.898. Activations from three named sites are captured with forward hooks (0.232 s CPU for 64,000 tokens × 3 sites). A TopK SAE and a transcoder are then trained through NNx with a two-term objective (MSE + AuxK), with decoder renormalization in `after_update`:
- **SAE:** FVU 0.006 (raw 0.006), L0 8.00, 0/384 dead latents, CE recovered 1.000.
- **Transcoder:** FVU 0.004, CE recovered 0.974.

NNx has two private hook users, neither of which returns activations as data:
- `viz.activation_map` hooks one layer to draw a Plotly figure;
- feature distillation hooks layers inside its step.

**P-CALIB-CAPTURE (M)** adds `nnx.capture`: named capture with streaming reductions, shared with GPTQ/AWQ/Wanda calibration, plus an output-splicing context manager. **P-SAE (M)** adds the SAE / transcoder module, objective and evaluation. Overhead is 0.99× raw.

### Cited Findings
**(a) Research reference**
- Core `cores/sae.py`: `TopKSAE` (:7), `topk_sae_loss` (:25), `normalize_decoder` (:44). SAELens-logic; the transcoder follows Dunefsky et al. 2024 — `research_gen.md:964-1027`.
- Upstream: TopK SAEs (Gao et al., ICLR 2025); SAELens 6.56.6 (MIT), where AuxK uses k_aux = d_in // 2 scaled by min(n_dead / k_aux, 1); circuit-tracer (MIT) — `research_gen.md:131-135`.

**(b) NNx today** (`code/gen_b/16_sae_transcoder.py`)
```python
lm = NNModel(net_params=NNTransformerParams(input_dim=V, output_dim=V, vocab_size=V, n_layers=2, d_model=48, n_heads=4, max_seq_len=T,
                                            hidden_dims=None, dropout_prob=0.0), params=NNModelParams(net=Nets.TRANSFORMER, loss=Losses.CROSS_ENTROPY))
task = CausalLMTask(vocab_size=V, alignment="shift_inputs")
lm.train(params=NNTrainParams(n_epochs=4, ...), objective=task.objective(), eval_step_fn=task.eval_step())

@torch.no_grad()
def capture(model, names, seqs, batch_size=200):       # not in NNx yet (P-CALIB-CAPTURE)
    net, store = model.net, {n: [] for n in names}
    def flat(out):                                      # TransformerNN blocks return (hidden, kv)
        t = out[0] if isinstance(out, tuple) else out
        return t.reshape(-1, t.shape[-1]).clone()
    mods = dict(net.named_modules()); hooks = [mods[n].register_forward_hook(lambda _m, _i, out, n=n: store[n].append(flat(out))) for n in names]
    was = net.training; net.eval()
    try:
        for i in range(0, len(seqs), batch_size): net(seqs[i:i + batch_size])
    finally:
        for h in hooks: h.remove()
        net.train(was)
    return {n: torch.cat(v) for n, v in store.items()}

class TopKSAEObjective(Objective):                     # not in NNx yet (P-SAE)
    def __call__(self, ctx):
        batch = ctx.batch; x_in, x_t = (batch[0], batch[1]) if len(batch) == 2 else (batch[0], batch[0])
        sse, aux = topk_sae_terms(ctx.model.net, x_in, x_t, self.dead_after)
        n = x_in.shape[0]
        return ObjectiveResult(terms=[LossTerm("mse", sse, denominator=n), LossTerm("auxk", aux, denominator=n, weight=self.aux_coef)])
    @torch.no_grad()
    def after_update(self, events):                     # once per committed update
        self.sae.W_dec.div_(self.sae.W_dec.norm(dim=1, keepdim=True).clamp_min(1e-8))
```
- Sites are `"blocks.0"` (residual stream), and `"blocks.1.norm2"` → `"blocks.1.ffn"` (transcoder input → MLP output) — `16_sae_transcoder.py:63`.
- Dead-latent counters live in a module buffer, so they are checkpointed with the weights (`:79`).
- Splicing for the CE-recovered metric uses ad-hoc forward hooks (`:139-155`).

Output (`code/gen_b/16_sae_transcoder.out`):
```
[LM/NNx] val NLL=0.919 (Markov entropy floor 0.898) ppl=2.51
[capture] blocks.0: (64000, 48), blocks.1.norm2: (64000, 48), blocks.1.ffn: (64000, 48) in 0.34s CPU
[SAE  @blocks.0/NNx] val FVU epoch1=0.044 last=0.006; L0=8.00; dead latents=0/384; LM CE clean=0.919 spliced=0.917 ablated=4.480 -> CE recovered=1.000
[TC   @blocks.1.mlp/NNx] val FVU epoch1=0.048 last=0.004; L0=7.98; dead latents=0/384; LM CE clean=0.919 spliced=0.920 ablated=0.962 -> CE recovered=0.974
[SAE interpretability] 316 alive latents; mean token purity=0.757; latents with purity > 0.9: 139; distinct top tokens covered=32/32
[SAE/raw ref] val FVU=0.006; dead=0
[bench SAE 48->384 k8 b512] NNx objective: 4.23 ms/step marginal, 59 ms fixed per train() | raw loop: 4.26 ms/step | ratio 0.99x | amortized over 60 steps: NNx 5.20 vs raw 4.23 ms/step
[bench capture] 3 hooked sites over 64000 tokens: 0.232s CPU (3.6 us/token)
```

**What NNx has for capture today**
- **`viz.activation_map(model, x, layer_name, ...)`.**
  - It resolves the name against `named_modules()` and refuses an unknown one, listing candidates — `src/nnx/viz/activation.py:103-115`.
  - It hooks one layer and takes the first tensor of a tuple or mapping output — `:118-133`.
  - It runs one input in eval mode under no_grad and restores training modes — `:145-154`.
  - It returns a Plotly figure, never the tensor — `:165`. Plotly is the optional `plots` extra (`pyproject.toml:110`).
- **`feature_kd_train_step_factory`** hooks teacher/student layer pairs per step to compute a distillation loss — `src/nnx/paradigms/distillation.py:224, 325-350`.
- **Linear selection by glob** exists for pruning: `_patterns` / `_matched_linears` — `src/nnx/prune/_select.py:13-36`. `quantize/` has `quantize_int8` and QAT only — `src/nnx/quantize/ptq.py:44`, `src/nnx/quantize/qat.py:193-250`. There is no calibration-data capture for GPTQ / AWQ.
- **Objectives.** `after_update(events)` runs once per committed update — `src/nnx/objectives.py:234`. `CausalLMTask.objective()` / `.eval_step()` — `src/nnx/lm_tasks.py:160, 508-511`.
- **Module names in `TransformerNN`.** `blocks.N.norm1`, `.attn` (`w_qkv`, `w_o`, `rope`), `.norm2`, `.ffn` (`w1`, `w2`, `w3`), `norm_out`, `lm_head`. Blocks return `(hidden, kv)` tuples — `scratchpad/research/map/gen_b/probe1.py` output and `16_sae_transcoder.py:49-51`.

**(d) Efficiency**
- SAE training: 0.99× raw, 59 ms fixed.
- Capture: 3.6 µs/token for 3 sites (0.232 s for 64,000 tokens, best of 5).
- LOC: the core is 53 (39 + 14). The NNx-today part is 139 lines: 29 core-shared, 110 glue and evaluation (LM, capture, splice metrics, purity), of which 44 replace loops.

### Inferences
**(c) PROPOSED** (P-CALIB-CAPTURE + P-SAE)
```python
# PROPOSED -- not in NNx at 5235014f
from nnx.capture import capture_activations, replace_output
from nnx.interp import TopKSAE, sae_objective, sae_eval_step, spliced_ce
loader = DataLoader(TensorDataset(seq_tr), batch_size=200)
acts = capture_activations(lm, ["blocks.0", "blocks.1.norm2", "blocks.1.ffn"], loader,
                           output_index=0, flatten="tokens", dtype=torch.float32, device="cpu")    # -> ActivationSet
sae = NNModel(module=TopKSAE(d_in=48, d_sae=384, k=8), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))
sae.train(params=NNTrainParams(n_epochs=8, train_loader=acts.loader("blocks.0", batch_size=512, shuffle=True, seed=0),
                               val_loader=[None], optim=adam),
          objective=sae_objective(aux_coef=1 / 32, dead_after=200), eval_step_fn=sae_eval_step(acts_va["blocks.0"]))
tc = NNModel(module=TopKSAE(48, 384, k=8, d_out=48), ...)            # transcoder: acts.loader(("blocks.1.norm2", "blocks.1.ffn"), ...)
report = spliced_ce(lm, "blocks.0", sae.net, val_loader, ablation="mean", output_index=0)   # clean / spliced / ablated / recovered

# the same capture, reduced on the fly, is GPTQ/AWQ/Wanda calibration:
stats = capture_activations(lm, "blocks.*.ffn.w*", calib_loader, inputs=True, reduce="gram")        # per-Linear X^T X, no rows kept
```

**Change list**
1. **P-CALIB-CAPTURE (M): new `src/nnx/capture.py`.**
   - **Signature:** `capture_activations(model: NNModel | nn.Module, names: str | Sequence[str], loader: Iterable, *, inputs: bool = False, output_index: Optional[int] = None, flatten: Literal["none", "tokens"] = "tokens", reduce: Optional[Literal["gram", "abs_mean", "sq_norm"] | Callable] = None, dtype: Optional[torch.dtype] = None, device: str | torch.device = "cpu", max_rows: Optional[int] = None, to_disk: Optional[str] = None) -> ActivationSet`.
   - **Name resolution.**
     - Names are exact module paths or fnmatch globs, resolved as `src/nnx/prune/_select.py:13-36` does (not only for Linear layers).
     - An unknown name or a glob that matches nothing is refused, listing candidates as `src/nnx/viz/activation.py:103-115`.
   - **Hooks.**
     - Forward hooks, or forward pre-hooks when `inputs=True` (GPTQ / AWQ / Wanda need layer inputs).
     - A tuple or mapping output without `output_index` is refused. `activation_map` silently takes `out[0]` (`src/nnx/viz/activation.py:124-125`); capture must not guess.
   - **Running the model.**
     - Batches go through the model's own unpacking: `net.unpack_batch` or the batch adapter, `src/nnx/nn/nn_model.py:6512-6521`.
     - Eval mode under no_grad, restoring training modes as `src/nnx/viz/activation.py:145-151`.
     - Hooks are removed in `finally`.
   - **Output handling.**
     - Each capture is moved to `device` / `dtype`, and leading axes are flattened to rows when `flatten="tokens"`.
     - Capture stops after `max_rows`.
     - `reduce` accumulates streaming statistics (Σ XᵀX with a row count; per-channel mean |x|; per-channel Σ x²) instead of keeping rows.
     - `to_disk` writes shards instead of holding them in memory.
   - **`ActivationSet`:** `name → Tensor (rows, d)` or the reduced statistics; `.loader(name | (in_name, out_name), batch_size, *, shuffle=False, seed=None)`; row provenance (batch index, position).
   - **`replace_output(model, name, fn, *, output_index=None)`** is a context manager hook returning `fn(output)`, removed on exit even after an exception.
   - **Optional refactor.** `activation_map` and feature KD use the shared hook helper.
   - **Tests.** New `tests/test_capture.py`:
     - `TransformerNN` sites (tuple refusal without `output_index`);
     - training modes restored;
     - hooks removed after an exception;
     - `max_rows`;
     - `inputs=True` equals a manual pre-hook;
     - `reduce="gram"` equals XᵀX of the captured rows;
     - `replace_output` changes the loss and is removed on exit.
   - **Docs.** A new `docs/concepts.md` section "Capturing activations", cross-linked from §15-ish pruning/quantization pages and `docs/api.md`.
2. **P-SAE (M): new `src/nnx/interp/__init__.py` and `src/nnx/interp/sae.py`.**
   - **`TopKSAE(d_in, d_sae, k, *, d_out=None, init="tied")`.**
     - It is a transcoder when `d_out` is given.
     - It keeps a `steps_since_fired` buffer.
     - Refuse `k > d_sae` and a batch width ≠ `d_in`.
   - **`sae_objective(*, aux_coef=1/32, dead_after=1000, k_aux=None, normalize_decoder=True) -> Objective`.**
     - Terms `mse` + `auxk` as `16_sae_transcoder.py:88-114`. AuxK targets the detached residual with k_aux = min(d // 2, n_dead), scaled by min(n_dead / (d // 2), 1).
     - Decoder rows are renormalized in `after_update`.
     - Batches are `(x,)` or `(x_in, x_target)`.
   - **`sae_eval_step(x_val, x_target=None)`** gives a record with `fvu`, `l0` and `dead`.
   - **`spliced_ce(model, name, sae, loader, *, ablation="mean" | "zero", output_index=None)`** returns clean / spliced / ablated CE and CE recovered = (ablated − spliced) / (ablated − clean).
   - **Tests.** New `tests/test_interp_sae.py`:
     - the loss equals `cores/sae.py:25` on fixed data;
     - AuxK is non-zero only with dead latents;
     - decoder rows have unit norm after each committed update, once per update under `accumulate_grad(2)`;
     - dead counters survive a resume.
   - **Docs.** A new `docs/concepts.md` section "Sparse dictionaries (`nnx.interp`)".

**(e) Grade**
- SAE / transcoder training on captured activations: **A** (module + objective, parity 0.006 = 0.006).
- Capture and splice: **B** (raw hooks today; `activation_map` only plots).

### Gaps
- The transcoder's CE-recovered (0.974) rests on a small clean-vs-ablated gap (0.919 vs 0.962): zeroing this toy LM's second MLP barely hurts it. Treat 0.974 as a weak test.
- The SAE's spliced CE (0.917) is below clean (0.919), so CE recovered prints 1.000.
- No GPTQ / AWQ run was made, so the `reduce=` statistics are specified from those methods' needs, not measured.

## 9. Efficiency: where does NNx's overhead come from, and what would remove it?

### Takeaway
Three sources explain every gap between NNx and the raw loops:
1. **Per-batch sklearn metrics in the default categorical step: the big one.** 2.3× on GPS and 11.8–13.4× on a tiny MLP. Using NNx's own bounded confusion-count accumulator cuts the tiny MLP's step from 5.68 to 1.26 ms (4.5× faster). **P-FAST-RECORD (S).**
2. **Fixed per-`train()` checkpoint cost.** 51–114 ms for small models, 221–575 ms for the CRL agent. It scales with tensor count, and every checkpoint writes its training-state sidecar twice. `save_phase_checkpoints=False` already cuts a 4-step depth-64 run from 1.35 s to 0.89 s. **P-CKPT-ALIAS (S)** removes the duplicate write.
3. **The objective path's small per-step host work:** one host sync per `LossTerm` plus one per device for the gradient finiteness check. It costs 0.98–1.39× on CPU.

No GPU was available. The GPU notes below are code-level inferences.

### Cited Findings
**Per-step and fixed costs (final `.out` files)**

| Method | Bench | NNx path | NNx ms/step | raw ms/step | ratio (earlier run) | NNx fixed / `train()` |
|---|---|---|---|---|---|---|
| 10 GPS | b16 | default categorical step | 13.34 | 5.78 | 2.31× | 68 ms |
| 10 GPS | b16 | objective | 6.25 | 5.78 | 1.08× | 88 ms |
| 10 EGNN | b32 | default regression step | 5.07 | 4.48 | 1.13× | 74 ms |
| 11 FNO | 32×32 b16 | objective | 29.68 | 28.28 | 1.05× (1.10×) | 76 ms |
| 11 PINN | 128 collocation points | objective | 1.49 | 1.43 | 1.05× (1.16×) | 51 ms |
| 12 forecaster | b128 | objective | 2.84 | 2.70 | 1.05× (1.36×, 1.39×) | 82 ms (63, 63) |
| 13 PFN | 16 datasets × 128 rows | objective | 107.62 | 109.59 | 0.98× (1.01×) | 114 ms |
| 14 CRL depth 16 | b256 | Trainer, objective, 2 optimizers | 22.49 | 21.14 | 1.06× (1.06×) | 221 ms |
| 14 CRL depth 64 | b256 | Trainer, objective, 2 optimizers | 102.07 | 80.19 | 1.27× (1.16×) | 575 ms |
| 15 MLP classifier | b64 | default categorical step | 5.68 | 0.48 | 11.8× (13.4×) | 59 ms |
| 16 SAE 48→384 k8 | b512 | objective | 4.23 | 4.26 | 0.99× | 59 ms |

**Source 1: per-batch sklearn records**
- The default step builds `adapter.accumulator(keep_arrays=bool(ctx.extra_metrics))` (unbounded) for every batch, then `result()` — `src/nnx/nn/nn_model.py:3361-3367`.
- For categorical tasks that means a `.cpu().numpy()` copy (`src/nnx/tasks.py:637`) and `NNEvaluationDataPoint.of` → sklearn `f1_score` / `recall_score` / `precision_score` (`src/nnx/tasks.py:640-645`; `src/nnx/nn/params/nn_evaluation_data_point.py:170-173`).
- The bounded `_CategoricalCounts` produces "the same accuracy and macro f1 / recall / precision" from confusion counts — `src/nnx/tasks.py:657-680`.
- Measured with a runtime patch that makes `_CategoricalAdapter.accumulator` bounded when no `extra_metrics` are given (`scratchpad/research/map/gen_b/prof_fix.py mlp`): `[mlp b64 default step] sklearn per-batch record: 5.68 ms/step (fixed 50 ms) | bounded confusion counts: 1.26 ms/step (fixed 53 ms)`.
- Profile of GPS (`prof10.py`): the sklearn record was ≈ 56% of `default_train_step` time.

**Source 2: fixed per-`train()` checkpoint cost**
- A cold one-step, depth-64 CRL `Trainer` run profile (`prof14.py`; 689,893 parameters, 658 tensors) showed:
  - `_pickle.Pickler.dump`: 12 calls, 1.261 s cumulative;
  - `torch/serialization.py persistent_id`: 415,380 calls;
  - `nnx/nn/params/nn_checkpoint.py:291(write)`: 92,568 calls;
  - `_objective_microbatch`: 0.121 s.
- The same cold run also paid one-time lazy imports (torch.distributed FSDP `_flat_param` 1.107 s, `torch._dynamo` 0.578 s). These are per-process, and min-of-5 excludes them.
- Every checkpoint save writes the training state twice: once to the generation sidecar and once more to "the legacy alias" `.opt.pt` (`src/nnx/nn/params/nn_checkpoint.py:861-872`). Measured in a depth-64 run directory: `best.pt.opt.pt` and `best.pt.opt.<generation>.pt` are separate inodes (link count 1) with identical 6,105,568-byte contents. The same holds for `first` and `last`; the run directory is 44 MB.
- `save_phase_checkpoints` (default `True`) adds FIRST + Q1–Q3 to LAST + BEST — `src/nnx/nn/params/nn_train_params.py:251-255`. Measured with `prof_fix.py crl` (min of 5, 4 steps):
  - `True`: t(4) = 1073 + 4 × 69.5 ≈ 1.35 s;
  - `False`: 526 + 4 × 90.1 ≈ 0.89 s.
  - The marginal split between the two is noisy; t(4) is the direct measurement.

**Source 3: host syncs on the objective path**
- One `float(numerator)` per `LossTerm`, cached — `src/nnx/objectives.py:140-143`, `src/nnx/_update_engine.py:217-218`.
- One `bool(isfinite(stack(norms)))` per device over the gradients — `src/nnx/_update_engine.py:530-538`.
- `check_graph_batch` adds about 7 host reads per graph batch (`.tolist()`, `int()`, `bool()`) — `src/nnx/graph_tasks.py:274-293`.

**LOC (code lines; no blanks, comments or docstrings; `scratchpad/research/map/gen_b/loc.py`)**

| Script | Core total (defs + demo) | NNx-today part | of which core-shared | glue + evaluation | loop replacement |
|---|---|---|---|---|---|
| 10 GPS + EGNN | 48 (34 + 14) | 125 | 48 | 77 | 7 |
| 11 FNO + PINN | 51 (39 + 12) | 129 | 29 | 100 | 45 |
| 12 forecaster | 53 (42 + 11) | 112 | 38 | 74 | 23 |
| 13 PFN | 34 (26 + 8) | 81 | 17 | 64 | 23 |
| 14 CRL | 40 (29 + 11) | 99 | 22 | 77 | 27 |
| 15 conformal | 46 (28 + 18) | 151 | 14 | 137 | 5 |
| 16 SAE + transcoder | 53 (39 + 14) | 139 | 29 | 110 | 44 |

"Glue + evaluation" includes checks the cores do not perform: baselines, invariance, validity studies, comparison, interpretability.

### Inferences
**P-FAST-RECORD (S).**
- `src/nnx/nn/nn_model.py:3363`: use `adapter.accumulator(keep_arrays=False, bounded=True)` when `ctx.extra_metrics` is empty and the adapter supports bounded counts (`_bounded_task_accumulator`, `:3500-3510`).
- Keep the sklearn path when `extra_metrics` are given.
- **Tests.**
  - `tests/test_task_adapters.py`: the bounded and unbounded per-batch records are equal (accuracy, macro f1 / recall / precision) on random batches, including absent classes.
  - `tests/test_objective_engine.py`: the default-step record is unchanged.
- **Expected effect** (measured by patch): tiny MLP 5.68 → 1.26 ms/step. GPS should drop toward its objective-path 6.25 ms.

**P-CKPT-ALIAS (S).**
- `src/nnx/nn/params/nn_checkpoint.py:871-872`: write the legacy alias `.opt.pt` with `os.link` to the generation sidecar, falling back to a copy only where hard links fail. Alternatively, make the alias opt-in through a setting.
- Keep `load_training_state` reading the generation sidecar, as it does now (`:953-975`).
- Consider `save_phase_checkpoints=False` as the default for `n_epochs == 1`.
- **Tests.** `tests/test_component_resume.py` and the checkpoint tests: the alias has identical bytes, and resume reads the generation file.

**GPU notes (code-level; not measured).**
- Each forced host sync above stalls the CUDA stream once per step: 2 for one-term objectives, 3 for CRL and SAE (two terms).
- The default categorical step also copies outputs to the host and runs sklearn each batch. P-FAST-RECORD removes the sklearn part, but not the argmax copy (`src/nnx/tasks.py:670`).
- `check_graph_batch`'s ≈ 7 reads per batch matter for many small graph batches. A "validate the first batch only" option on `GraphClassifier` belongs in P-GRAPH-ENC's follow-up.
- Objectives that draw on a CPU generator (PINN; DiffusionObjective by design, `src/nnx/diffusion/objective.py:27-30`) pay one host-to-device copy per microbatch.

### Gaps
- No CUDA timing.
- The two-run noise on depth 64 (1.16× vs 1.27×) means its ratio is only known to about ±0.1.
- P-CKPT-ALIAS's saving was not measured separately from `save_phase_checkpoints`.

## 10. What exact NNx changes are needed, how big is each, and how does each method grade?

### Takeaway
Ten proposals cover every `# not in NNx yet` marker in the seven scripts.

**Already-named proposals:**
- P-GRAPH-ENC (M)
- P-QUANTILE (M)
- P-CONFORMAL (core M + abstention S + decisions S)
- P-CALIB-CAPTURE (M)
- P-SAE (M)
- P-FM-ADAPTERS (M)

**New ones:**
- P-OPERATOR (M)
- P-SAMPLED-OBJ (S)
- P-RESMLP (S)
- P-CRL-OBJ (S)
- P-SPLIT-ROLES (S)
- P-FAST-RECORD (S)
- P-CKPT-ALIAS (S)

**Shared with the sibling notes:** P-TRAINER-EVAL (S).

The smallest high-value set is:
1. P-FAST-RECORD (S): every default categorical step, up to 4.5× faster.
2. P-CONFORMAL (M + S + S): reliability, with a natural fit to calibration, abstention and decisions.
3. P-CALIB-CAPTURE (M): shared with GPTQ / AWQ / Wanda.
4. P-QUANTILE (M).
5. P-GRAPH-ENC (M).

### Cited Findings
**Fit grades (this session's runs)**

| # | Method | Train today | Eval / serve / registry today | NNx vs raw result | Step ratio | Evidence |
|---|---|---|---|---|---|---|
| 10 | GraphGPS | A (custom module + batch contract) | C (`GraphCollection` / registry cannot carry `edge_attr` / PE) | 0.938 vs 0.922 test accuracy | 2.31× default; 1.08× objective | `code/gen_b/10_graph_gps_egnn.out` |
| 10 | EGNN | A | C (no graph regression in `GraphCollection`) | MAE 0.0756; invariance 1.9e-6 | 1.13× | same |
| 11 | FNO | A | C for registry / reload (no operator net) | rel-L2 0.0060 vs 0.0049 | 1.05× | `code/gen_b/11_fno_pinn.out` |
| 11 | PINN | A (objective + component RNG) | A | max error 0.0044 vs 0.0101 | 1.05× | same |
| 12 | Quantile forecaster | A | B (`predict()` argmax over quantiles; `eval_step_fn` needed) | identical (WQL 0.0313) | 1.05–1.39× | `code/gen_b/12_quantile_forecaster.out` |
| 12 | Pretrained TSFM as baseline | — | B (callable contract + `nnx.comparison` work; no adapter) | seasonal-naive stand-in | — | same |
| 13 | PFN | A | A (`PredictionResult` + calibration metrics) | in-context accuracy 0.916 vs 0.919 | 0.98× | `code/gen_b/13_pfn_tabular.out` |
| 13 | TabPFN / TabICL baseline | — | B (hand adapter) | `LogisticRegression` stand-in | — | same |
| 14 | Deep CRL (depth 16) | A (Trainer, 2 scoped optimizers) | B (no Trainer `eval_step_fn`); D for online environment loop (out of scope) | identical (6.993; 0.995) | 1.06× (depth 64: 1.16–1.27×) | `code/gen_b/14_deep_crl.out` |
| 15 | Conformal (LAC / APS / RAPS / Mondrian / CRC / CQR) | n/a (post-hoc) | B (works on NNx artifacts; conformal artifact, basis, set-size policy hand-rolled) | coverage 0.901; CRC 0.0493 mean | post-hoc < 1 ms | `code/gen_b/15_conformal.out` |
| 16 | TopK SAE + transcoder | A | B (capture / splice via raw hooks) | FVU 0.006 = 0.006 | 0.99× | `code/gen_b/16_sae_transcoder.out` |

**What stays raw PyTorch after all proposals** (`# not in NNx yet` markers, by design):
- the GPS / EGNN layer maths when not registered;
- each method's own wiring (CRL agent, PFN module, Chronos forecaster's instance-norm loss);
- the RL environment;
- the PFN prior.

Each of these is the method itself, not infrastructure.

### Inferences
**Consolidated change list, by size** (details are in each method's section)

| Proposal | Size | Files (`src/nnx/...`) | Unblocks | Section |
|---|---|---|---|---|
| P-FAST-RECORD | S | `nn/nn_model.py:3363` | default-step speed for all categorical tasks (10, 15) | §9 |
| P-CKPT-ALIAS | S | `nn/params/nn_checkpoint.py:871-872` | fixed cost, disk (all) | §9 |
| P-SAMPLED-OBJ | S | `objectives.py`, `diffusion/objective.py` | PINN and any self-sampling objective; `ctx.device` | §3 |
| P-RESMLP | S | new `nn/net/res_mlp_nn.py`, `nn/enum/nets.py` | 14 | §6 |
| P-CRL-OBJ | S | `paradigms/contrastive.py` | 14 | §6 |
| P-TRAINER-EVAL | S | `trainer/trainer.py:317-327`, `nn/nn_model.py:1794` | 14 (and sibling Core 14) | §6 |
| P-SPLIT-ROLES | S | `data_splits.py`, `calibration.py:840` | 15 split hygiene, verified disjointness | §7 |
| P-CONFORMAL abstention + decisions | S + S | `abstention.py:119, 1198, 1219-1220, 1451-1476` | 15 | §7 |
| P-CONFORMAL core | M | new `conformal.py` | 15, and CQR for 12 | §7 |
| P-QUANTILE | M | `tasks.py:87`, `nn/enum/losses.py`, new `losses.py`, `prediction.py`, `nn/nn_model.py:6197-6210` | 12, 15 (CQR head) | §4 |
| P-GRAPH-ENC | M | `graph_tasks.py:71, 106-196, 335-458, 469`, `link_tasks.py:723-727, 763-814` | 10 | §2 |
| P-OPERATOR | M | new `nn/net/fno_nn.py`, `nn/params/nn_fno_params.py`, `nn/enum/nets.py`, `nn/enum/losses.py`, `tasks.py` | 11 | §3 |
| P-CALIB-CAPTURE | M | new `capture.py` | 16, GPTQ / AWQ / Wanda calibration | §8 |
| P-SAE | M | new `interp/sae.py` | 16 | §8 |
| P-FM-ADAPTERS | M | new `baselines/` (`tabular.py`, `forecasting.py`), `_optional.py:25-40`, `pyproject.toml:103-111` | 12, 13 baselines; licence gating | §4, §5 |

**Ordering advice.**
- P-QUANTILE before P-CONFORMAL's CQR (it consumes `QuantilePrediction`).
- P-SPLIT-ROLES before or with P-CONFORMAL (split ids).
- P-CALIB-CAPTURE before P-SAE, and before any GPTQ / AWQ ticket.

### Gaps
- The proposal sizes are estimates from the surface each touches, not implementation trials.
- No proposal was prototyped inside NNx: the checkout was read-only. P-FAST-RECORD's effect is the one exception; it was measured with a runtime patch.
