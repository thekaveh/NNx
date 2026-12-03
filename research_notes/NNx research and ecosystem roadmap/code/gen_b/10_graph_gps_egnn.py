"""Method 10 -- GraphGPS (PyG GPSConv + RWSE) and EGNN, end to end in NNx @ 5235014f.

Replaces research core research/genrep/cores/graph.py (GPS + EGNNLayer + raw loops).
Toy tasks:
  (a) GPS graph classification: one 2k-cycle vs two disjoint k-cycles (1-WL-indistinguishable with
      constant node features; random-walk structural encodings (RWSE) separate them).
  (b) EGNN graph regression: E(3)-invariant spring energy of random 3-D point clouds.
Run: PYTHONPATH=<nnx>/src python 10_graph_gps_egnn.py   (from a scratch cwd: NNx writes ./runs/)
"""
import contextlib, io, math, time, warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader as PyGLoader
from torch_geometric.nn import GPSConv, GINEConv
from torch_geometric.transforms import AddRandomWalkPE
from nnx import (NNModel, NNModelParams, NNTrainParams, NNOptimParams, Losses, TaskSpec, MonitorSpec, set_seed,
                 Objective, ObjectiveResult, LossTerm)
from nnx.graph_tasks import GraphCollection, GraphPool, check_graph_batch, graph_classifier_spec

def quiet(fn, *a, **k):                       # NNx prints a config table per train(); keep the .out readable
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)

# ============================ data (shared by NNx and the raw reference) ============================
WALK = 12
def cycle(n, offset=0):
    s = torch.arange(n) + offset; d = (torch.arange(n) + 1) % n + offset
    return torch.cat([torch.stack([s, d]), torch.stack([d, s])], 1)

def make_cycle_graphs(n_graphs, seed):
    g = torch.Generator().manual_seed(seed); out = []
    for i in range(n_graphs):
        k = int(torch.randint(3, 7, (1,), generator=g)); label = i % 2          # 0: one 2k-cycle, 1: two k-cycles
        ei = cycle(2 * k) if label == 0 else torch.cat([cycle(k), cycle(k, k)], 1)
        d = Data(x=torch.ones(2 * k, 1), edge_index=ei, edge_attr=torch.randn(ei.shape[1], 3, generator=g),
                 y=torch.tensor([label]), graph_id=torch.tensor([10_000 + seed * 1000 + i]), num_nodes=2 * k)
        out.append(AddRandomWalkPE(walk_length=WALK, attr_name="rwse")(d))
    return out

def make_point_clouds(n_graphs, seed):
    g = torch.Generator().manual_seed(seed); out = []
    for i in range(n_graphs):
        n = int(torch.randint(4, 9, (1,), generator=g)); pos = 0.8 * torch.randn(n, 3, generator=g)
        src, dst = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij"); keep = src != dst
        ei = torch.stack([src[keep], dst[keep]])
        r = torch.cdist(pos, pos); iu = torch.triu_indices(n, n, 1)
        energy = (r[iu[0], iu[1]] - 1.0).pow(2).sum() / n                       # E(3)-invariant target
        out.append(Data(x=torch.ones(n, 1), pos=pos, edge_index=ei, y=energy.view(1),
                        graph_id=torch.tensor([20_000 + seed * 1000 + i]), num_nodes=n))
    return out

# ============================ models (custom torch modules: not in NNx yet) ============================
class GPSNet(nn.Module):
    """# not in NNx yet: graph_tasks encoders get only (x, edge_index) (graph_tasks.py:368) and the registry
    knows graph_conv/graph_sage/graph_att only (graph_tasks.py:71); GPS needs batch, edge_attr and a PE."""
    def __init__(self, in_dim=1, edge_dim=3, hidden=32, pe_dim=8, layers=2, heads=4, n_cls=2):
        super().__init__()
        self.node = nn.Linear(in_dim, hidden - pe_dim)
        self.pe = nn.Sequential(nn.BatchNorm1d(WALK), nn.Linear(WALK, pe_dim))
        self.edge = nn.Linear(edge_dim, hidden)
        mlp = lambda: nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.convs = nn.ModuleList(GPSConv(hidden, GINEConv(mlp()), heads=heads, attn_type="multihead") for _ in range(layers))
        self.pool = GraphPool("sum")                                   # NNx's own graph-local pool
        self.head = nn.Linear(hidden, n_cls)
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

class EGNNLayer(nn.Module):                                            # paper eqs. 3-6 (same as the core)
    def __init__(self, d, m=32):
        super().__init__()
        self.phi_e = nn.Sequential(nn.Linear(2 * d + 1, m), nn.SiLU(), nn.Linear(m, m), nn.SiLU())
        self.phi_x = nn.Sequential(nn.Linear(m, m), nn.SiLU(), nn.Linear(m, 1))
        self.phi_h = nn.Sequential(nn.Linear(d + m, m), nn.SiLU(), nn.Linear(m, d))
    def forward(self, h, pos, edge_index):
        src, dst = edge_index; rel = pos[dst] - pos[src]
        m_ij = self.phi_e(torch.cat([h[dst], h[src], rel.pow(2).sum(-1, keepdim=True)], -1))
        deg = torch.zeros(h.shape[0], 1).index_add_(0, dst, torch.ones(dst.shape[0], 1)).clamp_min(1)
        pos = pos + torch.zeros_like(pos).index_add_(0, dst, rel * self.phi_x(m_ij)) / deg
        m_i = torch.zeros(h.shape[0], m_ij.shape[1]).index_add_(0, dst, m_ij)
        return h + self.phi_h(torch.cat([h, m_i], -1)), pos

class EGNNRegressor(nn.Module):
    """# not in NNx yet: no equivariant encoder, no node positions in graph batches, and GraphCollection
    targets are integer classes only (graph_tasks.py:98-103), so graph regression needs a custom module."""
    def __init__(self, d=16, layers=3):
        super().__init__()
        self.emb = nn.Linear(1, d); self.layers = nn.ModuleList(EGNNLayer(d) for _ in range(layers))
        self.pool = GraphPool("mean"); self.head = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 1))
    def forward(self, x, pos, edge_index, batch, ptr):
        h = self.emb(x)
        for layer in self.layers:
            h, pos = layer(h, pos, edge_index)
        return self.head(self.pool(h, batch, int(ptr.shape[0]) - 1))
    def unpack_batch(self, b):
        x, ei, vec, ptr = check_graph_batch(b)
        return (x, b.pos, ei, vec, ptr), b.y.view(-1)
    def sample_ids(self, b):
        return b.graph_id

# ============================ NNx today: end to end ============================
set_seed(0)
tr_g, va_g, te_g = make_cycle_graphs(192, 1), make_cycle_graphs(64, 2), make_cycle_graphs(64, 3)
LABELS = ("one_cycle", "two_cycles")
gps = NNModel(module=GPSNet(), params=NNModelParams(loss=Losses.CROSS_ENTROPY, task=TaskSpec.categorical(2, labels=LABELS)))
opt = NNOptimParams.builder().adamw(max_lr=3e-3, weight_decay=1e-4).grad_clip(1.0).build()
run = quiet(gps.train, params=NNTrainParams(n_epochs=30, seed=0, overwrite_existing=True, optim=opt,
                                           train_loader=PyGLoader(tr_g, batch_size=16, shuffle=True),
                                           val_loader=PyGLoader(va_g, batch_size=32)))
te = gps.evaluate(PyGLoader(te_g, batch_size=32))
pp = gps.predict_proba(PyGLoader(te_g[:4], batch_size=4))
vals = [i.val_edp.accuracy for i in run.idps if i.val_edp is not None]
print(f"[GPS/NNx] val acc epoch1={vals[0]:.3f} last={vals[-1]:.3f} "
      f"test acc={te.accuracy:.3f} loss={te.loss:.3f}; predict_proba ids={pp.sample_ids.tolist()} decoded={pp.decoded.tolist()}")

# Baseline the registry CAN express today: GraphCollection + graph_classifier_spec (GCN). With constant x it is blind
# to cycle structure; concatenating RWSE into x is the only PE route (edge_attr/pos/rwse are dropped, graph_tasks.py:190-197).
def collection(graphs, with_pe):
    xs = [torch.cat([g.x, g.rwse], 1) if with_pe else g.x for g in graphs]
    return GraphCollection([Data(x=x, edge_index=g.edge_index) for x, g in zip(xs, graphs)],
                           [int(g.graph_id) for g in graphs], targets=[int(g.y) for g in graphs], num_classes=2)
probe = GraphCollection([tr_g[0]], [1], targets=[0])
print(f"[GraphCollection] keys kept from a Data with edge_attr+rwse: {sorted(probe[0].keys())}")
for with_pe in (False, True):
    gc = NNModel(params=NNModelParams(net=graph_classifier_spec(input_dim=1 + WALK * with_pe, num_classes=2, hidden_dims=[32, 32], pool="sum"),
                                      loss=Losses.CROSS_ENTROPY, task=TaskSpec.categorical(2, labels=LABELS)))
    quiet(gc.train, params=NNTrainParams(n_epochs=30, seed=0, overwrite_existing=True, optim=opt,
                                         train_loader=collection(tr_g, with_pe).loader(batch_size=16, shuffle=True, seed=0)))
    print(f"[GCN/NNx registry] x{'+RWSE' if with_pe else ' only'}: test acc={gc.evaluate(collection(te_g, with_pe).loader(batch_size=32)).accuracy:.3f}")

# EGNN regression through NNx's regression task (mse/mae metrics, BEST by val loss)
tr_p, va_p, te_p = make_point_clouds(256, 4), make_point_clouds(64, 5), make_point_clouds(128, 6)
eg = NNModel(module=EGNNRegressor(), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR, task=TaskSpec.regression(1, labels=("energy",))))
run_e = quiet(eg.train, params=NNTrainParams(n_epochs=15, seed=0, overwrite_existing=True,
                                             optim=NNOptimParams.builder().adam(max_lr=3e-3).build(),
                                             train_loader=PyGLoader(tr_p, batch_size=32, shuffle=True),
                                             val_loader=PyGLoader(va_p, batch_size=64), monitor=MonitorSpec("loss")))
ev = eg.evaluate(PyGLoader(te_p, batch_size=64))
ys = torch.cat([g.y for g in te_p]); base_mae = (ys - torch.cat([g.y for g in tr_p]).mean()).abs().mean()
Q, _ = torch.linalg.qr(torch.randn(3, 3)); shift = torch.randn(3)
rot = [Data(**{**{k: g[k] for k in g.keys()}, "pos": g.pos @ Q.T + shift}) for g in te_p]
p0 = torch.as_tensor(eg.predict(PyGLoader(te_p, batch_size=64)).logits); p1 = torch.as_tensor(eg.predict(PyGLoader(rot, batch_size=64)).logits)
vm = [i.val_edp.metrics['mse'] for i in run_e.idps if i.val_edp is not None]
print(f"[EGNN/NNx] val mse epoch1={vm[0]:.4f} last={vm[-1]:.4f}; "
      f"test mae={ev.metrics['mae']:.4f} (predict-mean baseline {base_mae:.4f}); E(3) invariance |dy|max={(p0 - p1).abs().max():.1e}")

# ============================ raw reference loops (cores/graph.py models + plain PyTorch) ============================
def raw_gps_epoch(net, opt_, loader):
    net.train()
    for b in loader:
        loss = F.cross_entropy(net(b.x, b.rwse, b.edge_index, b.edge_attr, b.batch, b.ptr), b.y)
        opt_.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt_.step()
    return float(loss.detach())

def raw_egnn_epoch(net, opt_, loader):
    net.train()
    for b in loader:
        loss = F.mse_loss(net(b.x, b.pos, b.edge_index, b.batch, b.ptr).view(-1), b.y)
        opt_.zero_grad(); loss.backward(); opt_.step()
    return float(loss.detach())

torch.manual_seed(0); ref = GPSNet(); ro = torch.optim.AdamW(ref.parameters(), 3e-3, weight_decay=1e-4)
for _ in range(30): raw_gps_epoch(ref, ro, PyGLoader(tr_g, batch_size=16, shuffle=True))
ref.eval()
with torch.no_grad(): acc = np.mean([float((ref(b.x, b.rwse, b.edge_index, b.edge_attr, b.batch, b.ptr).argmax(-1) == b.y).float().mean()) for b in PyGLoader(te_g, batch_size=64)])
print(f"[GPS/raw ref] test acc={acc:.3f}")

# ============================ efficiency: CPU time per optimizer step (min of 5 repeats) ============================
# One epoch over K1 then K2 pre-collated batches: marginal = (T(K2) - T(K1)) / (K2 - K1) is the pure per-step cost
# (per-run and per-epoch persistence cancel out); fixed = T(K1) - K1 * marginal is the per-run cost of train().
def cpu_min(fn, repeats=5):
    best = float("inf")
    for _ in range(repeats):
        t = time.process_time(); fn(); best = min(best, time.process_time() - t)
    return best

def per_step(make_go, k1, k2):
    t1, t2 = cpu_min(make_go(k1)), cpu_min(make_go(k2)); m = (t2 - t1) / (k2 - k1)
    return m, t1 - k1 * m

class CEObjective(Objective):
    """Same loss as the default step, but returns no per-batch record (no sklearn metrics per batch)."""
    def __call__(self, ctx):
        (inp, y) = ctx.model.net.unpack_batch(ctx.batch)
        return ObjectiveResult(terms=[LossTerm("ce", F.cross_entropy(ctx.model.net(*inp), y, reduction="sum"), denominator=y.shape[0])])

def bench(name, make_module, make_params, raw_step, batches, k1, k2, objective=None):
    def nnx_go(obj):
        def make(k):
            def go():
                m = NNModel(module=make_module(), params=make_params())
                quiet(m.train, params=NNTrainParams(n_epochs=1, seed=0, overwrite_existing=True, train_loader=batches[:k],
                                                    optim=NNOptimParams.builder().adam(max_lr=1e-3).build()), objective=obj)
            return go
        return make
    def raw_make(k):
        def go():
            net = make_module(); o = torch.optim.Adam(net.parameters(), 1e-3); net.train()
            for b in batches[:k]: raw_step(net, o, b)
        return go
    rm, rf = per_step(raw_make, k1, k2)
    for label, obj in (("default step", None),) + ((("custom objective", objective),) if objective else ()):
        m, f = per_step(nnx_go(obj), k1, k2)
        print(f"[bench {name}] NNx {label}: {1e3 * m:.2f} ms/step marginal, {1e3 * f:.0f} ms fixed per train() | "
              f"raw loop: {1e3 * rm:.2f} ms/step | ratio {m / rm:.2f}x | amortized over {k2} steps: NNx {1e3 * (m + f / k2):.2f} vs raw {1e3 * (rm + rf / k2):.2f} ms/step")

def raw_gps_step(net, o, b):
    loss = F.cross_entropy(net(b.x, b.rwse, b.edge_index, b.edge_attr, b.batch, b.ptr), b.y)
    o.zero_grad(); loss.backward(); o.step()

def raw_egnn_step(net, o, b):
    loss = F.mse_loss(net(b.x, b.pos, b.edge_index, b.batch, b.ptr).view(-1), b.y)
    o.zero_grad(); loss.backward(); o.step()

LBL = lambda: NNModelParams(loss=Losses.CROSS_ENTROPY, task=TaskSpec.categorical(2, labels=LABELS))
REG = lambda: NNModelParams(loss=Losses.MEAN_SQUARED_ERROR, task=TaskSpec.regression(1, labels=("energy",)))
gps_batches = list(PyGLoader(tr_g * 4, batch_size=16)); egnn_batches = list(PyGLoader(tr_p * 2, batch_size=32))
bench("GPS", GPSNet, LBL, raw_gps_step, gps_batches, 8, 40, CEObjective())
bench("EGNN", EGNNRegressor, REG, raw_egnn_step, egnn_batches, 4, 16)
