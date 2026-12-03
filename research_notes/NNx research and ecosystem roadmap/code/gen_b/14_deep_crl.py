"""Method 14 -- deep residual encoders + contrastive RL critic ("1000 Layer Networks for Self-Supervised RL"), at small
depth, end to end in NNx @ 5235014f: critic AND actor with two name-scoped optimizers through nnx.Trainer + an objective.

Replaces research core research/genrep/cores/crl.py (lecun_uniform_, ResidualBlock, DeepEncoder, crl_critic_loss, raw loop).
Toy goal-reaching task: a point in [0,1]^2, 5 discrete actions (+-x, +-y, stay; step 0.05). Offline data from a random
policy; hindsight goals g = s_{t+k}, k ~ Geometric(1 - gamma). Evaluate goal-reaching success of the trained actor
against a random policy. (The paper uses continuous Brax control in JAX; the RL environment loop stays out of NNx.)
"""
import contextlib, io, math, time, warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
from nnx import (NNModel, NNModelParams, NNOptimParams, NNParamGroupSpec, Losses, Trainer, NNTrainerParams,
                 Objective, ObjectiveResult, LossTerm, set_seed)

def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)

# ===== toy environment + offline hindsight data (# not in NNx yet: an RL environment / rollout loop -- out of NNx's scope by design) =====
ACTS = torch.tensor([[0.05, 0], [-0.05, 0], [0, 0.05], [0, -0.05], [0, 0]])
def env_step(s, a_idx): return (s + ACTS[a_idx]).clamp(0, 1)

def collect(n_traj=300, T=100, seed=0):
    g = torch.Generator().manual_seed(seed); S = torch.empty(n_traj, T + 1, 2); A = torch.randint(0, 5, (n_traj, T), generator=g)
    S[:, 0] = torch.rand(n_traj, 2, generator=g)
    for t in range(T): S[:, t + 1] = env_step(S[:, t], A[:, t])
    return S, A

class HindsightBatches:
    """(s, a_onehot, g) with g a future state of the SAME trajectory (CRL's positive); fresh draws each step."""
    def __init__(self, S, A, n_batches, batch_size, gamma=0.95, seed=1):
        self.S, self.A, self.n, self.bs, self.gamma, self.seed, self.epoch = S, A, n_batches, batch_size, gamma, seed, 0
    def __len__(self): return self.n
    def set_epoch(self, epoch): self.epoch = epoch   # NNx announces each epoch (nn_model.py:2677-2685): a resumed run redraws the same stream
    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed * 1000 + self.epoch); self.epoch += 1
        n_traj, T = self.A.shape
        for _ in range(self.n):
            i = torch.randint(0, n_traj, (self.bs,), generator=g); t = torch.randint(0, T, (self.bs,), generator=g)
            k = 1 + torch.floor(torch.log(torch.rand(self.bs, generator=g)) / math.log(self.gamma)).long()   # Geometric(1-gamma)
            yield self.S[i, t], F.one_hot(self.A[i, t], 5).float(), self.S[i, torch.minimum(t + k, torch.tensor(T))]

# ============================ model (core code; not in NNx yet) ============================
def lecun_uniform_(lin):
    bound = math.sqrt(3 * (1 / 3) / lin.in_features); nn.init.uniform_(lin.weight, -bound, bound); nn.init.zeros_(lin.bias); return lin

class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.ModuleList(lecun_uniform_(nn.Linear(width, width)) for _ in range(4))
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(4))
    def forward(self, x):
        identity = x
        for lin, ln in zip(self.layers, self.norms): x = F.silu(ln(lin(x)))
        return x + identity

class DeepEncoder(nn.Module):
    """# not in NNx yet: FeedFwdNN has no residual blocks / LayerNorm / LeCun init (feed_fwd_nn.py), so the paper's
    residual MLP is a custom module."""
    def __init__(self, in_dim, width=64, depth=16, out_dim=16):
        super().__init__()
        self.inp, self.ln = lecun_uniform_(nn.Linear(in_dim, width)), nn.LayerNorm(width)
        self.blocks = nn.Sequential(*[ResidualBlock(width) for _ in range(depth // 4)])
        self.out = lecun_uniform_(nn.Linear(width, out_dim))
    def forward(self, x): return self.out(self.blocks(F.silu(self.ln(self.inp(x)))))

class CRLAgent(nn.Module):
    def __init__(self, depth=16, width=64):
        super().__init__()
        self.critic = nn.ModuleDict({"phi": DeepEncoder(2 + 5, width, depth), "psi": DeepEncoder(2, width, depth)})
        self.actor = DeepEncoder(4, width, max(4, depth // 2), out_dim=5)          # pi(a | s, g): 5 logits
    def critic_logits(self, s, a, g):                                          # f(s,a,g) = -||phi(s,a) - psi(g)||
        return -torch.cdist(self.critic["phi"](torch.cat([s, a], -1)), self.critic["psi"](g))
    def forward(self, s, g): return self.actor(torch.cat([s, g], -1))

def crl_critic_loss(agent, s, a, g, logsumexp_penalty=0.1):                    # core loss
    logits = agent.critic_logits(s, a, g)
    loss = -(logits.diag() - torch.logsumexp(logits, dim=1)).mean()
    return loss + logsumexp_penalty * torch.logsumexp(logits + 1e-6, dim=1).pow(2).mean()

def actor_loss(agent, s, g, alpha=0.05):
    """Discrete SAC-style actor: maximise E_pi[f(s,a,g)] + alpha * entropy; the critic is held fixed."""
    logp = F.log_softmax(agent(s, g), -1)
    with torch.no_grad():
        psi_g = agent.critic["psi"](g)
        q = torch.stack([-(agent.critic["phi"](torch.cat([s, F.one_hot(torch.full((s.shape[0],), j), 5).float()], -1)) - psi_g).norm(dim=-1)
                         for j in range(5)], -1)
    return (logp.exp() * (alpha * logp - q)).sum(-1).mean()

# ============================ NNx today: Trainer + objective (two scoped optimizers) ============================
class CRLObjective(Objective):
    """# not in NNx yet: contrastive-RL objective (InfoNCE over an L2 critic + logsumexp penalty) and actor term.
    Two LossTerms; the engine backprops their sum once and steps each name-scoped optimizer that holds gradients."""
    def __call__(self, ctx):
        s, a, g = ctx.batch; agent = ctx.model.net; B = s.shape[0]
        return ObjectiveResult(terms=[LossTerm("critic", crl_critic_loss(agent, s, a, g) * B, denominator=B),
                                      LossTerm("actor", actor_loss(agent, s, g) * B, denominator=B)])

scoped = lambda pat, lr: NNOptimParams.builder().adam(max_lr=lr).param_groups([NNParamGroupSpec(name_pattern=pat)]).build()
S, A = collect()
set_seed(0)
agent = NNModel(module=CRLAgent(depth=16), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))
run = quiet(Trainer(model=agent).train, params=NNTrainerParams(n_epochs=8, seed=0, overwrite_existing=True,
                                                               train_loader=HindsightBatches(S, A, 50, 256),
                                                               optims={"critic": scoped("critic.*", 3e-4), "actor": scoped("actor.*", 3e-4)}),
            objective=CRLObjective())
print(f"[CRL/NNx Trainer] 400 steps, depth 16 (x2 encoders + depth-8 actor); train loss first step={run.idps[0].train_edp.loss:.3f} "
      f"last step={run.idps[-1].train_edp.loss:.3f}; Linear layers in phi={sum(isinstance(m, nn.Linear) for m in agent.net.critic['phi'].modules())}")

def rollout_success(policy, n=400, horizon=50, seed=123):
    g = torch.Generator().manual_seed(seed)
    s = torch.rand(n, 2, generator=g); goal = (s + (torch.rand(n, 2, generator=g) - 0.5) * 0.6).clamp(0, 1)
    done = torch.zeros(n, dtype=torch.bool)
    for _ in range(horizon):
        s = torch.where(done[:, None], s, env_step(s, policy(s, goal, g)))
        done |= (s - goal).norm(dim=-1) < 0.075
    return float(done.float().mean())

@torch.no_grad()
def actor_policy(net): return lambda s, goal, g: net(s, goal).argmax(-1)
def random_policy(s, goal, g): return torch.randint(0, 5, (s.shape[0],), generator=g)
def oracle_policy(s, goal, g):
    d = goal - s; return torch.where(d[:, 0].abs() > d[:, 1].abs(), torch.where(d[:, 0] > 0, 0, 1), torch.where(d[:, 1] > 0, 2, 3))
@torch.no_grad()
def batch_retrieval_acc(net):                                   # top-1: is the positive goal the critic's best match?
    s, a, g = next(iter(HindsightBatches(S, A, 1, 256, seed=77)))
    return float((net.critic_logits(s, a, g).argmax(1) == torch.arange(256)).float().mean())
agent.net.eval()
print(f"[CRL/NNx eval] goal-reaching success: actor={rollout_success(actor_policy(agent.net)):.3f} random={rollout_success(random_policy):.3f} "
      f"greedy-oracle={rollout_success(oracle_policy):.3f}; critic top-1 retrieval in a 256 batch={batch_retrieval_acc(agent.net):.3f} (chance 0.004)")

# ============================ raw reference loop (core loss + two Adam optimizers, same data stream) ============================
torch.manual_seed(0); ref = CRLAgent(depth=16)
oc, oa = torch.optim.Adam(ref.critic.parameters(), 3e-4), torch.optim.Adam(ref.actor.parameters(), 3e-4)
hb = HindsightBatches(S, A, 50, 256)
for ep in range(8):
    for s, a, g in hb:
        loss = crl_critic_loss(ref, s, a, g) + actor_loss(ref, s, g)
        oc.zero_grad(); oa.zero_grad(); loss.backward(); oc.step(); oa.step()
ref.eval()
print(f"[CRL/raw ref] last loss={float(loss.detach()):.3f}; actor success={rollout_success(actor_policy(ref)):.3f}; retrieval={batch_retrieval_acc(ref):.3f}")

# ============================ efficiency (min of 5; marginal per step within one epoch) ============================
def cpu_min(fn, repeats=5):
    best = float("inf")
    for _ in range(repeats):
        t = time.process_time(); fn(); best = min(best, time.process_time() - t)
    return best

def per_step(make_go, k1, k2):
    t1, t2 = cpu_min(make_go(k1)), cpu_min(make_go(k2)); m = (t2 - t1) / (k2 - k1)
    return m, t1 - k1 * m

for depth in (16, 64):
    batches = list(HindsightBatches(S, A, 20, 256, seed=9))
    def nnx_make(k):
        def go():
            m = NNModel(module=CRLAgent(depth=depth), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))
            quiet(Trainer(model=m).train, params=NNTrainerParams(n_epochs=1, seed=0, overwrite_existing=True, train_loader=batches[:k],
                                                                 optims={"critic": scoped("critic.*", 3e-4), "actor": scoped("actor.*", 3e-4)}),
                  objective=CRLObjective())
        return go
    def raw_make(k):
        def go():
            net = CRLAgent(depth=depth); o1, o2 = torch.optim.Adam(net.critic.parameters(), 3e-4), torch.optim.Adam(net.actor.parameters(), 3e-4)
            for s, a, g in batches[:k]:
                loss = crl_critic_loss(net, s, a, g) + actor_loss(net, s, g); o1.zero_grad(); o2.zero_grad(); loss.backward(); o1.step(); o2.step()
        return go
    (m, fx), (rm, rf) = per_step(nnx_make, 4, 20), per_step(raw_make, 4, 20)
    print(f"[bench CRL depth {depth} b256] NNx Trainer objective: {1e3 * m:.2f} ms/step marginal, {1e3 * fx:.0f} ms fixed per train() | raw loop: "
          f"{1e3 * rm:.2f} ms/step | ratio {m / rm:.2f}x | amortized over 20 steps: NNx {1e3 * (m + fx / 20):.2f} vs raw {1e3 * (rm + rf / 20):.2f} ms/step")
