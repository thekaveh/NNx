"""Optimizer step-time and state-memory benchmark at a fixed parameter count (CPU, 1 thread).

Run: PYTHONPATH=<nnx-develop>/src python 00_optimizer_step_bench.py
Parameter set: 4 x (256x256) matrices + 4 x 256 vectors = 263,168 parameters, fixed random gradients.
Time = mean optimizer.step() over a block of 10 steps (SOAP refreshes its eigenbasis every 10), min over 5 blocks,
after 10 warm-up steps. NNx adds no per-step work around optimizer.step(): its engine calls step() directly.
"""
import math, time, warnings
import torch
torch.set_num_threads(1)
warnings.filterwarnings("ignore")

# ---- from 14_muon.py (cores.py core, verbatim)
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
# ---- from 15_soap.py (cores.py core, verbatim)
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
# ---- from 16_schedule_free.py (cores.py core, verbatim)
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
# ---- from 17_ademamix.py (cores.py core, verbatim)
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
# ---- from 18_wsd_mup.py (cores.py core, verbatim)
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

def make_params():
    g = torch.Generator().manual_seed(0)
    ps = [torch.nn.Parameter(torch.randn(256, 256, generator=g) * 0.05) for _ in range(4)] + \
         [torch.nn.Parameter(torch.ones(256)) for _ in range(4)]
    grads = [torch.randn(p.shape, generator=g) * 1e-2 for p in ps]
    return ps, grads

def wsd_adamw(ps):
    opt = torch.optim.AdamW(ps, lr=3e-3, foreach=False)
    f = wsd_lambda(10, 1000)
    for gr in opt.param_groups: gr.update(base_lr=gr["lr"], wsd_step=0)
    def hook(o, a, k):
        for gr in o.param_groups: gr["lr"] = gr["base_lr"] * f(gr["wsd_step"]); gr["wsd_step"] += 1
    opt.register_step_pre_hook(hook)
    return opt

class Pair:                                   # torch.optim.Muon on matrices + AdamW on vectors (what the Trainer builds)
    def __init__(self, ps):
        self.opts = [torch.optim.Muon([p for p in ps if p.ndim == 2], lr=0.02), torch.optim.AdamW([p for p in ps if p.ndim != 2], lr=3e-3)]
        self.state = {k: v for o in self.opts for k, v in o.state.items()}
    def step(self):
        for o in self.opts: o.step()
        self.state = {k: v for o in self.opts for k, v in o.state.items()}

OPTS = {
    "AdamW (torch, foreach=False)": lambda ps: torch.optim.AdamW(ps, lr=3e-3, foreach=False),
    "AdamW (torch, foreach=True)": lambda ps: torch.optim.AdamW(ps, lr=3e-3, foreach=True),
    "AdamW + WSD step pre-hook (18)": wsd_adamw,
    "torch.optim.Muon + AdamW (14 C)": Pair,
    "core MuonWithAuxAdamW (14 A/B)": lambda ps: MuonWithAuxAdamW([dict(params=[p for p in ps if p.ndim == 2], use_muon=True),
                                                                   dict(params=[p for p in ps if p.ndim != 2], lr=3e-3)]),
    "core SOAP (15)": lambda ps: SOAP(ps, lr=3e-3),
    "core Schedule-Free AdamW (16)": lambda ps: ScheduleFreeAdamW(ps, lr=2.5e-3),
    "core AdEMAMix (17)": lambda ps: AdEMAMix(ps, lr=1e-3, T_alpha_beta3=100),
}

if __name__ == "__main__":
    n = sum(p.numel() for p in make_params()[0])
    print(f"parameters: {n:,}")
    base = None
    for name, make in OPTS.items():
        ps, grads = make_params()
        opt = make(ps)
        for p, g in zip(ps, grads): p.grad = g
        for _ in range(10): opt.step()
        best = float("inf")
        for _ in range(5):
            t = time.process_time()
            for _ in range(10): opt.step()
            best = min(best, (time.process_time() - t) / 10)
        state = sum(v.numel() for s in opt.state.values() for v in s.values() if torch.is_tensor(v))
        base = base or best
        print(f"{name:34s} step {1e3 * best:7.3f} ms ({best / base:5.2f}x AdamW)  state {state / n:4.2f} floats/param")
