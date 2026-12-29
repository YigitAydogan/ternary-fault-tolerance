# ============================================================================
# Ternary-weight fault tolerance | STAGE 2b: reinforcement learning (CPU)
# ----------------------------------------------------------------------------
# Run locally:  python stage2b_rl.py
# Runs on the CPU in parallel worker processes; it does not use the GPU, so it
# can run alongside the GPU stages.
#
# Design
#   * Environments: LunarLander-v3 (discrete, 4 actions; solved at return 200)
#     and Hopper-v5 (MuJoCo, continuous, 3 actions).
#   * Algorithm: PPO with standard published settings, the same for every arm:
#       LunarLander: RL Zoo settings (16 environments, 1024 steps per rollout,
#                    minibatch 64, 4 epochs, gamma 0.999, GAE lambda 0.98,
#                    entropy 0.01, lr 3e-4), 1M steps.
#       Hopper:      CleanRL continuous-action settings (1 environment, 2048
#                    steps per rollout, 32 minibatches, 10 epochs, gamma 0.99,
#                    GAE lambda 0.95, lr 3e-4 annealed, observation and reward
#                    normalisation), 1M steps.
#   * Policy (deployed network): obs -> 256 (FP32) -> 256 (quantised) ->
#     256 (quantised) -> actions (FP32), tanh activations. The value network
#     is only needed for training, is never deployed, and stays FP32 in every
#     arm. No BatchNorm, so no recalibration question arises.
#   * Arms: FP32, TWN, and FP32_DC and STL at p_max = 0.2 and 0.05 (same
#     schedule as the vision experiments: p = 0 for the first 10% of training,
#     linear ramp to p_max at 75%, then held). Perturbations act only in the
#     PPO update; rollouts use the unperturbed policy.
#   * Value-function clipping follows each source: off for LunarLander (RL
#     Zoo; returns are not normalised there), on for Hopper (CleanRL, with
#     reward normalisation). Version 2 of this script fixed LunarLander, which
#     had been run with value clipping; those runs are retrained automatically
#     (config_id check), finished Hopper runs are reused.
#   * 10 seeds per arm and environment (120 runs). Learning curves are logged
#     for every run and the FINAL policy is evaluated (no snapshot selection).
#   * Clean evaluation: 100 deterministic episodes (argmax / mean action).
#   * Fault evaluation of the deployed policy, one fault mask per simulated
#     chip held fixed for 10 episodes, 10 chips per condition, masks shared
#     across arms:
#       stuck-at-zero on 1, 5, 10, 20% of quantised weights;
#       stuck-at-0 / stuck-at-1 bit faults at BER 1e-5, 1e-4, 1e-3, 1e-2 in
#       the native storage format (FP32: IEEE-754 and INT8; ternary: 2-bit
#       sign-magnitude and two's complement).
#     Non-finite actions from faulty FP32 policies are replaced by zero before
#     the environment step (the environment would otherwise abort).
#
# Outputs: ROOT/rl/runs/<env>/<arm>_s<seed>.json and .pt (policy + obs stats)
#          ROOT/rl/rl_results.csv, ROOT/rl/report.txt
# Re-running resumes: finished runs are skipped.
# ============================================================================

import os, sys, json, time, math, random, zlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SMOKE = os.environ.get("STL_SMOKE") == "1"   # local check only; leave unset

ROOT = "C:/STL_Revision"                       # <-- project folder (same as earlier stages)
N_WORKERS = 6                                  # parallel processes (7800X3D: 8 cores)
ENVS = ("LunarLander-v3", "Hopper-v5")
# (tag, arm, p_max). Tags without a suffix are the p_max = 0.2 runs of the first version.
RL_SPECS = (("FP32", "FP32", 0.0), ("FP32_DC", "FP32_DC", 0.2), ("TWN", "TWN", 0.0), ("STL", "STL", 0.2),
            ("FP32_DC_p0.05", "FP32_DC", 0.05), ("STL_p0.05", "STL", 0.05))
SEEDS = tuple(range(1, 11))
HIDDEN = 256

HP = {
    "LunarLander-v3": dict(total_steps=1_000_000, n_envs=16, n_steps=1024, minibatch=64, epochs=4,
                           gamma=0.999, lam=0.98, ent=0.01, vf=0.5, clip=0.2, lr=3e-4, anneal=False,
                           max_grad=0.5, norm_obs=False, norm_rew=False, solved=200.0,
                           clip_vloss=False, config_id="v2"),
    "Hopper-v5": dict(total_steps=1_000_000, n_envs=1, n_steps=2048, minibatch=64, epochs=10,
                      gamma=0.99, lam=0.95, ent=0.0, vf=0.5, clip=0.2, lr=3e-4, anneal=True,
                      max_grad=0.5, norm_obs=True, norm_rew=True, solved=None,
                      clip_vloss=True, config_id="v1"),
}
EVAL_EPISODES = 100
SAZ_RATES = (0.01, 0.05, 0.10, 0.20)
BERS = (1e-5, 1e-4, 1e-3, 1e-2)
CHIPS = 10
EPISODES_PER_CHIP = 10
EVAL_PARALLEL = 10

if SMOKE:
    ROOT = "/tmp/STL_Revision"
    N_WORKERS = 2
    SEEDS = (1,)
    for k in HP:
        HP[k]["total_steps"] = 8192 if k.startswith("Lunar") else 4096
        HP[k]["n_steps"] = 256 if k.startswith("Lunar") else 1024
        HP[k]["n_envs"] = 4 if k.startswith("Lunar") else 1
    EVAL_EPISODES = 2
    SAZ_RATES = (0.10,)
    BERS = (1e-3,)
    CHIPS = 2
    EPISODES_PER_CHIP = 1
    EVAL_PARALLEL = 2

OUT_DIR = os.path.join(ROOT, "rl")
RUN_DIR = os.path.join(OUT_DIR, "runs")
DEVICE = torch.device("cpu")

class _C:  # fields read by the shared fault code
    block_size = 64
cfg = _C()

# ============================================================================
# 1) SHARED LIBRARY (identical copy is reused by later stages)
# ============================================================================
# Arm definitions. 'quant' sets the weight format, 'noise' the training-time
# perturbation. First and last layers stay FP32 in every arm.
ARMS: Dict[str, Dict] = {
    "FP32":       dict(quant="fp32", noise="none"),
    "FP32_DC":    dict(quant="fp32", noise="dropconnect", rescale=True,  masked_bwd=True),
    "TWN":        dict(quant="twn",  noise="none"),
    "TTQ":        dict(quant="ttq",  noise="none"),
    "LSQ":        dict(quant="lsq",  noise="none"),
    "TWN_GN":     dict(quant="twn",  noise="gauss"),
    "STL":        dict(quant="twn",  noise="lesion",      rescale=True,  masked_bwd=False),
}
# FP32_PRUNE (magnitude pruning to TWN sparsity) is derived from trained FP32 models in Stage 2.

def round_ste(x: torch.Tensor) -> torch.Tensor:
    return (x.round() - x).detach() + x

def grad_scale(x: torch.Tensor, s: float) -> torch.Tensor:
    return (x - x * s).detach() + x * s

class TTQFn(torch.autograd.Function):
    """Trained ternary quantisation (Zhu et al. 2017): w_q in {-Wn, 0, +Wp}."""
    @staticmethod
    def forward(ctx, w, wp, wn, delta):
        pos = (w > delta).to(w.dtype)
        neg = (w < -delta).to(w.dtype)
        ctx.save_for_backward(pos, neg, wp, wn)
        return wp * pos - wn * neg

    @staticmethod
    def backward(ctx, g):
        pos, neg, wp, wn = ctx.saved_tensors
        zero = 1.0 - pos - neg
        gw = g * (wp * pos + wn * neg + zero)
        gwp = (g * pos).sum().reshape(wp.shape)
        gwn = (-g * neg).sum().reshape(wn.shape)
        return gw, gwp, gwn, None

class QBase(nn.Module):
    """Weight holder shared by quantised conv/linear layers.

    qweight() returns the weight used in the forward pass:
      quantisation (with straight-through gradients) -> optional pruning mask
      -> optional training-time perturbation (lesion, DropConnect, Gaussian).
    deploy() returns the stored deployment format (codes and scales), and
    from_deploy() rebuilds the dense weight; Stage 3 injects faults there and
    passes the faulty weight back through `override`.
    """
    def _init_q(self, quant: str, noise: str = "none", rescale: bool = True,
                masked_bwd: bool = False, twn_delta: float = 0.7, ttq_t: float = 0.05):
        self.quant, self.noise = quant, noise
        self.rescale, self.masked_bwd = bool(rescale), bool(masked_bwd)
        self.twn_delta, self.ttq_t = float(twn_delta), float(ttq_t)
        self.p = 0.0
        self.override: Optional[torch.Tensor] = None
        self.register_buffer("prune_mask", None, persistent=True)
        nn.init.kaiming_normal_(self.weight, mode="fan_in", nonlinearity="relu")
        if quant == "ttq":
            self.wp = nn.Parameter(torch.ones(1))
            self.wn = nn.Parameter(torch.ones(1))
        if quant == "lsq":
            self.s = nn.Parameter(torch.ones(1))
        self.reset_quant_params()

    @torch.no_grad()
    def reset_quant_params(self) -> None:
        w = self.weight.detach()
        if self.quant == "ttq":
            d = self.ttq_t * w.abs().max()
            pos, neg = w > d, w < -d
            self.wp.fill_(float(w[pos].abs().mean()) if pos.any() else float(w.abs().mean()))
            self.wn.fill_(float(w[neg].abs().mean()) if neg.any() else float(w.abs().mean()))
        if self.quant == "lsq":
            self.s.fill_(max(float(2.0 * w.abs().mean()), 1e-4))   # Qp = 1

    def _base_w(self) -> torch.Tensor:
        w = self.weight
        if self.prune_mask is not None:
            w = w * self.prune_mask
        return w

    def codes_and_scales(self) -> Dict[str, torch.Tensor]:
        """Deployment format (no gradients)."""
        with torch.no_grad():
            w = self._base_w().detach()
            if self.quant == "fp32":
                return {"kind": "fp32", "w": w.clone()}
            if self.quant == "twn":
                d = self.twn_delta * w.abs().mean()
                codes = (w > d).to(torch.int8) - (w < -d).to(torch.int8)
                act = codes != 0
                alpha = w.abs()[act].mean() if act.any() else w.abs().mean()
                return {"kind": "twn", "codes": codes, "alpha": alpha.reshape(1).float()}
            if self.quant == "ttq":
                d = self.ttq_t * w.abs().max()
                codes = (w > d).to(torch.int8) - (w < -d).to(torch.int8)
                return {"kind": "ttq", "codes": codes, "wp": self.wp.detach().clone(), "wn": self.wn.detach().clone()}
            if self.quant == "lsq":
                s = self.s.detach().abs().clamp_min(1e-8)
                codes = torch.clamp(torch.round(w / s), -1, 1).to(torch.int8)
                return {"kind": "lsq", "codes": codes, "s": s.clone()}
        raise ValueError(self.quant)

    deploy = codes_and_scales

    @staticmethod
    def from_deploy(d: Dict[str, torch.Tensor]) -> torch.Tensor:
        k = d["kind"]
        if k == "fp32":
            return d["w"]
        c = d["codes"].float()
        if k == "twn":
            return d["alpha"] * c
        if k == "ttq":
            return d["wp"] * (c > 0).float() - d["wn"] * (c < 0).float()
        if k == "lsq":
            return d["s"] * c
        raise ValueError(k)

    def _quantise(self) -> torch.Tensor:
        w = self._base_w()
        if self.quant == "fp32":
            return w
        if self.quant == "twn":
            wd = w.detach()
            d = self.twn_delta * wd.abs().mean()
            t = (wd > d).to(w.dtype) - (wd < -d).to(w.dtype)
            act = t != 0
            alpha = wd.abs()[act].mean() if bool(act.any()) else wd.abs().mean()
            return w + (alpha * t - w).detach()          # straight-through estimator
        if self.quant == "ttq":
            d = (self.ttq_t * w.detach().abs().max())
            return TTQFn.apply(w, self.wp, self.wn, d)
        if self.quant == "lsq":
            g = 1.0 / math.sqrt(w.numel() * 1.0)
            s = grad_scale(self.s, g).abs() + 1e-8
            return round_ste(torch.clamp(w / s, -1.0, 1.0)) * s
        raise ValueError(self.quant)

    def qweight(self) -> torch.Tensor:
        if self.override is not None:
            return self.override
        wq = self._quantise()
        p = float(self.p)
        if not self.training or p <= 0.0 or self.noise == "none":
            return wq
        if self.noise in ("lesion", "dropconnect"):
            m = torch.bernoulli(torch.full_like(wq, 1.0 - p))
            scale = 1.0 / (1.0 - p) if self.rescale else 1.0
            if self.masked_bwd:
                return wq * m * scale
            return wq + (wq * m * scale - wq).detach()    # masked forward, unmasked backward
        if self.noise == "gauss":                         # variance matched to Bernoulli dropout
            sigma = math.sqrt(p / (1.0 - p))
            return wq * (1.0 + sigma * torch.randn_like(wq))
        raise ValueError(self.noise)

class QConv2d(QBase):
    def __init__(self, cin, cout, k, stride=1, padding=0, arm: Dict = None):
        super().__init__()
        self.stride, self.padding = stride, padding
        self.weight = nn.Parameter(torch.empty(cout, cin, k, k))
        self._init_q(**(arm or ARMS["FP32"]))
    def forward(self, x):
        return F.conv2d(x, self.qweight(), None, self.stride, self.padding)

class QConv1d(QBase):
    def __init__(self, cin, cout, k, stride=1, padding=0, arm: Dict = None):
        super().__init__()
        self.stride, self.padding = stride, padding
        self.weight = nn.Parameter(torch.empty(cout, cin, k))
        self._init_q(**(arm or ARMS["FP32"]))
    def forward(self, x):
        return F.conv1d(x, self.qweight(), None, self.stride, self.padding)

class QLinear(QBase):
    def __init__(self, cin, cout, arm: Dict = None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(cout, cin))
        self._init_q(**(arm or ARMS["FP32"]))
    def forward(self, x):
        return F.linear(x, self.qweight(), None)

def qlayers(model: nn.Module) -> List[Tuple[str, QBase]]:
    return [(n, m) for n, m in model.named_modules() if isinstance(m, QBase)]

def set_p(model: nn.Module, p: float) -> None:
    for _, m in qlayers(model):
        m.p = float(p)

def clear_overrides(model: nn.Module) -> None:
    for _, m in qlayers(model):
        m.override = None

def linear_ramp(epoch: int, warmup: int, total: int, p_max: float) -> float:
    """epoch is 1-based. p = 0 during warm-up, then linear to p_max at the last epoch."""
    if epoch <= warmup:
        return 0.0
    return float(p_max) * min(1.0, (epoch - warmup) / max(1, total - warmup))

# 3) Fault injection utilities
# ============================================================================
def cond_seed(*parts) -> int:
    """Deterministic seed shared by all models for a given condition and mask."""
    return zlib.crc32("|".join(str(p) for p in parts).encode()) & 0x7FFFFFFF

def bitval32(b: int) -> int:
    return -(1 << 31) if b == 31 else (1 << b)

ENC = {
    # code value -> 2-bit pattern, and pattern -> decoded value
    "signmag": ({0: 0, 1: 1, -1: 3}, {0: 0.0, 1: 1.0, 2: 0.0, 3: -1.0}),
    "twos":    ({0: 0, 1: 1, -1: 3}, {0: 0.0, 1: 1.0, 2: -2.0, 3: -1.0}),
}

def scales_of(d: Dict) -> Tuple[torch.Tensor, torch.Tensor]:
    """Positive and negative magnitudes of a ternary layer."""
    if d["kind"] == "twn":
        return d["alpha"], d["alpha"]
    if d["kind"] == "ttq":
        return d["wp"], d["wn"]
    if d["kind"] == "lsq":
        return d["s"], d["s"]
    raise ValueError(d["kind"])

def _bit_planes(n: int, nbits: int, ber: float, rng: np.random.Generator):
    """For each bit plane, random weight indices whose bit is faulty."""
    out = []
    for b in range(nbits):
        k = int(rng.binomial(n, ber))
        if k > 0:
            out.append((b, torch.from_numpy(rng.integers(0, n, k)).to(DEVICE)))
    return out

def fault_dense(d: Dict, dense: torch.Tensor, f: Dict, enc: str, gen: torch.Generator,
                rng: np.random.Generator) -> torch.Tensor:
    kind, r = f["kind"], f["level"]
    if kind == "saz":
        keep = (torch.rand(dense.shape, generator=gen, device=DEVICE) >= r).to(dense.dtype)
        return dense * keep
    if kind == "saz_nonzero":
        hit = (dense != 0) & (torch.rand(dense.shape, generator=gen, device=DEVICE) < r)
        return dense.masked_fill(hit, 0.0)
    if kind == "block":
        n = dense.numel(); B = cfg.block_size
        nb = (n + B - 1) // B
        hb = torch.rand(nb, generator=gen, device=DEVICE) < r
        hit = hb.repeat_interleave(B)[:n].view_as(dense)
        return dense.masked_fill(hit, 0.0)
    if kind in ("bit", "bitpos"):
        sa = f["sa"]
        if d["kind"] == "fp32":
            wi = dense.detach().float().contiguous().clone().view(torch.int32).view(-1)
            planes = _bit_planes(wi.numel(), 32, r, rng)
            if kind == "bitpos":
                planes = [(b, idx) for b, idx in planes if b == f["bit"]]
            for b, idx in planes:
                v = bitval32(b)
                wi[idx] = (wi[idx] | v) if sa == 1 else (wi[idx] & ~v)
            return wi.view(torch.float32).view_as(dense)
        enc_map, dec_map = ENC[enc]
        codes = d["codes"].to(torch.int64)
        u = torch.zeros_like(codes)
        for cval, pat in enc_map.items():
            u = torch.where(codes == cval, torch.full_like(u, pat), u)
        u = u.view(-1)
        planes = _bit_planes(u.numel(), 2, r, rng)
        if kind == "bitpos":
            planes = [(b, idx) for b, idx in planes if b == f["bit"]]
        for b, idx in planes:
            v = 1 << b
            u[idx] = (u[idx] | v) if sa == 1 else (u[idx] & ~v)
        lut = torch.tensor([dec_map[i] for i in range(4)], device=DEVICE)
        val = lut[u].view_as(dense)
        sp, sn = scales_of(d)
        return torch.where(val > 0, val * sp, val * sn)
    raise ValueError(kind)

def int8_quantise(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-output-channel INT8. Returns int64 codes in [-127, 127]
    and a scale broadcastable to w."""
    wf = w.detach().float()
    amax = wf.abs().reshape(wf.shape[0], -1).amax(dim=1).clamp_min(1e-12)
    scale = (amax / 127.0).reshape([-1] + [1] * (wf.dim() - 1))
    q = torch.clamp(torch.round(wf / scale), -127, 127).to(torch.int64)
    return q, scale

def int8_bit_faults(q: torch.Tensor, scale: torch.Tensor, f: Dict, rng: np.random.Generator) -> torch.Tensor:
    u = (q & 0xFF).view(-1).clone()                      # 8-bit two's complement pattern
    planes = _bit_planes(u.numel(), 8, f["level"], rng)
    if f["kind"] == "bitpos":
        planes = [(b, idx) for b, idx in planes if b == f["bit"]]
    for b, idx in planes:
        v = 1 << b
        u[idx] = (u[idx] | v) if f["sa"] == 1 else (u[idx] & ~v)
    s = torch.where(u >= 128, u - 256, u).view_as(q)     # decode, 10000000 -> -128
    return s.float() * scale


# ============================================================================
# 3) RL components
# ============================================================================
import gymnasium as gym

def p_at(frac: float, p_max: float) -> float:
    if frac <= 0.10:
        return 0.0
    return p_max * min(1.0, (frac - 0.10) / (0.75 - 0.10))

class RunningMeanStd:
    def __init__(self, shape):
        self.mean = np.zeros(shape, np.float64); self.var = np.ones(shape, np.float64); self.count = 1e-4
    def update(self, x):
        x = np.asarray(x, np.float64)
        bm, bv, bc = x.mean(0), x.var(0), x.shape[0]
        d = bm - self.mean; tot = self.count + bc
        self.mean = self.mean + d * bc / tot
        self.var = (self.var * self.count + bv * bc + d ** 2 * self.count * bc / tot) / tot
        self.count = tot

class Actor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, arm: Dict, continuous: bool):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, HIDDEN)
        self.fc2 = QLinear(HIDDEN, HIDDEN, arm=arm)
        self.fc3 = QLinear(HIDDEN, HIDDEN, arm=arm)
        self.out = nn.Linear(HIDDEN, act_dim)
        nn.init.orthogonal_(self.fc1.weight, math.sqrt(2)); nn.init.zeros_(self.fc1.bias)
        nn.init.orthogonal_(self.out.weight, 0.01); nn.init.zeros_(self.out.bias)
        self.continuous = continuous
        if continuous:
            self.logstd = nn.Parameter(torch.zeros(act_dim))
    def forward(self, x):
        h = torch.tanh(self.fc1(x)); h = torch.tanh(self.fc2(h)); h = torch.tanh(self.fc3(h))
        return self.out(h)

def make_critic(obs_dim: int) -> nn.Module:
    c = nn.Sequential(nn.Linear(obs_dim, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, 1))
    for m in c:
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, math.sqrt(2)); nn.init.zeros_(m.bias)
    nn.init.orthogonal_(c[-1].weight, 1.0)
    return c

def norm_obs(o, rms: Optional[RunningMeanStd]):
    if rms is None:
        return np.asarray(o, np.float32)
    return np.clip((o - rms.mean) / np.sqrt(rms.var + 1e-8), -10, 10).astype(np.float32)

def dist_of(actor: Actor, x: torch.Tensor):
    out = actor(x)
    if actor.continuous:
        return torch.distributions.Normal(out, actor.logstd.exp().expand_as(out)), out
    return torch.distributions.Categorical(logits=out), out

def to_env_action(a: np.ndarray, space):
    if isinstance(space, gym.spaces.Box):
        a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip(a, space.low, space.high)
    return int(a)

def train_ppo(env_id: str, arm_name: str, seed: int, p_max: float) -> Tuple[Actor, Optional[RunningMeanStd], List[Dict], Dict]:
    hp = HP[env_id]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    envs = [gym.make(env_id) for _ in range(hp["n_envs"])]
    obs = np.stack([e.reset(seed=seed * 1000 + i)[0] for i, e in enumerate(envs)])
    space = envs[0].action_space
    continuous = isinstance(space, gym.spaces.Box)
    obs_dim = envs[0].observation_space.shape[0]
    act_dim = space.shape[0] if continuous else space.n
    actor = Actor(obs_dim, act_dim, ARMS[arm_name], continuous)
    critic = make_critic(obs_dim)
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=hp["lr"], eps=1e-5)
    obs_rms = RunningMeanStd(obs_dim) if hp["norm_obs"] else None
    ret_rms = RunningMeanStd(()) if hp["norm_rew"] else None
    disc_ret = np.zeros(hp["n_envs"])
    N, T = hp["n_envs"], hp["n_steps"]
    n_updates = hp["total_steps"] // (N * T)
    ep_ret = np.zeros(N); ep_len = np.zeros(N, int); finished: List[float] = []
    curve = []
    t0 = time.time()
    for upd in range(n_updates):
        frac = upd / max(1, n_updates)
        if hp["anneal"]:
            for g in opt.param_groups:
                g["lr"] = hp["lr"] * (1.0 - frac)
        B_obs = np.zeros((T, N, obs_dim), np.float32)
        B_act = np.zeros((T, N, act_dim) if continuous else (T, N), np.float32)
        B_logp = np.zeros((T, N), np.float32); B_val = np.zeros((T, N), np.float32)
        B_rew = np.zeros((T, N), np.float32); B_done = np.zeros((T, N), np.float32)
        actor.eval(); set_p(actor, 0.0)
        for t in range(T):
            if obs_rms is not None:
                obs_rms.update(obs)
            o = norm_obs(obs, obs_rms)
            with torch.no_grad():
                ot = torch.from_numpy(o)
                d, _ = dist_of(actor, ot)
                a = d.sample()
                lp = d.log_prob(a).sum(-1) if continuous else d.log_prob(a)
                v = critic(ot).squeeze(-1)
            a_np = a.numpy()
            rew = np.zeros(N); done = np.zeros(N)
            for i, e in enumerate(envs):
                nob, r, term, trunc, _ = e.step(to_env_action(a_np[i], space))
                ep_ret[i] += r; ep_len[i] += 1; rew[i] = r
                if term or trunc:
                    finished.append(ep_ret[i]); ep_ret[i] = 0.0; ep_len[i] = 0; done[i] = 1.0
                    nob, _ = e.reset()
                obs[i] = nob
            if ret_rms is not None:
                disc_ret = disc_ret * hp["gamma"] * (1.0 - done) + rew
                ret_rms.update(disc_ret.reshape(-1))
                rew = np.clip(rew / math.sqrt(ret_rms.var + 1e-8), -10, 10)
                disc_ret = disc_ret * (1.0 - done)
            B_obs[t] = o; B_act[t] = a_np; B_logp[t] = lp.numpy(); B_val[t] = v.numpy()
            B_rew[t] = rew; B_done[t] = done
        with torch.no_grad():
            next_v = critic(torch.from_numpy(norm_obs(obs, obs_rms))).squeeze(-1).numpy()
        adv = np.zeros((T, N), np.float32); last = np.zeros(N, np.float32)
        for t in reversed(range(T)):
            nv = next_v if t == T - 1 else B_val[t + 1]
            nonterm = 1.0 - B_done[t]
            delta = B_rew[t] + hp["gamma"] * nv * nonterm - B_val[t]
            last = delta + hp["gamma"] * hp["lam"] * nonterm * last
            adv[t] = last
        ret = adv + B_val
        b_obs = torch.from_numpy(B_obs.reshape(T * N, obs_dim))
        b_act = torch.from_numpy(B_act.reshape((T * N, act_dim) if continuous else (T * N,)))
        b_logp = torch.from_numpy(B_logp.reshape(-1)); b_adv = torch.from_numpy(adv.reshape(-1))
        b_ret = torch.from_numpy(ret.reshape(-1)); b_val = torch.from_numpy(B_val.reshape(-1))
        p = p_at(frac, p_max)
        actor.train(); set_p(actor, p)
        idx = np.arange(T * N)
        for _ in range(hp["epochs"]):
            np.random.shuffle(idx)
            for s in range(0, T * N, hp["minibatch"]):
                mb = torch.from_numpy(idx[s:s + hp["minibatch"]])
                d, _ = dist_of(actor, b_obs[mb])
                a_mb = b_act[mb] if continuous else b_act[mb].long()
                nlp = d.log_prob(a_mb).sum(-1) if continuous else d.log_prob(a_mb)
                ent = d.entropy().sum(-1).mean() if continuous else d.entropy().mean()
                ratio = (nlp - b_logp[mb]).exp()
                ma = b_adv[mb]; ma = (ma - ma.mean()) / (ma.std() + 1e-8)
                pg = torch.max(-ma * ratio, -ma * ratio.clamp(1 - hp["clip"], 1 + hp["clip"])).mean()
                nv = critic(b_obs[mb]).squeeze(-1)
                if hp.get("clip_vloss", True):
                    v_clip = b_val[mb] + (nv - b_val[mb]).clamp(-hp["clip"], hp["clip"])
                    vl = 0.5 * torch.max((nv - b_ret[mb]) ** 2, (v_clip - b_ret[mb]) ** 2).mean()
                else:
                    vl = 0.5 * ((nv - b_ret[mb]) ** 2).mean()
                loss = pg - hp["ent"] * ent + hp["vf"] * vl
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), hp["max_grad"])
                opt.step()
        set_p(actor, 0.0); actor.eval()
        recent = finished[-20:]
        curve.append({"step": (upd + 1) * N * T, "p": round(p, 4),
                      "train_return_last20": float(np.mean(recent)) if recent else None})
    for e in envs:
        e.close()
    info = dict(train_seconds=round(time.time() - t0, 1), n_updates=n_updates,
                episodes=len(finished))
    return actor, obs_rms, curve, info

def run_episodes(actor: Actor, env_id: str, n: int, seed0: int, obs_rms) -> List[float]:
    """Deterministic episodes, EVAL_PARALLEL environments stepped together."""
    rets = []
    k = 0
    while k < n:
        m = min(EVAL_PARALLEL, n - k)
        envs = [gym.make(env_id) for _ in range(m)]
        obs = np.stack([e.reset(seed=seed0 + k + i)[0] for i, e in enumerate(envs)])
        alive = np.ones(m, bool); acc = np.zeros(m)
        space = envs[0].action_space
        while alive.any():
            with torch.no_grad():
                out = actor(torch.from_numpy(norm_obs(obs, obs_rms)))
                a = out.numpy() if actor.continuous else out.argmax(-1).numpy()
            for i, e in enumerate(envs):
                if not alive[i]:
                    continue
                nob, r, term, trunc, _ = e.step(to_env_action(a[i], space))
                acc[i] += r; obs[i] = nob
                if term or trunc:
                    alive[i] = False
        rets.extend(acc.tolist())
        for e in envs:
            e.close()
        k += m
    return rets

def deployed_layers(actor: Actor) -> List[Dict]:
    out = []
    for n, m in qlayers(actor):
        d = m.deploy()
        dense = QBase.from_deploy(d).float()
        q, sc = int8_quantise(dense)
        out.append(dict(m=m, d=d, dense=dense, q=q, scale=sc))
    return out

def apply_fault(layers: List[Dict], f: Dict, fmt: str, k: int) -> None:
    s = cond_seed("rl", f["kind"], f["level"], f.get("sa", "-"), k)
    gen = torch.Generator(); gen.manual_seed(s)
    for li, L in enumerate(layers):
        rng = np.random.default_rng(s + 7919 * li)
        if f["kind"] == "saz":
            w = fault_dense(L["d"], L["dense"], {"kind": "saz", "level": f["level"]}, "signmag", gen, rng)
        elif fmt == "int8":
            w = int8_bit_faults(L["q"], L["scale"], {"kind": "bit", "level": f["level"], "sa": f["sa"]}, rng)
        else:
            enc = "signmag" if fmt in ("ieee754", "signmag") else "twos"
            w = fault_dense(L["d"], L["dense"], {"kind": "bit", "level": f["level"], "sa": f["sa"]}, enc, gen, rng)
        L["m"].override = w

def rl_conditions(is_fp32: bool) -> List[Tuple[Dict, str]]:
    out = [({"kind": "saz", "level": r}, "-") for r in SAZ_RATES]
    fmts = ("ieee754", "int8") if is_fp32 else ("signmag", "twos")
    for ber in BERS:
        for sa in (0, 1):
            for fm in fmts:
                out.append(({"kind": "bit", "level": ber, "sa": sa}, fm))
    return out

def worker(task: Tuple[str, str, str, float, int]) -> Dict:
    env_id, tag, arm, p_max, seed = task
    torch.set_num_threads(1)
    d = os.path.join(RUN_DIR, env_id); os.makedirs(d, exist_ok=True)
    jpath = os.path.join(d, f"{tag}_s{seed}.json"); ppath = os.path.join(d, f"{tag}_s{seed}.pt")
    if os.path.exists(jpath):
        r = json.load(open(jpath))
        if r.get("config_id", "v1") == HP[env_id]["config_id"]:
            r["_cached"] = True; r.setdefault("tag", tag)
            return r
    actor, rms, curve, info = train_ppo(env_id, arm, seed, p_max)
    torch.save({"actor": actor.state_dict(),
                "obs_mean": None if rms is None else rms.mean, "obs_var": None if rms is None else rms.var}, ppath)
    t0 = time.time()
    clean = run_episodes(actor, env_id, EVAL_EPISODES, 10_000_000 + 1000 * seed, rms)
    layers = deployed_layers(actor)
    is_fp32 = layers[0]["d"]["kind"] == "fp32"
    rows = [dict(kind="clean", level=0.0, sa="-", fmt="-", chip=-1, mean_return=float(np.mean(clean)))]
    for f, fm in rl_conditions(is_fp32):
        for k in range(CHIPS):
            apply_fault(layers, f, fm, k)
            rets = run_episodes(actor, env_id, EPISODES_PER_CHIP, 20_000_000 + 1000 * k, rms)
            clear_overrides(actor)
            rows.append(dict(kind=f["kind"], level=f["level"], sa=f.get("sa", "-"), fmt=fm, chip=k,
                             mean_return=float(np.mean(rets))))
    rec = dict(env=env_id, tag=tag, arm=arm, seed=seed, p_max=p_max, config_id=HP[env_id]["config_id"],
               clean_returns=clean, clean_mean=float(np.mean(clean)), curve=curve, rows=rows,
               eval_seconds=round(time.time() - t0, 1), **info)
    json.dump(rec, open(jpath, "w"))
    rec["_cached"] = False
    return rec

# ============================================================================
# 4) Main (guarded: worker processes re-import this file on Windows)
# ============================================================================
def ci95(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float("nan")
    t = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}.get(len(x), 1.96)
    return t * x.std(ddof=1) / math.sqrt(len(x))

def main():
    import multiprocessing as mp
    os.makedirs(RUN_DIR, exist_ok=True)
    lines: List[str] = []
    def log(s=""):
        print(s, flush=True); lines.append(s)
    log("=" * 78); log("STAGE 2b | reinforcement learning (PPO, CPU workers)"); log("=" * 78)
    log(f"gymnasium {gym.__version__}, torch {torch.__version__}, workers {N_WORKERS}")
    # Hopper runs are slower, so they are queued first to keep the tail short
    tasks = [(e, t, a, p, s) for e in reversed(ENVS) for s in SEEDS for (t, a, p) in RL_SPECS]
    log(f"{len(tasks)} runs: {ENVS} x {[t for t, _, _ in RL_SPECS]} x {len(SEEDS)} seeds")
    t0 = time.time(); results = []
    ctx = mp.get_context("spawn")
    with ctx.Pool(N_WORKERS) as pool:
        for i, r in enumerate(pool.imap_unordered(worker, tasks), 1):
            results.append(r)
            el = time.time() - t0
            log(f"  {i:3d}/{len(tasks)} {r['env']:15s} {r['tag']:14s} s{r['seed']:<2d} clean return "
                f"{r['clean_mean']:8.1f}{' (cached)' if r.get('_cached') else ''} | elapsed {el / 60:6.1f} min")
    import pandas as pd
    rows = []
    for r in results:
        for x in r["rows"]:
            rows.append(dict(env=r["env"], tag=r["tag"], arm=r["arm"], seed=r["seed"], p_max=r.get("p_max"), **x))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "rl_results.csv"), index=False)

    log("\n" + "=" * 78); log("CLEAN PERFORMANCE (final policy, 100 deterministic episodes per seed)"); log("=" * 78)
    for env in ENVS:
        log(f"\n[{env}]")
        for arm, _, _ in RL_SPECS:
            rs = [r for r in results if r["env"] == env and r["tag"] == arm]
            if not rs:
                continue
            m = np.array([r["clean_mean"] for r in rs])
            extra = ""
            if HP[env]["solved"] is not None:
                extra = f" | seeds solved (mean >= {HP[env]['solved']:g}): {int((m >= HP[env]['solved']).sum())}/{len(m)}"
            log(f"  {arm:14s} n={len(m):2d} return {m.mean():8.1f} +/- {ci95(m):6.1f} (median {np.median(m):8.1f}){extra}")

    log("\n" + "=" * 78)
    log("FAULT TOLERANCE: mean return over chips (mean +/- 95% CI over seeds); in brackets the fraction of")
    log("chips that still solve the task (LunarLander: return >= 200; Hopper: >= 90% of the same policy's clean return)")
    log("=" * 78)
    for env in ENVS:
        log(f"\n[{env}]")
        sub = df[df.env == env]
        conds = [("saz", r, "-", "-") for r in SAZ_RATES]
        for ber in BERS:
            for sa in (1, 0):
                for fm in ("ieee754", "int8", "signmag", "twos"):
                    conds.append(("bit", ber, sa, fm))
        for kind, lvl, sa, fm in conds:
            label = f"saz {100 * lvl:g}%" if kind == "saz" else f"SA{sa} BER {lvl:.0e} {fm}"
            cells = []
            for arm, _, _ in RL_SPECS:
                st = sub[(sub.tag == arm) & (sub.kind == kind) & (sub.level == lvl)
                         & (sub.sa.astype(str) == str(sa)) & (sub.fmt == fm)]
                if st.empty:
                    continue
                clean = sub[(sub.tag == arm) & (sub.kind == "clean")].set_index("seed")["mean_return"]
                per_seed = st.groupby("seed")["mean_return"].mean()
                solved = HP[env]["solved"]
                if solved is not None:
                    keep = [(st[st.seed == s]["mean_return"] >= solved).mean() for s in per_seed.index]
                else:
                    keep = [(st[st.seed == s]["mean_return"] >= 0.9 * clean[s]).mean()
                            for s in per_seed.index if clean[s] > 0]
                kf = float(np.mean(keep)) if len(keep) else float("nan")
                cells.append(f"{arm} {per_seed.mean():7.1f}+/-{ci95(per_seed.values):5.1f} ({kf:.2f})")
            if cells:
                log(f"  {label:26s} " + " | ".join(cells))
    log(f"\nTotal time {(time.time() - t0) / 3600:.2f} h")
    open(os.path.join(OUT_DIR, "report.txt"), "w").write("\n".join(lines))

if __name__ == "__main__":
    main()
