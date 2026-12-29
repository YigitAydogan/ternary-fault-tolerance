# ============================================================================
# Ternary-weight fault tolerance | STAGE 0: data caching, sanity checks, timing
# ----------------------------------------------------------------------------
# Run locally (Windows, Linux or WSL):  python stage0_sanity_timing.py
# Set ROOT below to your project folder. Expected layout:
#   ROOT/raw/GOLD_XYZ_OSC.0001_1024.hdf5        (RadioML 2018.01A, from DeepSig)
#   ROOT/raw/hdc_amc_indices/{train,val,test}_{indices,labels}.npy   (optional; drawn from a fixed seed when absent)
# Everything else (FashionMNIST, CIFAR-10, caches, results) is created here.
#
# What this stage does
#   0a  Builds cached datasets (FashionMNIST, CIFAR-10, RadioML 2018.01a)
#       with fixed, stratified validation splits. RadioML uses
#       70/15/15 partitions drawn with a fixed seed.
#   0b  Unit tests for every training arm. The key test asserts that gradients
#       reach the latent weights of every quantised layer, and it reproduces the
#       defect of the earlier version (plain ternarisation, no STE, no gradient).
#   0c  One-epoch timing run of every arm on every dataset, with checks that the
#       ternary states actually change during training and accuracy beats chance.
#   0d  Installs and times the RL environments (LunarLander-v3, Hopper-v5).
#   0e  Installs Yosys and synthesises a test multiply-accumulate unit.
#   0f  Projects the compute budget of the whole study from measured timings.
#
# Outputs: ROOT/stage0/{report.txt, report.json, timing.csv}
# Re-running is safe: cached datasets are reused.
# ============================================================================

import os, sys, json, time, math, shutil, subprocess, random, platform
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SMOKE = os.environ.get("STL_SMOKE") == "1"   # local CPU check only; leave unset on Colab

# ----------------------------------------------------------------------------
# 0) Configuration
# ----------------------------------------------------------------------------
@dataclass
class CFG:
    root: str = "C:/STL_Revision"           # <-- project folder
    # RadioML file and optional stored partitions
    radioml_h5: str = "C:/STL_Revision/raw/GOLD_XYZ_OSC.0001_1024.hdf5"
    radioml_idx_dir: str = "C:/STL_Revision/raw/hdc_amc_indices"
    radioml_train_frac: float = 0.25   # stratified by (class, SNR)
    radioml_val_frac: float = 0.20
    radioml_test_frac: float = 0.50
    split_seed: int = 2026
    vision_val_size: int = 5000

    # Batch sizes
    bs_fashion: int = 256
    bs_cifar: int = 512
    bs_radioml: int = 1024

    # Timing run
    timing_lr: float = 1e-3
    timing_p: float = 0.2            # lesion / DropConnect / noise level used in the timing epoch

    # Planned budget of later stages (used only for the projection)
    plan_epochs: Dict[str, int] = field(default_factory=lambda: {"fashion": 30, "cifar": 60, "radioml": 30})
    plan_seeds: int = 5
    plan_tuning_runs: Dict[str, int] = field(default_factory=lambda: {"fashion": 60, "cifar": 60, "radioml": 40})
    plan_ablation_runs_cifar: int = 18          # 6 variants x 3 seeds
    plan_fault_conditions: int = 35
    plan_fault_masks: int = 5
    plan_bn_modes: int = 2
    plan_rl_runs: int = 80                      # 4 arms x 10 seeds x 2 envs
    plan_rl_steps: int = 1_000_000
    plan_rl_parallel: int = 6

cfg = CFG()
PROJECT_DIR = cfg.root
DATA_DIR = os.path.join(PROJECT_DIR, "data")
OUT_DIR = os.path.join(PROJECT_DIR, "stage0")

if SMOKE:
    PROJECT_DIR = "/tmp/STL_Revision"
    DATA_DIR = os.path.join(PROJECT_DIR, "data")
    OUT_DIR = os.path.join(PROJECT_DIR, "stage0")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"
# A100 / L4 / H100 support bfloat16; T4 and older need float16 with loss scaling
BF16_OK = DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()
AMP_DTYPE = torch.bfloat16 if BF16_OK else torch.float16
SCALER = torch.amp.GradScaler("cuda", enabled=(USE_AMP and not BF16_OK))
if DEVICE.type == "cuda":
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

REPORT: Dict = {"env": {}, "data": {}, "unit_tests": {}, "timing": [], "rl": {}, "yosys": {}, "projection": {}}
LOG_LINES: List[str] = []

def log(msg: str = "") -> None:
    print(msg, flush=True)
    LOG_LINES.append(msg)

def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def sync() -> None:
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

log("=" * 78)
log("STAGE 0 | data, sanity checks, timing")
log("=" * 78)
REPORT["env"] = {
    "python": platform.python_version(), "torch": torch.__version__,
    "device": str(DEVICE),
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
    "gpu_mem_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1) if torch.cuda.is_available() else 0,
    "amp_dtype": str(AMP_DTYPE) if USE_AMP else "none",
    "cpu_count": os.cpu_count(),
}
log(json.dumps(REPORT["env"]))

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

@torch.no_grad()
def set_prune_masks(model: nn.Module, sparsity: Dict[str, float]) -> None:
    """Magnitude pruning per layer to a target zero fraction."""
    for n, m in qlayers(model):
        s = float(sparsity.get(n, 0.0))
        w = m.weight.detach().abs().flatten()
        k = int(round(s * w.numel()))
        mask = torch.ones_like(m.weight)
        if k > 0:
            thr = torch.kthvalue(w, k).values
            mask = (m.weight.detach().abs() > thr).float()
        m.prune_mask = mask

@torch.no_grad()
def layer_sparsity(model: nn.Module) -> Dict[str, float]:
    out = {}
    for n, m in qlayers(model):
        d = m.deploy()
        z = (d["codes"] == 0) if "codes" in d else (d["w"] == 0)
        out[n] = float(z.float().mean())
    return out

# ---------------------------- models ----------------------------------------
class FashionNet(nn.Module):
    """VGG-style CNN. conv1 and fc2 stay FP32."""
    def __init__(self, arm: Dict):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1, bias=False); self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = QConv2d(32, 64, 3, padding=1, arm=arm);    self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = QConv2d(64, 128, 3, padding=1, arm=arm);   self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = QConv2d(128, 128, 3, padding=1, arm=arm);  self.bn4 = nn.BatchNorm2d(128)
        self.fc1 = QLinear(128 * 3 * 3, 256, arm=arm);          self.bn5 = nn.BatchNorm1d(256)
        self.fc2 = nn.Linear(256, 10)
    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.max_pool2d(F.relu(self.bn2(self.conv2(x))), 2)     # 14
        x = F.max_pool2d(F.relu(self.bn3(self.conv3(x))), 2)     # 7
        x = F.max_pool2d(F.relu(self.bn4(self.conv4(x))), 2)     # 3
        x = F.relu(self.bn5(self.fc1(x.flatten(1))))
        return self.fc2(x)

class ResNet9(nn.Module):
    """ResNet-9 (Page, 2018). The prep conv and the classifier stay FP32."""
    def __init__(self, arm: Dict, num_classes: int = 10):
        super().__init__()
        def cbr(cin, cout):
            return nn.Sequential(QConv2d(cin, cout, 3, padding=1, arm=arm), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))
        self.prep = nn.Sequential(nn.Conv2d(3, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.layer1 = nn.Sequential(cbr(64, 128), nn.MaxPool2d(2))
        self.res1 = nn.Sequential(cbr(128, 128), cbr(128, 128))
        self.layer2 = nn.Sequential(cbr(128, 256), nn.MaxPool2d(2))
        self.layer3 = nn.Sequential(cbr(256, 512), nn.MaxPool2d(2))
        self.res3 = nn.Sequential(cbr(512, 512), cbr(512, 512))
        self.fc = nn.Linear(512, num_classes, bias=False)
    def forward(self, x):
        x = self.prep(x)
        x = self.layer1(x); x = x + self.res1(x)
        x = self.layer2(x)
        x = self.layer3(x); x = x + self.res3(x)
        x = F.adaptive_max_pool2d(x, 1).flatten(1)
        return self.fc(x) * 0.125

class ResBlock1D(nn.Module):
    def __init__(self, cin, cout, stride, arm):
        super().__init__()
        self.c1 = QConv1d(cin, cout, 3, stride=stride, padding=1, arm=arm); self.b1 = nn.BatchNorm1d(cout)
        self.c2 = QConv1d(cout, cout, 3, stride=1, padding=1, arm=arm);     self.b2 = nn.BatchNorm1d(cout)
        self.short = None
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(QConv1d(cin, cout, 1, stride=stride, arm=arm), nn.BatchNorm1d(cout))
    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        s = x if self.short is None else self.short(x)
        return F.relu(y + s)

class RadioNet1D(nn.Module):
    """Compact 1D ResNet for RadioML (2 x 1024 IQ). Stem conv and output layer stay FP32."""
    def __init__(self, arm: Dict, num_classes: int = 24):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(2, 32, 7, padding=3, bias=False), nn.BatchNorm1d(32), nn.ReLU(inplace=True))
        chans = [(32, 32), (32, 64), (64, 64), (64, 128), (128, 128)]
        self.blocks = nn.Sequential(*[ResBlock1D(a, b, 2, arm) for a, b in chans])
        self.fc1 = QLinear(128, 128, arm=arm); self.bn = nn.BatchNorm1d(128)
        self.out = nn.Linear(128, num_classes)
    def forward(self, x):
        x = self.blocks(self.stem(x))
        x = x.mean(dim=2)
        x = F.relu(self.bn(self.fc1(x)))
        return self.out(x)

MODEL_FOR = {"fashion": FashionNet, "cifar": ResNet9, "radioml": RadioNet1D}
CHANCE = {"fashion": 0.10, "cifar": 0.10, "radioml": 1.0 / 24}

def build_model(dataset: str, arm_name: str, overrides: Optional[Dict] = None) -> nn.Module:
    arm = dict(ARMS[arm_name]); arm.update(overrides or {})
    return MODEL_FOR[dataset](arm).to(DEVICE)

def make_optimizer(model: nn.Module, lr: float, wd: float) -> torch.optim.Optimizer:
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if (p.ndim > 1) else no_decay).append(p)
    return torch.optim.AdamW([{"params": decay, "weight_decay": wd},
                              {"params": no_decay, "weight_decay": 0.0}], lr=lr)

# ---------------------------- data ------------------------------------------
NORM = {
    "fashion": (torch.tensor([0.2860]), torch.tensor([0.3530])),
    "cifar": (torch.tensor([0.4914, 0.4822, 0.4465]), torch.tensor([0.2470, 0.2435, 0.2616])),
}

def stratified_holdout(y: np.ndarray, n_val: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    per = n_val // len(classes)
    val = []
    for c in classes:
        idx = np.flatnonzero(y == c)
        val.append(rng.choice(idx, per, replace=False))
    val = np.sort(np.concatenate(val))
    tr = np.setdiff1d(np.arange(len(y)), val)
    return tr, val

def cache_vision(name: str) -> str:
    path = os.path.join(DATA_DIR, f"{name}.npz")
    if os.path.exists(path):
        return path
    if SMOKE:
        rng = np.random.default_rng(0)
        shp = (28, 28) if name == "fashion" else (32, 32, 3)
        xtr = rng.integers(0, 255, (1200,) + shp, dtype=np.uint8); ytr = rng.integers(0, 10, 1200)
        xte = rng.integers(0, 255, (300,) + shp, dtype=np.uint8);  yte = rng.integers(0, 10, 300)
        tr, va = stratified_holdout(ytr, 200, cfg.split_seed)
    else:
        import torchvision
        root = os.path.join(DATA_DIR, "torchvision")
        if name == "fashion":
            a = torchvision.datasets.FashionMNIST(root, train=True, download=True)
            b = torchvision.datasets.FashionMNIST(root, train=False, download=True)
            xtr, ytr = a.data.numpy(), a.targets.numpy()
            xte, yte = b.data.numpy(), b.targets.numpy()
        else:
            a = torchvision.datasets.CIFAR10(root, train=True, download=True)
            b = torchvision.datasets.CIFAR10(root, train=False, download=True)
            xtr, ytr = a.data, np.array(a.targets)
            xte, yte = b.data, np.array(b.targets)
        tr, va = stratified_holdout(ytr, cfg.vision_val_size, cfg.split_seed)
    np.savez(path, x_train=xtr[tr], y_train=ytr[tr], x_val=xtr[va], y_val=ytr[va],
             x_test=xte, y_test=yte)
    return path

def _stratified_subsample(labels: np.ndarray, snrs: np.ndarray, frac: float, rng) -> np.ndarray:
    keys = labels.astype(np.int64) * 1000 + (snrs.astype(np.int64) + 100)
    out = []
    for k in np.unique(keys):
        idx = np.flatnonzero(keys == k)
        n = max(1, int(round(frac * len(idx))))
        out.append(rng.choice(idx, n, replace=False))
    return np.sort(np.concatenate(out))

def cache_radioml() -> str:
    """Caches stratified RadioML subsets as float16 .npy files (N, 2, 1024),
    per-sample RMS-normalised, with labels and SNRs."""
    d = os.path.join(DATA_DIR, "radioml")
    done = os.path.join(d, "DONE.json")
    if os.path.exists(done):
        return d
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(cfg.split_seed)
    if SMOKE:
        for split, n in (("train", 2048), ("val", 512), ("test", 512)):
            x = rng.standard_normal((n, 2, 1024)).astype(np.float16)
            np.save(os.path.join(d, f"x_{split}.npy"), x)
            np.save(os.path.join(d, f"y_{split}.npy"), rng.integers(0, 24, n).astype(np.int64))
            np.save(os.path.join(d, f"snr_{split}.npy"), rng.choice(np.arange(-20, 32, 2), n).astype(np.int64))
        json.dump({"smoke": True}, open(done, "w"))
        return d

    import h5py
    t0 = time.time()
    with h5py.File(cfg.radioml_h5, "r") as f:
        X, Y, Z = f["X"], f["Y"], f["Z"]
        N = X.shape[0]
        log(f"[radioml] HDF5 X shape {X.shape}, Y {Y.shape}, Z {Z.shape}")
        labels_all = np.argmax(Y[:], axis=1).astype(np.int64)
        snr_all = Z[:].reshape(-1).astype(np.int64)

        # Use stored partitions when present and consistent with the HDF5 file
        splits = {}
        reuse_ok = True
        for split in ("train", "val", "test"):
            ip = os.path.join(cfg.radioml_idx_dir, f"{split}_indices.npy")
            lp = os.path.join(cfg.radioml_idx_dir, f"{split}_labels.npy")
            if not (os.path.exists(ip) and os.path.exists(lp)):
                reuse_ok = False; break
            idx = np.load(ip).astype(np.int64)
            lab = np.load(lp).reshape(-1)
            if lab.ndim > 1:
                lab = np.argmax(lab, axis=1)
            chk = np.random.default_rng(0).choice(len(idx), min(5000, len(idx)), replace=False)
            if idx.max() >= N or not np.array_equal(labels_all[idx[chk]], lab[chk].astype(np.int64)):
                reuse_ok = False; break
            splits[split] = idx
        if reuse_ok:
            log("[radioml] reusing HDC_AMC train/val/test indices (label check passed)")
        else:
            log("[radioml] HDC_AMC indices missing or inconsistent; building a new 70/15/15 stratified split")
            perm = np.random.default_rng(cfg.split_seed).permutation(N)
            a, b = int(0.70 * N), int(0.85 * N)
            splits = {"train": np.sort(perm[:a]), "val": np.sort(perm[a:b]), "test": np.sort(perm[b:])}

        fracs = {"train": cfg.radioml_train_frac, "val": cfg.radioml_val_frac, "test": cfg.radioml_test_frac}
        chosen = {}
        for split, idx in splits.items():
            sub = _stratified_subsample(labels_all[idx], snr_all[idx], fracs[split], rng)
            chosen[split] = np.sort(idx[sub])
            log(f"[radioml] {split}: {len(idx)} available, {len(chosen[split])} cached ({fracs[split]:.2f})")

        # one sequential pass over the file
        outs = {s: np.lib.format.open_memmap(os.path.join(d, f"x_{s}.npy"), mode="w+",
                                             dtype=np.float16, shape=(len(c), 2, 1024))
                for s, c in chosen.items()}
        all_rows = np.concatenate([chosen[s] for s in ("train", "val", "test")])
        all_split = np.concatenate([np.full(len(chosen[s]), i) for i, s in enumerate(("train", "val", "test"))])
        all_pos = np.concatenate([np.arange(len(chosen[s])) for s in ("train", "val", "test")])
        order = np.argsort(all_rows, kind="stable")
        all_rows, all_split, all_pos = all_rows[order], all_split[order], all_pos[order]
        names = ("train", "val", "test")
        chunk = 65536
        for a0 in range(0, N, chunk):
            b0 = min(N, a0 + chunk)
            i0, i1 = np.searchsorted(all_rows, a0), np.searchsorted(all_rows, b0)
            if i1 <= i0:
                continue
            block = X[a0:b0]                                   # (n, 1024, 2) float32
            rows = all_rows[i0:i1] - a0
            sel = block[rows].transpose(0, 2, 1).astype(np.float32)
            rms = np.sqrt((sel ** 2).sum(axis=1, keepdims=True).mean(axis=2, keepdims=True)) + 1e-8
            sel = (sel / rms).astype(np.float16)
            for si in range(3):
                mk = all_split[i0:i1] == si
                if mk.any():
                    outs[names[si]][all_pos[i0:i1][mk]] = sel[mk]
            if (a0 // chunk) % 8 == 0:
                log(f"[radioml] read {b0}/{N} rows ({time.time() - t0:.0f} s)")
        for s in names:
            outs[s].flush()
            np.save(os.path.join(d, f"y_{s}.npy"), labels_all[chosen[s]])
            np.save(os.path.join(d, f"snr_{s}.npy"), snr_all[chosen[s]])
            np.save(os.path.join(d, f"rows_{s}.npy"), chosen[s])
    json.dump({"reused_hdc_splits": bool(reuse_ok),
               "sizes": {s: int(len(chosen[s])) for s in chosen},
               "fracs": fracs, "seconds": round(time.time() - t0, 1)}, open(done, "w"), indent=2)
    return d

class GPULoader:
    """Whole split resident on the GPU; augmentation done on the GPU."""
    def __init__(self, x: torch.Tensor, y: torch.Tensor, batch: int, shuffle: bool,
                 kind: str, augment: bool = False):
        self.x, self.y, self.batch, self.shuffle = x, y, batch, shuffle
        self.kind, self.augment = kind, augment
        if kind in NORM:
            m, s = NORM[kind]
            c = m.numel()
            self.mean = m.view(1, c, 1, 1).to(DEVICE); self.std = s.view(1, c, 1, 1).to(DEVICE)
    def __len__(self):
        return math.ceil(self.x.shape[0] / self.batch)
    def _prep(self, xb: torch.Tensor) -> torch.Tensor:
        if self.kind == "radioml":
            return xb.float()
        xb = xb.float().div_(255.0)
        if self.kind == "fashion":
            xb = xb.unsqueeze(1)
        else:
            xb = xb.permute(0, 3, 1, 2)
        xb = (xb - self.mean) / self.std
        if self.augment and self.kind == "cifar":
            B = xb.shape[0]
            xp = F.pad(xb, (4, 4, 4, 4), mode="reflect")
            ox = torch.randint(0, 9, (B,), device=xb.device)
            oy = torch.randint(0, 9, (B,), device=xb.device)
            ar = torch.arange(32, device=xb.device)
            rows = (oy[:, None] + ar[None, :])[:, :, None].expand(B, 32, 32)
            cols = (ox[:, None] + ar[None, :])[:, None, :].expand(B, 32, 32)
            bidx = torch.arange(B, device=xb.device)[:, None, None].expand(B, 32, 32)
            xb = xp.permute(0, 2, 3, 1)[bidx, rows, cols].permute(0, 3, 1, 2)
            flip = torch.rand(B, device=xb.device) < 0.5
            xb = torch.where(flip[:, None, None, None], xb.flip(3), xb)
        return xb.contiguous()
    def __iter__(self):
        n = self.x.shape[0]
        idx = torch.randperm(n, device=self.x.device) if self.shuffle else torch.arange(n, device=self.x.device)
        for i in range(0, n, self.batch):
            j = idx[i:i + self.batch]
            yield self._prep(self.x[j]), self.y[j]

def load_dataset(name: str, batch: int) -> Dict[str, GPULoader]:
    if name in ("fashion", "cifar"):
        z = np.load(cache_vision(name))
        t = lambda a: torch.from_numpy(a).to(DEVICE)
        return {
            "train": GPULoader(t(z["x_train"]), t(z["y_train"]).long(), batch, True, name, augment=True),
            "val": GPULoader(t(z["x_val"]), t(z["y_val"]).long(), 1024, False, name),
            "test": GPULoader(t(z["x_test"]), t(z["y_test"]).long(), 1024, False, name),
        }
    d = cache_radioml()
    out = {}
    for s in ("train", "val", "test"):
        x = torch.from_numpy(np.load(os.path.join(d, f"x_{s}.npy"))).to(DEVICE)
        y = torch.from_numpy(np.load(os.path.join(d, f"y_{s}.npy"))).long().to(DEVICE)
        out[s] = GPULoader(x, y, batch if s == "train" else 4096, s == "train", "radioml")
    return out

# ---------------------------- train / eval ----------------------------------
def train_one_epoch(model: nn.Module, loader: GPULoader, opt, p: float, max_iters: Optional[int] = None) -> float:
    model.train(); set_p(model, p)
    tot, n = 0.0, 0
    for it, (xb, yb) in enumerate(loader):
        if max_iters is not None and it >= max_iters:
            break
        with torch.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=USE_AMP):
            loss = F.cross_entropy(model(xb), yb)
        opt.zero_grad(set_to_none=True)
        SCALER.scale(loss).backward()
        SCALER.step(opt)
        SCALER.update()
        tot += float(loss.detach()) * yb.shape[0]; n += yb.shape[0]
    set_p(model, 0.0)
    return tot / max(1, n)

@torch.no_grad()
def evaluate(model: nn.Module, loader: GPULoader) -> float:
    model.eval()
    correct, n = 0, 0
    for xb, yb in loader:
        with torch.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=USE_AMP):
            pred = model(xb).argmax(1)
        correct += int((pred == yb).sum()); n += yb.shape[0]
    return correct / max(1, n)

@torch.no_grad()
def snapshot_codes(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {n: m.deploy()["codes"].clone() for n, m in qlayers(model) if m.quant != "fp32"}

# ============================================================================
# 2) STAGE 0a: datasets
# ============================================================================
log("\n[0a] Caching datasets")
for ds in ("fashion", "cifar"):
    t0 = time.time()
    p = cache_vision(ds)
    z = np.load(p)
    REPORT["data"][ds] = {k: list(z[k].shape) for k in z.files}
    log(f"  {ds}: " + ", ".join(f"{k}={tuple(z[k].shape)}" for k in z.files) + f" ({time.time() - t0:.1f} s)")
t0 = time.time()
rd = cache_radioml()
REPORT["data"]["radioml"] = json.load(open(os.path.join(rd, "DONE.json")))
log(f"  radioml: {REPORT['data']['radioml']} ({time.time() - t0:.1f} s)")

# ============================================================================
# 3) STAGE 0b: unit tests
# ============================================================================
log("\n[0b] Unit tests")
UT = REPORT["unit_tests"]

def record(name: str, ok: bool, detail: str = "") -> None:
    UT[name] = {"pass": bool(ok), "detail": detail}
    log(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" | {detail}" if detail else ""))

xb_f = torch.randn(64, 1, 28, 28, device=DEVICE)
yb_f = torch.randint(0, 10, (64,), device=DEVICE)

# T1 the earlier-version defect: ternarisation with torch.where and no STE gives no gradient
def legacy_ternarize(w, delta):
    out = torch.zeros_like(w)
    out = torch.where(w > delta, torch.ones_like(out), out)
    return torch.where(w < -delta, -torch.ones_like(out), out)
w_leg = nn.Parameter(torch.randn(16, 8, device=DEVICE))
y_leg = F.linear(torch.randn(4, 8, device=DEVICE), legacy_ternarize(w_leg, 0.5 * w_leg.detach().abs().mean()))
try:
    y_leg.sum().backward()
    leg_grad = w_leg.grad
except RuntimeError:
    leg_grad = None
record("legacy_TWN_has_no_gradient (reproduces submitted defect)", leg_grad is None,
       "grad is None: latent weights of the submitted TWN baseline were never updated")

# T2 gradients reach every quantised layer in every arm
for arm in ARMS:
    set_seed(0)
    m = build_model("fashion", arm)
    m.train(); set_p(m, 0.3)
    F.cross_entropy(m(xb_f), yb_f).backward()
    bad = []
    for n, l in qlayers(m):
        g = l.weight.grad
        if g is None or not torch.isfinite(g).all() or float(g.abs().sum()) == 0.0:
            bad.append(n)
        if l.quant == "ttq" and (l.wp.grad is None or float(l.wp.grad.abs()) == 0.0 or l.wn.grad is None):
            bad.append(n + ".wp/wn")
        if l.quant == "lsq" and (l.s.grad is None or float(l.s.grad.abs()) == 0.0):
            bad.append(n + ".s")
    record(f"gradient_reaches_latent_weights[{arm}]", not bad, "missing: " + ", ".join(bad) if bad else "")

# T3 ternary states change during training (the check that the submitted logs fail)
for arm in ("TWN", "TTQ", "LSQ", "TWN_GN", "STL"):
    set_seed(0)
    m = build_model("fashion", arm)
    opt = make_optimizer(m, 5e-3, 0.0)
    before = snapshot_codes(m)
    m.train(); set_p(m, 0.2)
    for _ in range(30):
        loss = F.cross_entropy(m(xb_f), yb_f)
        opt.zero_grad(); loss.backward(); opt.step()
    after = snapshot_codes(m)
    frac = float(np.mean([float((before[k] != after[k]).float().mean()) for k in before]))
    record(f"ternary_states_change[{arm}]", frac > 0.001, f"mean fraction of codes changed = {frac:.4f}")

# T4 lesion rate and eval-mode behaviour
set_seed(1)
l = QConv2d(64, 64, 3, padding=1, arm=dict(ARMS["STL"], rescale=False)).to(DEVICE)
codes = l.deploy()["codes"]
act = codes != 0
l.train(); l.p = 0.3
rates = []
with torch.no_grad():
    for _ in range(20):
        w = l.qweight()
        rates.append(float(((w == 0) & act).float().sum() / act.float().sum()))
l.eval()
with torch.no_grad():
    same = torch.allclose(l.qweight(), QBase.from_deploy(l.deploy()), atol=1e-6)
r = float(np.mean(rates))
record("lesion_rate_matches_p", abs(r - 0.3) < 0.01, f"observed {r:.4f} for p = 0.3")
record("no_lesion_in_eval_mode", same)

# T5 backward semantics: unmasked backward keeps gradients at lesioned positions, masked removes them
for mb in (False, True):
    set_seed(2)
    l = QConv2d(16, 16, 3, padding=1, arm=dict(ARMS["STL"], rescale=False, masked_bwd=mb)).to(DEVICE)
    l.train(); l.p = 0.5
    act = l.deploy()["codes"] != 0
    w = l.qweight()
    R = torch.randn_like(w)
    (w * R).sum().backward()
    lesioned = (w.detach() == 0) & act
    g_les = l.weight.grad[lesioned].abs().mean()
    ok = (float(g_les) > 0) if not mb else (float(g_les) == 0.0)
    record(f"backward_semantics[masked_bwd={mb}]", ok, f"mean |grad| at lesioned weights = {float(g_les):.4f}")

# T6 rescaling keeps the expected weight unbiased
for rs in (True, False):
    set_seed(3)
    l = QLinear(256, 256, arm=dict(ARMS["STL"], rescale=rs)).to(DEVICE)
    l.train(); l.p = 0.4
    with torch.no_grad():
        base = QBase.from_deploy(l.deploy())
        acc = torch.zeros_like(base)
        for _ in range(200):
            acc += l.qweight()
        ratio = float((acc / 200)[base != 0].abs().mean() / base[base != 0].abs().mean())
    target = 1.0 if rs else 0.6
    record(f"expected_weight_ratio[rescale={rs}]", abs(ratio - target) < 0.02, f"E[w_eff]/w_q = {ratio:.3f} (target {target})")

# T7 deployment format round trip
for arm in ARMS:
    set_seed(4)
    m = build_model("fashion", arm).eval()
    with torch.no_grad():
        errs = [float((l.qweight() - QBase.from_deploy(l.deploy())).abs().max()) for _, l in qlayers(m)]
    record(f"deploy_round_trip[{arm}]", max(errs) < 1e-5, f"max abs error {max(errs):.2e}")

# T8 override path used for fault injection
set_seed(5)
m = build_model("fashion", "TWN").eval()
with torch.no_grad():
    y0 = m(xb_f)
    n0, l0 = qlayers(m)[0]
    l0.override = torch.zeros_like(l0.weight)
    y1 = m(xb_f)
    clear_overrides(m)
    y2 = m(xb_f)
record("override_changes_output_and_clears", (not torch.allclose(y0, y1)) and torch.allclose(y0, y2))

# T9 magnitude pruning to a target sparsity, and pruned weights stay at zero
set_seed(6)
m = build_model("fashion", "FP32")
set_prune_masks(m, {n: 0.4 for n, _ in qlayers(m)})
opt = make_optimizer(m, 1e-2, 0.0)
m.train()
for _ in range(5):
    loss = F.cross_entropy(m(xb_f), yb_f); opt.zero_grad(); loss.backward(); opt.step()
sp = layer_sparsity(m)
record("pruning_sparsity_and_persistence", all(abs(v - 0.4) < 0.01 for v in sp.values()),
       "per-layer zero fraction " + ", ".join(f"{k}={v:.3f}" for k, v in sp.items()))

# T10 identical seeds give identical initialisation
set_seed(7); a = build_model("cifar", "STL")
set_seed(7); b = build_model("cifar", "STL")
same = all(torch.equal(p1, p2) for p1, p2 in zip(a.parameters(), b.parameters()))
record("deterministic_initialisation", same)
del a, b

# T11 GPU augmentation shape and range
z = np.load(cache_vision("cifar"))
L = GPULoader(torch.from_numpy(z["x_train"][:64]).to(DEVICE), torch.zeros(64, dtype=torch.long, device=DEVICE),
              64, True, "cifar", augment=True)
xa, _ = next(iter(L))
record("cifar_gpu_augmentation", tuple(xa.shape) == (64, 3, 32, 32) and bool(torch.isfinite(xa).all()),
       f"batch {tuple(xa.shape)}, mean {float(xa.mean()):.3f}, std {float(xa.std()):.3f}")

n_fail = sum(1 for v in UT.values() if not v["pass"])
log(f"  unit tests: {len(UT) - n_fail}/{len(UT)} passed")
if n_fail:
    log("  WARNING: failures above must be resolved before Stage 1.")

# ============================================================================
# 4) STAGE 0c: one-epoch timing of every arm on every dataset
# ============================================================================
log("\n[0c] Timing runs (1 epoch per arm, p = %.2f for perturbed arms)" % cfg.timing_p)
BS = {"fashion": cfg.bs_fashion, "cifar": cfg.bs_cifar, "radioml": cfg.bs_radioml}
timing_rows = []
for ds in ("fashion", "cifar", "radioml"):
    data = load_dataset(ds, BS[ds])
    n_train = data["train"].x.shape[0]
    # evaluation time of one full test pass (used for fault-sweep projection)
    for arm in ARMS:
        set_seed(0)
        model = build_model(ds, arm)
        opt = make_optimizer(model, cfg.timing_lr, 5e-4)
        before = snapshot_codes(model)
        max_iters = 3 if SMOKE else None
        sync(); t0 = time.time()
        loss = train_one_epoch(model, data["train"], opt, cfg.timing_p if ARMS[arm]["noise"] != "none" else 0.0, max_iters)
        sync(); t_ep = time.time() - t0
        sync(); t0 = time.time()
        acc = evaluate(model, data["val"])
        sync(); t_val = time.time() - t0
        sync(); t0 = time.time()
        _ = evaluate(model, data["test"])
        sync(); t_test = time.time() - t0
        after = snapshot_codes(model)
        changed = float(np.mean([float((before[k] != after[k]).float().mean()) for k in before])) if before else float("nan")
        n_params = sum(p.numel() for p in model.parameters())
        ok_learn = acc > CHANCE[ds] + 0.05 or SMOKE
        ok_codes = (not before) or changed > 0.001
        row = dict(dataset=ds, arm=arm, n_train=int(n_train), params=int(n_params),
                   sec_per_epoch=round(t_ep, 2), sec_val=round(t_val, 2), sec_test_pass=round(t_test, 2),
                   train_loss=round(loss, 4), val_acc=round(acc, 4),
                   frac_codes_changed=None if math.isnan(changed) else round(changed, 4),
                   learns=bool(ok_learn), codes_move=bool(ok_codes))
        timing_rows.append(row)
        flag = "" if (ok_learn and ok_codes) else "  <-- CHECK"
        log(f"  {ds:8s} {arm:8s} | {t_ep:6.1f} s/epoch | val acc {acc:.4f} | codes changed "
            f"{'n/a' if row['frac_codes_changed'] is None else f'{changed:.4f}'}{flag}")
        del model, opt
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
    del data
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
REPORT["timing"] = timing_rows
try:
    import pandas as pd
    pd.DataFrame(timing_rows).to_csv(os.path.join(OUT_DIR, "timing.csv"), index=False)
except Exception as e:
    log(f"  (could not write timing.csv: {e})")

# ============================================================================
# 5) STAGE 0d: RL environments
# ============================================================================
log("\n[0d] RL environments")
rl = REPORT["rl"]
if SMOKE:
    rl["skipped"] = "smoke test"
    log("  skipped (smoke test)")
else:
    try:
        def _pip(*pkgs):
            return subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs]).returncode == 0
        try:
            import gymnasium as gym, mujoco  # noqa: F401
        except ImportError:
            log("  installing gymnasium + MuJoCo from pip (one-off)")
            _pip("gymnasium[mujoco]>=1.0")
        try:
            import Box2D  # noqa: F401
        except ImportError:
            log("  installing Box2D from pip (one-off; may fail on Windows without C++ build tools)")
            _pip("swig"); _pip("gymnasium[box2d]>=1.0")
        import gymnasium as gym
        rl["gymnasium"] = gym.__version__
        for env_id in ("LunarLander-v3", "Hopper-v5"):
            try:
                envs = gym.vector.SyncVectorEnv([lambda e=env_id: gym.make(e) for _ in range(8)])
                obs, _ = envs.reset(seed=0)
                obs_dim = int(np.prod(envs.single_observation_space.shape))
                act_space = envs.single_action_space
                n_out = int(act_space.n) if hasattr(act_space, "n") else int(np.prod(act_space.shape))
                pol = nn.Sequential(nn.Linear(obs_dim, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, n_out))
                steps = 0; t0 = time.time()
                while steps < 8000:
                    with torch.no_grad():
                        _ = pol(torch.as_tensor(obs, dtype=torch.float32))
                    obs, r, term, trunc, _ = envs.step(envs.action_space.sample())
                    steps += 8
                sps = steps / (time.time() - t0)
                envs.close()
                rl[env_id] = {"ok": True, "env_steps_per_sec_8envs": round(sps, 1), "obs_dim": obs_dim, "n_out": n_out}
                log(f"  {env_id}: OK | {sps:.0f} env steps/s with 8 synchronous envs (one process)")
            except Exception as e:
                rl[env_id] = {"ok": False, "error": repr(e)}
                log(f"  {env_id}: FAILED | {e!r}")
    except Exception as e:
        rl["install_error"] = repr(e)
        log(f"  gymnasium import failed: {e!r}  (install: conda install -c conda-forge box2d-py; pip install \"gymnasium[mujoco]>=1.0\")")

# ============================================================================
# 6) STAGE 0e: Yosys
# ============================================================================
log("\n[0e] Yosys synthesis check")
ys = REPORT["yosys"]
if SMOKE:
    ys["skipped"] = "smoke test"; log("  skipped (smoke test)")
else:
    try:
        # Yosys via pip (YoWASP build: WebAssembly, runs on Windows/Linux/macOS, includes ABC)
        try:
            import yowasp_yosys  # noqa: F401
        except ImportError:
            log("  installing yowasp-yosys from pip (one-off)")
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "yowasp-yosys"], check=True)
        runner = [sys.executable, "-c",
                  "import sys; from yowasp_yosys import run_yosys; sys.exit(run_yosys(sys.argv[1:]))"]
        vdir = os.path.join(OUT_DIR, "yosys_test"); os.makedirs(vdir, exist_ok=True)
        ver = subprocess.run(runner + ["-V"], capture_output=True, text=True, cwd=vdir).stdout.strip().splitlines()[-1]
        open(os.path.join(vdir, "mac8.v"), "w").write(
            "module mac8(input signed [7:0] a, input signed [7:0] b, input signed [19:0] acc,\n"
            "            output signed [19:0] y);\n  assign y = acc + a * b;\nendmodule\n")
        script = ("read_verilog mac8.v; synth -top mac8 -flatten; "
                  "abc -g AND,NAND,OR,NOR,XOR,XNOR,MUX; opt_clean; tee -o stat.txt stat")
        res = subprocess.run(runner + ["-q", "-p", script], cwd=vdir, capture_output=True, text=True)
        out = open(os.path.join(vdir, "stat.txt")).read() if os.path.exists(os.path.join(vdir, "stat.txt")) else res.stdout + res.stderr
        cells = None
        for line in out.splitlines():
            s_ = line.strip()
            if s_.lower().startswith("number of cells"):
                try:
                    cells = int(s_.split(":")[-1].strip().split()[0])
                except Exception:
                    pass
            elif s_.endswith(" cells") and s_.split()[0].isdigit():
                cells = int(s_.split()[0])
        ys.update({"version": ver, "ok": cells is not None, "mac8_cells_generic_gates": cells})
        log(f"  {ver} | 8-bit MAC (20-bit accumulator) -> {cells} generic gates")
        if cells is None:
            ys["raw_output_tail"] = out[-2000:]
            log("  could not parse the cell count; raw output saved in report.json")
    except Exception as e:
        ys.update({"ok": False, "error": repr(e)})
        log(f"  FAILED: {e!r}")

# ============================================================================
# 7) STAGE 0f: compute projection
# ============================================================================
log("\n[0f] Compute projection for the full revision")
proj = {}
for ds in ("fashion", "cifar", "radioml"):
    rows = [r for r in timing_rows if r["dataset"] == ds]
    s_ep = float(np.mean([r["sec_per_epoch"] for r in rows]))
    s_test = float(np.mean([r["sec_test_pass"] for r in rows]))
    n_arms = len(ARMS) + 1                                   # + FP32_PRUNE (fine-tune counted as a full run)
    E = cfg.plan_epochs[ds]
    main = n_arms * cfg.plan_seeds * E * s_ep
    tuning = cfg.plan_tuning_runs[ds] * E * s_ep
    ablation = cfg.plan_ablation_runs_cifar * E * s_ep if ds == "cifar" else 0.0
    faults = (cfg.plan_fault_conditions * cfg.plan_fault_masks * cfg.plan_bn_modes
              * n_arms * cfg.plan_seeds * s_test * 1.3)       # 1.3 covers BN recalibration passes
    proj[ds] = {k: round(v / 3600.0, 2) for k, v in
                dict(tuning_h=tuning, main_h=main, ablation_h=ablation, faults_h=faults).items()}
    proj[ds]["sec_per_epoch_mean"] = round(s_ep, 2)
    proj[ds]["sec_test_pass_mean"] = round(s_test, 2)
rl_h = None
if not SMOKE and all(REPORT["rl"].get(e, {}).get("ok") for e in ("LunarLander-v3", "Hopper-v5")):
    sps = np.mean([REPORT["rl"][e]["env_steps_per_sec_8envs"] for e in ("LunarLander-v3", "Hopper-v5")])
    # PPO update overhead roughly doubles wall time; runs execute in parallel processes
    rl_h = cfg.plan_rl_runs * cfg.plan_rl_steps / sps * 2.0 / cfg.plan_rl_parallel / 3600.0
proj["rl_wall_h"] = None if rl_h is None else round(float(rl_h), 2)
gpu_total = sum(sum(v for k, v in proj[d].items() if k.endswith("_h")) for d in ("fashion", "cifar", "radioml"))
proj["gpu_total_h_excluding_rl"] = round(gpu_total, 2)
REPORT["projection"] = proj
for ds in ("fashion", "cifar", "radioml"):
    p = proj[ds]
    log(f"  {ds:8s} | {p['sec_per_epoch_mean']:6.1f} s/epoch | tuning {p['tuning_h']:5.2f} h | main {p['main_h']:5.2f} h"
        f" | ablation {p['ablation_h']:5.2f} h | faults {p['faults_h']:5.2f} h")
log(f"  RL (wall time, {cfg.plan_rl_parallel} parallel processes): "
    f"{'n/a' if rl_h is None else f'{rl_h:.1f} h'}")
log(f"  GPU total excluding RL: {gpu_total:.1f} h")

# ============================================================================
# 8) Save report
# ============================================================================
REPORT["config"] = asdict(cfg)
json.dump(REPORT, open(os.path.join(OUT_DIR, "report.json"), "w"), indent=2, default=str)
open(os.path.join(OUT_DIR, "report.txt"), "w").write("\n".join(LOG_LINES))
log("\n" + "=" * 78)
log(f"Unit tests failed: {n_fail}")
bad_rows = [r for r in timing_rows if not (r["learns"] and r["codes_move"])]
log(f"Timing rows flagged: {len(bad_rows)}")
log(f"Report saved to {OUT_DIR}")
log("=" * 78)