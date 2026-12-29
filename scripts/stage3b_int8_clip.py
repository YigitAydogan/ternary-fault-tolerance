# ============================================================================
# Ternary-weight fault tolerance | STAGE 3b: INT8 storage and range clipping
# ----------------------------------------------------------------------------
# Run locally:  python stage3b_int8_clip.py
# Requires the Stage 2 checkpoints, the data cache and (for the comparison
# tables) Stage 3's fault_results.csv.
#
# Purpose: FP32 storage is a weak baseline for bit faults, because one fault
# in the top exponent bit can produce a weight of about 1e38 or NaN. This
# stage re-evaluates every FP32-storage model (FP32, FP32_PRUNE, FP32_DC at
# all p_max) under the same bit faults in two stronger formats, without
# retraining:
#   int8      post-training symmetric INT8, one scale per output channel
#             (scale = max|w| / 127), weights stored as 8-bit two's complement.
#             The pattern 10000000 decodes to -128, as in real hardware.
#   fp32_clip FP32 storage with range restriction after the memory read:
#             each weight is clamped to its layer's clean [min, max] and NaN is
#             replaced by 0 (a standard low-cost protection).
# Faults: stuck-at-0 and stuck-at-1 at BER in {1e-6, 1e-5, 1e-4, 1e-3, 1e-2},
# 5 masks each, no BatchNorm recalibration (as for the Stage 3 bit faults).
# fp32_clip uses exactly the same faulty bit positions as Stage 3's FP32
# runs, so the effect of clipping is a paired comparison. A bit-position
# experiment (BER 1e-3, strict FP32 evaluation) is run for INT8 on FP32 and
# FP32_DC_p0.2.
#
# Outputs: ROOT/stage3b/results/<dataset>/<tag>_s<seed>.json
#          ROOT/stage3b/fault_results_3b.csv
#          ROOT/stage3b/report.txt  (tables include the Stage 3 FP32 and
#                                    ternary rows for direct comparison)
# Re-running resumes: finished models are skipped.
# ============================================================================

import os, sys, json, time, math, shutil, subprocess, random, platform, copy, itertools, zlib
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SMOKE = os.environ.get("STL_SMOKE") == "1"   # local CPU check only; leave unset

@dataclass
class CFG:
    root: str = "C:/STL_Revision"           # <-- project folder (same as earlier stages)
    radioml_h5: str = "C:/STL_Revision/raw/GOLD_XYZ_OSC.0001_1024.hdf5"
    radioml_idx_dir: str = "C:/STL_Revision/raw/hdc_amc_indices"
    radioml_train_frac: float = 0.25
    radioml_val_frac: float = 0.20
    radioml_test_frac: float = 0.50
    split_seed: int = 2026
    vision_val_size: int = 5000

    datasets: Tuple[str, ...] = ("fashion", "cifar", "radioml")
    seeds: Tuple[int, ...] = (1, 2, 3, 4, 5)
    batch: Dict[str, int] = field(default_factory=lambda: {"fashion": 256, "cifar": 512, "radioml": 1024})
    radioml_sweep_frac: float = 0.25

    bers: Tuple[float, ...] = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)
    masks: int = 5
    formats: Tuple[str, ...] = ("int8", "fp32_clip")
    fp32_storage_arms: Tuple[str, ...] = ("FP32", "FP32_PRUNE", "FP32_DC")
    ternary_reference_tags: Tuple[str, ...] = ("TWN", "STL_p0.2", "TWN_GN_p0.2")
    bitpos_tags: Tuple[str, ...] = ("FP32", "FP32_DC_p0.2")
    bitpos_ber: float = 1e-3
    bitpos_masks: int = 3
    bn_recal_batches: int = 50
    block_size: int = 64

cfg = CFG()
PROJECT_DIR = cfg.root
DATA_DIR = os.path.join(PROJECT_DIR, "data")
S2_DIR = os.path.join(PROJECT_DIR, "stage2")
S3_DIR = os.path.join(PROJECT_DIR, "stage3")
OUT_DIR = os.path.join(PROJECT_DIR, "stage3b")
if SMOKE:
    PROJECT_DIR = "/tmp/STL_Revision"
    DATA_DIR = os.path.join(PROJECT_DIR, "data")
    S2_DIR = os.path.join(PROJECT_DIR, "stage2")
    S3_DIR = os.path.join(PROJECT_DIR, "stage3")
    OUT_DIR = os.path.join(PROJECT_DIR, "stage3b")
    cfg.datasets = ("fashion", "radioml")
    cfg.seeds = (1, 2)
    cfg.bers = (1e-4, 1e-2)
    cfg.masks = 1
    cfg.bitpos_masks = 1
RES_DIR = os.path.join(OUT_DIR, "results")
os.makedirs(RES_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"
BF16_OK = DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()
AMP_DTYPE = torch.bfloat16 if BF16_OK else torch.float16
SCALER = torch.amp.GradScaler("cuda", enabled=(USE_AMP and not BF16_OK))
if DEVICE.type == "cuda":
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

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
# 2) Training utilities (identical to Stage 1)
# ============================================================================
def lr_lambda_factory(total_steps: int, warm_frac: float):
    warm = max(1, int(warm_frac * total_steps))
    def f(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        prog = (step - warm) / max(1, total_steps - warm)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    return f

def p_schedule(epoch: int, total: int, p_max: float) -> float:
    """epoch is 1-based. 0 during warm-up, linear ramp, then held at p_max."""
    w = max(1, int(round(cfg.warmup_frac_p * total)))
    e = max(w + 1, int(round(cfg.ramp_end_frac_p * total)))
    if epoch <= w:
        return 0.0
    return float(p_max) * min(1.0, (epoch - w) / (e - w))

def train_epoch_sched(model, loader, opt, sched, p: float) -> float:
    model.train(); set_p(model, p)
    tot, n = 0.0, 0
    for xb, yb in loader:
        with torch.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=USE_AMP):
            loss = F.cross_entropy(model(xb), yb)
        if not torch.isfinite(loss):
            set_p(model, 0.0)
            return float("nan")
        opt.zero_grad(set_to_none=True)
        SCALER.scale(loss).backward()
        SCALER.step(opt); SCALER.update()
        sched.step()
        tot += float(loss.detach()) * yb.shape[0]; n += yb.shape[0]
    set_p(model, 0.0)
    return tot / max(1, n)

@torch.no_grad()
def eval_stuck_at_zero(model, loader, rates, n_masks) -> Dict[str, float]:
    """Random stuck-at-zero faults on the stored (deployed) quantised weights.
    Mask k at rate index r uses a fixed generator seed, so masks are identical
    across arms that share an architecture (paired comparison)."""
    model.eval()
    base = {n: QBase.from_deploy(m.deploy()).float() for n, m in qlayers(model)}
    out = {}
    for ri, r in enumerate(rates):
        accs = []
        for k in range(n_masks):
            g = torch.Generator(device=DEVICE); g.manual_seed(10_000 + 100 * ri + k)
            for n, m in qlayers(model):
                w = base[n]
                keep = (torch.rand(w.shape, generator=g, device=DEVICE) >= r).to(w.dtype)
                m.override = w * keep
            accs.append(evaluate(model, loader))
        clear_overrides(model)
        out[f"{r:g}"] = float(np.mean(accs))
    return out

@torch.no_grad()
def recalibrate_bn(model, loader, n_batches: int) -> None:
    """Re-estimates BatchNorm running statistics on clean training batches."""
    bns = [m for m in model.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]
    moms = [bn.momentum for bn in bns]
    for bn in bns:
        bn.reset_running_stats(); bn.momentum = None
    model.train(); set_p(model, 0.0)
    for i, (xb, _) in enumerate(loader):
        if i >= n_batches:
            break
        with torch.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=USE_AMP):
            model(xb)
    for bn, mo in zip(bns, moms):
        bn.momentum = mo
    model.eval()

def warm_start(model: nn.Module, ckpt: str) -> None:
    sd = torch.load(ckpt, map_location=DEVICE)
    res = model.load_state_dict(sd, strict=False)
    unexpected = [k for k in res.unexpected_keys]
    if unexpected:
        raise RuntimeError(f"unexpected keys in warm start: {unexpected[:5]}")
    for _, m in qlayers(model):
        m.reset_quant_params()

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

@torch.no_grad()
def evaluate_strict(model, loader) -> float:
    """Full FP32 evaluation: no autocast, no TF32."""
    prev = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model.eval()
    correct, n = 0, 0
    for xb, yb in loader:
        pred = model(xb).argmax(1)
        correct += int((pred == yb).sum()); n += yb.shape[0]
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prev
    return correct / max(1, n)

def bn_snapshot(model) -> Dict[str, torch.Tensor]:
    return {k: v.clone() for k, v in model.state_dict().items()
            if k.endswith("running_mean") or k.endswith("running_var") or k.endswith("num_batches_tracked")}

def load_stage2_model(ds: str, rec: Dict, ckpt: str) -> nn.Module:
    arm = rec["arm"]
    if arm == "FP32_PRUNE":
        model = build_model(ds, "FP32")
    else:
        model = build_model(ds, arm, rec.get("layer_overrides") or {})
    sd = torch.load(ckpt, map_location=DEVICE, weights_only=True)
    for n, m in qlayers(model):
        if f"{n}.prune_mask" in sd:
            m.prune_mask = torch.ones_like(m.weight)
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model

def conditions_for(is_fp32: bool) -> List[Dict]:
    out = []
    for r in cfg.saz_rates:
        out.append({"kind": "saz", "level": r, "sa": "-", "enc": "-"})
    for r in cfg.nz_rates:
        out.append({"kind": "saz_nonzero", "level": r, "sa": "-", "enc": "-"})
    for r in cfg.block_rates:
        out.append({"kind": "block", "level": r, "sa": "-", "enc": "-"})
    encs = ["ieee754"] if is_fp32 else ["signmag", "twos"]
    for ber in cfg.bers:
        for sa in (0, 1):
            for e in encs:
                out.append({"kind": "bit", "level": ber, "sa": sa, "enc": e})
    return out

def bitpos_conditions(is_fp32: bool) -> List[Dict]:
    out = []
    nb = 32 if is_fp32 else 2
    encs = ["ieee754"] if is_fp32 else ["signmag", "twos"]
    for e in encs:
        for b in range(nb):
            for sa in (0, 1):
                out.append({"kind": "bitpos", "level": cfg.bitpos_ber, "sa": sa, "enc": e, "bit": b})
    return out

def run_condition(model, layers, f: Dict, k: int, loader, recal: bool, train_loader,
                  strict: bool = False) -> Tuple[float, float, float]:
    """Injects mask k of condition f, evaluates, clears. Returns accuracy,
    fraction of quantised weights whose value changed, fraction non-finite."""
    # seed excludes the encoding, so both ternary encodings see the same faulty bit positions
    s = cond_seed(f["kind"], f["level"], f["sa"], f.get("bit", "-"), k)
    gen = torch.Generator(device=DEVICE); gen.manual_seed(s)
    changed, nonfinite, total = 0, 0, 0
    for li, (n, m, d, dense) in enumerate(layers):
        rng = np.random.default_rng(s + 7919 * li)
        enc = f["enc"] if f["enc"] not in ("-", "ieee754") else "signmag"
        w = fault_dense(d, dense, f, enc, gen, rng)
        changed += int((w != dense).sum()); nonfinite += int((~torch.isfinite(w)).sum()); total += w.numel()
        m.override = w
    if recal:
        snap = bn_snapshot(model)
        recalibrate_bn(model, train_loader, cfg.bn_recal_batches)
    acc = evaluate_strict(model, loader) if strict else evaluate(model, loader)
    if recal:
        model.load_state_dict(snap, strict=False)
    clear_overrides(model)
    model.eval()
    return acc, changed / max(1, total), nonfinite / max(1, total)

def subset_loader(loader: GPULoader, frac: float, seed: int) -> GPULoader:
    y = loader.y.detach().cpu().numpy()
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        keep.append(rng.choice(idx, max(1, int(round(frac * len(idx)))), replace=False))
    keep = torch.from_numpy(np.sort(np.concatenate(keep))).to(loader.x.device)
    return GPULoader(loader.x[keep], loader.y[keep], loader.batch, False, loader.kind)

# ============================================================================

# ============================================================================
# 4) INT8 and clipped-FP32 storage
# ============================================================================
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

def build_layers(model) -> List[Dict]:
    out = []
    for n, m in qlayers(model):
        d = m.deploy()
        dense = QBase.from_deploy(d).float()
        q, sc = int8_quantise(dense)
        out.append(dict(name=n, m=m, d=d, dense=dense, lo=float(dense.min()), hi=float(dense.max()),
                        q=q, scale=sc))
    return out

def set_format_weights(layers: List[Dict], fmt: str, f: Optional[Dict], k: int) -> Tuple[float, float]:
    """Writes the (possibly faulty) weights of storage format `fmt` into the
    layer overrides. f = None means no faults. Returns the fraction of weights
    whose value changed relative to the clean weights of that format, and the
    fraction that is non-finite."""
    changed = nonfinite = total = 0
    if f is not None:
        # same seed recipe as Stage 3, so fp32_clip faults match Stage 3's FP32 positions
        s = cond_seed(f["kind"], f["level"], f["sa"], f.get("bit", "-"), k)
        gen = torch.Generator(device=DEVICE); gen.manual_seed(s)
    for li, L in enumerate(layers):
        clean_fmt = L["q"].float() * L["scale"] if fmt == "int8" else L["dense"]
        if f is None:
            w = clean_fmt
        else:
            rng = np.random.default_rng(s + 7919 * li)
            if fmt == "int8":
                w = int8_bit_faults(L["q"], L["scale"], f, rng)
            elif fmt == "fp32_clip":
                w = fault_dense(L["d"], L["dense"], f, "signmag", gen, rng)
                w = torch.nan_to_num(w, nan=0.0, posinf=L["hi"], neginf=L["lo"]).clamp(L["lo"], L["hi"])
            else:
                raise ValueError(fmt)
        changed += int((w != clean_fmt).sum()); nonfinite += int((~torch.isfinite(w)).sum()); total += w.numel()
        L["m"].override = w
    return changed / max(1, total), nonfinite / max(1, total)

# ============================================================================
# 5) Main loop
# ============================================================================
log("=" * 78)
log("STAGE 3b | INT8 storage and FP32 range clipping under bit faults")
log("=" * 78)
log(json.dumps({"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                "torch": torch.__version__, "amp": str(AMP_DTYPE) if USE_AMP else "none"}))

t_all = time.time()
for ds in cfg.datasets:
    run_dir = os.path.join(S2_DIR, "runs", ds); ck_dir = os.path.join(S2_DIR, "checkpoints", ds)
    if not os.path.isdir(run_dir):
        log(f"[{ds}] no Stage 2 runs found, skipped"); continue
    models = []
    for fn in sorted(os.listdir(run_dir)):
        if not fn.endswith(".json"):
            continue
        rec = json.load(open(os.path.join(run_dir, fn)))
        if rec.get("seed") not in cfg.seeds or rec.get("diverged") or rec["arm"] not in cfg.fp32_storage_arms:
            continue
        ck = os.path.join(ck_dir, fn.replace(".json", ".pt"))
        if os.path.exists(ck):
            models.append((rec, ck))
    log(f"\n{'-' * 78}\n[{ds}] {len(models)} FP32-storage models")
    data = load_dataset(ds, cfg.batch[ds])
    sweep = data["test"] if ds != "radioml" else subset_loader(data["test"], cfg.radioml_sweep_frac, cfg.split_seed)
    log(f"[{ds}] sweep set: {sweep.x.shape[0]} samples (same subset as Stage 3)")
    out_dir = os.path.join(RES_DIR, ds); os.makedirs(out_dir, exist_ok=True)
    t_ds, executed = time.time(), 0
    for mi, (rec, ck) in enumerate(models, 1):
        tag, seed = rec["tag"], rec["seed"]
        opath = os.path.join(out_dir, f"{tag}_s{seed}.json")
        if os.path.exists(opath):
            log(f"  [{ds}] {mi:3d}/{len(models)} {tag:14s} s{seed} (cached)")
            continue
        t0 = time.time()
        model = load_stage2_model(ds, rec, ck)
        layers = build_layers(model)
        rows = []
        for fmt in cfg.formats:
            set_format_weights(layers, fmt, None, 0)
            acc = evaluate(model, sweep)
            clear_overrides(model)
            rows.append(dict(format=fmt, kind="clean", level=0.0, sa="-", bit="-", mask=0, acc=acc,
                             changed=0.0, nonfinite=0.0))
            for ber in cfg.bers:
                for sa in (0, 1):
                    f = {"kind": "bit", "level": ber, "sa": sa}
                    for k in range(cfg.masks):
                        ch, nf = set_format_weights(layers, fmt, f, k)
                        acc = evaluate(model, sweep)
                        clear_overrides(model)
                        rows.append(dict(format=fmt, kind="bit", level=ber, sa=sa, bit="-", mask=k, acc=acc,
                                         changed=ch, nonfinite=nf))
        if tag in cfg.bitpos_tags:
            set_format_weights(layers, "int8", None, 0)
            acc = evaluate_strict(model, sweep)
            clear_overrides(model)
            rows.append(dict(format="int8", kind="clean_strict_fp32", level=0.0, sa="-", bit="-", mask=0,
                             acc=acc, changed=0.0, nonfinite=0.0))
            for b in range(8):
                for sa in (0, 1):
                    f = {"kind": "bitpos", "level": cfg.bitpos_ber, "sa": sa, "bit": b}
                    for k in range(cfg.bitpos_masks):
                        ch, nf = set_format_weights(layers, "int8", f, k)
                        acc = evaluate_strict(model, sweep)
                        clear_overrides(model)
                        rows.append(dict(format="int8", kind="bitpos", level=cfg.bitpos_ber, sa=sa, bit=b,
                                         mask=k, acc=acc, changed=ch, nonfinite=nf))
        out = dict(dataset=ds, tag=tag, arm=rec["arm"], seed=seed, p_max=rec.get("p_max", 0.0),
                   n_quantised_weights=int(sum(L["dense"].numel() for L in layers)), rows=rows,
                   seconds=round(time.time() - t0, 1))
        json.dump(out, open(opath, "w"))
        executed += 1
        eta = (time.time() - t_ds) / executed * (len(models) - mi)
        cl = {r["format"]: r["acc"] for r in rows if r["kind"] == "clean"}
        s1 = {r["format"]: r["acc"] for r in rows if r["kind"] == "bit" and r["sa"] == 1 and r["level"] == max(cfg.bers) and r["mask"] == 0}
        log(f"  [{ds}] {mi:3d}/{len(models)} {tag:14s} s{seed} clean int8 {cl.get('int8', 0):.4f} "
            f"clip {cl.get('fp32_clip', 0):.4f} | SA1 BER {max(cfg.bers):.0e}: int8 {s1.get('int8', 0):.4f} "
            f"clip {s1.get('fp32_clip', 0):.4f} | {out['seconds']:5.1f} s | ETA {eta / 60:5.1f} min")
        del model, layers
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
    del data, sweep
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

# ============================================================================
# 6) Aggregation and report (with Stage 3 FP32 and ternary rows for comparison)
# ============================================================================
import pandas as pd
recs = []
for ds in cfg.datasets:
    d = os.path.join(RES_DIR, ds)
    if not os.path.isdir(d):
        continue
    for fn in sorted(os.listdir(d)):
        o = json.load(open(os.path.join(d, fn)))
        for r in o["rows"]:
            recs.append(dict(dataset=ds, tag=o["tag"], arm=o["arm"], seed=o["seed"], p_max=o["p_max"],
                             n_weights=o["n_quantised_weights"], **r))
df = pd.DataFrame(recs)
df.to_csv(os.path.join(OUT_DIR, "fault_results_3b.csv"), index=False)

s3_path = os.path.join(S3_DIR, "fault_results.csv")
s3 = pd.read_csv(s3_path) if os.path.exists(s3_path) else None
if s3 is None:
    log("(Stage 3 fault_results.csv not found: comparison rows omitted)")

def ci95(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float("nan")
    t = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}.get(len(x), 1.96)
    return t * x.std(ddof=1) / math.sqrt(len(x))

def cell(vals_per_seed) -> str:
    x = np.asarray(vals_per_seed, float)
    return f"{x.mean():.4f}+/-{ci95(x):.3f}" if len(x) else "n/a"

def seedwise(frame, extra=None) -> List[float]:
    """Mask-average per seed."""
    return list(frame.groupby("seed")["acc"].mean().values)

FP_TAGS = ["FP32", "FP32_PRUNE"] + [f"FP32_DC_p{p:g}" for p in (0.05, 0.1, 0.2, 0.4)]

log("\n" + "=" * 78)
log("BIT FAULTS BY STORAGE FORMAT (test accuracy, mean over masks, then mean +/- 95% CI over seeds)")
log("=" * 78)
for ds in cfg.datasets:
    if df.empty or ds not in set(df.dataset):
        continue
    log(f"\n[{ds}]")
    sub = df[df.dataset == ds]
    for sa in (1, 0):
        log(f"\n  stuck-at-{sa}")
        log(f"    {'arm / format':30s} {'clean':>7s} " + " ".join(f"{'BER ' + format(b, '.0e'):>13s}" for b in cfg.bers))
        for tag in FP_TAGS:
            if tag not in set(sub.tag):
                continue
            blocks = []
            if s3 is not None:
                blocks.append(("fp32 (Stage 3)", s3[(s3.dataset == ds) & (s3.tag == tag)], "s3"))
            for fmt in cfg.formats:
                blocks.append((fmt, sub[(sub.tag == tag) & (sub.format == fmt)], "s3b"))
            for name, fr, src in blocks:
                if fr.empty:
                    continue
                if src == "s3":
                    cl = fr[fr.kind == "clean"]["acc"].mean()
                    cells = [cell(seedwise(fr[(fr.kind == "bit") & (fr.level == b) & (fr.sa.astype(str) == str(sa))
                                                & (fr.recal.astype(str) == "False")])) for b in cfg.bers]
                else:
                    cl = fr[fr.kind == "clean"]["acc"].mean()
                    cells = [cell(seedwise(fr[(fr.kind == "bit") & (fr.level == b) & (fr.sa.astype(str) == str(sa))]))
                             for b in cfg.bers]
                log(f"    {tag + ' / ' + name:30s} {cl:7.4f} " + " ".join(f"{c:>13s}" for c in cells))
        if s3 is not None:
            for tag in cfg.ternary_reference_tags:
                for enc in ("signmag", "twos"):
                    fr = s3[(s3.dataset == ds) & (s3.tag == tag)]
                    if fr.empty:
                        continue
                    cl = fr[fr.kind == "clean"]["acc"].mean()
                    cells = [cell(seedwise(fr[(fr.kind == "bit") & (fr.level == b) & (fr.sa.astype(str) == str(sa))
                                                & (fr.enc == enc) & (fr.recal.astype(str) == "False")])) for b in cfg.bers]
                    log(f"    {tag + ' / ternary ' + enc:30s} {cl:7.4f} " + " ".join(f"{c:>13s}" for c in cells))

    bp = sub[sub.kind == "bitpos"]
    if not bp.empty:
        log(f"\n  INT8 bit-position sensitivity (BER {cfg.bitpos_ber:g}, strict FP32 evaluation, bit 7 = sign)")
        for tag in cfg.bitpos_tags:
            st = bp[bp.tag == tag]
            if st.empty:
                continue
            cl = sub[(sub.tag == tag) & (sub.kind == "clean_strict_fp32")]["acc"].mean()
            g = st.groupby(["sa", "bit"])["acc"].mean().reset_index()
            parts = [f"SA{int(r.sa)}/b{int(r.bit)} {r.acc:.3f}" for r in g.itertuples()]
            log(f"    {tag:14s} clean {cl:.4f}")
            log("      " + ", ".join(parts))

    # bits per weight and faulty bits per weight at the tolerance limit
    log("\n  storage cost: FP32 32 bits, INT8 8 bits (+ one FP32 scale per output channel), "
        "ternary 2 bits (+ one or two FP32 scales per layer) per quantised weight")

log(f"\nTotal time {(time.time() - t_all) / 3600:.2f} h")
open(os.path.join(OUT_DIR, "report.txt"), "w").write("\n".join(LOG_LINES))
log(f"Saved to {OUT_DIR}")
