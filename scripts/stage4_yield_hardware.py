# ============================================================================
# Ternary-weight fault tolerance | STAGE 4: chip yield, hardware synthesis,
#                                  and integer-activation check
# ----------------------------------------------------------------------------
# Run locally:  python stage4_yield_hardware.py
# Requires the Stage 2 checkpoints, Stage 3 fault_results.csv, Stage 3b
# fault_results_3b.csv and the data cache. Yosys is the pip build used in
# Stage 0 (installed automatically if missing).
#
# Part A  Yield over a production lot.
#         Each simulated chip draws its own defect rate from a log-normal
#         distribution (median m, standard deviation sigma in log10 units,
#         sigma = 0.5 main and 1.0 sensitivity). The chip's accuracy is
#         interpolated in log(rate) between the two measured fault rates that
#         bracket it, using a randomly chosen measured fault mask at each, so
#         mask-to-mask variation is carried into the chip population. Chips
#         below the lowest measured rate take the lowest measured rate
#         (conservative). 20000 chips per model and condition.
#         Reported per model, then mean +/- 95% CI over seeds:
#           E[acc]   expected accuracy over the lot
#           P5       5th percentile chip (tail risk)
#           Y1, Y5   fraction of chips whose accuracy is at least the FP32
#                    clean accuracy minus 1 (or 5) percentage points; one
#                    fixed threshold per dataset for all models
#         Fault families: stuck-at-zero on all stored weights (without and
#         with BatchNorm recalibration), 64-weight block faults, and
#         stuck-at-1 / stuck-at-0 bit faults in each storage format
#         (IEEE-754 FP32, clipped FP32, INT8, 2-bit ternary sign-magnitude
#         and two's complement).
#
# Part B  Datapath synthesis. Yosys (generic gate
#         library, ABC mapping) for INT8 activations and a 24-bit
#         accumulator, the configuration checked in Part C:
#           product stage only     INT8 x INT8 multiplier, INT8 x INT4,
#                                  ternary select (sign-magnitude and two's
#                                  complement codes), and a 24 x 24 integer
#                                  multiplier as a LOWER bound for the FP32
#                                  mantissa multiplier
#           single MAC             acc + a * w for the same weight formats
#           16-lane dot product    acc + sum of 16 products (adder tree):
#                                  the processing element of an accelerator
#         Reported: generic gate count, Yosys CMOS transistor estimate
#         (stat -tech cmos) and logic depth (longest topological path).
#         Storage cost per weight is reported separately: 32, 8, 4 or 2 bits.
#
# Part C  Integer-activation check. The accuracy results used floating-point
#         activations; the datapaths in Part B assume INT8 activations. Every
#         main Stage 2 model is re-evaluated with the inputs of all quantised
#         layers fake-quantised to INT8 (per-tensor symmetric scale,
#         calibrated as the maximum absolute value over 20 clean training
#         batches). FP32-weight models are evaluated with INT8 weights
#         (per-output-channel, as in Stage 3b), so the comparison is W8A8
#         against ternary W2A8. Clean accuracy and stuck-at-zero at 5% and
#         10% (Stage 3 masks 0 and 1, no recalibration) are reported in strict
#         FP32 arithmetic. The first and last layers stay floating point, as
#         in training.
#
# No figures are produced here; Stage 6 makes all figures from these files.
# Outputs: ROOT/stage4/yield_results.csv   (Part A, one row per model x condition)
#          ROOT/stage4/hardware/*.v, *_stat.txt, hardware.csv   (Part B)
#          ROOT/stage4/int8_activations.csv   (Part C)
#          ROOT/stage4/report.txt
# ============================================================================

import os, sys, json, time, math, shutil, subprocess, random, platform, copy, itertools, zlib, re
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
    warmup_frac_p: float = 0.10
    ramp_end_frac_p: float = 0.75
    warmup_frac_lr: float = 0.05
    bn_recal_batches: int = 50
    block_size: int = 64

    run_part_a: bool = True
    run_part_b: bool = True
    run_part_c: bool = True

    # Part A
    n_chips: int = 20000
    sigmas: Tuple[float, ...] = (0.5, 1.0)
    saz_medians: Tuple[float, ...] = (1e-3, 3e-3, 1e-2, 3e-2)
    block_medians: Tuple[float, ...] = (1e-2, 3e-2)
    ber_medians: Tuple[float, ...] = (1e-5, 1e-4, 1e-3)

    # Part B
    acc_bits: int = 24
    lanes: int = 16

    # Part C
    c_tags: Tuple[str, ...] = ("FP32", "TWN", "TTQ", "LSQ", "FP32_DC_p0.2", "TWN_GN_p0.2", "STL_p0.2")
    calib_batches: int = 20
    c_rates: Tuple[float, ...] = (0.05, 0.10)
    c_masks: int = 2

cfg = CFG()
PROJECT_DIR = cfg.root
DATA_DIR = os.path.join(PROJECT_DIR, "data")
S2_DIR = os.path.join(PROJECT_DIR, "stage2")
S3_DIR = os.path.join(PROJECT_DIR, "stage3")
S3B_DIR = os.path.join(PROJECT_DIR, "stage3b")
OUT_DIR = os.path.join(PROJECT_DIR, "stage4")
if SMOKE:
    PROJECT_DIR = "/tmp/STL_Revision"
    DATA_DIR = os.path.join(PROJECT_DIR, "data")
    S2_DIR = os.path.join(PROJECT_DIR, "stage2")
    S3_DIR = os.path.join(PROJECT_DIR, "stage3")
    S3B_DIR = os.path.join(PROJECT_DIR, "stage3b")
    OUT_DIR = os.path.join(PROJECT_DIR, "stage4")
    cfg.datasets = ("fashion", "radioml")
    cfg.seeds = (1, 2)
    cfg.n_chips = 2000
    cfg.saz_medians = (1e-2, 3e-2)
    cfg.ber_medians = (1e-4, 1e-3)
    cfg.lanes = 4
    cfg.c_tags = ("FP32", "TWN", "FP32_DC_p0.4", "STL_p0.4")
    cfg.calib_batches = 2
    cfg.c_rates = (0.10,)
    cfg.c_masks = 1
    cfg.bn_recal_batches = 2
HW_DIR = os.path.join(OUT_DIR, "hardware")
for d in (OUT_DIR, HW_DIR):
    os.makedirs(d, exist_ok=True)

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
# 4) Helpers
# ============================================================================
import pandas as pd

def ci95(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return float("nan")
    t = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}.get(len(x), 1.96)
    return t * x.std(ddof=1) / math.sqrt(len(x))

def as_bool(s) -> pd.Series:
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])

def sa_str(v) -> str:
    try:
        return str(int(float(v)))
    except Exception:
        return "-"

def free_gpu() -> None:
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

# ============================================================================
# 5) PART A: yield over a production lot
# ============================================================================
def build_curves() -> Tuple[Dict, Dict]:
    """(dataset, tag, seed) -> {'arm', 'clean', families: {key: (levels, A[L, M])}}"""
    p3 = os.path.join(S3_DIR, "fault_results.csv")
    p3b = os.path.join(S3B_DIR, "fault_results_3b.csv")
    frames = []
    s3 = pd.read_csv(p3)
    s3 = s3[s3.dataset.isin(cfg.datasets) & s3.seed.isin(cfg.seeds)].copy()
    s3["recal"] = as_bool(s3["recal"])
    s3["fmt"] = s3["enc"].astype(str)
    frames.append(s3[["dataset", "tag", "arm", "seed", "kind", "level", "sa", "fmt", "recal", "mask", "acc"]])
    if os.path.exists(p3b):
        s3b = pd.read_csv(p3b)
        s3b = s3b[s3b.dataset.isin(cfg.datasets) & s3b.seed.isin(cfg.seeds) & (s3b.kind == "bit")].copy()
        s3b["recal"] = False
        s3b["fmt"] = s3b["format"].astype(str)
        frames.append(s3b[["dataset", "tag", "arm", "seed", "kind", "level", "sa", "fmt", "recal", "mask", "acc"]])
    else:
        log("  (Stage 3b results not found: INT8 and clipped-FP32 rows omitted)")
    df = pd.concat(frames, ignore_index=True)
    df["sa"] = df["sa"].map(sa_str)
    models: Dict = {}
    clean = s3[s3.kind == "clean"].groupby(["dataset", "tag", "seed"])["acc"].mean()
    arm_of = s3.groupby(["dataset", "tag", "seed"])["arm"].first()
    for (ds, tag, seed), cl in clean.items():
        models[(ds, tag, seed)] = {"arm": arm_of[(ds, tag, seed)], "clean": float(cl), "fam": {}}
    sel = df[df.kind.isin(["saz", "block", "bit"])]
    for (ds, tag, seed, kind, sa, fmt, recal), g in sel.groupby(["dataset", "tag", "seed", "kind", "sa", "fmt", "recal"]):
        if (ds, tag, seed) not in models:
            continue
        if kind == "block" and recal:
            continue
        levels = np.sort(g.level.unique())
        M = int(g.groupby("level")["mask"].nunique().min())
        A = np.stack([g[g.level == L].sort_values("mask")["acc"].values[:M] for L in levels])
        key = (kind, sa, fmt, bool(recal))
        models[(ds, tag, seed)]["fam"][key] = (levels, A)
    fp32_clean = {ds: float(np.mean([v["clean"] for (d, t, s), v in models.items() if d == ds and t == "FP32"]))
                  for ds in cfg.datasets}
    return models, fp32_clean

def simulate_lot(levels: np.ndarray, A: np.ndarray, median: float, sigma: float, rng) -> np.ndarray:
    n = cfg.n_chips
    x = math.log10(median) + sigma * rng.standard_normal(n)
    xs = np.log10(levels)
    L, M = A.shape
    k1 = rng.integers(0, M, n)
    if L == 1:
        return A[0, k1]
    k2 = rng.integers(0, M, n)
    xc = np.clip(x, xs[0], xs[-1])
    j = np.clip(np.searchsorted(xs, xc, side="right") - 1, 0, L - 2)
    t = (xc - xs[j]) / (xs[j + 1] - xs[j])
    return (1 - t) * A[j, k1] + t * A[j + 1, k2]

def part_a() -> None:
    log("\n" + "=" * 78); log("PART A | yield over a production lot (log-normal defect rate per chip)"); log("=" * 78)
    models, fp32_clean = build_curves()
    log(f"  {len(models)} models, {cfg.n_chips} chips per model and condition")
    for ds in cfg.datasets:
        log(f"  [{ds}] thresholds: FP32 clean {fp32_clean[ds]:.4f} -> Y1 >= {fp32_clean[ds] - 0.01:.4f}, "
            f"Y5 >= {fp32_clean[ds] - 0.05:.4f}")
    rows = []
    for (ds, tag, seed), mdl in models.items():
        for key, (levels, A) in mdl["fam"].items():
            kind, sa, fmt, recal = key
            meds = cfg.saz_medians if kind == "saz" else cfg.block_medians if kind == "block" else cfg.ber_medians
            for med in meds:
                for sg in cfg.sigmas:
                    rng = np.random.default_rng(zlib.crc32(f"{kind}|{sa}|{fmt}|{recal}|{med}|{sg}".encode()))
                    acc = simulate_lot(levels, A, med, sg, rng)
                    rows.append(dict(dataset=ds, tag=tag, arm=mdl["arm"], seed=seed, kind=kind, sa=sa, fmt=fmt,
                                     recal=recal, median=med, sigma=sg, clean=mdl["clean"],
                                     E=float(acc.mean()), P5=float(np.percentile(acc, 5)),
                                     Y1=float((acc >= fp32_clean[ds] - 0.01).mean()),
                                     Y5=float((acc >= fp32_clean[ds] - 0.05).mean())))
    yd = pd.DataFrame(rows)
    yd.to_csv(os.path.join(OUT_DIR, "yield_results.csv"), index=False)
    # the same random chip population is used for every model (seeded by condition), so comparisons are paired

    def table(title, filt, row_keys, meds, sigma=0.5):
        log(f"\n  {title}  [cells: E[acc] / P5 / Y1 / Y5, mean over seeds]")
        log(f"    {'model':26s} " + " ".join(f"{('m=%g' % m):>27s}" for m in meds))
        for ds in cfg.datasets:
            sub = yd[(yd.dataset == ds) & (np.isclose(yd.sigma, sigma))]
            sub = filt(sub)
            if sub.empty:
                continue
            log(f"    [{ds}]")
            for label, sel in row_keys:
                st = sel(sub)
                if st.empty:
                    continue
                cells = []
                for m in meds:
                    x = st[np.isclose(st["median"], m)]
                    cells.append(f"{x.E.mean():.3f}/{x.P5.mean():.3f}/{x.Y1.mean():.2f}/{x.Y5.mean():.2f}"
                                 if len(x) else "n/a")
                log(f"    {label:26s} " + " ".join(f"{c:>27s}" for c in cells))

    tags = ["FP32", "FP32_PRUNE", "TWN", "TTQ", "LSQ"] + [f"{a}_p{p:g}" for a in ("FP32_DC", "TWN_GN", "STL")
                                                          for p in (0.05, 0.1, 0.2, 0.4)]
    by_tag = [(t, (lambda d, t=t: d[d.tag == t])) for t in tags]
    for recal in (False, True):
        table(f"stuck-at-zero, all stored weights, {'with' if recal else 'without'} BN recalibration (sigma 0.5)",
              lambda d, recal=recal: d[(d.kind == "saz") & (d.recal == recal)], by_tag, cfg.saz_medians)
    table("block faults, 64-weight blocks (sigma 0.5)", lambda d: d[d.kind == "block"], by_tag, cfg.block_medians)
    fmt_rows = []
    for t in ["FP32", "FP32_PRUNE", "FP32_DC_p0.2"]:
        for f in ("ieee754", "fp32_clip", "int8"):
            fmt_rows.append((f"{t} {f}", (lambda d, t=t, f=f: d[(d.tag == t) & (d.fmt == f)])))
    for t in ["TWN", "TTQ", "LSQ", "STL_p0.2", "TWN_GN_p0.2"]:
        for f in ("signmag", "twos"):
            fmt_rows.append((f"{t} {f}", (lambda d, t=t, f=f: d[(d.tag == t) & (d.fmt == f)])))
    for sa in ("1", "0"):
        table(f"stuck-at-{sa} bit faults by storage format, median BER (sigma 0.5)",
              lambda d, sa=sa: d[(d.kind == "bit") & (d.sa == sa)], fmt_rows, cfg.ber_medians)
    table("sensitivity: stuck-at-zero without recalibration, wider spread (sigma 1.0)",
          lambda d: d[(d.kind == "saz") & (~d.recal)], by_tag, cfg.saz_medians, sigma=1.0)
    table("sensitivity: stuck-at-1 bit faults, wider spread (sigma 1.0)",
          lambda d: d[(d.kind == "bit") & (d.sa == "1")], fmt_rows, cfg.ber_medians, sigma=1.0)

# ============================================================================
# 6) PART B: datapath synthesis
# ============================================================================
def verilog_designs(acc: int, lanes: int) -> Dict[str, Tuple[str, str, int]]:
    """name -> (verilog, weight format, weight bits)"""
    D = {}
    D["prod_int8"] = (f"""module prod_int8(input signed [7:0] a, input signed [7:0] w, output signed [15:0] p);
  assign p = a * w;
endmodule
""", "INT8", 8)
    D["prod_int4"] = (f"""module prod_int4(input signed [7:0] a, input signed [3:0] w, output signed [11:0] p);
  assign p = a * w;
endmodule
""", "INT4", 4)
    # sign-magnitude ternary: 00 = 0, 01 = +1, 11 = -1, 10 = 0 (w[0] = non-zero, w[1] = sign)
    D["prod_tern_sm"] = (f"""module prod_tern_sm(input signed [7:0] a, input [1:0] w, output signed [8:0] p);
  wire signed [8:0] ae = a;
  assign p = w[0] ? (w[1] ? -ae : ae) : 9'sd0;
endmodule
""", "ternary sign-magnitude", 2)
    # two's complement 2-bit: 00 = 0, 01 = +1, 11 = -1, 10 = -2
    D["prod_tern_tc"] = (f"""module prod_tern_tc(input signed [7:0] a, input [1:0] w, output reg signed [9:0] p);
  wire signed [9:0] ae = a;
  always @* case (w)
    2'b00: p = 10'sd0;
    2'b01: p = ae;
    2'b11: p = -ae;
    default: p = -(ae <<< 1);
  endcase
endmodule
""", "ternary two's complement", 2)
    D["prod_mul24"] = (f"""module prod_mul24(input [23:0] x, input [23:0] y, output [47:0] p);
  assign p = x * y;
endmodule
""", "FP32 mantissa multiplier only (lower bound)", 32)
    D["mac_int8"] = (f"""module mac_int8(input signed [7:0] a, input signed [7:0] w, input signed [{acc - 1}:0] acc,
                output signed [{acc - 1}:0] y);
  assign y = acc + a * w;
endmodule
""", "INT8", 8)
    D["mac_int4"] = (f"""module mac_int4(input signed [7:0] a, input signed [3:0] w, input signed [{acc - 1}:0] acc,
                output signed [{acc - 1}:0] y);
  assign y = acc + a * w;
endmodule
""", "INT4", 4)
    # conditional negation folded into the accumulator adder: acc + (a XOR s) + s, gated by non-zero
    D["mac_tern_sm"] = (f"""module mac_tern_sm(input signed [7:0] a, input [1:0] w, input signed [{acc - 1}:0] acc,
                   output signed [{acc - 1}:0] y);
  wire nz = w[0]; wire s = w[1] & w[0];
  wire signed [8:0] ae = a;
  wire signed [8:0] t = nz ? (ae ^ {{9{{s}}}}) : 9'sd0;
  assign y = acc + {{{{{acc - 9}{{t[8]}}}}, t}} + s;
endmodule
""", "ternary sign-magnitude", 2)
    D["mac_tern_tc"] = (f"""module mac_tern_tc(input signed [7:0] a, input [1:0] w, input signed [{acc - 1}:0] acc,
                   output signed [{acc - 1}:0] y);
  wire neg = w[1]; wire nz = w[0] | w[1]; wire dbl = w[1] & ~w[0];
  wire signed [9:0] ae = a;
  wire signed [9:0] m = dbl ? (ae <<< 1) : ae;
  wire signed [9:0] t = nz ? (m ^ {{10{{neg}}}}) : 10'sd0;
  assign y = acc + {{{{{acc - 10}{{t[9]}}}}, t}} + (neg & nz);
endmodule
""", "ternary two's complement", 2)
    for wb, name in ((8, "int8"), (4, "int4")):
        D[f"dot{lanes}_{name}"] = (f"""module dot{lanes}_{name}(input [{lanes * 8 - 1}:0] A, input [{lanes * wb - 1}:0] W,
                     input signed [{acc - 1}:0] acc, output reg signed [{acc - 1}:0] y);
  integer i;
  always @* begin
    y = acc;
    for (i = 0; i < {lanes}; i = i + 1)
      y = y + $signed(A[i*8 +: 8]) * $signed(W[i*{wb} +: {wb}]);
  end
endmodule
""", name.upper(), wb)
    D[f"dot{lanes}_tern_sm"] = (f"""module dot{lanes}_tern_sm(input [{lanes * 8 - 1}:0] A, input [{lanes * 2 - 1}:0] W,
                         input signed [{acc - 1}:0] acc, output reg signed [{acc - 1}:0] y);
  integer i;
  reg signed [8:0] t; reg s; reg nz;
  always @* begin
    y = acc;
    for (i = 0; i < {lanes}; i = i + 1) begin
      nz = W[2*i]; s = W[2*i] & W[2*i+1];
      t = nz ? ($signed({{A[i*8+7], A[i*8 +: 8]}}) ^ {{9{{s}}}}) : 9'sd0;
      y = y + {{{{{acc - 9}{{t[8]}}}}, t}} + s;
    end
  end
endmodule
""", "ternary sign-magnitude", 2)
    return D

def yosys_runner() -> List[str]:
    try:
        import yowasp_yosys  # noqa: F401
    except ImportError:
        log("  installing yowasp-yosys from pip (one-off)")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "yowasp-yosys"], check=True)
    return [sys.executable, "-c", "import sys; from yowasp_yosys import run_yosys; sys.exit(run_yosys(sys.argv[1:]))"]

def synth(runner, name: str, src: str) -> Dict:
    vf = os.path.join(HW_DIR, f"{name}.v")
    open(vf, "w").write(src)
    script = (f"read_verilog {name}.v; synth -top {name} -flatten; "
              "abc -g AND,NAND,OR,NOR,XOR,XNOR,ANDNOT,ORNOT,MUX; opt_clean; "
              f"tee -o {name}_stat.txt stat; tee -a {name}_stat.txt stat -tech cmos; tee -a {name}_stat.txt ltp -noff")
    t0 = time.time()
    res = subprocess.run(runner + ["-q", "-p", script], cwd=HW_DIR, capture_output=True, text=True)
    sp = os.path.join(HW_DIR, f"{name}_stat.txt")
    txt = open(sp).read() if os.path.exists(sp) else res.stdout + res.stderr
    cells = trans = depth = None
    for line in txt.splitlines():
        s_ = line.strip()
        m = re.match(r"^(\d+)\s+cells$", s_) or re.match(r"^Number of cells:\s+(\d+)", s_)
        if m and cells is None:
            cells = int(m.group(1))
        m = re.search(r"Estimated number of transistors:\s+(\d+)", s_)
        if m:
            trans = int(m.group(1))
        m = re.search(r"\(length=(\d+)\)", s_)
        if m:
            depth = int(m.group(1))
    if cells is None:
        log(f"    could not parse {name}; Yosys output tail:\n{(res.stdout + res.stderr)[-1500:]}")
    return dict(cells=cells, transistors=trans, depth=depth, seconds=round(time.time() - t0, 1))

def reference_and_miters(acc: int, lanes: int) -> Tuple[str, Dict[str, str]]:
    """Plain behavioural references for the optimised ternary designs, and miter
    circuits whose output 'ok' is 1 when design and reference agree."""
    ref = f"""module ref_sm(input signed [7:0] a, input [1:0] w, input signed [{acc - 1}:0] acc, output signed [{acc - 1}:0] y);
  wire signed [{acc - 1}:0] ae = a;
  assign y = (w == 2'b01) ? acc + ae : (w == 2'b11) ? acc - ae : acc;
endmodule
module ref_tc(input signed [7:0] a, input [1:0] w, input signed [{acc - 1}:0] acc, output signed [{acc - 1}:0] y);
  wire signed [{acc - 1}:0] ae = a;
  assign y = (w == 2'b01) ? acc + ae : (w == 2'b11) ? acc - ae : (w == 2'b10) ? acc - 2 * ae : acc;
endmodule
module ref_psm(input signed [7:0] a, input [1:0] w, output signed [8:0] p);
  wire signed [8:0] ae = a;
  assign p = (w == 2'b01) ? ae : (w == 2'b11) ? -ae : 9'sd0;
endmodule
module ref_ptc(input signed [7:0] a, input [1:0] w, output signed [9:0] p);
  wire signed [9:0] ae = a;
  assign p = (w == 2'b01) ? ae : (w == 2'b11) ? -ae : (w == 2'b10) ? -2 * ae : 10'sd0;
endmodule
module ref_dot(input [{lanes * 8 - 1}:0] A, input [{lanes * 2 - 1}:0] W, input signed [{acc - 1}:0] acc,
               output reg signed [{acc - 1}:0] y);
  integer i; reg signed [{acc - 1}:0] ae;
  always @* begin
    y = acc;
    for (i = 0; i < {lanes}; i = i + 1) begin
      ae = $signed(A[i*8 +: 8]);
      if (W[2*i +: 2] == 2'b01) y = y + ae; else if (W[2*i +: 2] == 2'b11) y = y - ae;
    end
  end
endmodule
"""
    io = (f"input [{lanes * 8 - 1}:0] A, input [{lanes * 2 - 1}:0] W, input signed [7:0] a, input [1:0] w, "
          f"input signed [{acc - 1}:0] acc, output ok")
    m = {
        "mac_tern_sm": f"wire signed [{acc - 1}:0] y1, y2; ref_sm r(a, w, acc, y1); mac_tern_sm d(a, w, acc, y2);",
        "mac_tern_tc": f"wire signed [{acc - 1}:0] y1, y2; ref_tc r(a, w, acc, y1); mac_tern_tc d(a, w, acc, y2);",
        "prod_tern_sm": "wire signed [8:0] y1, y2; ref_psm r(a, w, y1); prod_tern_sm d(a, w, y2);",
        "prod_tern_tc": "wire signed [9:0] y1, y2; ref_ptc r(a, w, y1); prod_tern_tc d(a, w, y2);",
        f"dot{lanes}_tern_sm": f"wire signed [{acc - 1}:0] y1, y2; ref_dot r(A, W, acc, y1); dot{lanes}_tern_sm d(A, W, acc, y2);",
    }
    miters = {k: f"module miter_{k}({io});\n  {v}\n  assign ok = (y1 == y2);\nendmodule\n" for k, v in m.items()}
    return ref, miters

def prove_equivalence(runner, designs: Dict) -> Dict[str, bool]:
    ref, miters = reference_and_miters(cfg.acc_bits, cfg.lanes)
    open(os.path.join(HW_DIR, "reference.v"), "w").write(ref)
    out = {}
    for name, mv in miters.items():
        open(os.path.join(HW_DIR, f"miter_{name}.v"), "w").write(mv)
        script = (f"read_verilog reference.v {name}.v miter_{name}.v; prep -top miter_{name}; flatten; "
                  "sat -verify -prove ok 1")
        res = subprocess.run(runner + ["-q", "-p", script], cwd=HW_DIR, capture_output=True, text=True)
        out[name] = res.returncode == 0
        log(f"  formal equivalence {name:16s} vs plain reference: {'PROVED' if out[name] else 'FAILED'}")
        if not out[name]:
            log((res.stdout + res.stderr)[-1500:])
    return out

def part_b() -> None:
    log("\n" + "=" * 78)
    log(f"PART B | datapath synthesis (Yosys, generic gates; INT8 activations, {cfg.acc_bits}-bit accumulator)")
    log("=" * 78)
    runner = yosys_runner()
    ver = subprocess.run(runner + ["-V"], capture_output=True, text=True, cwd=HW_DIR).stdout.strip().splitlines()
    log(f"  {ver[-1] if ver else 'Yosys version not reported'}")
    rows = []
    designs = verilog_designs(cfg.acc_bits, cfg.lanes)
    for name, (src, fmt, wbits) in designs.items():
        r = synth(runner, name, src)
        group = "product" if name.startswith("prod") else "mac" if name.startswith("mac") else "dot"
        rows.append(dict(design=name, group=group, weight_format=fmt, weight_bits=wbits, **r))
        log(f"  {name:16s} {fmt:44s} cells {r['cells']}  transistors {r['transistors']}  depth {r['depth']}  "
            f"({r['seconds']} s)")
    eq = prove_equivalence(runner, designs)
    for r in rows:
        r["equivalence_proved"] = eq.get(r["design"], None)
    hw = pd.DataFrame(rows)
    hw.to_csv(os.path.join(HW_DIR, "hardware.csv"), index=False)
    log("\n  Ratios to the INT8 design of the same kind (gates / transistors / logic depth)")
    ref = {"product": "prod_int8", "mac": "mac_int8", "dot": f"dot{cfg.lanes}_int8"}
    for _, r in hw.iterrows():
        b = hw[hw.design == ref[r.group]].iloc[0]
        def rt(k):
            return f"{r[k] / b[k]:.3f}" if (r[k] and b[k]) else "n/a"
        log(f"    {r.design:16s} {rt('cells'):>7s} {rt('transistors'):>7s} {rt('depth'):>7s}")
    log("\n  Weight storage per weight: FP32 32 bits, INT8 8 bits (+ one scale per output channel), "
        "INT4 4 bits, ternary 2 bits (+ one scale per layer)")
    log("  The per-layer or per-channel scale multiplication happens once per output, not per weight, "
        "and is common to all integer formats.")

# ============================================================================
# 7) PART C: integer-activation check
# ============================================================================
class ActQuant:
    """INT8 fake quantisation of the inputs of every quantised layer."""
    def __init__(self, model):
        self.mode = "off"; self.scale: Dict[str, float] = {}; self.hs = []
        for n, m in qlayers(model):
            self.hs.append(m.register_forward_pre_hook(self._hook(n)))
    def _hook(self, n):
        def f(mod, inp):
            x = inp[0]
            if self.mode == "calib":
                self.scale[n] = max(self.scale.get(n, 0.0), float(x.detach().abs().max()))
                return None
            if self.mode == "quant":
                s = max(self.scale[n], 1e-12) / 127.0
                return (torch.clamp(torch.round(x / s), -127, 127) * s,)
            return None
        return f
    def remove(self):
        for h in self.hs:
            h.remove()

@torch.no_grad()
def calibrate(model, aq: ActQuant, loader, n: int) -> None:
    aq.mode = "calib"; model.eval()
    for i, (xb, _) in enumerate(loader):
        if i >= n:
            break
        model(xb.float())
    aq.mode = "off"

def int8_weight(w: torch.Tensor) -> torch.Tensor:
    flat = w.reshape(w.shape[0], -1)
    s = (flat.abs().max(1).values / 127.0).clamp_min(1e-12)
    q = torch.clamp(torch.round(flat / s[:, None]), -127, 127)
    return (q * s[:, None]).reshape(w.shape)

def part_c() -> None:
    log("\n" + "=" * 78)
    log("PART C | integer activations: INT8 inputs to every quantised layer (strict FP32 evaluation)")
    log("=" * 78)
    rows = []
    for ds in cfg.datasets:
        run_dir = os.path.join(S2_DIR, "runs", ds); ck_dir = os.path.join(S2_DIR, "checkpoints", ds)
        models = []
        for tag in cfg.c_tags:
            for seed in cfg.seeds:
                jp = os.path.join(run_dir, f"{tag}_s{seed}.json"); cp = os.path.join(ck_dir, f"{tag}_s{seed}.pt")
                if os.path.exists(jp) and os.path.exists(cp):
                    rec = json.load(open(jp))
                    if not rec.get("diverged"):
                        models.append((rec, cp))
        if not models:
            continue
        data = load_dataset(ds, cfg.batch[ds])
        test = data["test"]
        log(f"\n[{ds}] {len(models)} models, {test.x.shape[0]} test samples")
        t_ds = time.time()
        for mi, (rec, cp) in enumerate(models, 1):
            model = load_stage2_model(ds, rec, cp)
            ql = qlayers(model)
            is_fp32 = ql[0][1].quant == "fp32"
            acc_native = evaluate_strict(model, test)
            # stored weights: INT8 per output channel for FP32-weight models, ternary otherwise
            base = []
            for n, m in ql:
                dense = int8_weight(m._base_w().detach().float()) if is_fp32 else QBase.from_deploy(m.deploy()).float()
                d = {"kind": "fp32", "w": dense} if is_fp32 else m.deploy()
                base.append((n, m, d, dense))
                m.override = dense
            acc_w = evaluate_strict(model, test)
            aq = ActQuant(model)
            calibrate(model, aq, data["val"], cfg.calib_batches)
            aq.mode = "quant"
            acc_wa = evaluate_strict(model, test)
            out = dict(dataset=ds, tag=rec["tag"], arm=rec["arm"], seed=rec["seed"],
                       weights="INT8" if is_fp32 else "ternary", acc_native=acc_native,
                       acc_w=acc_w, acc_wa8=acc_wa)
            for r in cfg.c_rates:
                f = {"kind": "saz", "level": r, "sa": "-", "enc": "-"}
                for act in ("float", "int8"):
                    aq.mode = "quant" if act == "int8" else "off"
                    accs = []
                    for k in range(cfg.c_masks):
                        s = cond_seed("saz", r, "-", "-", k)          # Stage 3 mask k
                        gen = torch.Generator(device=DEVICE); gen.manual_seed(s)
                        for li, (n, m, d, dense) in enumerate(base):
                            rng = np.random.default_rng(s + 7919 * li)
                            m.override = fault_dense(d, dense, f, "signmag", gen, rng)
                        accs.append(evaluate_strict(model, test))
                        for n, m, d, dense in base:
                            m.override = dense
                    out[f"saz{int(round(100 * r))}_{act}"] = float(np.mean(accs))
            aq.remove(); clear_overrides(model)
            rows.append(out)
            eta = (time.time() - t_ds) / mi * (len(models) - mi)
            log(f"  [{ds}] {mi:3d}/{len(models)} {rec['tag']:14s} s{rec['seed']} native {acc_native:.4f} | "
                f"{'W8' if is_fp32 else 'W2'} {acc_w:.4f} | {'W8A8' if is_fp32 else 'W2A8'} {acc_wa:.4f} "
                f"| ETA {eta / 60:5.1f} min")
            del model, base
            free_gpu()
        del data, test
        free_gpu()
    if not rows:
        return
    cd = pd.DataFrame(rows)
    cd.to_csv(os.path.join(OUT_DIR, "int8_activations.csv"), index=False)
    log("\n  Clean test accuracy and stuck-at-zero, mean +/- 95% CI over seeds")
    for ds in cfg.datasets:
        sub = cd[cd.dataset == ds]
        if sub.empty:
            continue
        rcols = [c for c in sub.columns if c.startswith("saz")]
        log(f"\n  [{ds}]")
        log(f"    {'arm':14s} {'native':>15s} {'stored W':>15s} {'stored W + A8':>15s} {'A8 cost':>16s} "
            + " ".join(f"{c:>15s}" for c in rcols))
        for tag in cfg.c_tags:
            st = sub[sub.tag == tag]
            if st.empty:
                continue
            d = (st.acc_wa8 - st.acc_native).values
            cells = [f"{st[c].mean():.4f}+/-{ci95(st[c]):.3f}" for c in ("acc_native", "acc_w", "acc_wa8")]
            cells.append(f"{d.mean():+.4f}+/-{ci95(d):.3f}")
            cells += [f"{st[c].mean():.4f}+/-{ci95(st[c]):.3f}" for c in rcols]
            log(f"    {tag:14s} " + " ".join(f"{c:>15s}" for c in cells[:4]) + " "
                + " ".join(f"{c:>15s}" for c in cells[4:]))

# ============================================================================
# 8) Main
# ============================================================================
log("=" * 78)
log("STAGE 4 | chip yield, datapath synthesis and integer-activation check")
log("=" * 78)
log(json.dumps({"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                "torch": torch.__version__}))
t_all = time.time()
if cfg.run_part_a:
    part_a()
if cfg.run_part_b:
    part_b()
if cfg.run_part_c:
    part_c()
log(f"\nTotal time {(time.time() - t_all) / 3600:.2f} h")
open(os.path.join(OUT_DIR, "report.txt"), "w").write("\n".join(LOG_LINES))
log(f"Saved to {OUT_DIR}")
