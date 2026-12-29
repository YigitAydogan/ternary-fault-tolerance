# ============================================================================
# Ternary-weight fault tolerance | STAGE 1: hyperparameter tuning
# ----------------------------------------------------------------------------
# Run locally:  python stage1_tuning.py
# Requires Stage 0 to have run (cached datasets in ROOT/data).
#
# Design (single tuning seed 0; main experiments later use seeds 1 to 5)
#   * Every run is selected on the VALIDATION split at the FINAL epoch.
#     The test split is never touched in this stage.
#   * Optimiser for all arms: AdamW, linear warm-up (5% of iterations) then
#     cosine decay to zero. Grid: learning rate x weight decay.
#   * Ternary arms (TWN, TTQ, LSQ, TWN_GN, STL) are also tried with a warm
#     start from the tuned FP32 model.
#   * lr, weight decay and initialisation are chosen by clean validation
#     accuracy for every arm (the usual meaning of a tuned baseline).
#   * Perturbed arms (FP32_DC, TWN_GN, STL) are tuned at a reference
#     p_max = 0.2. p_max itself is NOT tuned: it is an experimental factor
#     swept in Stage 2, since clean accuracy would always prefer p_max -> 0.
#   * Perturbation schedule: p = 0 for the first 10% of epochs, linear ramp
#     to p_max at 75% of training, then held at p_max until the end.
#   * Clean BatchNorm recalibration (50 clean training batches) is a standard
#     post-training step for EVERY arm; selection uses the recalibrated
#     validation accuracy. Accuracy without recalibration is also recorded.
#   * STL uses one fixed variant on all datasets (1/(1-p) rescaling, unmasked
#     backward pass). The four rescaling x backward-pass variants are still
#     run at the tuned lr / wd / init and reported as an ablation, with a
#     robust score: mean validation accuracy over stuck-at-zero rates
#     0, 1, 5, 10% of quantised weights (3 masks each, shared across arms).
#   * The learning-rate grids were widened in steps until they bracketed the
#     optimum of every arm, ending with the per-dataset grids defined below.
#     Finished runs are reused.
#
# Outputs: ROOT/stage1/runs/<dataset>/<arm>/<config>.json  (one file per run)
#          ROOT/stage1/checkpoints/<dataset>_FP32_best.pt  (warm-start source)
#          ROOT/stage1/best_configs.json                    (consumed by Stage 2)
#          ROOT/stage1/summary.csv, ROOT/stage1/report.txt
# Re-running resumes: finished runs are skipped.
# ============================================================================

import os, sys, json, time, math, shutil, subprocess, random, platform, copy, itertools
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SMOKE = os.environ.get("STL_SMOKE") == "1"   # local CPU check only; leave unset

# ----------------------------------------------------------------------------
# 0) Configuration
# ----------------------------------------------------------------------------
@dataclass
class CFG:
    root: str = "C:/STL_Revision"           # <-- project folder (same as Stage 0)
    radioml_h5: str = "C:/STL_Revision/raw/GOLD_XYZ_OSC.0001_1024.hdf5"
    radioml_idx_dir: str = "C:/STL_Revision/raw/hdc_amc_indices"
    radioml_train_frac: float = 0.25
    radioml_val_frac: float = 0.20
    radioml_test_frac: float = 0.50
    split_seed: int = 2026
    vision_val_size: int = 5000

    datasets: Tuple[str, ...] = ("fashion", "cifar", "radioml")   # order of execution
    tuning_seed: int = 0
    epochs: Dict[str, int] = field(default_factory=lambda: {"fashion": 30, "cifar": 60, "radioml": 15})
    batch: Dict[str, int] = field(default_factory=lambda: {"fashion": 256, "cifar": 512, "radioml": 1024})

    lrs: Dict[str, Tuple[float, ...]] = field(default_factory=lambda: {
        "fashion": (5e-4, 1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2),
        "cifar":   (2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3, 8e-3),
        "radioml": (5e-4, 1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2)})
    wds: Tuple[float, ...] = (0.0, 1e-3)
    p_ref: float = 0.2
    warmup_frac_p: float = 0.10      # p = 0 for this fraction of epochs
    ramp_end_frac_p: float = 0.75    # p reaches p_max here, then held
    warmup_frac_lr: float = 0.05

    robust_rates: Tuple[float, ...] = (0.01, 0.05, 0.10)
    robust_masks: int = 3
    bn_recal_batches: int = 50

cfg = CFG()
PROJECT_DIR = cfg.root
DATA_DIR = os.path.join(PROJECT_DIR, "data")
OUT_DIR = os.path.join(PROJECT_DIR, "stage1")
if SMOKE:
    PROJECT_DIR = "/tmp/STL_Revision"
    DATA_DIR = os.path.join(PROJECT_DIR, "data")
    OUT_DIR = os.path.join(PROJECT_DIR, "stage1")
    cfg.epochs = {"fashion": 3, "cifar": 2, "radioml": 2}
    cfg.lrs = {"fashion": (1e-3, 2e-3), "cifar": (1e-3, 2e-3), "radioml": (1e-3, 2e-3)}
    cfg.wds = (0.0,)
    cfg.robust_masks = 1
    cfg.bn_recal_batches = 2
RUN_DIR = os.path.join(OUT_DIR, "runs")
CKPT_DIR = os.path.join(OUT_DIR, "checkpoints")
for d in (DATA_DIR, OUT_DIR, RUN_DIR, CKPT_DIR):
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
# 2) STAGE 1 utilities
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

def cfg_id(lr: float, wd: float, init: str, ov: Dict) -> str:
    s = f"lr{lr:g}_wd{wd:g}_init-{init}"
    for k in sorted(ov):
        s += f"_{k}-{ov[k]}"
    return s.replace(".", "p")

def run_path(ds: str, arm: str, cid: str) -> str:
    d = os.path.join(RUN_DIR, ds, arm); os.makedirs(d, exist_ok=True)
    return os.path.join(d, cid + ".json")

PERTURBED = {"FP32_DC", "TWN_GN", "STL"}

def run_config(ds: str, arm: str, lr: float, wd: float, init: str, ov: Dict,
               data: Dict[str, GPULoader], save_ckpt: Optional[str] = None) -> Dict:
    cid = cfg_id(lr, wd, init, ov)
    path = run_path(ds, arm, cid)
    if os.path.exists(path):
        r = json.load(open(path)); r["_cached"] = True
        return r
    set_seed(cfg.tuning_seed)
    model = build_model(ds, arm, {k: v for k, v in ov.items() if k != "p_max"})
    if init == "fp32":
        warm_start(model, os.path.join(CKPT_DIR, f"{ds}_FP32_best.pt"))
    opt = make_optimizer(model, lr, wd)
    E = cfg.epochs[ds]
    total_steps = E * len(data["train"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda_factory(total_steps, cfg.warmup_frac_lr))
    p_max = ov.get("p_max", cfg.p_ref) if arm in PERTURBED else 0.0
    curve, diverged = [], False
    t0 = time.time()
    for ep in range(1, E + 1):
        p = p_schedule(ep, E, p_max)
        loss = train_epoch_sched(model, data["train"], opt, sched, p)
        if not math.isfinite(loss):
            diverged = True
            break
        va = evaluate(model, data["val"])
        curve.append({"epoch": ep, "p": round(p, 4), "lr": opt.param_groups[0]["lr"],
                      "train_loss": round(loss, 5), "val_acc": round(va, 5)})
    rec = dict(dataset=ds, arm=arm, cfg_id=cid, lr=lr, wd=wd, init=init, overrides=ov,
               p_max=p_max, epochs=E, seed=cfg.tuning_seed, diverged=diverged, curve=curve)
    if diverged:
        rec.update(val_acc=0.0, val_acc_recal=0.0, robust={}, robust_recal={},
                   robust_score=0.0, robust_score_recal=0.0, sparsity={}, mean_sparsity=None)
    else:
        rec["val_acc"] = evaluate(model, data["val"])
        rob = eval_stuck_at_zero(model, data["val"], cfg.robust_rates, cfg.robust_masks)
        rec["robust"] = rob
        rec["robust_score"] = float(np.mean([rec["val_acc"]] + list(rob.values())))
        sp = layer_sparsity(model)
        rec["sparsity"] = {k: round(v, 4) for k, v in sp.items()}
        rec["mean_sparsity"] = round(float(np.mean(list(sp.values()))), 4)
        if save_ckpt:
            torch.save(model.state_dict(), save_ckpt)
        recalibrate_bn(model, data["train"], cfg.bn_recal_batches)
        rec["val_acc_recal"] = evaluate(model, data["val"])
        rob_r = eval_stuck_at_zero(model, data["val"], cfg.robust_rates, cfg.robust_masks)
        rec["robust_recal"] = rob_r
        rec["robust_score_recal"] = float(np.mean([rec["val_acc_recal"]] + list(rob_r.values())))
    rec["seconds"] = round(time.time() - t0, 1)
    json.dump(rec, open(path, "w"), indent=1)
    rec["_cached"] = False
    del model, opt
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return rec

def best_of(recs: List[Dict], key: str = "val_acc_recal") -> Dict:
    ok = [r for r in recs if not r["diverged"]]
    if not ok:
        return recs[0]
    return sorted(ok, key=lambda r: (-r[key], r["lr"]))[0]

# ============================================================================
# 3) Tuning loop
# ============================================================================
STL_DEFAULT = {"rescale": True, "masked_bwd": False}
STL_VARIANTS = [{"rescale": rs, "masked_bwd": mb} for rs in (True, False) for mb in (False, True)]

def n_runs_planned(ds: str) -> int:
    g = len(cfg.lrs[ds]) * len(cfg.wds)
    # FP32, FP32_DC: scratch only; TWN, TTQ, LSQ, TWN_GN, STL: x2 inits; + 3 extra STL variants
    return 2 * g + 5 * 2 * g + (len(STL_VARIANTS) - 1)

log("=" * 78)
log("STAGE 1 | hyperparameter tuning (validation split, final epoch, seed %d)" % cfg.tuning_seed)
log("=" * 78)
log(json.dumps({"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                "torch": torch.__version__, "amp": str(AMP_DTYPE) if USE_AMP else "none"}))
log(f"runs per dataset: { {d: n_runs_planned(d) for d in cfg.datasets} } | epochs {cfg.epochs} | wd {cfg.wds}")
log(f"lr grids: {cfg.lrs}")

if SMOKE:
    cfg.datasets = ("fashion", "radioml")

ALL_BEST: Dict[str, Dict] = {}
ALL_RECS: List[Dict] = []
t_start = time.time()
for ds in cfg.datasets:
    log(f"\n{'-' * 78}\n[{ds}] loading data")
    data = load_dataset(ds, cfg.batch[ds])
    grid = list(itertools.product(cfg.lrs[ds], cfg.wds))
    total = n_runs_planned(ds); t_ds = time.time(); executed = [0]

    seen = set()
    def go(arm, lr, wd, init, ov, save_ckpt=None):
        r = run_config(ds, arm, lr, wd, init, ov, data, save_ckpt)
        if (arm, r["cfg_id"]) not in seen:
            seen.add((arm, r["cfg_id"])); ALL_RECS.append(r)
        done_local = len(seen)
        if not r.get("_cached"):
            executed[0] += 1
        el = time.time() - t_ds
        eta = el / executed[0] * (total - done_local) if executed[0] else float("nan")
        log(f"  [{ds}] {done_local:3d}/{total} {arm:7s} lr={lr:g} wd={wd:g} init={init:6s} "
            f"{'' if not ov else json.dumps(ov):40s} val={r['val_acc']:.4f} "
            f"recal={r.get('val_acc_recal', 0):.4f} robust={r['robust_score']:.4f} "
            f"{'DIVERGED' if r['diverged'] else ''}{' (cached)' if r.get('_cached') else ''} | ETA {eta / 60:5.1f} min")
        return r

    best = {}
    # (1) FP32 grid, keep the best model as the warm-start source
    recs = []
    for lr, wd in grid:
        ck = os.path.join(CKPT_DIR, f"{ds}_FP32_{cfg_id(lr, wd, 'scratch', {})}.pt")
        recs.append(go("FP32", lr, wd, "scratch", {}, save_ckpt=ck))
    b = best_of(recs)
    src = os.path.join(CKPT_DIR, f"{ds}_FP32_{b['cfg_id']}.pt")
    shutil.copyfile(src, os.path.join(CKPT_DIR, f"{ds}_FP32_best.pt"))
    best["FP32"] = b

    # (2) FP32 + DropConnect at the reference p_max
    recs = [go("FP32_DC", lr, wd, "scratch", {"p_max": cfg.p_ref}) for lr, wd in grid]
    best["FP32_DC"] = best_of(recs)

    # (3) ternary baselines and the ternary perturbed arms: scratch and FP32 warm start
    for arm in ("TWN", "TTQ", "LSQ", "TWN_GN", "STL"):
        ov = {"p_max": cfg.p_ref} if arm in PERTURBED else {}
        if arm == "STL":
            ov.update(STL_DEFAULT)
        recs = [go(arm, lr, wd, init, dict(ov)) for init in ("scratch", "fp32") for lr, wd in grid]
        best[arm] = best_of(recs)

    # (4) STL design variants at the tuned lr / wd / init, chosen by robust score
    bs = best["STL"]
    var_recs = []
    for v in STL_VARIANTS:
        ov = {"p_max": cfg.p_ref, **v}
        var_recs.append(go("STL", bs["lr"], bs["wd"], bs["init"], ov))
    # STL keeps its fixed default variant; the other variants are an ablation
    best["STL"] = [r for r in var_recs if all(r["overrides"].get(k) == v for k, v in STL_DEFAULT.items())][0]
    best["_STL_variants"] = [{k: r[k] for k in ("overrides", "val_acc", "val_acc_recal", "robust_score",
                                                  "robust_score_recal", "robust", "robust_recal")}
                             for r in var_recs]
    ALL_BEST[ds] = best
    del data
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

# ============================================================================
# 4) Outputs
# ============================================================================
def slim(r: Dict) -> Dict:
    keys = ("arm", "lr", "wd", "init", "overrides", "val_acc", "val_acc_recal", "robust_score",
            "robust_score_recal", "robust", "robust_recal", "mean_sparsity", "cfg_id", "epochs")
    return {k: r.get(k) for k in keys}

out_best = {}
for ds, b in ALL_BEST.items():
    out_best[ds] = {arm: slim(r) for arm, r in b.items() if not arm.startswith("_")}
    out_best[ds]["_STL_variants"] = b["_STL_variants"]
    out_best[ds]["_epochs"] = cfg.epochs[ds]
    out_best[ds]["_post_bn_recal"] = True
    out_best[ds]["_bn_recal_batches"] = cfg.bn_recal_batches
    out_best[ds]["_stl_variant"] = dict(STL_DEFAULT)
    out_best[ds]["_p_ref"] = cfg.p_ref
json.dump(out_best, open(os.path.join(OUT_DIR, "best_configs.json"), "w"), indent=2)

try:
    import pandas as pd
    rows = []
    for r in ALL_RECS:
        row = {k: r.get(k) for k in ("dataset", "arm", "cfg_id", "lr", "wd", "init", "p_max", "diverged",
                                      "val_acc", "val_acc_recal", "robust_score", "robust_score_recal",
                                      "mean_sparsity", "seconds")}
        row["overrides"] = json.dumps(r.get("overrides", {}))
        for k, v in (r.get("robust") or {}).items():
            row[f"val_acc_saz_{k}"] = v
        rows.append(row)
    pd.DataFrame(rows).drop_duplicates(subset=["dataset", "arm", "cfg_id"]).to_csv(
        os.path.join(OUT_DIR, "summary.csv"), index=False)
except Exception as e:
    log(f"(summary.csv not written: {e})")

log("\n" + "=" * 78)
log("BEST CONFIGURATIONS (validation, final epoch)")
log("=" * 78)
for ds, b in ALL_BEST.items():
    log(f"\n[{ds}]  epochs = {cfg.epochs[ds]}")
    log("  (val = no recalibration; val_rc, robust and saz columns = after clean BN recalibration)")
    log(f"  {'arm':8s} {'lr':>7s} {'wd':>7s} {'init':>7s} {'val':>7s} {'val_rc':>7s} {'robust':>7s} "
        f"{'saz1%':>7s} {'saz5%':>7s} {'saz10%':>7s} {'sparsity':>8s}")
    for arm in ("FP32", "FP32_DC", "TWN", "TTQ", "LSQ", "TWN_GN", "STL"):
        r = b[arm]; rb = r.get("robust_recal") or r.get("robust") or {}
        sp = r.get("mean_sparsity")
        log(f"  {arm:8s} {r['lr']:7.0e} {r['wd']:7.0e} {r['init']:>7s} {r['val_acc']:7.4f} "
            f"{r.get('val_acc_recal', 0):7.4f} {r.get('robust_score_recal', r['robust_score']):7.4f} "
            f"{rb.get('0.01', 0):7.4f} {rb.get('0.05', 0):7.4f} {rb.get('0.1', 0):7.4f} "
            f"{'   n/a' if sp is None else f'{sp:8.3f}'}")
    log("  STL variants (tuned lr/wd/init, p_max = %.2f):" % cfg.p_ref)
    for v in b["_STL_variants"]:
        o = v["overrides"]
        log(f"    rescale={str(o.get('rescale')):5s} masked_bwd={str(o.get('masked_bwd')):5s} | "
            f"val {v['val_acc']:.4f} (recal {v.get('val_acc_recal', 0):.4f}) | robust {v['robust_score']:.4f} "
            f"(recal {v.get('robust_score_recal', 0):.4f})")
    sel = b["STL"]["overrides"]
    log(f"  STL variant used (fixed): rescale={sel.get('rescale')} masked_bwd={sel.get('masked_bwd')}")
    gap = b["FP32"]["val_acc_recal"] - b["TWN"]["val_acc_recal"]
    log(f"  FP32 - TWN clean validation gap (recalibrated): {100 * gap:.2f} points")
    edge = [a for a in ("FP32", "FP32_DC", "TWN", "TTQ", "LSQ", "TWN_GN", "STL")
            if b[a]["lr"] in (min(cfg.lrs[ds]), max(cfg.lrs[ds]))]
    log(f"  arms whose best lr is at a grid edge: {', '.join(edge) if edge else 'none'}")

log(f"\nTotal time {(time.time() - t_start) / 3600:.2f} h")
log(f"Saved: {os.path.join(OUT_DIR, 'best_configs.json')}, summary.csv, report.txt")
open(os.path.join(OUT_DIR, "report.txt"), "w").write("\n".join(LOG_LINES))