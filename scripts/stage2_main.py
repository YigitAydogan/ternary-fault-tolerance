# ============================================================================
# Ternary-weight fault tolerance | STAGE 2: main training (5 seeds)
# ----------------------------------------------------------------------------
# Run locally:  python stage2_main.py
# Requires Stage 1 (ROOT/stage1/best_configs.json) and the Stage 0 data cache.
#
# Design
#   * Seeds 1 to 5 (tuning used seed 0). Every arm uses its Stage 1 settings
#     (lr, weight decay, initialisation, STL variant).
#   * Arms per dataset and seed:
#       FP32, TWN, TTQ, LSQ
#       FP32_PRUNE : the seed's FP32 model, magnitude-pruned layer by layer to
#                    the sparsity of the same seed's TWN model, then fine-tuned
#                    (20% of the epochs, lr / 10, cosine). Separates sparsity
#                    from ternarisation.
#       FP32_DC, TWN_GN, STL at p_max in {0.05, 0.1, 0.2, 0.4}: p_max is the
#                    experimental factor (clean accuracy vs fault tolerance).
#   * Warm starts use the FP32 model of the SAME seed (FP32 is trained first).
#   * Final model = last epoch, followed by clean BatchNorm recalibration
#     (50 clean training batches) for every arm, as in Stage 1.
#   * Recorded per run: training curves (loss, validation accuracy, p),
#     per-layer ternary sparsity at every epoch,
#     a flag for layers that become entirely zero, validation and
#     TEST accuracy with and without recalibration, and the checkpoint used by
#     the fault-injection stage.
#
# Outputs: ROOT/stage2/runs/<dataset>/<tag>_s<seed>.json
#          ROOT/stage2/checkpoints/<dataset>/<tag>_s<seed>.pt
#          ROOT/stage2/summary.csv, ROOT/stage2/report.txt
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

@dataclass
class CFG:
    root: str = "C:/STL_Revision"           # <-- project folder (same as Stages 0 and 1)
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
    p_sweep: Tuple[float, ...] = (0.05, 0.1, 0.2, 0.4)
    prune_ft_frac: float = 0.20
    prune_ft_lr_factor: float = 0.1

    warmup_frac_p: float = 0.10
    ramp_end_frac_p: float = 0.75
    warmup_frac_lr: float = 0.05
    bn_recal_batches: int = 50

cfg = CFG()
PROJECT_DIR = cfg.root
DATA_DIR = os.path.join(PROJECT_DIR, "data")
S1_DIR = os.path.join(PROJECT_DIR, "stage1")
OUT_DIR = os.path.join(PROJECT_DIR, "stage2")
if SMOKE:
    PROJECT_DIR = "/tmp/STL_Revision"
    DATA_DIR = os.path.join(PROJECT_DIR, "data")
    S1_DIR = os.path.join(PROJECT_DIR, "stage1")
    OUT_DIR = os.path.join(PROJECT_DIR, "stage2")
    cfg.datasets = ("fashion", "radioml")
    cfg.seeds = (1, 2)
    cfg.p_sweep = (0.1, 0.4)
    cfg.bn_recal_batches = 2
RUN_DIR = os.path.join(OUT_DIR, "runs")
CKPT_DIR = os.path.join(OUT_DIR, "checkpoints")
for d in (OUT_DIR, RUN_DIR, CKPT_DIR):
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


# ============================================================================
# 3) Stage 2 runs
# ============================================================================
BEST = json.load(open(os.path.join(S1_DIR, "best_configs.json")))

def specs_for(ds: str) -> List[Dict]:
    b = BEST[ds]
    out = []
    def add(tag, arm, src, p_max=0.0, layer_ov=None):
        out.append(dict(tag=tag, arm=arm, lr=float(src["lr"]), wd=float(src["wd"]), init=src["init"],
                        p_max=float(p_max), layer_ov=dict(layer_ov or {})))
    add("FP32", "FP32", b["FP32"])
    for a in ("TWN", "TTQ", "LSQ"):
        add(a, a, b[a])
    out.append(dict(tag="FP32_PRUNE", arm="FP32_PRUNE"))
    stl_ov = {k: v for k, v in b["STL"]["overrides"].items() if k != "p_max"}
    for p in cfg.p_sweep:
        add(f"FP32_DC_p{p:g}", "FP32_DC", b["FP32_DC"], p)
        add(f"TWN_GN_p{p:g}", "TWN_GN", b["TWN_GN"], p)
        add(f"STL_p{p:g}", "STL", b["STL"], p, stl_ov)
    return out

def paths(ds: str, tag: str, seed: int) -> Tuple[str, str]:
    rd = os.path.join(RUN_DIR, ds); cd = os.path.join(CKPT_DIR, ds)
    os.makedirs(rd, exist_ok=True); os.makedirs(cd, exist_ok=True)
    return os.path.join(rd, f"{tag}_s{seed}.json"), os.path.join(cd, f"{tag}_s{seed}.pt")

def finish_and_save(model, rec: Dict, data, jpath: str, cpath: str) -> Dict:
    rec["val_acc_raw"] = evaluate(model, data["val"])
    rec["test_acc_raw"] = evaluate(model, data["test"])
    recalibrate_bn(model, data["train"], cfg.bn_recal_batches)
    rec["val_acc"] = evaluate(model, data["val"])
    rec["test_acc"] = evaluate(model, data["test"])
    sp = layer_sparsity(model)
    rec["sparsity"] = {k: round(v, 4) for k, v in sp.items()}
    rec["mean_sparsity"] = round(float(np.mean(list(sp.values()))), 4)
    rec["all_zero_layers_final"] = [k for k, v in sp.items() if v >= 0.999]
    torch.save(model.state_dict(), cpath)
    json.dump(rec, open(jpath, "w"), indent=1)
    return rec

def train_spec(ds: str, spec: Dict, seed: int, data, E: int) -> Dict:
    jpath, cpath = paths(ds, spec["tag"], seed)
    if os.path.exists(jpath) and os.path.exists(cpath):
        r = json.load(open(jpath)); r["_cached"] = True
        return r
    t0 = time.time()
    set_seed(seed)
    model = build_model(ds, spec["arm"], spec["layer_ov"])
    if spec["init"] == "fp32":
        warm_start(model, paths(ds, "FP32", seed)[1])
    opt = make_optimizer(model, spec["lr"], spec["wd"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda_factory(E * len(data["train"]), cfg.warmup_frac_lr))
    ternary = ARMS[spec["arm"]]["quant"] != "fp32"
    curve, diverged, all_zero_any = [], False, set()
    for ep in range(1, E + 1):
        p = p_schedule(ep, E, spec["p_max"])
        loss = train_epoch_sched(model, data["train"], opt, sched, p)
        if not math.isfinite(loss):
            diverged = True
            break
        row = {"epoch": ep, "p": round(p, 4), "train_loss": round(loss, 5),
               "val_acc": round(evaluate(model, data["val"]), 5)}
        if ternary:
            sp = layer_sparsity(model)
            row["sparsity"] = {k: round(v, 4) for k, v in sp.items()}
            all_zero_any.update(k for k, v in sp.items() if v >= 0.999)
        curve.append(row)
    rec = dict(dataset=ds, tag=spec["tag"], arm=spec["arm"], seed=seed, lr=spec["lr"], wd=spec["wd"],
               init=spec["init"], p_max=spec["p_max"], layer_overrides=spec["layer_ov"], epochs=E,
               diverged=diverged, curve=curve, all_zero_layers_any_epoch=sorted(all_zero_any))
    if diverged:
        rec.update(val_acc=0.0, test_acc=0.0, val_acc_raw=0.0, test_acc_raw=0.0, sparsity={}, mean_sparsity=None)
        json.dump(rec, open(jpath, "w"), indent=1)
        torch.save(model.state_dict(), cpath)
    else:
        rec = finish_and_save(model, rec, data, jpath, cpath)
    rec["seconds"] = round(time.time() - t0, 1)
    json.dump(rec, open(jpath, "w"), indent=1)
    del model, opt
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    rec["_cached"] = False
    return rec

def train_pruned(ds: str, seed: int, data, E: int) -> Dict:
    jpath, cpath = paths(ds, "FP32_PRUNE", seed)
    if os.path.exists(jpath) and os.path.exists(cpath):
        r = json.load(open(jpath)); r["_cached"] = True
        return r
    t0 = time.time()
    set_seed(seed)
    fp = BEST[ds]["FP32"]
    twn = json.load(open(paths(ds, "TWN", seed)[0]))
    target = twn["sparsity"]
    model = build_model(ds, "FP32")
    model.load_state_dict(torch.load(paths(ds, "FP32", seed)[1], map_location=DEVICE))
    set_prune_masks(model, target)
    E_ft = max(1, int(round(cfg.prune_ft_frac * E)))
    lr = float(fp["lr"]) * cfg.prune_ft_lr_factor
    opt = make_optimizer(model, lr, float(fp["wd"]))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda_factory(E_ft * len(data["train"]), cfg.warmup_frac_lr))
    acc_after_prune = evaluate(model, data["val"])
    curve = []
    for ep in range(1, E_ft + 1):
        loss = train_epoch_sched(model, data["train"], opt, sched, 0.0)
        curve.append({"epoch": ep, "p": 0.0, "train_loss": round(loss, 5),
                      "val_acc": round(evaluate(model, data["val"]), 5)})
    rec = dict(dataset=ds, tag="FP32_PRUNE", arm="FP32_PRUNE", seed=seed, lr=lr, wd=float(fp["wd"]),
               init="fp32_seed_model", p_max=0.0, layer_overrides={}, epochs=E_ft, diverged=False,
               curve=curve, target_sparsity=target, val_acc_after_prune_before_ft=acc_after_prune,
               all_zero_layers_any_epoch=[])
    rec = finish_and_save(model, rec, data, jpath, cpath)
    rec["seconds"] = round(time.time() - t0, 1)
    json.dump(rec, open(jpath, "w"), indent=1)
    rec["_cached"] = False
    return rec

log("=" * 78)
log("STAGE 2 | main training, seeds %s" % (cfg.seeds,))
log("=" * 78)
log(json.dumps({"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                "torch": torch.__version__, "amp": str(AMP_DTYPE) if USE_AMP else "none"}))

ALL: List[Dict] = []
t_all = time.time()
for ds in cfg.datasets:
    E = int(BEST[ds]["_epochs"])
    specs = specs_for(ds)
    total = len(specs) * len(cfg.seeds)
    log(f"\n{'-' * 78}\n[{ds}] {len(specs)} arms x {len(cfg.seeds)} seeds = {total} runs, {E} epochs")
    data = load_dataset(ds, cfg.batch[ds])
    t_ds, executed, k = time.time(), 0, 0
    for seed in cfg.seeds:
        for spec in specs:
            k += 1
            if spec["arm"] == "FP32_PRUNE":
                r = train_pruned(ds, seed, data, E)
            else:
                r = train_spec(ds, spec, seed, data, E)
            if not r.get("_cached"):
                executed += 1
            ALL.append(r)
            eta = (time.time() - t_ds) / executed * (total - k) if executed else float("nan")
            sp = r.get("mean_sparsity")
            flag = ""
            if r.get("diverged"):
                flag = " DIVERGED"
            elif r.get("all_zero_layers_any_epoch"):
                flag = f" ALL-ZERO LAYER: {r['all_zero_layers_any_epoch']}"
            log(f"  [{ds}] {k:3d}/{total} seed {seed} {spec['tag']:14s} test {r['test_acc']:.4f} "
                f"(raw {r.get('test_acc_raw', 0):.4f}) val {r['val_acc']:.4f} "
                f"sparsity {'  n/a' if sp is None else f'{sp:.3f}'}"
                f"{' (cached)' if r.get('_cached') else ''}{flag} | ETA {eta / 60:6.1f} min")
    del data
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

# ============================================================================
# 4) Summary
# ============================================================================
def ci95(x: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    from math import sqrt
    tcrit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}
    return tcrit.get(len(x), 1.96) * float(np.std(x, ddof=1)) / sqrt(len(x))

rows = []
for r in ALL:
    rows.append({k: r.get(k) for k in ("dataset", "tag", "arm", "seed", "p_max", "lr", "wd", "init",
                                       "val_acc", "test_acc", "val_acc_raw", "test_acc_raw",
                                       "mean_sparsity", "diverged", "seconds")})
try:
    import pandas as pd
    df = pd.DataFrame(rows).drop_duplicates(subset=["dataset", "tag", "seed"])
    df.to_csv(os.path.join(OUT_DIR, "summary.csv"), index=False)
except Exception as e:
    df = None
    log(f"(summary.csv not written: {e})")

log("\n" + "=" * 78)
log("CLEAN TEST ACCURACY (after clean BN recalibration), mean +/- 95% CI over seeds")
log("=" * 78)
for ds in cfg.datasets:
    log(f"\n[{ds}]")
    log(f"  {'arm':14s} {'n':>2s} {'test':>8s} {'+/-CI':>7s} {'test_raw':>9s} {'val':>8s} {'sparsity':>9s}")
    seen = []
    for r in ALL:
        if r["dataset"] == ds and r["tag"] not in seen:
            seen.append(r["tag"])
    for tag in seen:
        rs = {r["seed"]: r for r in ALL if r["dataset"] == ds and r["tag"] == tag}
        t = np.array([v["test_acc"] for v in rs.values()])
        tr = np.array([v.get("test_acc_raw", np.nan) for v in rs.values()])
        va = np.array([v["val_acc"] for v in rs.values()])
        sp = [v.get("mean_sparsity") for v in rs.values() if v.get("mean_sparsity") is not None]
        log(f"  {tag:14s} {len(t):2d} {t.mean():8.4f} {ci95(t):7.4f} {np.nanmean(tr):9.4f} {va.mean():8.4f} "
            f"{(np.mean(sp) if sp else float('nan')):9.3f}")
flags = [r for r in ALL if r.get("diverged") or r.get("all_zero_layers_any_epoch")]
log(f"\nRuns flagged (diverged or a layer entirely zero at any epoch): {len(flags)}")
for r in flags:
    log(f"  {r['dataset']} {r['tag']} seed {r['seed']} diverged={r.get('diverged')} "
        f"all_zero={r.get('all_zero_layers_any_epoch')}")
log(f"\nTotal time {(time.time() - t_all) / 3600:.2f} h")
open(os.path.join(OUT_DIR, "report.txt"), "w").write("\n".join(LOG_LINES))
log(f"Saved to {OUT_DIR}")