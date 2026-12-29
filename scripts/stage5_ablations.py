# ============================================================================
# Ternary-weight fault tolerance | STAGE 5: ablations and mechanism analyses
# ----------------------------------------------------------------------------
# Run locally:  python stage5_ablations.py
# Requires Stage 1 (best_configs.json), the Stage 2 runs and checkpoints, the
# Stage 3 fault_results.csv and the data cache.
#
# Part A  Design ablations of STL.
#         New arms, all at p_max = 0.2, seeds 1 to 3, the tuned STL settings:
#           STL_MB       1/(1-p) rescaling, MASKED backward pass
#                        (this is DropConnect applied to ternary weights)
#           STL_NORS     no rescaling, unmasked backward pass
#                        (the configuration of the original submission)
#           STL_NORS_MB  no rescaling, masked backward pass
#           STL_CONST    the main STL variant with p = p_max from the first
#                        epoch (no warm-up, no ramp)
#         Together with the Stage 2 STL_p0.2 run (rescaling, unmasked
#         backward), the first three form a 2 x 2 design: rescaling x
#         backward-pass masking. STL_CONST against STL_p0.2 isolates the
#         schedule. The ramp-only control with a different perturbation is
#         Stage 2's TWN_GN_p0.2 (same ramp, Gaussian noise instead of lesions).
#         Every new model is evaluated under exactly the Stage 3 fault
#         conditions and masks, so its rows can be compared directly with the
#         Stage 3 rows of the reference arms (same seeds, same faulty
#         positions).
#
# Part B  Weight statistics, replacing the qualitative weight histograms
#         (comment 5f). For every Stage 2 and Stage 5 model and every
#         quantised layer, on the latent weights w with the TWN threshold
#         D = 0.7 E|w|:
#           near_thr   fraction of weights with | |w| - D | < 0.1 D
#                      (weights one small update away from changing code)
#           polar      E| |w| - D | / D  (distance from the threshold;
#                      larger = more polarised)
#         and on the stored (deployed) weights:
#           sparsity   fraction of stored weights equal to zero
#           eff_frac   per output unit, (sum |w|)^2 / (fan-in * sum w^2),
#                      averaged over units: the effective fraction of inputs
#                      that carry the unit's weight (for ternary weights this
#                      is the fraction of non-zero weights)
#         These are related to stuck-at-zero robustness from Stage 3
#         (accuracy retained at 5% and 10%, no recalibration) by Spearman
#         rank correlation across models, within each dataset.
#
# Part C  Clean versus faulty internal representations, replacing the old
#         Figure 5. Arms FP32, TWN, FP32_DC_p0.2, TWN_GN_p0.2, STL_p0.2,
#         seeds 1 to 5, stuck-at-zero on all stored weights at 1, 5, 10 and
#         20% (Stage 3 masks 0 and 1), with and without BatchNorm
#         recalibration after the faults. On the WHOLE test split, at several
#         depths: linear CKA between clean and faulty features (computed from
#         streamed cross-covariances, so no sample limit), mean cosine
#         similarity of the per-sample feature vectors, and agreement of the
#         clean and faulty predicted classes. Convolutional features are
#         averaged over space or time first.
#
# No figures are produced here; Stage 6 makes all figures from these files.
# Outputs: ROOT/stage5/runs, checkpoints, faults/   (Part A)
#          ROOT/stage5/ablation_faults.csv          (Part A, Stage 3 format)
#          ROOT/stage5/ablation_clean.csv           (Part A, clean accuracy)
#          ROOT/stage5/weight_stats.csv             (Part B, one row per layer)
#          ROOT/stage5/weight_stats_model.csv       (Part B, one row per model)
#          ROOT/stage5/cka/<dataset>/*.json, cka.csv (Part C)
#          ROOT/stage5/report.txt
# Re-running resumes: finished runs, fault sweeps and CKA models are skipped.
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
    batch: Dict[str, int] = field(default_factory=lambda: {"fashion": 256, "cifar": 512, "radioml": 1024})
    warmup_frac_p: float = 0.10
    ramp_end_frac_p: float = 0.75
    warmup_frac_lr: float = 0.05
    bn_recal_batches: int = 50

    run_part_a: bool = True
    run_part_b: bool = True
    run_part_c: bool = True

    # Part A
    abl_seeds: Tuple[int, ...] = (1, 2, 3)
    p_abl: float = 0.2
    radioml_sweep_frac: float = 0.25          # identical to Stage 3
    saz_rates: Tuple[float, ...] = (1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50)
    nz_rates: Tuple[float, ...] = (0.01, 0.05, 0.10, 0.20)
    block_rates: Tuple[float, ...] = (0.01, 0.05, 0.10)
    block_size: int = 64
    bers: Tuple[float, ...] = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)
    masks_norecal: int = 5
    masks_recal: int = 3

    # Part B
    near_band: float = 0.10

    # Part C
    cka_seeds: Tuple[int, ...] = (1, 2, 3, 4, 5)
    cka_rates: Tuple[float, ...] = (0.01, 0.05, 0.10, 0.20)
    cka_masks: int = 2

cfg = CFG()
PROJECT_DIR = cfg.root
DATA_DIR = os.path.join(PROJECT_DIR, "data")
S1_DIR = os.path.join(PROJECT_DIR, "stage1")
S2_DIR = os.path.join(PROJECT_DIR, "stage2")
S3_DIR = os.path.join(PROJECT_DIR, "stage3")
OUT_DIR = os.path.join(PROJECT_DIR, "stage5")
if SMOKE:
    PROJECT_DIR = "/tmp/STL_Revision"
    DATA_DIR = os.path.join(PROJECT_DIR, "data")
    S1_DIR = os.path.join(PROJECT_DIR, "stage1")
    S2_DIR = os.path.join(PROJECT_DIR, "stage2")
    S3_DIR = os.path.join(PROJECT_DIR, "stage3")
    OUT_DIR = os.path.join(PROJECT_DIR, "stage5")
    cfg.datasets = ("fashion", "radioml")
    cfg.abl_seeds = (1,)
    cfg.p_abl = 0.4                      # the smoke Stage 2 only has p_max 0.1 and 0.4
    cfg.saz_rates = (0.01, 0.1)
    cfg.nz_rates = (0.1,)
    cfg.block_rates = (0.05,)
    cfg.bers = (1e-4, 1e-2)
    cfg.masks_norecal = 2
    cfg.masks_recal = 1
    cfg.bn_recal_batches = 2
    cfg.cka_seeds = (1, 2)
    cfg.cka_rates = (0.05, 0.2)
    cfg.cka_masks = 1
RUN_DIR = os.path.join(OUT_DIR, "runs")
CKPT_DIR = os.path.join(OUT_DIR, "checkpoints")
FAULT_DIR = os.path.join(OUT_DIR, "faults")
CKA_DIR = os.path.join(OUT_DIR, "cka")
for d in (OUT_DIR, RUN_DIR, CKPT_DIR, FAULT_DIR, CKA_DIR):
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
# 4) Shared helpers
# ============================================================================
import pandas as pd

BEST = json.load(open(os.path.join(S1_DIR, "best_configs.json")))
P = cfg.p_abl
REF_TAGS = ["TWN", f"TWN_GN_p{P:g}", f"FP32_DC_p{P:g}", f"STL_p{P:g}"]
ABL_ORDER = [f"STL_p{P:g}", "STL_MB", "STL_NORS", "STL_NORS_MB", "STL_CONST", f"TWN_GN_p{P:g}",
             f"FP32_DC_p{P:g}", "TWN"]
ABL_DESC = {
    f"STL_p{P:g}": "rescale yes, masked backward no, ramp (main STL, Stage 2)",
    "STL_MB": "rescale yes, masked backward yes, ramp",
    "STL_NORS": "rescale no,  masked backward no, ramp (original submission)",
    "STL_NORS_MB": "rescale no,  masked backward yes, ramp",
    "STL_CONST": "rescale yes, masked backward no, constant p from epoch 1",
    f"TWN_GN_p{P:g}": "Gaussian weight noise, same ramp (Stage 2)",
    f"FP32_DC_p{P:g}": "FP32 DropConnect, same ramp (Stage 2)",
    "TWN": "no perturbation (Stage 2)",
}

def ci95(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return float("nan")
    t = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}.get(len(x), 1.96)
    return t * x.std(ddof=1) / math.sqrt(len(x))

def stage2_models(ds: str, seeds) -> List[Tuple[Dict, str]]:
    run_dir = os.path.join(S2_DIR, "runs", ds); ck_dir = os.path.join(S2_DIR, "checkpoints", ds)
    out = []
    if not os.path.isdir(run_dir):
        return out
    for fn in sorted(os.listdir(run_dir)):
        if not fn.endswith(".json"):
            continue
        rec = json.load(open(os.path.join(run_dir, fn)))
        ck = os.path.join(ck_dir, fn.replace(".json", ".pt"))
        if rec.get("seed") in seeds and not rec.get("diverged") and os.path.exists(ck):
            out.append((rec, ck))
    return out

def stage5_models(ds: str) -> List[Tuple[Dict, str]]:
    run_dir = os.path.join(RUN_DIR, ds); ck_dir = os.path.join(CKPT_DIR, ds)
    out = []
    if not os.path.isdir(run_dir):
        return out
    for fn in sorted(os.listdir(run_dir)):
        if fn.endswith(".json"):
            rec = json.load(open(os.path.join(run_dir, fn)))
            ck = os.path.join(ck_dir, fn.replace(".json", ".pt"))
            if not rec.get("diverged") and os.path.exists(ck):
                out.append((rec, ck))
    return out

def sweep_loader(ds: str, data) -> GPULoader:
    return data["test"] if ds != "radioml" else subset_loader(data["test"], cfg.radioml_sweep_frac, cfg.split_seed)

def deployed_layers(model) -> List[Tuple]:
    out = []
    for n, m in qlayers(model):
        d = m.deploy()
        out.append((n, m, d, QBase.from_deploy(d).float()))
    return out

def free_gpu() -> None:
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

# ============================================================================
# 5) PART A: design ablations
# ============================================================================
def abl_specs(ds: str) -> List[Dict]:
    b = BEST[ds]["STL"]
    base = {k: v for k, v in b["overrides"].items() if k != "p_max"}
    def spec(tag, rescale, masked_bwd, schedule):
        ov = dict(base); ov.update(rescale=rescale, masked_bwd=masked_bwd)
        return dict(tag=tag, arm="STL", lr=float(b["lr"]), wd=float(b["wd"]), init=b["init"],
                    p_max=P, layer_ov=ov, schedule=schedule)
    return [spec("STL_MB", True, True, "ramp"),
            spec("STL_NORS", False, False, "ramp"),
            spec("STL_NORS_MB", False, True, "ramp"),
            spec("STL_CONST", True, False, "const")]

def p_of(schedule: str, ep: int, E: int, p_max: float) -> float:
    return float(p_max) if schedule == "const" else p_schedule(ep, E, p_max)

def train_ablation(ds: str, spec: Dict, seed: int, data, E: int) -> Dict:
    rd = os.path.join(RUN_DIR, ds); cd = os.path.join(CKPT_DIR, ds)
    os.makedirs(rd, exist_ok=True); os.makedirs(cd, exist_ok=True)
    jpath = os.path.join(rd, f"{spec['tag']}_s{seed}.json"); cpath = os.path.join(cd, f"{spec['tag']}_s{seed}.pt")
    if os.path.exists(jpath) and os.path.exists(cpath):
        r = json.load(open(jpath)); r["_cached"] = True
        return r
    t0 = time.time()
    set_seed(seed)
    model = build_model(ds, spec["arm"], spec["layer_ov"])
    if spec["init"] == "fp32":
        warm_start(model, os.path.join(S2_DIR, "checkpoints", ds, f"FP32_s{seed}.pt"))
    opt = make_optimizer(model, spec["lr"], spec["wd"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda_factory(E * len(data["train"]), cfg.warmup_frac_lr))
    curve, diverged, all_zero_any = [], False, set()
    for ep in range(1, E + 1):
        p = p_of(spec["schedule"], ep, E, spec["p_max"])
        loss = train_epoch_sched(model, data["train"], opt, sched, p)
        if not math.isfinite(loss):
            diverged = True
            break
        sp = layer_sparsity(model)
        all_zero_any.update(k for k, v in sp.items() if v >= 0.999)
        curve.append({"epoch": ep, "p": round(p, 4), "train_loss": round(loss, 5),
                      "val_acc": round(evaluate(model, data["val"]), 5),
                      "sparsity": {k: round(v, 4) for k, v in sp.items()}})
    rec = dict(dataset=ds, tag=spec["tag"], arm=spec["arm"], seed=seed, lr=spec["lr"], wd=spec["wd"],
               init=spec["init"], p_max=spec["p_max"], schedule=spec["schedule"],
               layer_overrides=spec["layer_ov"], epochs=E, diverged=diverged, curve=curve,
               all_zero_layers_any_epoch=sorted(all_zero_any))
    if diverged:
        rec.update(val_acc=0.0, test_acc=0.0, val_acc_raw=0.0, test_acc_raw=0.0, mean_sparsity=None)
    else:
        rec["val_acc_raw"] = evaluate(model, data["val"])
        rec["test_acc_raw"] = evaluate(model, data["test"])
        recalibrate_bn(model, data["train"], cfg.bn_recal_batches)
        rec["val_acc"] = evaluate(model, data["val"])
        rec["test_acc"] = evaluate(model, data["test"])
        sp = layer_sparsity(model)
        rec["sparsity"] = {k: round(v, 4) for k, v in sp.items()}
        rec["mean_sparsity"] = round(float(np.mean(list(sp.values()))), 4)
    torch.save(model.state_dict(), cpath)
    rec["seconds"] = round(time.time() - t0, 1)
    json.dump(rec, open(jpath, "w"), indent=1)
    del model, opt
    free_gpu()
    rec["_cached"] = False
    return rec

def fault_sweep(ds: str, rec: Dict, ck: str, sweep, data) -> Dict:
    od = os.path.join(FAULT_DIR, ds); os.makedirs(od, exist_ok=True)
    opath = os.path.join(od, f"{rec['tag']}_s{rec['seed']}.json")
    if os.path.exists(opath):
        o = json.load(open(opath)); o["_cached"] = True
        return o
    t0 = time.time()
    model = load_stage2_model(ds, rec, ck)
    layers = deployed_layers(model)
    rows = [dict(kind="clean", level=0.0, sa="-", enc="-", bit="-", recal=False, mask=0,
                 acc=evaluate(model, sweep), changed=0.0, nonfinite=0.0)]
    for f in conditions_for(False):
        for recal, M in ((False, cfg.masks_norecal), (True, cfg.masks_recal)):
            for k in range(M):
                acc, ch, nf = run_condition(model, layers, f, k, sweep, recal, data["train"])
                rows.append(dict(kind=f["kind"], level=f["level"], sa=f["sa"], enc=f["enc"], bit="-",
                                 recal=recal, mask=k, acc=acc, changed=ch, nonfinite=nf))
    o = dict(dataset=ds, tag=rec["tag"], arm=rec["arm"], seed=rec["seed"], p_max=rec.get("p_max"),
             storage="ternary2bit", n_quantised_weights=int(sum(l[3].numel() for l in layers)),
             mean_sparsity=rec.get("mean_sparsity"), rows=rows, seconds=round(time.time() - t0, 1))
    json.dump(o, open(opath, "w"))
    del model, layers
    free_gpu()
    o["_cached"] = False
    return o

def part_a() -> None:
    log("\n" + "=" * 78); log(f"PART A | design ablations (p_max = {P:g}, seeds {cfg.abl_seeds})"); log("=" * 78)
    for tag in ABL_ORDER:
        log(f"  {tag:14s} {ABL_DESC[tag]}")
    for ds in cfg.datasets:
        E = int(BEST[ds]["_epochs"])
        specs = abl_specs(ds)
        total = len(specs) * len(cfg.abl_seeds)
        log(f"\n{'-' * 78}\n[{ds}] {total} training runs, {E} epochs each")
        data = load_dataset(ds, cfg.batch[ds])
        sweep = sweep_loader(ds, data)
        t_ds, executed, k = time.time(), 0, 0
        for seed in cfg.abl_seeds:
            for spec in specs:
                k += 1
                r = train_ablation(ds, spec, seed, data, E)
                ck = os.path.join(CKPT_DIR, ds, f"{spec['tag']}_s{seed}.pt")
                fs = None if r.get("diverged") else fault_sweep(ds, r, ck, sweep, data)
                if not r.get("_cached") or (fs is not None and not fs.get("_cached")):
                    executed += 1
                eta = (time.time() - t_ds) / executed * (total - k) if executed else float("nan")
                flag = " DIVERGED" if r.get("diverged") else (
                    f" ALL-ZERO LAYER {r['all_zero_layers_any_epoch']}" if r.get("all_zero_layers_any_epoch") else "")
                saz = {} if fs is None else {x["level"]: x["acc"] for x in fs["rows"]
                                             if x["kind"] == "saz" and not x["recal"] and x["mask"] == 0}
                log(f"  [{ds}] {k:2d}/{total} s{seed} {spec['tag']:12s} test {r['test_acc']:.4f} "
                    f"(raw {r.get('test_acc_raw', 0):.4f}) | saz 10% {saz.get(0.10, float('nan')):.4f}"
                    f"{' (cached)' if r.get('_cached') and fs is not None and fs.get('_cached') else ''}{flag}"
                    f" | ETA {eta / 60:6.1f} min")
        del data, sweep
        free_gpu()

def report_a() -> None:
    clean_rows, frows = [], []
    for ds in cfg.datasets:
        for rec, _ in stage2_models(ds, cfg.abl_seeds) + stage5_models(ds):
            if rec["tag"] in ABL_ORDER:
                clean_rows.append(dict(dataset=ds, tag=rec["tag"], seed=rec["seed"], test_acc=rec["test_acc"],
                                       test_acc_raw=rec.get("test_acc_raw"), val_acc=rec["val_acc"],
                                       mean_sparsity=rec.get("mean_sparsity"),
                                       source="stage5" if rec["tag"] not in REF_TAGS else "stage2"))
        d = os.path.join(FAULT_DIR, ds)
        if os.path.isdir(d):
            for fn in sorted(os.listdir(d)):
                o = json.load(open(os.path.join(d, fn)))
                for r in o["rows"]:
                    frows.append(dict(dataset=ds, tag=o["tag"], arm=o["arm"], seed=o["seed"], p_max=o["p_max"],
                                      storage=o["storage"], n_weights=o["n_quantised_weights"], **r))
    cdf = pd.DataFrame(clean_rows)
    cdf.to_csv(os.path.join(OUT_DIR, "ablation_clean.csv"), index=False)
    fdf = pd.DataFrame(frows)
    fdf.to_csv(os.path.join(OUT_DIR, "ablation_faults.csv"), index=False)
    s3p = os.path.join(S3_DIR, "fault_results.csv")
    if os.path.exists(s3p):
        s3 = pd.read_csv(s3p)
        s3 = s3[s3.tag.isin(REF_TAGS) & s3.seed.isin(cfg.abl_seeds) & (s3.kind != "bitpos")]
        fdf = pd.concat([fdf, s3[[c for c in fdf.columns if c in s3.columns]]], ignore_index=True)
    else:
        log("  (Stage 3 fault_results.csv not found: reference arms omitted from the fault tables)")
    if fdf.empty:
        return
    fdf["recal"] = fdf["recal"].astype(str).str.lower().isin(["true", "1"])
    fdf["sa"] = fdf["sa"].astype(str)
    pm = (fdf.groupby(["dataset", "tag", "seed", "kind", "level", "sa", "enc", "recal"], dropna=False)["acc"]
            .mean().reset_index())

    log("\n" + "=" * 78)
    log("PART A | clean test accuracy (mean +/- 95% CI over seeds; raw = before the clean BN recalibration)")
    log("=" * 78)
    for ds in cfg.datasets:
        log(f"\n[{ds}]")
        log(f"  {'arm':14s} {'n':>2s} {'test':>15s} {'test raw':>15s} {'sparsity':>9s}")
        for tag in ABL_ORDER:
            st = cdf[(cdf.dataset == ds) & (cdf.tag == tag)] if not cdf.empty else cdf
            if st.empty:
                continue
            log(f"  {tag:14s} {len(st):2d} {st.test_acc.mean():8.4f}+/-{ci95(st.test_acc):.3f} "
                f"{st.test_acc_raw.astype(float).mean():8.4f}+/-{ci95(st.test_acc_raw.astype(float)):.3f} "
                f"{st.mean_sparsity.astype(float).mean():9.3f}")

    def row(ds, tag, sel):
        st = pm[(pm.dataset == ds) & (pm.tag == tag)]
        return sel(st)

    blocks = [
        ("stuck-at-zero, all stored weights, no recalibration",
         [(f"{100 * r:g}%", (lambda st, r=r: st[(st.kind == "saz") & (st.level == r) & (~st.recal)]["acc"]))
          for r in (0.01, 0.05, 0.10, 0.20) if r in cfg.saz_rates]),
        ("stuck-at-zero, all stored weights, BN recalibrated after faults",
         [(f"{100 * r:g}%", (lambda st, r=r: st[(st.kind == "saz") & (st.level == r) & (st.recal)]["acc"]))
          for r in (0.01, 0.05, 0.10, 0.20) if r in cfg.saz_rates]),
        ("non-zero weights only, blocks, and 2-bit stuck-at-1 (no recalibration)",
         [(f"nz {100 * r:g}%", (lambda st, r=r: st[(st.kind == "saz_nonzero") & (st.level == r) & (~st.recal)]["acc"]))
          for r in (0.05, 0.10) if r in cfg.nz_rates] +
         [(f"blk {100 * r:g}%", (lambda st, r=r: st[(st.kind == "block") & (st.level == r) & (~st.recal)]["acc"]))
          for r in (0.05,) if r in cfg.block_rates] +
         [(f"SA1 {e} 1e-2", (lambda st, e=e: st[(st.kind == "bit") & (st.level == 1e-2) & (st.sa == "1")
                                               & (st.enc == e) & (~st.recal)]["acc"]))
          for e in ("signmag", "twos") if 1e-2 in cfg.bers]),
    ]
    log("\n" + "=" * 78)
    log("PART A | faults (Stage 3 conditions and masks; mean over masks, then mean +/- 95% CI over seeds)")
    log("=" * 78)
    for ds in cfg.datasets:
        if ds not in set(pm.dataset):
            continue
        log(f"\n[{ds}]")
        for title, cols in blocks:
            log(f"  {title}")
            log(f"    {'arm':14s} {'clean':>7s} " + " ".join(f"{c:>15s}" for c, _ in cols))
            for tag in ABL_ORDER:
                st = pm[(pm.dataset == ds) & (pm.tag == tag)]
                if st.empty:
                    continue
                cl = st[st.kind == "clean"]["acc"].mean()
                cells = []
                for _, sel in cols:
                    x = sel(st).values
                    cells.append(f"{x.mean():.4f}+/-{ci95(x):.3f}" if len(x) else "n/a")
                log(f"    {tag:14s} {cl:7.4f} " + " ".join(f"{c:>15s}" for c in cells))
        # paired differences against the main STL variant (same seed, same masks)
        main = f"STL_p{P:g}"
        log(f"  paired difference to {main} (same seeds and masks), saz no recalibration, "
            f"mean +/- 95% CI over seeds")
        for tag in ["STL_MB", "STL_NORS", "STL_NORS_MB", "STL_CONST", f"TWN_GN_p{P:g}"]:
            cells = []
            for r in (0.05, 0.10, 0.20):
                if r not in cfg.saz_rates:
                    continue
                a = pm[(pm.dataset == ds) & (pm.tag == tag) & (pm.kind == "saz") & (pm.level == r) & (~pm.recal)].set_index("seed")["acc"]
                b = pm[(pm.dataset == ds) & (pm.tag == main) & (pm.kind == "saz") & (pm.level == r) & (~pm.recal)].set_index("seed")["acc"]
                dd = (a - b).dropna().values
                cells.append(f"{100 * r:g}%: {dd.mean():+.4f}+/-{ci95(dd):.3f}" if len(dd) else f"{100 * r:g}%: n/a")
            log(f"    {tag:14s} " + " | ".join(cells))

# ============================================================================
# 6) PART B: weight statistics
# ============================================================================
@torch.no_grad()
def layer_stats(m: QBase) -> Dict[str, float]:
    w = m._base_w().detach().float()
    a = w.abs()
    D = m.twn_delta * a.mean()
    rel = (a - D).abs() / D.clamp_min(1e-12)
    dense = QBase.from_deploy(m.deploy()).float()
    wd = dense.reshape(dense.shape[0], -1).abs()
    fan = wd.shape[1]
    s1 = wd.sum(1); s2 = (wd ** 2).sum(1)
    eff = torch.where(s2 > 0, s1 ** 2 / (fan * s2.clamp_min(1e-30)), torch.zeros_like(s1))
    return dict(near_thr=float((rel < cfg.near_band).float().mean()), polar=float(rel.mean()),
                sparsity=float((dense == 0).float().mean()), eff_frac=float(eff.mean()),
                dead_units=float((s2 == 0).float().mean()), numel=int(w.numel()))

def part_b() -> None:
    log("\n" + "=" * 78); log("PART B | weight statistics (latent and stored weights)"); log("=" * 78)
    rows = []
    for ds in cfg.datasets:
        models = [(r, c, "stage2") for r, c in stage2_models(ds, range(1, 100))] + \
                 [(r, c, "stage5") for r, c in stage5_models(ds)]
        log(f"[{ds}] {len(models)} models")
        for rec, ck, src in models:
            model = load_stage2_model(ds, rec, ck)
            for n, m in qlayers(model):
                rows.append(dict(dataset=ds, tag=rec["tag"], arm=rec["arm"], seed=rec["seed"],
                                 p_max=rec.get("p_max", 0.0), source=src, layer=n, **layer_stats(m)))
            del model
        free_gpu()
    if not rows:
        return
    lw = pd.DataFrame(rows)
    lw.to_csv(os.path.join(OUT_DIR, "weight_stats.csv"), index=False)
    stat_keys = ["near_thr", "polar", "sparsity", "eff_frac", "dead_units"]
    keys = ["dataset", "tag", "arm", "seed", "p_max", "source"]
    tmp = lw[keys + ["numel"]].copy()
    for k in stat_keys:
        tmp[k] = lw[k] * lw["numel"]
    mw = tmp.groupby(keys).sum(numeric_only=True).reset_index()
    for k in stat_keys:
        mw[k] = mw[k] / mw["numel"]

    # robustness from Stage 3 (Stage 2 models) and Part A (Stage 5 models)
    rob = []
    s3p = os.path.join(S3_DIR, "fault_results.csv")
    srcs = []
    if os.path.exists(s3p):
        srcs.append(pd.read_csv(s3p))
    ap = os.path.join(OUT_DIR, "ablation_faults.csv")
    if os.path.exists(ap) and os.path.getsize(ap) > 5:
        srcs.append(pd.read_csv(ap))
    if srcs:
        fr = pd.concat(srcs, ignore_index=True)
        fr["recal"] = fr["recal"].astype(str).str.lower().isin(["true", "1"])
        fr = fr[~fr.recal]
        for (ds, tag, seed), g in fr.groupby(["dataset", "tag", "seed"]):
            cl = g[g.kind == "clean"]["acc"].mean()
            ch = CHANCE[ds]
            out = dict(dataset=ds, tag=tag, seed=seed, clean_sweep=cl)
            ok = cl - ch >= 0.05          # retained accuracy is undefined for a model near chance
            for r in (0.05, 0.10):
                x = g[(g.kind == "saz") & (np.isclose(g.level, r))]["acc"].mean()
                out[f"ret_saz{int(100 * r)}"] = (x - ch) / (cl - ch) if ok else float("nan")
            x = g[(g.kind == "saz_nonzero") & (np.isclose(g.level, 0.10))]["acc"].mean()
            out["ret_nz10"] = (x - ch) / (cl - ch) if ok else float("nan")
            rob.append(out)
    rob = pd.DataFrame(rob)
    if not rob.empty:
        mw = mw.merge(rob, on=["dataset", "tag", "seed"], how="left")
    mw.to_csv(os.path.join(OUT_DIR, "weight_stats_model.csv"), index=False)

    order = ["FP32", "FP32_PRUNE", "TWN", "TTQ", "LSQ"] + \
            [f"{a}_p{p:g}" for a in ("FP32_DC", "TWN_GN", "STL") for p in (0.05, 0.1, 0.2, 0.4)] + \
            ["STL_MB", "STL_NORS", "STL_NORS_MB", "STL_CONST"]
    log("\n  Per arm (mean over seeds; layers weighted by size). retained = (acc - chance) / (clean - chance)")
    for ds in cfg.datasets:
        sub = mw[mw.dataset == ds]
        if sub.empty:
            continue
        log(f"\n  [{ds}]")
        log(f"    {'arm':14s} {'n':>2s} {'near_thr':>9s} {'polar':>7s} {'sparsity':>9s} {'eff_frac':>9s} "
            f"{'ret 5%':>8s} {'ret 10%':>8s} {'ret nz10':>9s}")
        for tag in order:
            st = sub[sub.tag == tag]
            if st.empty:
                continue
            g = lambda k: st[k].mean() if k in st else float("nan")
            log(f"    {tag:14s} {len(st):2d} {g('near_thr'):9.4f} {g('polar'):7.3f} {g('sparsity'):9.3f} "
                f"{g('eff_frac'):9.3f} {g('ret_saz5'):8.3f} {g('ret_saz10'):8.3f} {g('ret_nz10'):9.3f}")
    try:
        from scipy.stats import spearmanr
    except Exception:
        spearmanr = None
    if spearmanr is not None and "ret_saz10" in mw:
        log("\n  Spearman rank correlation between weight statistics and retained accuracy, across models")
        for ds in cfg.datasets:
            for label, filt in (("all models", lambda d: d),
                                ("ternary-weight models", lambda d: d[~d.arm.isin(["FP32", "FP32_DC", "FP32_PRUNE"])])):
                sub = filt(mw[mw.dataset == ds]).dropna(subset=["ret_saz10"])
                if len(sub) < 5:
                    continue
                cells = []
                for k in ("near_thr", "polar", "sparsity", "eff_frac"):
                    for t in ("ret_saz10", "ret_nz10"):
                        s2 = sub.dropna(subset=[t])
                        if len(s2) < 5 or s2[k].nunique() < 2:
                            continue
                        rho, pv = spearmanr(s2[k], s2[t])
                        cells.append(f"{k}~{t.replace('ret_', '')}: {rho:+.2f} (p={pv:.2g})")
                log(f"    [{ds}] {label} (n={len(sub)}): " + "; ".join(cells))

# ============================================================================
# 7) PART C: clean versus faulty representations
# ============================================================================
TAPS = {
    "fashion": [("conv2", "bn2", "out"), ("conv3", "bn3", "out"), ("conv4", "bn4", "out"),
                ("fc1", "bn5", "out"), ("logits", "fc2", "out")],
    "cifar": [("layer1", "layer1", "out"), ("layer2", "layer2", "out"), ("layer3", "layer3", "out"),
              ("penultimate", "fc", "in"), ("logits", "fc", "out")],
    "radioml": [("block1", "blocks.0", "out"), ("block3", "blocks.2", "out"), ("block5", "blocks.4", "out"),
                ("fc1", "bn", "out"), ("logits", "out", "out")],
}
CKA_TAGS = ["FP32", "TWN", f"FP32_DC_p{P:g}", f"TWN_GN_p{P:g}", f"STL_p{P:g}"]

def attach_taps(model, ds: str, store: Dict) -> List:
    mods = dict(model.named_modules())
    hs = []
    for name, mod, where in TAPS[ds]:
        def pool(t):
            t = t.detach().float()
            return t.mean(dim=tuple(range(2, t.ndim))) if t.ndim > 2 else t
        if where == "out":
            hs.append(mods[mod].register_forward_hook(lambda m, i, o, name=name: store.__setitem__(name, pool(o))))
        else:
            hs.append(mods[mod].register_forward_pre_hook(lambda m, i, name=name: store.__setitem__(name, pool(i[0]))))
    return hs

class CKAAcc:
    """Streamed linear CKA between paired feature matrices X (clean) and Y (faulty)."""
    def __init__(self):
        self.n = 0; self.sx = None
    def add(self, x: torch.Tensor, y: torch.Tensor) -> None:
        x = x.double(); y = y.double()
        if self.sx is None:
            p, q = x.shape[1], y.shape[1]
            z = lambda *s: torch.zeros(*s, dtype=torch.float64, device=x.device)
            self.sx, self.sy = z(p), z(q)
            self.sxx, self.syy, self.sxy = z(p, p), z(q, q), z(p, q)
            self.cos = 0.0
        self.n += x.shape[0]
        self.sx += x.sum(0); self.sy += y.sum(0)
        self.sxx += x.T @ x; self.syy += y.T @ y; self.sxy += x.T @ y
        self.cos += float(F.cosine_similarity(x, y, dim=1, eps=1e-12).sum())
    def result(self) -> Tuple[float, float]:
        n = self.n
        cxx = self.sxx - torch.outer(self.sx, self.sx) / n
        cyy = self.syy - torch.outer(self.sy, self.sy) / n
        cxy = self.sxy - torch.outer(self.sx, self.sy) / n
        den = torch.linalg.norm(cxx) * torch.linalg.norm(cyy)
        cka = float((cxy ** 2).sum() / den) if float(den) > 0 else float("nan")
        return cka, self.cos / n

@torch.no_grad()
def compare(clean_m, faulty_m, ds: str, loader) -> Dict:
    sc, sf = {}, {}
    hc = attach_taps(clean_m, ds, sc); hf = attach_taps(faulty_m, ds, sf)
    accs = {name: CKAAcc() for name, _, _ in TAPS[ds]}
    agree, corr_f, n = 0, 0, 0
    clean_m.eval(); faulty_m.eval()
    for xb, yb in loader:
        with torch.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=USE_AMP):
            pc = clean_m(xb).argmax(1)
            pf = faulty_m(xb).argmax(1)
        for name in accs:
            accs[name].add(sc[name], sf[name])
        agree += int((pc == pf).sum()); corr_f += int((pf == yb).sum()); n += yb.shape[0]
    for h in hc + hf:
        h.remove()
    out = {"agreement": agree / n, "acc_faulty": corr_f / n}
    for name, a in accs.items():
        cka, cos = a.result()
        out[f"cka_{name}"] = cka; out[f"cos_{name}"] = cos
    return out

def part_c() -> None:
    log("\n" + "=" * 78)
    log("PART C | clean versus faulty representations, whole test split (stuck-at-zero, Stage 3 masks)")
    log("=" * 78)
    for ds in cfg.datasets:
        models = [(r, c) for r, c in stage2_models(ds, cfg.cka_seeds) if r["tag"] in CKA_TAGS]
        if not models:
            continue
        data = load_dataset(ds, cfg.batch[ds])
        test = data["test"]
        log(f"\n[{ds}] {len(models)} models, {test.x.shape[0]} test samples")
        od = os.path.join(CKA_DIR, ds); os.makedirs(od, exist_ok=True)
        t_ds, executed = time.time(), 0
        for mi, (rec, ck) in enumerate(models, 1):
            opath = os.path.join(od, f"{rec['tag']}_s{rec['seed']}.json")
            if os.path.exists(opath):
                log(f"  [{ds}] {mi:2d}/{len(models)} {rec['tag']:14s} s{rec['seed']} (cached)")
                continue
            clean_m = load_stage2_model(ds, rec, ck)
            faulty_m = copy.deepcopy(clean_m)
            layers = deployed_layers(faulty_m)
            base_sd = {k: v.clone() for k, v in faulty_m.state_dict().items()}
            clean_acc = evaluate(clean_m, test)
            rows = []
            for r in cfg.cka_rates:
                f = {"kind": "saz", "level": r, "sa": "-", "enc": "-"}
                for k in range(cfg.cka_masks):
                    s = cond_seed(f["kind"], f["level"], f["sa"], "-", k)    # identical to Stage 3 mask k
                    gen = torch.Generator(device=DEVICE); gen.manual_seed(s)
                    for li, (n, m, d, dense) in enumerate(layers):
                        rng = np.random.default_rng(s + 7919 * li)
                        m.override = fault_dense(d, dense, f, "signmag", gen, rng)
                    for recal in (False, True):
                        if recal:
                            recalibrate_bn(faulty_m, data["train"], cfg.bn_recal_batches)
                        res = compare(clean_m, faulty_m, ds, test)
                        rows.append(dict(level=r, mask=k, recal=recal, **res))
                        if recal:
                            faulty_m.load_state_dict(base_sd, strict=False)
                            faulty_m.eval()
                    clear_overrides(faulty_m)
            json.dump(dict(dataset=ds, tag=rec["tag"], seed=rec["seed"], clean_acc=clean_acc, rows=rows),
                      open(opath, "w"))
            executed += 1
            eta = (time.time() - t_ds) / executed * (len(models) - mi)
            r10 = [x for x in rows if x["level"] == max(cfg.cka_rates) and not x["recal"]]
            last = TAPS[ds][-2][0]
            log(f"  [{ds}] {mi:2d}/{len(models)} {rec['tag']:14s} s{rec['seed']} clean {clean_acc:.4f} | "
                f"saz {100 * max(cfg.cka_rates):g}%: CKA {last} {np.mean([x['cka_' + last] for x in r10]):.3f} "
                f"agreement {np.mean([x['agreement'] for x in r10]):.3f} | ETA {eta / 60:5.1f} min")
            del clean_m, faulty_m, layers
            free_gpu()
        del data, test
        free_gpu()

def report_c() -> None:
    recs = []
    for ds in cfg.datasets:
        d = os.path.join(CKA_DIR, ds)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            o = json.load(open(os.path.join(d, fn)))
            for r in o["rows"]:
                recs.append(dict(dataset=ds, tag=o["tag"], seed=o["seed"], clean_acc=o["clean_acc"], **r))
    if not recs:
        return
    df = pd.DataFrame(recs)
    df.to_csv(os.path.join(OUT_DIR, "cka.csv"), index=False)
    pm = df.groupby(["dataset", "tag", "seed", "level", "recal"]).mean(numeric_only=True).reset_index()
    log("\n  Linear CKA between clean and faulty features (mean over masks, then mean +/- 95% CI over seeds)")
    for ds in cfg.datasets:
        sub = pm[pm.dataset == ds]
        if sub.empty:
            continue
        names = [t[0] for t in TAPS[ds]]
        for recal in (False, True):
            for r in cfg.cka_rates:
                log(f"\n  [{ds}] stuck-at-zero {100 * r:g}%, {'with' if recal else 'without'} BN recalibration")
                log(f"    {'arm':14s} " + " ".join(f"{n:>14s}" for n in names) + f" {'agreement':>14s} {'acc':>7s}")
                for tag in CKA_TAGS:
                    st = sub[(sub.tag == tag) & (np.isclose(sub.level, r)) & (sub.recal == recal)]
                    if st.empty:
                        continue
                    cells = [f"{st['cka_' + n].mean():.3f}+/-{ci95(st['cka_' + n]):.3f}" for n in names]
                    cells.append(f"{st.agreement.mean():.3f}+/-{ci95(st.agreement):.3f}")
                    log(f"    {tag:14s} " + " ".join(f"{c:>14s}" for c in cells) + f" {st.acc_faulty.mean():7.4f}")
        log(f"\n  [{ds}] mean cosine similarity of per-sample features, penultimate tap, without recalibration")
        pen = names[-2]
        for tag in CKA_TAGS:
            st = sub[(sub.tag == tag) & (~sub.recal)]
            if st.empty:
                continue
            cells = [f"{100 * r:g}%: {st[np.isclose(st.level, r)]['cos_' + pen].mean():.3f}" for r in cfg.cka_rates]
            log(f"    {tag:14s} " + " | ".join(cells))

# ============================================================================
# 8) Main
# ============================================================================
log("=" * 78)
log("STAGE 5 | ablations and mechanism analyses")
log("=" * 78)
log(json.dumps({"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                "torch": torch.__version__, "amp": str(AMP_DTYPE) if USE_AMP else "none"}))
t_all = time.time()
if cfg.run_part_a:
    part_a()
    report_a()
if cfg.run_part_b:
    part_b()
if cfg.run_part_c:
    part_c()
    report_c()
log(f"\nTotal time {(time.time() - t_all) / 3600:.2f} h")
open(os.path.join(OUT_DIR, "report.txt"), "w").write("\n".join(LOG_LINES))
log(f"Saved to {OUT_DIR}")
