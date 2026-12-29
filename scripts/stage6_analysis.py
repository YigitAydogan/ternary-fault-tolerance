# ============================================================================
# Ternary-weight fault tolerance | STAGE 6: statistics, tables and figures
# ----------------------------------------------------------------------------
# Run locally:  python stage6_analysis.py
# CPU only, a few minutes. Reads the outputs of every earlier stage:
#   stage2/runs, stage3/fault_results.csv, stage3b/fault_results_3b.csv,
#   stage4/yield_results.csv, stage4/int8_activations.csv,
#   stage4/hardware/hardware.csv, stage5/ablation_clean.csv,
#   stage5/ablation_faults.csv, stage5/weight_stats_model.csv,
#   stage5/cka.csv, rl/rl_results.csv, rl/runs
#
# Statistics
#   * Every model is summarised per seed first (mean over fault masks or
#     chips), then mean +/- 95% CI over seeds (t distribution).
#   * Comparisons between two DIFFERENT trained arms: Welch two-sample t-test
#     on the seed-level values (the models are independent; sharing a seed
#     index does not make them paired).
#   * Comparisons within the SAME trained model (storage formats of one
#     model, recalibration on and off, floating-point versus INT8
#     activations): paired t-test over seeds.
#   * Holm correction within each family of comparisons (stated per table).
#   * Rank tests are not used: with 5 seeds the smallest attainable two-sided
#     p of a Wilcoxon or sign-flip test is 0.0625. Effect sizes are reported
#     as mean differences with 95% CIs, which carry the main evidence.
#   * The 3-seed ablations are reported with CIs only.
#
# Outputs (ROOT/stage6):
#   figures/fig1..fig6 .png (600 dpi) and .pdf
#   tables/table1..table9 .csv
#   figure_captions.txt   draft captions describing every panel
#   report.txt            all tables and tests in text form
# ============================================================================

import os, sys, json, math, glob, traceback
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator, LogFormatterMathtext

SMOKE = os.environ.get("STL_SMOKE") == "1"   # local check only; leave unset
ROOT = "C:/STL_Revision"                       # <-- project folder (same as earlier stages)
if SMOKE:
    ROOT = "/tmp/STL_Revision"
OUT = os.path.join(ROOT, "stage6")
FIG_DIR = os.path.join(OUT, "figures")
TAB_DIR = os.path.join(OUT, "tables")
for d in (OUT, FIG_DIR, TAB_DIR):
    os.makedirs(d, exist_ok=True)

DATASETS = ["fashion", "cifar", "radioml"]
DS_NAME = {"fashion": "Fashion-MNIST", "cifar": "CIFAR-10", "radioml": "RadioML 2018.01A"}
CHANCE = {"fashion": 0.1, "cifar": 0.1, "radioml": 1.0 / 24}
DPI = 600

LOG_LINES: List[str] = []
def log(msg: str = "") -> None:
    print(msg, flush=True)
    LOG_LINES.append(msg)

CAPTIONS: List[str] = []

# ============================================================================
# 1) Style
# ============================================================================
SPINE_W = 1.4
LEGEND_W = 0.8          # thinner than the spines
plt.rcParams.update({
    "font.size": 15, "axes.labelsize": 17, "xtick.labelsize": 14, "ytick.labelsize": 14,
    "legend.fontsize": 13, "axes.linewidth": SPINE_W, "lines.linewidth": 2.2, "lines.markersize": 7,
    "xtick.major.width": SPINE_W, "ytick.major.width": SPINE_W, "xtick.major.size": 5, "ytick.major.size": 5,
    "legend.fancybox": False, "legend.edgecolor": "black", "legend.framealpha": 1.0,
    "axes.spines.top": True, "axes.spines.right": True, "savefig.dpi": DPI, "pdf.fonttype": 42,
})

ARM_STYLE = {   # display name, colour (Okabe-Ito), marker, line style
    "FP32": ("FP32", "#000000", "o", "-"),
    "FP32_PRUNE": ("Pruned FP32", "#7F7F7F", "s", "--"),
    "TWN": ("TWN", "#0072B2", "^", "-"),
    "TTQ": ("TTQ", "#56B4E9", "v", "-"),
    "LSQ": ("LSQ", "#CC79A7", "D", "-"),
    "FP32_DC": ("FP32 DropConnect", "#E69F00", "s", "--"),
    "TWN_GN": ("TWN with Gaussian noise", "#009E73", "P", "-"),
    "STL": ("STL", "#D55E00", "X", "-"),
}
STL_SHADES = {0.05: "#F4A582", 0.1: "#E66101", 0.2: "#D55E00", 0.4: "#7F2704"}

def split_tag(tag: str) -> Tuple[str, Optional[float]]:
    if "_p" in tag:
        a, p = tag.rsplit("_p", 1)
        try:
            return a, float(p)
        except ValueError:
            pass
    return tag, None

def tag_label(tag: str) -> str:
    a, p = split_tag(tag)
    base = ARM_STYLE.get(a, (a,))[0]
    return f"{base}, p = {p:g}" if p is not None else base

def tag_style(tag: str) -> Dict:
    a, p = split_tag(tag)
    name, col, mk, ls = ARM_STYLE.get(a, (a, "#444444", "o", "-"))
    if a == "STL" and p in STL_SHADES and tag.startswith("STL_p") and p != 0.2:
        col = STL_SHADES[p]
    return dict(color=col, marker=mk, linestyle=ls)

STEPS = [1e-4, 2e-4, 2.5e-4, 5e-4, 1e-3, 2e-3, 2.5e-3, 5e-3, 0.01, 0.02, 0.025, 0.05, 0.1, 0.2, 0.25, 0.5,
         1, 2, 2.5, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 2500, 5000, 10000]

def _decimals(step: float) -> int:
    for d in range(0, 6):
        if abs(round(step * 10 ** d) - step * 10 ** d) < 1e-9:
            return d
    return 6

def lin_axis(ax, lo: float, hi: float, which: str = "y", nmax: int = 7, lo_floor: Optional[float] = None,
             hi_ceil: Optional[float] = None) -> None:
    """Bounds are multiples of the tick step and contain [lo, hi]."""
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return
    if hi - lo < 1e-9:
        lo, hi = lo - 0.5 * max(abs(lo), 1e-3), hi + 0.5 * max(abs(hi), 1e-3)
    for step in STEPS:
        a = math.floor(lo / step + 1e-9) * step
        b = math.ceil(hi / step - 1e-9) * step
        if lo_floor is not None and a < lo_floor and abs(lo_floor / step - round(lo_floor / step)) < 1e-9:
            a = lo_floor
        if hi_ceil is not None and b > hi_ceil and abs(hi_ceil / step - round(hi_ceil / step)) < 1e-9 and hi <= hi_ceil:
            b = hi_ceil
        n = int(round((b - a) / step))
        if n <= nmax - 1 and n >= 2:
            break
    ticks = [a + i * step for i in range(n + 1)]
    d = _decimals(step)
    labels = [f"{t:.{d}f}" for t in ticks]
    if which == "y":
        ax.set_ylim(a, b); ax.yaxis.set_major_locator(FixedLocator(ticks)); ax.yaxis.set_major_formatter(FixedFormatter(labels))
        ax.yaxis.set_minor_locator(NullLocator())
    else:
        ax.set_xlim(a, b); ax.xaxis.set_major_locator(FixedLocator(ticks)); ax.xaxis.set_major_formatter(FixedFormatter(labels))
        ax.xaxis.set_minor_locator(NullLocator())

def log_axis(ax, lo: float, hi: float, which: str = "x") -> None:
    a = 10.0 ** math.floor(math.log10(lo) + 1e-9)
    b = 10.0 ** math.ceil(math.log10(hi) - 1e-9)
    if b <= a:
        b = a * 10
    ticks = [10.0 ** e for e in range(int(round(math.log10(a))), int(round(math.log10(b))) + 1)]
    axis = ax.xaxis if which == "x" else ax.yaxis
    (ax.set_xscale if which == "x" else ax.set_yscale)("log")
    (ax.set_xlim if which == "x" else ax.set_ylim)(a, b)
    axis.set_major_locator(FixedLocator(ticks)); axis.set_major_formatter(LogFormatterMathtext())
    axis.set_minor_locator(NullLocator())

def style_legend(leg) -> None:
    if leg is None:
        return
    fr = leg.get_frame()
    fr.set_linewidth(LEGEND_W); fr.set_edgecolor("black"); fr.set_facecolor("white")

def fig_legend(fig, handles, labels, ncol: int) -> None:
    try:
        leg = fig.legend(handles, labels, loc="outside upper center", ncol=ncol, frameon=True,
                         handlelength=2.6, columnspacing=1.4)
    except Exception:
        leg = fig.legend(handles, labels, loc="upper center", ncol=ncol, frameon=True, bbox_to_anchor=(0.5, 1.0))
    style_legend(leg)

def handle_for(tag_or_style, label: str):
    st = tag_style(tag_or_style) if isinstance(tag_or_style, str) else tag_or_style
    return Line2D([0], [0], color=st["color"], marker=st["marker"], linestyle=st["linestyle"], lw=2.2, ms=7), label

def panel_letters(fig, axes_grid: List[List]) -> None:
    """Letters above each panel, aligned in each column with the left edge of the
    y-axis title (the leftmost decoration of the axes)."""
    fig.canvas.draw()
    try:
        fig.set_layout_engine("none")
    except Exception:
        pass
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    nrow = len(axes_grid); ncol = max(len(row) for row in axes_grid)
    col_x = {}
    for j in range(ncol):
        xs = []
        for i in range(nrow):
            if j < len(axes_grid[i]) and axes_grid[i][j] is not None and axes_grid[i][j].get_visible():
                bb = axes_grid[i][j].get_tightbbox(r)
                xs.append(inv.transform((bb.x0, bb.y0))[0])
        col_x[j] = min(xs) if xs else None
    k = 0
    for i in range(nrow):
        for j in range(len(axes_grid[i])):
            ax = axes_grid[i][j]
            if ax is None or not ax.get_visible():
                continue
            y = ax.get_position().y1 + 0.012
            fig.text(col_x[j], y, "abcdefghijklmnopqrstuvwxyz"[k], fontsize=19, fontweight="bold", ha="left", va="bottom")
            k += 1

def reserve_letter_space(axs) -> None:
    for ax in np.ravel(axs):
        ax.set_title(" ", fontsize=19, pad=4)   # blank: keeps space for the panel letter, no visible title

def save(fig, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"{name}.{ext}"), dpi=DPI)
    plt.close(fig)
    log(f"  saved figures/{name}.png and .pdf")

# ============================================================================
# 2) Statistics helpers
# ============================================================================
def mci(x) -> Tuple[float, float, int]:
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return float("nan"), float("nan"), 0
    if n == 1:
        return float(x[0]), float("nan"), 1
    return float(x.mean()), float(stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / math.sqrt(n)), n

def welch(a, b) -> Dict:
    a = np.asarray(a, float); b = np.asarray(b, float)
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return dict(diff=float("nan"), ci=float("nan"), p=float("nan"), n_a=len(a), n_b=len(b))
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    dfree = (va + vb) ** 2 / ((va ** 2) / (len(a) - 1) + (vb ** 2) / (len(b) - 1)) if se > 0 else len(a) + len(b) - 2
    diff = a.mean() - b.mean()
    p = float(stats.ttest_ind(a, b, equal_var=False).pvalue) if se > 0 else (1.0 if diff == 0 else 0.0)
    return dict(diff=float(diff), ci=float(stats.t.ppf(0.975, dfree) * se), p=p, n_a=len(a), n_b=len(b))

def paired(a: pd.Series, b: pd.Series) -> Dict:
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    d = (j["a"] - j["b"]).values
    if len(d) < 2:
        return dict(diff=float("nan"), ci=float("nan"), p=float("nan"), n=len(d))
    m, c, n = mci(d)
    p = float(stats.ttest_rel(j["a"], j["b"]).pvalue) if np.std(d) > 0 else (1.0 if m == 0 else 0.0)
    return dict(diff=m, ci=c, p=p, n=n)

def holm(ps: List[float]) -> List[float]:
    ps = np.asarray(ps, float)
    out = np.full(len(ps), np.nan)
    ok = np.where(np.isfinite(ps))[0]
    if len(ok) == 0:
        return out.tolist()
    order = ok[np.argsort(ps[ok])]
    m = len(ok); run = 0.0
    for rank, idx in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[idx]))
        out[idx] = run
    return out.tolist()

def fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "n/a"
    return "<0.001" if p < 0.001 else f"{p:.3f}"

def fmt_mc(m: float, c: float, d: int = 4) -> str:
    if not np.isfinite(m):
        return "n/a"
    return f"{m:.{d}f} +/- {c:.{d}f}" if np.isfinite(c) else f"{m:.{d}f}"

def save_table(df: pd.DataFrame, name: str, title: str) -> None:
    df.to_csv(os.path.join(TAB_DIR, f"{name}.csv"), index=False)
    log("\n" + "=" * 78); log(f"{name.upper()} | {title}"); log("=" * 78)
    with pd.option_context("display.max_rows", 500, "display.max_columns", 50, "display.width", 250):
        log(df.to_string(index=False))

def band(ax, x, m, c, st, label=None, clip=(None, None), jitter: float = 1.0):
    x = np.asarray(x, float) * jitter if jitter != 1.0 else np.asarray(x, float)
    m = np.asarray(m, float); c = np.nan_to_num(np.asarray(c, float))
    lo, hi = m - c, m + c
    if clip[0] is not None:
        lo = np.maximum(lo, clip[0])
    if clip[1] is not None:
        hi = np.minimum(hi, clip[1])
    ax.fill_between(x, lo, hi, color=st["color"], alpha=0.18, lw=0)
    ax.plot(x, m, color=st["color"], marker=st["marker"], linestyle=st["linestyle"], label=label, clip_on=False, zorder=3,
            markersize=st.get("ms", 7))
    return float(np.nanmin(lo)), float(np.nanmax(hi))

# ============================================================================
# 3) Load
# ============================================================================
def read_csv(rel: str) -> Optional[pd.DataFrame]:
    p = os.path.join(ROOT, rel)
    if not os.path.exists(p) or os.path.getsize(p) < 5:
        log(f"  missing: {rel}")
        return None
    return pd.read_csv(p)

def as_bool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])

def sa_str(v) -> str:
    try:
        return str(int(float(v)))
    except Exception:
        return "-"

log("=" * 78)
log("STAGE 6 | statistics, tables and figures")
log("=" * 78)

S2 = []
for ds in DATASETS:
    for f in sorted(glob.glob(os.path.join(ROOT, "stage2", "runs", ds, "*.json"))):
        r = json.load(open(f))
        if r.get("diverged"):
            continue
        S2.append(dict(dataset=ds, tag=r["tag"], arm=r["arm"], seed=r["seed"], p_max=r.get("p_max", 0.0),
                       test_acc=r["test_acc"], test_acc_raw=r.get("test_acc_raw", np.nan),
                       sparsity=r.get("mean_sparsity", np.nan)))
S2 = pd.DataFrame(S2)
DATASETS = [d for d in DATASETS if not S2.empty and d in set(S2.dataset)]
log(f"  datasets found: {DATASETS}; {len(S2)} Stage 2 models")

S3 = read_csv("stage3/fault_results.csv")
if S3 is not None:
    S3["recal"] = as_bool(S3["recal"]); S3["sa"] = S3["sa"].map(sa_str); S3["fmt"] = S3["enc"].astype(str)
S3B = read_csv("stage3b/fault_results_3b.csv")
if S3B is not None:
    S3B["sa"] = S3B["sa"].map(sa_str); S3B["fmt"] = S3B["format"].astype(str); S3B["recal"] = False
YLD = read_csv("stage4/yield_results.csv")
if YLD is not None:
    YLD["recal"] = as_bool(YLD["recal"]); YLD["sa"] = YLD["sa"].map(sa_str)
A8 = read_csv("stage4/int8_activations.csv")
HW = read_csv("stage4/hardware/hardware.csv")
ABC = read_csv("stage5/ablation_clean.csv")
ABF = read_csv("stage5/ablation_faults.csv")
if ABF is not None:
    ABF["recal"] = as_bool(ABF["recal"]); ABF["sa"] = ABF["sa"].map(sa_str); ABF["fmt"] = ABF["enc"].astype(str)
WST = read_csv("stage5/weight_stats_model.csv")
CKA = read_csv("stage5/cka.csv")
if CKA is not None:
    CKA["recal"] = as_bool(CKA["recal"])
RL = read_csv("rl/rl_results.csv")
if RL is not None:
    RL["sa"] = RL["sa"].map(sa_str); RL["fmt"] = RL["fmt"].astype(str)

def seed_level(df: pd.DataFrame, keys: List[str], val: str = "acc") -> pd.DataFrame:
    """Mean over masks (or chips) per seed."""
    return df.groupby(keys + ["seed"], dropna=False)[val].mean().reset_index()

def summary(df: pd.DataFrame, keys: List[str], val: str = "acc") -> pd.DataFrame:
    rows = []
    for k, g in df.groupby(keys, dropna=False):
        m, c, n = mci(g[val])
        rows.append(dict(zip(keys, k if isinstance(k, tuple) else (k,)), mean=m, ci=c, n=n))
    return pd.DataFrame(rows)

def guarded(fn):
    def run():
        try:
            fn()
        except Exception as e:
            log(f"\n  !! {fn.__name__} failed: {e!r}")
            log(traceback.format_exc())
    return run

ORDER_ALL = ["FP32", "FP32_PRUNE", "TWN", "TTQ", "LSQ"] + \
            [f"{a}_p{p:g}" for a in ("FP32_DC", "TWN_GN", "STL") for p in (0.05, 0.1, 0.2, 0.4)]
ABL_LABEL = {"STL_MB": "STL, masked backward pass", "STL_NORS": "STL, no rescaling",
             "STL_NORS_MB": "STL, no rescaling, masked backward pass", "STL_CONST": "STL, constant p"}
MAIN5 = ["FP32", "TWN", "FP32_DC_p0.2", "TWN_GN_p0.2", "STL_p0.2"]
if SMOKE:
    MAIN5 = ["FP32", "TWN", "FP32_DC_p0.4", "TWN_GN_p0.4", "STL_p0.4"]

# ============================================================================
# 4) Tables
# ============================================================================
@guarded
def table1_clean():
    rows = []
    for ds in DATASETS:
        sub = S2[S2.dataset == ds]
        fp = sub[sub.tag == "FP32"]["test_acc"].values
        tests = []
        for tag in ORDER_ALL:
            st = sub[sub.tag == tag]
            if st.empty:
                continue
            m, c, n = mci(st.test_acc)
            w = welch(st.test_acc.values, fp) if tag != "FP32" else dict(diff=np.nan, ci=np.nan, p=np.nan)
            row = dict(dataset=DS_NAME[ds], model=tag_label(tag), n=n, test_acc=fmt_mc(m, c),
                       diff_vs_FP32=fmt_mc(w["diff"], w["ci"]), p=w["p"],
                       sparsity=f"{st.sparsity.mean():.3f}" if np.isfinite(st.sparsity.mean()) else "n/a")
            if A8 is not None:
                a8 = A8[(A8.dataset == ds) & (A8.tag == tag)]
                if len(a8):
                    pr = paired(a8.set_index("seed")["acc_wa8"], a8.set_index("seed")["acc_native"])
                    row["int8_activation_cost"] = fmt_mc(pr["diff"], pr["ci"])
                    row["int8_weights"] = "INT8" if a8.weights.iloc[0] == "INT8" else "ternary"
                else:
                    row["int8_activation_cost"] = ""; row["int8_weights"] = ""
            rows.append(row); tests.append(len(rows) - 1)
        hp = holm([rows[i]["p"] for i in tests])
        for i, h in zip(tests, hp):
            rows[i]["p_holm"] = fmt_p(h); rows[i]["p"] = fmt_p(rows[i]["p"])
    save_table(pd.DataFrame(rows), "table1_clean_accuracy",
               "clean test accuracy (mean +/- 95% CI over seeds); difference to FP32 by Welch t-test, "
               "Holm within dataset; INT8-activation cost is paired within model (W8A8 for FP32-weight "
               "models, W2A8 for ternary)")

@guarded
def table2_ablation():
    if ABC is None:
        return
    order = [MAIN5[-1], "STL_MB", "STL_NORS", "STL_NORS_MB", "STL_CONST", MAIN5[3], MAIN5[2], "TWN"]
    desc = {MAIN5[-1]: "rescaled, unmasked backward, ramp", "STL_MB": "rescaled, masked backward, ramp",
            "STL_NORS": "not rescaled, unmasked backward, ramp", "STL_NORS_MB": "not rescaled, masked backward, ramp",
            "STL_CONST": "rescaled, unmasked backward, constant p", MAIN5[3]: "Gaussian noise, ramp",
            MAIN5[2]: "FP32 DropConnect, ramp", "TWN": "no perturbation"}
    fr = []
    if ABF is not None:
        fr.append(ABF)
    if S3 is not None:
        seeds = set(ABC.seed)
        fr.append(S3[S3.tag.isin(order) & S3.seed.isin(seeds) & (S3.kind != "bitpos")])
    F = pd.concat(fr, ignore_index=True) if fr else None
    rows = []
    for ds in DATASETS:
        main_saz = None
        for tag in order:
            st = ABC[(ABC.dataset == ds) & (ABC.tag == tag)]
            if st.empty:
                continue
            row = dict(dataset=DS_NAME[ds], model=ABL_LABEL.get(tag, tag_label(tag)),
                       configuration=desc.get(tag, ""), n=len(st),
                       clean_before_recalibration=fmt_mc(*mci(st.test_acc_raw)[:2]),
                       clean_after_recalibration=fmt_mc(*mci(st.test_acc)[:2]))
            if F is not None:
                for recal in (False, True):
                    g = F[(F.dataset == ds) & (F.tag == tag) & (F.kind == "saz") & (np.isclose(F.level, 0.10)) & (F.recal == recal)]
                    sl = g.groupby("seed")["acc"].mean()
                    row[f"saz10_{'recal' if recal else 'norecal'}"] = fmt_mc(*mci(sl)[:2])
                    if not recal:
                        if tag == order[0]:
                            main_saz = sl
                            row["saz10_diff_vs_main_STL"] = "reference"
                        elif main_saz is not None:
                            w = welch(sl.values, main_saz.values)
                            row["saz10_diff_vs_main_STL"] = fmt_mc(w["diff"], w["ci"])
            rows.append(row)
    save_table(pd.DataFrame(rows), "table2_ablations",
               "design ablations, seeds 1 to 3 (mean +/- 95% CI); 10% stuck-at-zero on all stored weights; "
               "CIs only (3 seeds)")

@guarded
def table3_storage():
    if S3 is None:
        return
    fr = [S3[(S3.kind == "bit") & (~S3.recal)]]   # storage formats compared without recalibration
    if S3B is not None:
        fr.append(S3B[S3B.kind == "bit"])
    B = pd.concat(fr, ignore_index=True)
    B = B[B.sa == "1"]
    sl = seed_level(B, ["dataset", "tag", "fmt", "level"])
    combos = [("FP32", ["ieee754", "fp32_clip", "int8"]), (MAIN5[2], ["ieee754", "fp32_clip", "int8"]),
              ("TWN", ["signmag", "twos"]), (MAIN5[-1], ["signmag", "twos"]), ("LSQ", ["signmag", "twos"])]
    fname = {"ieee754": "IEEE-754 FP32", "fp32_clip": "range-clipped FP32", "int8": "INT8",
             "signmag": "2-bit sign-magnitude", "twos": "2-bit two's complement"}
    rows = []
    bers = [b for b in (1e-4, 1e-3, 1e-2) if np.isclose(sl.level, b).any()]
    for ds in DATASETS:
        for tag, fmts in combos:
            for f in fmts:
                row = dict(dataset=DS_NAME[ds], model=tag_label(tag), storage=fname[f])
                for b in bers:
                    x = sl[(sl.dataset == ds) & (sl.tag == tag) & (sl.fmt == f) & np.isclose(sl.level, b)]["acc"]
                    row[f"BER {b:g}"] = fmt_mc(*mci(x)[:2])
                rows.append(row)
    save_table(pd.DataFrame(rows), "table3_storage_formats",
               "accuracy under stuck-at-1 bit faults by storage format (mean +/- 95% CI over seeds)")
    # paired within-model format contrasts
    con = [("FP32", "int8", "ieee754"), ("FP32", "fp32_clip", "ieee754"), ("FP32", "int8", "fp32_clip"),
           (MAIN5[2], "int8", "ieee754"), ("TWN", "signmag", "twos"), (MAIN5[-1], "signmag", "twos"),
           ("LSQ", "signmag", "twos")]
    rows = []
    for ds in DATASETS:
        fam = []
        for b in bers:
            for tag, fa, fb in con:
                g = sl[(sl.dataset == ds) & (sl.tag == tag) & np.isclose(sl.level, b)]
                a_ = g[g.fmt == fa].set_index("seed")["acc"]; b_ = g[g.fmt == fb].set_index("seed")["acc"]
                if a_.empty or b_.empty:
                    continue
                pr = paired(a_, b_)
                rows.append(dict(dataset=DS_NAME[ds], BER=f"{b:g}", model=tag_label(tag),
                                 contrast=f"{fname[fa]} minus {fname[fb]}", diff=fmt_mc(pr["diff"], pr["ci"]),
                                 p=pr["p"], n=pr["n"]))
                fam.append(len(rows) - 1)
        for i, h in zip(fam, holm([rows[i]["p"] for i in fam])):
            rows[i]["p_holm"] = fmt_p(h); rows[i]["p"] = fmt_p(rows[i]["p"])
    save_table(pd.DataFrame(rows), "table3b_storage_contrasts",
               "storage-format contrasts within the same trained model (paired t-test over seeds, Holm within dataset)")

@guarded
def table4_perturbation():
    if S3 is None:
        return
    sl = seed_level(S3[(S3.kind == "saz") & (~S3.recal)], ["dataset", "tag", "level"])
    P = MAIN5[-1].split("_p")[1]
    con = [(f"STL_p{P}", "TWN"), (f"TWN_GN_p{P}", "TWN"), (f"FP32_DC_p{P}", "FP32"), (f"STL_p{P}", f"TWN_GN_p{P}"),
           (f"STL_p{P}", f"FP32_DC_p{P}"), ("TWN", "FP32"), ("STL_p0.05", "TWN"), ("FP32_DC_p0.05", "FP32")]
    rows = []
    for ds in DATASETS:
        fam = []
        for lv in (0.05, 0.10):
            for a, b in con:
                x = sl[(sl.dataset == ds) & (sl.tag == a) & np.isclose(sl.level, lv)]["acc"].values
                y = sl[(sl.dataset == ds) & (sl.tag == b) & np.isclose(sl.level, lv)]["acc"].values
                if len(x) < 2 or len(y) < 2:
                    continue
                w = welch(x, y)
                rows.append(dict(dataset=DS_NAME[ds], fault_rate=f"{100 * lv:g}%",
                                 contrast=f"{tag_label(a)} minus {tag_label(b)}",
                                 diff=fmt_mc(w["diff"], w["ci"]), p=w["p"]))
                fam.append(len(rows) - 1)
        for i, h in zip(fam, holm([rows[i]["p"] for i in fam])):
            rows[i]["p_holm"] = fmt_p(h); rows[i]["p"] = fmt_p(rows[i]["p"])
    save_table(pd.DataFrame(rows), "table4_perturbation_contrasts",
               "stuck-at-zero on all stored weights, no recalibration: differences between trained arms "
               "(Welch t-test over seeds, Holm within dataset)")

@guarded
def table5_recalibration():
    if S3 is None:
        return
    g = S3[(S3.kind == "saz") & (S3["mask"] < 3)]
    sl = seed_level(g, ["dataset", "tag", "level", "recal"])
    rows = []
    for ds in DATASETS:
        fam = []
        for lv in (0.05, 0.10, 0.20):
            for tag in ["FP32", "FP32_PRUNE", "TWN", "TTQ", "LSQ"] + MAIN5[2:]:
                s = sl[(sl.dataset == ds) & (sl.tag == tag) & np.isclose(sl.level, lv)]
                a_ = s[s.recal].set_index("seed")["acc"]; b_ = s[~s.recal].set_index("seed")["acc"]
                if a_.empty or b_.empty:
                    continue
                pr = paired(a_, b_)
                rows.append(dict(dataset=DS_NAME[ds], fault_rate=f"{100 * lv:g}%", model=tag_label(tag),
                                 without=fmt_mc(*mci(b_)[:2]), with_recalibration=fmt_mc(*mci(a_)[:2]),
                                 gain=fmt_mc(pr["diff"], pr["ci"]), p=pr["p"]))
                fam.append(len(rows) - 1)
        for i, h in zip(fam, holm([rows[i]["p"] for i in fam])):
            rows[i]["p_holm"] = fmt_p(h); rows[i]["p"] = fmt_p(rows[i]["p"])
    save_table(pd.DataFrame(rows), "table5_recalibration",
               "BatchNorm recalibration after stuck-at-zero faults, same masks (0 to 2) with and without "
               "(paired t-test over seeds, Holm within dataset)")

@guarded
def table6_hardware():
    if HW is None:
        return
    ref = {"product": "prod_int8", "mac": "mac_int8"}
    dot = [d for d in HW.design if d.startswith("dot") and d.endswith("int8")]
    if dot:
        ref["dot"] = dot[0]
    import re
    mlan = re.match(r"dot(\d+)_", dot[0]) if dot else None
    lanes = mlan.group(1) if mlan else "16"
    kind = {"product": "Product stage", "mac": "Multiply-accumulate", "dot": f"{lanes}-lane dot product"}
    rows = []
    for _, r in HW.iterrows():
        b = HW[HW.design == ref[r.group]].iloc[0]
        rows.append(dict(datapath=kind[r.group], weight_format=r.weight_format, weight_bits=int(r.weight_bits),
                         gates=int(r.cells), transistors=int(r.transistors), logic_depth=int(r.depth),
                         gates_vs_INT8=f"{r.cells / b.cells:.3f}", transistors_vs_INT8=f"{r.transistors / b.transistors:.3f}",
                         depth_vs_INT8=f"{r.depth / b.depth:.3f}",
                         formally_verified="yes" if str(r.get("equivalence_proved", "")).lower() == "true" else
                         ("reference" if "int" in r.design or "mul24" in r.design else "")))
    save_table(pd.DataFrame(rows), "table6_hardware",
               "datapath synthesis (Yosys, generic gates, INT8 activations, 24-bit accumulator)")

@guarded
def table7_rl():
    if RL is None:
        return
    envs = [e for e in ("LunarLander-v3", "Hopper-v5") if e in set(RL.env)]
    tags = ["FP32", "TWN", "FP32_DC_p0.05", "STL_p0.05", "FP32_DC", "STL"]
    lab = {"FP32_DC": "FP32 DropConnect, p = 0.2", "STL": "STL, p = 0.2"}
    sl = RL.groupby(["env", "tag", "kind", "level", "sa", "fmt", "seed"])["mean_return"].mean().reset_index()
    rows = []
    for env in envs:
        fam = []
        fp = sl[(sl.env == env) & (sl.tag == "FP32") & (sl.kind == "clean")].set_index("seed")["mean_return"]
        for tag in tags:
            s = sl[(sl.env == env) & (sl.tag == tag)]
            if s.empty:
                continue
            cl = s[s.kind == "clean"].set_index("seed")["mean_return"]
            w = welch(cl.values, fp.values) if tag != "FP32" else dict(diff=np.nan, ci=np.nan, p=np.nan)
            row = dict(environment=env, model=lab.get(tag, tag_label(tag)), clean_return=fmt_mc(*mci(cl)[:2], d=1),
                       diff_vs_FP32=fmt_mc(w["diff"], w["ci"], d=1), p=w["p"])
            for lv in (0.10, 0.20):
                x = s[(s.kind == "saz") & np.isclose(s.level, lv)]["mean_return"]
                row[f"saz {100 * lv:g}%"] = fmt_mc(*mci(x)[:2], d=1)
            for ber in (1e-3, 1e-2):
                for f in (["ieee754", "int8"] if "FP32" in tag else ["signmag", "twos"]):
                    x = s[(s.kind == "bit") & (s.sa == "1") & np.isclose(s.level, ber) & (s.fmt == f)]["mean_return"]
                    if len(x):
                        row[f"SA1 {ber:g} {f}"] = fmt_mc(*mci(x)[:2], d=1)
            rows.append(row)
            if tag != "FP32":
                fam.append(len(rows) - 1)
        for i, h in zip(fam, holm([rows[i]["p"] for i in fam])):
            rows[i]["p_holm"] = fmt_p(h)
        for r in rows:
            if not isinstance(r["p"], str):
                r["p"] = fmt_p(r["p"])
    save_table(pd.DataFrame(rows).fillna(""), "table7_rl",
               "reinforcement learning: return of the final policy (mean +/- 95% CI over seeds); clean "
               "difference to FP32 by Welch t-test, Holm within environment")

@guarded
def table8_yield():
    if YLD is None:
        return
    y = YLD[np.isclose(YLD.sigma, 0.5)]
    fname = {"ieee754": "IEEE-754 FP32", "fp32_clip": "range-clipped FP32", "int8": "INT8",
             "signmag": "2-bit sign-magnitude", "twos": "2-bit two's complement"}
    rows = []
    for ds in DATASETS:
        for recal in (False, True):
            for tag in ["FP32", "TWN", "LSQ"] + [f"{a}_p{p:g}" for a in ("FP32_DC", "STL") for p in (0.05, 0.1, 0.2, 0.4)]:
                s = y[(y.dataset == ds) & (y.tag == tag) & (y.kind == "saz") & (y.recal == recal) & np.isclose(y["median"], 0.01)]
                if s.empty:
                    continue
                rows.append(dict(dataset=DS_NAME[ds], condition=f"stuck-at-zero, median 1%, {'with' if recal else 'without'} recalibration",
                                 model=tag_label(tag), expected_acc=fmt_mc(*mci(s.E)[:2], d=3),
                                 p5_chip=fmt_mc(*mci(s.P5)[:2], d=3), yield_1pt=fmt_mc(*mci(s.Y1)[:2], d=2),
                                 yield_5pt=fmt_mc(*mci(s.Y5)[:2], d=2)))
        for tag, f in [("FP32", "ieee754"), ("FP32", "fp32_clip"), ("FP32", "int8"), ("TWN", "signmag"), ("TWN", "twos"),
                       (MAIN5[-1], "signmag"), (MAIN5[2], "int8")]:
            s = y[(y.dataset == ds) & (y.tag == tag) & (y.kind == "bit") & (~y.recal) & (y.sa == "1") & (y.fmt == f) & np.isclose(y["median"], 1e-3)]
            if s.empty:
                continue
            rows.append(dict(dataset=DS_NAME[ds], condition="stuck-at-1 bits, median BER 1e-3",
                             model=f"{tag_label(tag)} stored as {fname[f]}", expected_acc=fmt_mc(*mci(s.E)[:2], d=3),
                             p5_chip=fmt_mc(*mci(s.P5)[:2], d=3), yield_1pt=fmt_mc(*mci(s.Y1)[:2], d=2),
                             yield_5pt=fmt_mc(*mci(s.Y5)[:2], d=2)))
    save_table(pd.DataFrame(rows), "table8_yield",
               "production-lot yield (log-normal defect rate per chip, sigma 0.5 decades): expected accuracy, "
               "5th-percentile chip, and fraction of chips within 1 or 5 points of FP32 clean accuracy")

@guarded
def table9_weights():
    if WST is None:
        return
    rows = []
    for ds in DATASETS:
        sub = WST[WST.dataset == ds]
        for tag in ORDER_ALL + ["STL_MB", "STL_NORS", "STL_NORS_MB", "STL_CONST"]:
            st = sub[sub.tag == tag]
            if st.empty:
                continue
            rows.append(dict(dataset=DS_NAME[ds], model=ABL_LABEL.get(tag, tag_label(tag)),
                             n=len(st), near_threshold=fmt_mc(*mci(st.near_thr)[:2]), polarisation=fmt_mc(*mci(st.polar)[:2], d=3),
                             sparsity=fmt_mc(*mci(st.sparsity)[:2], d=3),
                             retained_saz10=fmt_mc(*mci(st.ret_saz10)[:2], d=3) if "ret_saz10" in st else "n/a"))
    save_table(pd.DataFrame(rows), "table9_weight_statistics",
               "latent-weight statistics per model (mean +/- 95% CI over seeds) and accuracy retained at 10% "
               "stuck-at-zero, (acc - chance) / (clean - chance)")
    rows = []
    for ds in DATASETS:
        sub = WST[(WST.dataset == ds) & (~WST.arm.isin(["FP32", "FP32_DC", "FP32_PRUNE"]))].dropna(subset=["ret_saz10"])
        if len(sub) < 5:
            continue
        for k in ("near_thr", "polar", "sparsity"):
            rho, p = stats.spearmanr(sub[k], sub["ret_saz10"])
            # within each perturbation strength, to remove the common effect of p
            parts = []
            for pv, g in sub.groupby("p_max"):
                if len(g) >= 5 and g[k].nunique() > 1:
                    parts.append(stats.spearmanr(g[k], g["ret_saz10"])[0])
            rows.append(dict(dataset=DS_NAME[ds], statistic=k, rho_all_ternary=f"{rho:+.2f}", p=fmt_p(p),
                             n=len(sub), mean_rho_within_p=f"{np.mean(parts):+.2f}" if parts else "n/a"))
    save_table(pd.DataFrame(rows), "table9b_weight_correlations",
               "Spearman correlation of weight statistics with retained accuracy across ternary-weight models; "
               "the last column averages the correlation computed within each perturbation strength")

# ============================================================================
# 5) Figures
# ============================================================================
def dataset_axes(nrow: int, width: float = 16.5, height_per_row: float = 4.3):
    ncol = len(DATASETS)
    fig, axs = plt.subplots(nrow, ncol, figsize=(width * ncol / 3, height_per_row * nrow + 0.9),
                            layout="constrained", squeeze=False)
    try:
        fig.get_layout_engine().set(h_pad=0.12, w_pad=0.12, hspace=0.06, wspace=0.05)
    except Exception:
        pass
    reserve_letter_space(axs)
    return fig, axs

@guarded
def fig1_stuck_at_zero():
    if S3 is None:
        return
    sl = seed_level(S3[S3.kind == "saz"], ["dataset", "tag", "level", "recal"])
    sm = summary(sl, ["dataset", "tag", "level", "recal"])
    fig, axs = dataset_axes(2)
    for j, ds in enumerate(DATASETS):
        for i, recal in enumerate((False, True)):
            ax = axs[i][j]; lo, hi = 1, 0
            for tag in MAIN5:
                s = sm[(sm.dataset == ds) & (sm.tag == tag) & (sm.recal == recal)].sort_values("level")
                if s.empty:
                    continue
                a, b = band(ax, s.level, s["mean"], s.ci, tag_style(tag), clip=(0, 1))
                lo, hi = min(lo, a), max(hi, b)
            lv = sm[sm.dataset == ds].level
            log_axis(ax, lv.min(), lv.max(), "x")
            lin_axis(ax, lo, hi, "y", lo_floor=0.0, hi_ceil=1.0)
            ax.set_xlabel("Stuck-at-zero fault rate"); ax.set_ylabel("Test accuracy")
    fig_legend(fig, *zip(*[handle_for(t, tag_label(t)) for t in MAIN5]), ncol=3)
    panel_letters(fig, axs.tolist())
    save(fig, "fig1_stuck_at_zero")
    n = len(DATASETS)
    CAPTIONS.append("Figure 1. Test accuracy under stuck-at-zero faults on all stored weights, as a function of "
                    "the fault rate. Columns: " + ", ".join(DS_NAME[d] for d in DATASETS) + ". Panels a to {'abcdef'[n - 1]}, top row: "
                    f"without recalibration. Bottom row: after BatchNorm "
                    "statistics are re-estimated on 50 clean training batches. Lines are means over seeds of the "
                    "mean over fault masks; shaded bands are 95% confidence intervals over seeds.")

@guarded
def fig2_bit_faults():
    if S3 is None:
        return
    fr = [S3[(S3.kind == "bit") & (~S3.recal)]]   # storage formats compared without recalibration
    if S3B is not None:
        fr.append(S3B[S3B.kind == "bit"])
    B = pd.concat(fr, ignore_index=True)
    sl = seed_level(B[B.sa == "1"], ["dataset", "tag", "fmt", "level"])
    sm = summary(sl, ["dataset", "tag", "fmt", "level"])
    lines = [("FP32", "ieee754", dict(color="#000000", marker="o", linestyle="-"), "FP32 model, IEEE-754"),
             ("FP32", "fp32_clip", dict(color="#7F7F7F", marker="s", linestyle="--"), "FP32 model, range-clipped"),
             ("FP32", "int8", dict(color="#E69F00", marker="D", linestyle="-"), "FP32 model, INT8"),
             ("TWN", "signmag", dict(color="#0072B2", marker="^", linestyle="-"), "TWN, 2-bit sign-magnitude"),
             ("TWN", "twos", dict(color="#56B4E9", marker="v", linestyle="--"), "TWN, 2-bit two's complement")]
    bp = S3[(S3.kind == "bitpos") & (S3.tag == "FP32") & (S3.fmt == "ieee754")]
    has_bp = not bp.empty
    fig, axs = dataset_axes(2 if has_bp else 1)
    for j, ds in enumerate(DATASETS):
        ax = axs[0][j]; lo, hi = 1, 0
        for tag, f, st, _ in lines:
            s = sm[(sm.dataset == ds) & (sm.tag == tag) & (sm.fmt == f)].sort_values("level")
            if s.empty:
                continue
            a, b = band(ax, s.level, s["mean"], s.ci, st, clip=(0, 1))
            lo, hi = min(lo, a), max(hi, b)
        lv = sm[sm.dataset == ds].level
        if len(lv):
            log_axis(ax, lv.min(), lv.max(), "x")
        lin_axis(ax, lo, hi, "y", lo_floor=0.0, hi_ceil=1.0)
        ax.set_xlabel("Stuck-at-1 bit error rate"); ax.set_ylabel("Test accuracy")
        if has_bp:
            ax = axs[1][j]; lo, hi = 1, 0
            b2 = seed_level(bp[bp.dataset == ds], ["sa", "bit"])
            for sa, st in (("1", dict(color="#000000", marker="o", linestyle="-", ms=4)),
                           ("0", dict(color="#7F7F7F", marker="o", linestyle=":", ms=4))):
                s = summary(b2[b2.sa == sa], ["bit"])
                if s.empty:
                    continue
                s["bit"] = s["bit"].astype(int); s = s.sort_values("bit")
                a, b = band(ax, s.bit, s["mean"], s.ci, st, clip=(0, 1))
                lo, hi = min(lo, a), max(hi, b)
            ax.set_xlim(0, 32); ax.xaxis.set_major_locator(FixedLocator([0, 8, 16, 24, 32]))
            ax.xaxis.set_major_formatter(FixedFormatter(["0", "8", "16", "24", "32"])); ax.xaxis.set_minor_locator(NullLocator())
            lin_axis(ax, lo, hi, "y", lo_floor=0.0, hi_ceil=1.0)
            ax.set_xlabel("IEEE-754 bit position"); ax.set_ylabel("Test accuracy")
    handles = [handle_for(st, lab) for _, _, st, lab in lines]
    if has_bp:
        handles += [handle_for(dict(color="#000000", marker="o", linestyle="-"), "Single bit stuck at 1"),
                    handle_for(dict(color="#7F7F7F", marker="o", linestyle=":"), "Single bit stuck at 0")]
    fig_legend(fig, *zip(*handles), ncol=3)
    panel_letters(fig, axs.tolist())
    save(fig, "fig2_bit_faults")
    ber = bp.level.iloc[0] if has_bp else float("nan")
    CAPTIONS.append("Figure 2. Bit faults in the stored weights. Top row: accuracy against the stuck-at-1 bit "
                    "error rate for the same FP32-trained models stored as IEEE-754 FP32, as range-clipped FP32 "
                    "and as per-channel INT8, and for TWN models stored with 2-bit sign-magnitude and two's "
                    "complement codes. Columns: " + ", ".join(DS_NAME[d] for d in DATASETS) + "."
                    + (f" Bottom row: FP32 models with faults confined to one bit position at a time "
                       f"at a fault probability of {ber:g} per weight, stuck at 1 and stuck at 0; position 31 is the "
                       "sign bit and 23 to 30 the exponent." if has_bp else "")
                    + " Means over seeds with 95% confidence intervals.")

@guarded
def fig3_strength():
    if S3 is None:
        return
    fam = [("FP32_DC", "FP32"), ("TWN_GN", "TWN"), ("STL", "TWN")]
    ps = [0.0, 0.05, 0.1, 0.2, 0.4]
    clean = S2.copy()
    sz = seed_level(S3[(S3.kind == "saz") & np.isclose(S3.level, 0.10)], ["dataset", "tag", "recal"])
    fig, axs = dataset_axes(3, height_per_row=4.0)
    ylabs = ["Clean accuracy", "Accuracy under faults", "Accuracy, recalibrated"]
    offs = {"FP32_DC": -0.08, "TWN_GN": 0.0, "STL": 0.08}
    for j, ds in enumerate(DATASETS):
        for i in range(3):
            ax = axs[i][j]; lo, hi = 1, 0
            for a, base in fam:
                xs, ms, cs = [], [], []
                for p in ps:
                    tag = base if p == 0 else f"{a}_p{p:g}"
                    if i == 0:
                        v = clean[(clean.dataset == ds) & (clean.tag == tag)]["test_acc"]
                    else:
                        v = sz[(sz.dataset == ds) & (sz.tag == tag) & (sz.recal == (i == 2))]["acc"]
                    if len(v) == 0:
                        continue
                    m, c, _ = mci(v); xs.append(ps.index(p) + 1 + offs[a]); ms.append(m); cs.append(c)
                if xs:
                    st = dict(tag_style(a)); st["color"] = ARM_STYLE[a][1]
                    lo_, hi_ = band(ax, xs, ms, cs, st, clip=(0, 1))
                    lo, hi = min(lo, lo_), max(hi, hi_)
            ax.set_xlim(0.6, len(ps) + 0.4)
            ax.xaxis.set_major_locator(FixedLocator(list(range(1, len(ps) + 1))))
            ax.xaxis.set_major_formatter(FixedFormatter([f"{p:g}" for p in ps]))
            ax.xaxis.set_minor_locator(NullLocator())
            lin_axis(ax, lo, hi, "y", lo_floor=0.0, hi_ceil=1.0)
            ax.set_xlabel("Perturbation strength p"); ax.set_ylabel(ylabs[i])
    hd = [handle_for(dict(color=ARM_STYLE[a][1], marker=ARM_STYLE[a][2], linestyle=ARM_STYLE[a][3]), ARM_STYLE[a][0])
          for a, _ in fam]
    fig_legend(fig, *zip(*hd), ncol=3)
    panel_letters(fig, axs.tolist())
    save(fig, "fig3_perturbation_strength")
    CAPTIONS.append("Figure 3. Effect of the perturbation strength p used during training. Rows: clean test "
                    "accuracy; accuracy under 10% stuck-at-zero faults on all stored weights without "
                    "recalibration; accuracy under the same faults after BatchNorm recalibration. Columns: " + ", ".join(DS_NAME[d] for d in DATASETS) + ". p = 0 is "
                    "the unperturbed model of the same weight format: FP32 for DropConnect, and TWN for Gaussian "
                    "noise and STL. The p axis is categorical; points are offset slightly for legibility. Means over seeds with 95% "
                    "confidence intervals.")

@guarded
def fig4_yield():
    if YLD is None:
        return
    y = YLD[(YLD.kind == "saz") & np.isclose(YLD.sigma, 0.5)]
    tags = ["FP32", "TWN", "STL_p0.05", "STL_p0.2", "STL_p0.4"]
    if SMOKE:
        tags = ["FP32", "TWN", "STL_p0.1", "STL_p0.4"]
    fig, axs = dataset_axes(2)
    for j, ds in enumerate(DATASETS):
        for i, recal in enumerate((False, True)):
            ax = axs[i][j]
            meds = sorted(y["median"].unique())
            pos = {m: k + 1 for k, m in enumerate(meds)}
            for tag in tags:
                s = y[(y.dataset == ds) & (y.tag == tag) & (y.recal == recal)]
                if s.empty:
                    continue
                sm = summary(s.rename(columns={"Y1": "v"}), ["median"], "v").sort_values("median")
                band(ax, [pos[m] for m in sm["median"]], sm["mean"], sm.ci, tag_style(tag), clip=(0, 1))
            ax.set_xlim(0.7, len(meds) + 0.3)
            ax.xaxis.set_major_locator(FixedLocator(list(range(1, len(meds) + 1))))
            ax.xaxis.set_major_formatter(FixedFormatter([f"{100 * m:g}%" for m in meds]))
            ax.xaxis.set_minor_locator(NullLocator())
            lin_axis(ax, 0, 1, "y", nmax=6)
            ax.set_xlabel("Median stuck-at-zero rate of the lot"); ax.set_ylabel("Yield, within 1 point")
    fig_legend(fig, *zip(*[handle_for(t, tag_label(t)) for t in tags]), ncol=3)
    panel_letters(fig, axs.tolist())
    save(fig, "fig4_yield")
    CAPTIONS.append("Figure 4. Production-lot yield under stuck-at-zero faults: fraction of simulated chips "
                    "whose accuracy is within one percentage point of the FP32 clean accuracy, against the "
                    "median defect rate of the lot. Defect rates vary between chips with a log-normal spread of 0.5 decades. Top row: "
                    "without recalibration; bottom row: with BatchNorm recalibration. Columns: "
                    + ", ".join(DS_NAME[d] for d in DATASETS) + ". A model whose clean accuracy is already more than "
                    "one point below FP32 has zero yield at every defect rate. Means over seeds with 95% confidence intervals.")

@guarded
def fig5_cka():
    if CKA is None:
        return
    taps = {"fashion": ["conv2", "conv3", "conv4", "fc1", "logits"],
            "cifar": ["layer1", "layer2", "layer3", "penultimate", "logits"],
            "radioml": ["block1", "block3", "block5", "fc1", "logits"]}
    tlabel = {"conv2": "Conv 2", "conv3": "Conv 3", "conv4": "Conv 4", "fc1": "Dense 1", "logits": "Output",
              "layer1": "Stage 1", "layer2": "Stage 2", "layer3": "Stage 3", "penultimate": "Pooled",
              "block1": "Block 1", "block3": "Block 3", "block5": "Block 5"}
    lv = 0.10 if np.isclose(CKA.level, 0.10).any() else float(CKA.level.max())
    fig, axs = dataset_axes(2)
    for j, ds in enumerate(DATASETS):
        sub = CKA[(CKA.dataset == ds) & np.isclose(CKA.level, lv)]
        for i, recal in enumerate((False, True)):
            ax = axs[i][j]; lo, hi = 1, 0
            for tag in MAIN5:
                s = sub[(sub.tag == tag) & (sub.recal == recal)]
                if s.empty:
                    continue
                per = s.groupby("seed")[[f"cka_{t}" for t in taps[ds]]].mean()
                ms, cs = zip(*[mci(per[f"cka_{t}"])[:2] for t in taps[ds]])
                a, b = band(ax, np.arange(1, len(taps[ds]) + 1), ms, cs, tag_style(tag), clip=(0, 1))
                lo, hi = min(lo, a), max(hi, b)
            ax.set_xlim(0.7, len(taps[ds]) + 0.3)
            ax.xaxis.set_major_locator(FixedLocator(list(range(1, len(taps[ds]) + 1))))
            ax.xaxis.set_major_formatter(FixedFormatter([tlabel[t] for t in taps[ds]]))
            ax.xaxis.set_minor_locator(NullLocator())
            lin_axis(ax, lo, hi, "y", lo_floor=0.0, hi_ceil=1.0)
            ax.set_xlabel("Depth"); ax.set_ylabel("Linear CKA, clean vs faulty")
    fig_legend(fig, *zip(*[handle_for(t, tag_label(t)) for t in MAIN5]), ncol=3)
    panel_letters(fig, axs.tolist())
    save(fig, "fig5_representation_similarity")
    CAPTIONS.append(f"Figure 5. Similarity between clean and faulty internal representations at "
                    f"{100 * lv:g}% stuck-at-zero faults, measured by linear centred kernel alignment over the "
                    "whole test split, at increasing depth. Convolutional features are averaged over space or "
                    "time. Top row: without recalibration; bottom row: after BatchNorm recalibration. Columns: "
                    + ", ".join(DS_NAME[d] for d in DATASETS) + ". Means over seeds of the mean over two fault "
                    "masks, with 95% confidence intervals.")

@guarded
def fig6_rl():
    if RL is None:
        return
    envs = [e for e in ("LunarLander-v3", "Hopper-v5") if e in set(RL.env)]
    sl = RL.groupby(["env", "tag", "kind", "level", "sa", "fmt", "seed"])["mean_return"].mean().reset_index()
    saz_tags = [("FP32", "FP32"), ("TWN", "TWN"), ("FP32_DC_p0.05", "FP32_DC_p0.05"), ("STL_p0.05", "STL_p0.05"),
                ("FP32_DC", "FP32_DC_p0.2"), ("STL", "STL_p0.2")]
    STL_SHADES_RL = {"STL_p0.05": "#F4A582", "STL": "#D55E00"}
    DC_SHADES = {"FP32_DC_p0.05": "#F5C26B", "FP32_DC": "#E69F00"}
    def st_for(tag, disp):
        st = tag_style(disp)
        if tag in STL_SHADES_RL:
            st["color"] = STL_SHADES_RL[tag]
        if tag in DC_SHADES:
            st["color"] = DC_SHADES[tag]
        return st
    bit_lines = [("FP32", "ieee754", dict(color="#000000", marker="o", linestyle="-"), "FP32, IEEE-754"),
                 ("FP32", "int8", dict(color="#E69F00", marker="D", linestyle="-"), "FP32, INT8"),
                 ("TWN", "signmag", dict(color="#0072B2", marker="^", linestyle="-"), "TWN, sign-magnitude"),
                 ("TWN", "twos", dict(color="#56B4E9", marker="v", linestyle="--"), "TWN, two's complement")]
    fig, axs = plt.subplots(len(envs), 2, figsize=(13.5, 4.4 * len(envs) + 1.6), layout="constrained", squeeze=False)
    try:
        fig.get_layout_engine().set(h_pad=0.12, w_pad=0.12, hspace=0.06, wspace=0.06)
    except Exception:
        pass
    reserve_letter_space(axs)
    levels = sorted(sl[sl.kind == "saz"].level.unique())
    pos = {v: k + 1 for k, v in enumerate(levels)}
    for i, env in enumerate(envs):
        ax = axs[i][0]; lo, hi = 1e9, -1e9
        for tag, disp in saz_tags:
            s = sl[(sl.env == env) & (sl.tag == tag) & (sl.kind == "saz")]
            if s.empty:
                continue
            sm = summary(s, ["level"], "mean_return").sort_values("level")
            a, b = band(ax, [pos[v] for v in sm.level], sm["mean"], sm.ci, st_for(tag, disp))
            lo, hi = min(lo, a), max(hi, b)
        ax.set_xlim(0.7, len(levels) + 0.3)
        ax.xaxis.set_major_locator(FixedLocator(list(range(1, len(levels) + 1))))
        ax.xaxis.set_major_formatter(FixedFormatter([f"{100 * v:g}%" for v in levels]))
        ax.xaxis.set_minor_locator(NullLocator())
        lin_axis(ax, lo, hi, "y")
        ax.set_xlabel("Stuck-at-zero fault rate"); ax.set_ylabel("Return")
        ax = axs[i][1]; lo, hi = 1e9, -1e9
        for tag, f, st, _ in bit_lines:
            s = sl[(sl.env == env) & (sl.tag == tag) & (sl.kind == "bit") & (sl.sa == "1") & (sl.fmt == f)]
            if s.empty:
                continue
            sm = summary(s, ["level"], "mean_return").sort_values("level")
            a, b = band(ax, sm.level, sm["mean"], sm.ci, st)
            lo, hi = min(lo, a), max(hi, b)
        lv = sl[(sl.env == env) & (sl.kind == "bit")].level
        if len(lv):
            log_axis(ax, lv.min(), lv.max(), "x")
        lin_axis(ax, lo, hi, "y")
        ax.set_xlabel("Stuck-at-1 bit error rate"); ax.set_ylabel("Return")
    hd = [handle_for(st_for(t, d), tag_label(d)) for t, d in saz_tags] + [handle_for(st, lab) for _, _, st, lab in bit_lines]
    fig_legend(fig, *zip(*hd), ncol=4)
    panel_letters(fig, axs.tolist())
    save(fig, "fig6_reinforcement_learning")
    CAPTIONS.append("Figure 6. Fault tolerance of reinforcement-learning policies. Rows: " + ", ".join(envs) +
                    ". Left: return under stuck-at-zero faults on the stored actor weights. Right: return under "
                    "stuck-at-1 bit faults for the FP32 policy stored as IEEE-754 FP32 or INT8 and the TWN "
                    "policy with 2-bit sign-magnitude or two's complement codes. Each point is the mean over "
                    "seeds of the mean return over chips, each chip evaluated over 10 episodes; bands are 95% confidence "
                    "intervals over seeds.")

# ============================================================================
# 6) Main
# ============================================================================
for fn in (table1_clean, table2_ablation, table3_storage, table4_perturbation, table5_recalibration,
           table6_hardware, table7_rl, table8_yield, table9_weights):
    fn()
log("\n" + "=" * 78); log("FIGURES"); log("=" * 78)
for fn in (fig1_stuck_at_zero, fig2_bit_faults, fig3_strength, fig4_yield, fig5_cka, fig6_rl):
    fn()
open(os.path.join(OUT, "figure_captions.txt"), "w", encoding="utf-8").write("\n\n".join(CAPTIONS))
open(os.path.join(OUT, "report.txt"), "w", encoding="utf-8").write("\n".join(LOG_LINES))
log(f"\nSaved to {OUT}")
