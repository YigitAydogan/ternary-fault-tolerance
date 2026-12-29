# ============================================================================
# Ternary-weight fault tolerance | APPENDIX: per-level tables and diagnostics
# ----------------------------------------------------------------------------
# Run locally:  python stage7_appendix.py
# CPU only, about a minute. Reads the outputs of the earlier stages:
#   stage2/runs/<dataset>/*.json      training curves and per-layer sparsity
#   stage3/fault_results.csv          stuck-at-zero, non-zero, block, bit faults
#   stage3b/fault_results_3b.csv      range-clipped FP32 and INT8 bit faults
#   rl/rl_results.csv, rl/runs        reinforcement-learning faults and curves
#
# Outputs (ROOT/stage7):
#   appendix_tables.tex      LaTeX tables A1..A19 for the manuscript appendix
#   figures/figB_training_diagnostics.png (600 dpi) and .pdf
#   figures/figC_rl_learning_curves.png (600 dpi) and .pdf
#   tables/*.csv             the same numbers as CSV
#   report.txt               training diagnostics and a log of what was built
#
# Every value is a mean over fault masks (or chips) per training seed first,
# then mean +/- 95% CI over seeds (t distribution), as in the manuscript.
# ============================================================================

import os, json, math, glob, traceback
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

SMOKE = os.environ.get("STL_SMOKE") == "1"   # local check only; leave unset
ROOT = "C:/STL_Revision"                       # <-- project folder (same as earlier stages)
if SMOKE:
    ROOT = "/tmp/STL_Revision"
OUT = os.path.join(ROOT, "stage7")
FIG_DIR = os.path.join(OUT, "figures")
TAB_DIR = os.path.join(OUT, "tables")
for d in (OUT, FIG_DIR, TAB_DIR):
    os.makedirs(d, exist_ok=True)

DATASETS = ["fashion", "cifar", "radioml"]
DS_NAME = {"fashion": "Fashion-MNIST", "cifar": "CIFAR-10", "radioml": "RadioML 2018.01A"}
ENV_NAME = {"LunarLander-v3": "LunarLander-v3", "Hopper-v5": "Hopper-v5"}
DPI = 600

LOG_LINES: List[str] = []
def log(msg: str = "") -> None:
    print(msg, flush=True)
    LOG_LINES.append(msg)

def guarded(fn):
    def run():
        try:
            fn()
        except Exception as e:
            log(f"\n  !! {fn.__name__} failed: {e!r}")
            log(traceback.format_exc())
    return run

# ============================================================================
# 1) Figure style (same as Stage 6)
# ============================================================================
SPINE_W = 1.4
LEGEND_W = 0.8
plt.rcParams.update({
    "font.size": 15, "axes.labelsize": 17, "xtick.labelsize": 14, "ytick.labelsize": 14,
    "legend.fontsize": 13, "axes.linewidth": SPINE_W, "lines.linewidth": 2.2, "lines.markersize": 7,
    "xtick.major.width": SPINE_W, "ytick.major.width": SPINE_W, "xtick.major.size": 5, "ytick.major.size": 5,
    "legend.fancybox": False, "legend.edgecolor": "black", "legend.framealpha": 1.0,
    "axes.spines.top": True, "axes.spines.right": True, "savefig.dpi": DPI, "pdf.fonttype": 42,
})

ARM_STYLE = {
    "FP32": ("FP32", "#000000", "-"),
    "TWN": ("TWN", "#0072B2", "-"),
    "TTQ": ("TTQ", "#56B4E9", "-"),
    "LSQ": ("LSQ", "#CC79A7", "-"),
    "FP32_DC_p0.2": ("FP32 DropConnect, p = 0.2", "#E69F00", "--"),
    "TWN_GN_p0.2": ("TWN with Gaussian noise, p = 0.2", "#009E73", "-"),
    "STL_p0.2": ("STL, p = 0.2", "#D55E00", "-"),
}
RL_STYLE = {
    "FP32": ("FP32", "#000000", "-"),
    "TWN": ("TWN", "#0072B2", "-"),
    "FP32_DC_p0.05": ("FP32 DropConnect, p = 0.05", "#F5C26B", "--"),
    "STL_p0.05": ("STL, p = 0.05", "#F4A582", "-"),
    "FP32_DC": ("FP32 DropConnect, p = 0.2", "#E69F00", "--"),
    "STL": ("STL, p = 0.2", "#D55E00", "-"),
}

STEPS = [1e-4, 2e-4, 2.5e-4, 5e-4, 1e-3, 2e-3, 2.5e-3, 5e-3, 0.01, 0.02, 0.025, 0.05, 0.1, 0.2, 0.25, 0.5,
         1, 2, 2.5, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 2500, 5000, 10000]

def _decimals(step: float) -> int:
    for d in range(0, 6):
        if abs(round(step * 10 ** d) - step * 10 ** d) < 1e-9:
            return d
    return 6

def lin_axis(ax, lo: float, hi: float, which: str = "y", nmax: int = 7, integer: bool = False) -> None:
    """Bounds are multiples of the tick step and contain [lo, hi]."""
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return
    if hi - lo < 1e-9:
        lo, hi = lo - 0.5 * max(abs(lo), 1e-3), hi + 0.5 * max(abs(hi), 1e-3)
    for step in (STEPS if not integer else [s for s in STEPS if s >= 1 and float(s).is_integer()]):
        a = math.floor(lo / step + 1e-9) * step
        b = math.ceil(hi / step - 1e-9) * step
        n = int(round((b - a) / step))
        if 2 <= n <= nmax - 1:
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

def reserve_letter_space(axs) -> None:
    for ax in np.ravel(axs):
        ax.set_title(" ", fontsize=22, pad=14)

def panel_letters(fig, axes_grid: List[List]) -> None:
    """Letters above each panel, aligned in each column with the left edge of the y-axis title."""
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
            y = ax.get_position().y1 + 0.008
            fig.text(col_x[j], y, "abcdefghijklmnopqrstuvwxyz"[k], fontsize=19, fontweight="bold", ha="left", va="bottom")
            k += 1

def save(fig, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"{name}.{ext}"), dpi=DPI)
    plt.close(fig)
    log(f"  saved figures/{name}.png and .pdf")

def band(ax, x, m, c, color, ls, clip=(None, None)) -> Tuple[float, float]:
    x = np.asarray(x, float); m = np.asarray(m, float); c = np.nan_to_num(np.asarray(c, float))
    lo, hi = m - c, m + c
    if clip[0] is not None:
        lo = np.maximum(lo, clip[0])
    if clip[1] is not None:
        hi = np.minimum(hi, clip[1])
    ok = np.isfinite(m)
    ax.fill_between(x[ok], lo[ok], hi[ok], color=color, alpha=0.18, lw=0)
    ax.plot(x[ok], m[ok], color=color, linestyle=ls, zorder=3)
    if not ok.any():
        return float("nan"), float("nan")
    return float(np.nanmin(lo[ok])), float(np.nanmax(hi[ok]))

# ============================================================================
# 2) Statistics and LaTeX helpers
# ============================================================================
def mci(x) -> Tuple[float, float, int]:
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return float("nan"), float("nan"), 0
    if n == 1:
        return float(x[0]), float("nan"), 1
    return float(x.mean()), float(stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / math.sqrt(n)), n

def mci_cols(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Column-wise mean and 95% CI of a seeds x points array, ignoring NaN."""
    ms, cs = [], []
    for j in range(arr.shape[1]):
        m, c, _ = mci(arr[:, j])
        ms.append(m); cs.append(c)
    return np.array(ms), np.array(cs)

def cell(m: float, c: float, d: int) -> str:
    if not np.isfinite(m):
        return ""
    if np.isfinite(c):
        return f"${m:.{d}f} \\pm {c:.{d}f}$"
    return f"${m:.{d}f}$"

def tag_tex(tag: str) -> str:
    base = {"FP32": "FP32", "FP32_PRUNE": "Pruned FP32", "TWN": "TWN", "TTQ": "TTQ", "LSQ": "LSQ"}
    if tag in base:
        return base[tag]
    for a, name in (("FP32_DC", "DropConnect"), ("TWN_GN", "Gaussian noise"), ("STL", "STL")):
        if tag.startswith(a + "_p"):
            return f"{name}, $\\pmax={float(tag.rsplit('_p', 1)[1]):g}$"
    return tag.replace("_", " ")

def rl_tag_tex(tag: str) -> str:
    return {"FP32": "FP32", "TWN": "TWN", "FP32_DC_p0.05": "DropConnect, $\\pmax=0.05$",
            "STL_p0.05": "STL, $\\pmax=0.05$", "FP32_DC": "DropConnect, $\\pmax=0.2$",
            "STL": "STL, $\\pmax=0.2$"}.get(tag, tag)

FMT_TEX = {"ieee754": "IEEE-754", "fp32_clip": "Range-clipped", "int8": "INT8",
           "signmag": "Sign-magnitude", "twos": "Two's complement"}

def pct_label(r: float) -> str:
    return f"{r * 100:g}\\%"

def ber_label(b: float) -> str:
    return f"$10^{{{int(round(math.log10(b)))}}}$"

TEX: List[str] = []

def tex_table(caption: str, label: str, head: List[str], rows: List[List[str]], wide: bool,
              rule_before: Optional[set] = None, group_head: Optional[str] = None, align: str = "l") -> None:
    rule_before = rule_before or set()
    env = "sidewaystable" if wide else "table"
    ncol = len(head)
    nlab = len(align)
    spec = align + "c" * (ncol - nlab)
    out = [f"\\begin{{{env}}}" + ("" if wide else "[htbp]"),
           f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\centering", "\\footnotesize",
           "\\setlength{\\tabcolsep}{3pt}", f"\\begin{{tabular}}{{{spec}}}", "\\toprule"]
    if group_head:
        out.append(group_head)
    out.append(" & ".join(head) + " \\\\")
    out.append("\\midrule")
    for i, r in enumerate(rows):
        if i in rule_before:
            out.append("\\midrule")
        out.append(" & ".join(r) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}", f"\\end{{{env}}}", ""]
    TEX.append("\n".join(out))

def save_csv(df: pd.DataFrame, name: str) -> None:
    df.to_csv(os.path.join(TAB_DIR, f"{name}.csv"), index=False)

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
log("APPENDIX | per-level tables, training diagnostics and learning curves")
log("=" * 78)

RUNS: Dict[str, List[Dict]] = {}
for ds in DATASETS:
    RUNS[ds] = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(ROOT, "stage2", "runs", ds, "*.json")))]
DATASETS = [d for d in DATASETS if RUNS[d]]
log(f"  Stage 2 runs: " + ", ".join(f"{d} {len(RUNS[d])}" for d in DATASETS))

S3 = read_csv("stage3/fault_results.csv")
if S3 is not None:
    S3["recal"] = as_bool(S3["recal"]); S3["sa"] = S3["sa"].map(sa_str); S3["fmt"] = S3["enc"].astype(str)
S3B = read_csv("stage3b/fault_results_3b.csv")
if S3B is not None:
    S3B["sa"] = S3B["sa"].map(sa_str); S3B["fmt"] = S3B["format"].astype(str); S3B["recal"] = False
RL = read_csv("rl/rl_results.csv")
if RL is not None:
    RL["sa"] = RL["sa"].map(sa_str); RL["fmt"] = RL["fmt"].astype(str)
RL_RUNS: Dict[str, List[Dict]] = {}
for env in ("LunarLander-v3", "Hopper-v5"):
    fs = sorted(glob.glob(os.path.join(ROOT, "rl", "runs", env, "*.json")))
    if fs:
        runs = []
        for f in fs:
            r = json.load(open(f))
            if not r.get("tag"):   # runs saved before the tag field existed: take it from the file name
                r["tag"] = os.path.splitext(os.path.basename(f))[0].rsplit("_s", 1)[0]
            runs.append(r)
        RL_RUNS[env] = runs
log(f"  RL runs: " + ", ".join(f"{e} {len(v)}" for e, v in RL_RUNS.items()))

ORDER_ALL = ["FP32", "FP32_PRUNE", "TWN", "TTQ", "LSQ"] + \
            [f"{a}_p{p:g}" for a in ("FP32_DC", "TWN_GN", "STL") for p in (0.05, 0.1, 0.2, 0.4)]
FP32_TAGS = ["FP32", "FP32_PRUNE"] + [f"FP32_DC_p{p:g}" for p in (0.05, 0.1, 0.2, 0.4)]
TER_TAGS = ["TWN", "TTQ", "LSQ"] + [f"{a}_p{p:g}" for a in ("TWN_GN", "STL") for p in (0.05, 0.1, 0.2, 0.4)]
RL_ORDER = ["FP32", "TWN", "FP32_DC_p0.05", "STL_p0.05", "FP32_DC", "STL"]

def level_table(df: pd.DataFrame, ds: str, levels: List[float], d: int = 1) -> Tuple[List[List[str]], set, List[Dict]]:
    """Rows of mean +/- CI (percent) per tag and level, from one kind of fault."""
    sl = df.groupby(["tag", "level", "seed"])["acc"].mean().reset_index()
    rows, rules, recs = [], set(), []
    tags = [t for t in ORDER_ALL if t in set(sl.tag)]
    for t in tags:
        if t.startswith("FP32_DC_p0.05") and rows:
            rules.add(len(rows))
        r = [tag_tex(t)]
        for lv in levels:
            v = sl[(sl.tag == t) & np.isclose(sl.level, lv)]["acc"].values * 100
            m, c, n = mci(v)
            r.append(cell(m, c, d))
            recs.append(dict(dataset=ds, model=t, level=lv, mean=m, ci95=c, n_seeds=n))
        rows.append(r)
    return rows, rules, recs

# ============================================================================
# 4) Appendix A tables
# ============================================================================
@guarded
def tables_saz():
    if S3 is None:
        return
    levels = sorted(S3[S3.kind == "saz"]["level"].unique())
    allrec = []
    for recal in (False, True):
        for ds in DATASETS:
            sub = S3[(S3.dataset == ds) & (S3.kind == "saz") & (S3.recal == recal)]
            if sub.empty:
                continue
            rows, rules, recs = level_table(sub, ds, levels, d=1)
            for r in recs:
                r["recal"] = recal
            allrec += recs
            nm = int(sub["mask"].nunique())
            cap = (f"Test accuracy in percent on {DS_NAME[ds]} under stuck-at-zero faults on all stored weights, "
                   + ("after batch-normalization recalibration" if recal else "without recalibration")
                   + f", as mean $\\pm$ 95\\% CI over five seeds of the mean over {nm} fault masks. "
                   "Columns give the fraction of faulty weights. Clean accuracies are given in Table~\\ref{tab:clean}")
            tex_table(cap, f"tab:saz_{ds}_{'recal' if recal else 'norecal'}",
                      ["Method"] + [pct_label(l) for l in levels], rows, wide=True, rule_before=rules)
    save_csv(pd.DataFrame(allrec), "A_stuck_at_zero")
    log(f"  stuck-at-zero tables: {len(levels)} rates, {len(allrec)} cells")

@guarded
def tables_nz_block():
    if S3 is None:
        return
    nz = sorted(S3[S3.kind == "saz_nonzero"]["level"].unique())
    bl = sorted(S3[S3.kind == "block"]["level"].unique())
    allrec = []
    for ds in DATASETS:
        sub = S3[(S3.dataset == ds) & (~S3.recal)]
        r1, rules, rec1 = level_table(sub[sub.kind == "saz_nonzero"], ds, nz, d=1)
        r2, _, rec2 = level_table(sub[sub.kind == "block"], ds, bl, d=1)
        if not r1:
            continue
        for r in rec1:
            r["kind"] = "nonzero"
        for r in rec2:
            r["kind"] = "block64"
        allrec += rec1 + rec2
        rows = [a + b[1:] for a, b in zip(r1, r2)]
        gh = (f" & \\multicolumn{{{len(nz)}}}{{c}}{{Non-zero weights only}} & \\multicolumn{{{len(bl)}}}{{c}}{{Blocks of 64 weights}} \\\\\n"
              f"\\cmidrule(lr){{2-{1 + len(nz)}}}\\cmidrule(lr){{{2 + len(nz)}-{1 + len(nz) + len(bl)}}}")
        cap = (f"Test accuracy in percent on {DS_NAME[ds]} under stuck-at-zero faults restricted to non-zero weights "
               "and under faults on contiguous blocks of 64 weights, without recalibration, as mean $\\pm$ 95\\% CI over "
               "five seeds of the mean over five fault masks. Columns give the fraction of faulty weights")
        tex_table(cap, f"tab:nzblock_{ds}", ["Method"] + [pct_label(l) for l in nz] + [pct_label(l) for l in bl],
                  rows, wide=True, rule_before=rules, group_head=gh)
    save_csv(pd.DataFrame(allrec), "A_nonzero_and_block")
    log(f"  non-zero and block tables: {len(allrec)} cells")

@guarded
def tables_bits():
    if S3 is None:
        return
    fr = [S3[(S3.kind == "bit") & (~S3.recal)][["dataset", "tag", "seed", "level", "sa", "fmt", "mask", "acc"]]]
    if S3B is not None:
        b = S3B[S3B.kind == "bit"][["dataset", "tag", "seed", "level", "sa", "fmt", "mask", "acc"]]
        fr.append(b[b.fmt != "ieee754"])
    bits = pd.concat(fr, ignore_index=True)
    bers = sorted(bits.level.unique())
    sl = bits.groupby(["dataset", "tag", "fmt", "sa", "level", "seed"])["acc"].mean().reset_index()
    allrec = []
    for sa in ("1", "0"):
        for ds in DATASETS:
            rows, rules = [], set()
            for tags, fmts in ((FP32_TAGS, ["ieee754", "fp32_clip", "int8"]), (TER_TAGS, ["signmag", "twos"])):
                if rows:
                    rules.add(len(rows))
                for t in tags:
                    for f in fmts:
                        s = sl[(sl.dataset == ds) & (sl.tag == t) & (sl.fmt == f) & (sl.sa == sa)]
                        if s.empty:
                            continue
                        r = [tag_tex(t), FMT_TEX[f]]
                        for b in bers:
                            m, c, n = mci(s[np.isclose(s.level, b)]["acc"].values * 100)
                            r.append(cell(m, c, 2))
                            allrec.append(dict(dataset=ds, model=t, storage=f, stuck_at=sa, ber=b, mean=m, ci95=c, n_seeds=n))
                        rows.append(r)
            if not rows:
                continue
            cap = (f"Test accuracy in percent on {DS_NAME[ds]} under stuck-at-{sa} bit faults in the stored weights, "
                   "for each storage format, as mean $\\pm$ 95\\% CI over five seeds of the mean over five fault masks. "
                   "Columns give the bit error rate. FP32-weight models are stored as IEEE-754 FP32, range-clipped FP32 "
                   "and INT8, and ternary models with 2-bit sign-magnitude and two's complement codes")
            tex_table(cap, f"tab:bit{sa}_{ds}", ["Method", "Storage"] + [ber_label(b) for b in bers], rows,
                      wide=True, rule_before=rules, align="ll")
    save_csv(pd.DataFrame(allrec), "A_bit_faults")
    log(f"  bit-fault tables: {len(bers)} bit error rates, {len(allrec)} cells")

@guarded
def tables_rl():
    if RL is None:
        return
    sl = RL.groupby(["env", "tag", "kind", "level", "sa", "fmt", "seed"])["mean_return"].mean().reset_index()
    envs = [e for e in ("LunarLander-v3", "Hopper-v5") if e in set(sl.env)]
    dec = {"LunarLander-v3": 1, "Hopper-v5": 0}
    saz = sorted(sl[sl.kind == "saz"]["level"].unique())
    rows, rules, recs = [], set(), []
    for e in envs:
        if rows:
            rules.add(len(rows))
        for t in RL_ORDER:
            s = sl[(sl.env == e) & (sl.tag == t)]
            if s.empty:
                continue
            r = [ENV_NAME[e], rl_tag_tex(t)]
            m, c, n = mci(s[s.kind == "clean"]["mean_return"].values)
            r.append(cell(m, c, dec[e])); recs.append(dict(env=e, policy=t, kind="clean", level=0, mean=m, ci95=c, n_seeds=n))
            for lv in saz:
                m, c, n = mci(s[(s.kind == "saz") & np.isclose(s.level, lv)]["mean_return"].values)
                r.append(cell(m, c, dec[e])); recs.append(dict(env=e, policy=t, kind="saz", level=lv, mean=m, ci95=c, n_seeds=n))
            rows.append(r)
    cap = ("Return of the final policy under stuck-at-zero faults on the stored actor weights, as mean $\\pm$ 95\\% CI "
           "over ten seeds of the mean over ten chips, each evaluated over ten episodes. The clean return is the mean "
           "over 100 episodes. Columns give the fraction of faulty weights")
    tex_table(cap, "tab:rl_saz", ["Task", "Policy", "Clean"] + [pct_label(l) for l in saz], rows,
              wide=False, rule_before=rules, align="ll")
    bers = sorted(sl[sl.kind == "bit"]["level"].unique())
    for sa in ("1", "0"):
        rows, rules = [], set()
        for e in envs:
            if rows:
                rules.add(len(rows))
            for t in RL_ORDER:
                for f in ("ieee754", "int8", "signmag", "twos"):
                    s = sl[(sl.env == e) & (sl.tag == t) & (sl.kind == "bit") & (sl.fmt == f) & (sl.sa == sa)]
                    if s.empty:
                        continue
                    r = [ENV_NAME[e], rl_tag_tex(t), FMT_TEX[f]]
                    for b in bers:
                        m, c, n = mci(s[np.isclose(s.level, b)]["mean_return"].values)
                        r.append(cell(m, c, dec[e]))
                        recs.append(dict(env=e, policy=t, kind=f"bit_sa{sa}_{f}", level=b, mean=m, ci95=c, n_seeds=n))
                    rows.append(r)
        if rows:
            cap = (f"Return of the final policy under stuck-at-{sa} bit faults in the stored actor weights, for each "
                   "storage format, as mean $\\pm$ 95\\% CI over ten seeds of the mean over ten chips, each evaluated "
                   "over ten episodes. Columns give the bit error rate")
            tex_table(cap, f"tab:rl_bit{sa}", ["Task", "Policy", "Storage"] + [ber_label(b) for b in bers], rows,
                      wide=True, rule_before=rules, align="lll")
    save_csv(pd.DataFrame(recs), "A_reinforcement_learning")
    log(f"  RL tables: {len(recs)} cells")

# ============================================================================
# 5) Appendix B: training diagnostics
# ============================================================================
B_TAGS = ["FP32", "TWN", "TTQ", "LSQ", "FP32_DC_p0.2", "TWN_GN_p0.2", "STL_p0.2"]
TERNARY_ARMS = {"TWN", "TTQ", "LSQ", "TWN_GN", "STL"}

@guarded
def diagnostics_report():
    log("\n" + "=" * 78)
    log("TRAINING DIAGNOSTICS | all Stage 2 runs")
    log("=" * 78)
    rows = []
    for ds in DATASETS:
        for tag in ORDER_ALL:
            rs = [r for r in RUNS[ds] if r.get("tag") == tag]
            if not rs:
                continue
            div = sum(bool(r.get("diverged")) for r in rs)
            allzero = sum(bool(r.get("all_zero_layers_any_epoch")) for r in rs)
            min_nonzero, max_mean_sp = float("nan"), float("nan")
            if rs[0].get("arm") in TERNARY_ARMS:
                vals, means = [], []
                for r in rs:
                    for row in r.get("curve", []):
                        sp = row.get("sparsity")
                        if sp:
                            vals.append(1.0 - max(sp.values())); means.append(float(np.mean(list(sp.values()))))
                if vals:
                    min_nonzero, max_mean_sp = min(vals), max(means)
            rows.append(dict(dataset=DS_NAME[ds], model=tag, runs=len(rs), diverged=div,
                             runs_with_all_zero_layer=allzero,
                             min_nonzero_fraction_any_layer_any_epoch=round(min_nonzero, 4) if np.isfinite(min_nonzero) else "",
                             max_mean_sparsity_any_epoch=round(max_mean_sp, 4) if np.isfinite(max_mean_sp) else "",
                             final_epoch_loss=round(float(np.mean([r["curve"][-1]["train_loss"] for r in rs if r.get("curve")])), 4)))
    df = pd.DataFrame(rows)
    save_csv(df, "B_training_diagnostics")
    with pd.option_context("display.max_rows", 500, "display.max_columns", 50, "display.width", 250):
        log(df.to_string(index=False))

@guarded
def figB_training():
    if not DATASETS:
        return
    nrow, ncol = 4, len(DATASETS)
    fig, axs = plt.subplots(nrow, ncol, figsize=(6.0 * ncol, 18.5), layout="constrained", squeeze=False)
    reserve_letter_space(axs)
    handles = {}
    for j, ds in enumerate(DATASETS):
        E = max(len(r.get("curve", [])) for r in RUNS[ds])
        ep = np.arange(1, E + 1)
        rng = [[np.inf, -np.inf] for _ in range(nrow)]
        for tag in B_TAGS:
            rs = [r for r in RUNS[ds] if r.get("tag") == tag and r.get("curve")]
            if not rs:
                continue
            _, col, ls = ARM_STYLE[tag]
            loss = np.full((len(rs), E), np.nan); val = np.full((len(rs), E), np.nan)
            spm = np.full((len(rs), E), np.nan); spx = np.full((len(rs), E), np.nan)
            for i, r in enumerate(rs):
                for row in r["curve"]:
                    k = int(row["epoch"]) - 1
                    if k >= E:
                        continue
                    loss[i, k] = row["train_loss"]; val[i, k] = row["val_acc"] * 100
                    sp = row.get("sparsity")
                    if sp:
                        spm[i, k] = float(np.mean(list(sp.values()))); spx[i, k] = float(max(sp.values()))
            panels = [(loss, (0, None)), (val, (0, 100)), (spm, (0, 1)), (spx, (0, 1))]
            for i, (arr, clip) in enumerate(panels):
                if not np.isfinite(arr).any():
                    continue
                m, c = mci_cols(arr)
                lo, hi = band(axs[i][j], ep, m, c, col, ls, clip=clip)
                rng[i] = [min(rng[i][0], lo), max(rng[i][1], hi)]
            handles[tag] = Line2D([0], [0], color=col, linestyle=ls, lw=2.2)
        for i in range(nrow):
            ax = axs[i][j]
            lin_axis(ax, 0, E, "x", integer=True)
            lo, hi = rng[i]
            if i == 0:
                lin_axis(ax, 0.0, hi)
            elif i == 1:
                lin_axis(ax, lo, min(hi, 100.0))
            else:
                lin_axis(ax, 0.0, 1.0)
            ax.set_xlabel("Epoch")
        axs[0][j].set_ylabel("Training loss")
        axs[1][j].set_ylabel("Validation accuracy, %")
        axs[2][j].set_ylabel("Mean layer sparsity")
        axs[3][j].set_ylabel("Highest layer sparsity")
    tags = [t for t in B_TAGS if t in handles]
    fig_legend(fig, [handles[t] for t in tags], [ARM_STYLE[t][0] for t in tags], ncol=4)
    panel_letters(fig, [list(r) for r in axs])
    save(fig, "figB_training_diagnostics")

# ============================================================================
# 6) Appendix C: reinforcement-learning learning curves
# ============================================================================
@guarded
def figC_rl():
    envs = [e for e in ("LunarLander-v3", "Hopper-v5") if e in RL_RUNS]
    if not envs:
        return
    fig, axs = plt.subplots(1, len(envs), figsize=(7.5 * len(envs), 6.6), layout="constrained", squeeze=False)
    reserve_letter_space(axs)
    handles = {}
    log("\n" + "=" * 78)
    log("LEARNING CURVES | mean training return over the last 20 episodes at the end of training")
    log("=" * 78)
    for j, e in enumerate(envs):
        ax = axs[0][j]
        lo_all, hi_all, xmax = np.inf, -np.inf, 0.0
        for tag in RL_ORDER:
            rs = [r for r in RL_RUNS[e] if r.get("tag") == tag and r.get("curve")]
            if not rs:
                continue
            steps = sorted({int(c["step"]) for r in rs for c in r["curve"]})
            idx = {s: k for k, s in enumerate(steps)}
            arr = np.full((len(rs), len(steps)), np.nan)
            for i, r in enumerate(rs):
                for c in r["curve"]:
                    v = c.get("train_return_last20")
                    if v is not None:
                        arr[i, idx[int(c["step"])]] = float(v)
            m, c = mci_cols(arr)
            x = np.array(steps) / 1e6
            _, col, ls = RL_STYLE[tag]
            lo, hi = band(ax, x, m, c, col, ls)
            lo_all, hi_all, xmax = min(lo_all, lo), max(hi_all, hi), max(xmax, x.max())
            handles[tag] = Line2D([0], [0], color=col, linestyle=ls, lw=2.2)
            fm, fc, n = mci(arr[:, -1])
            log(f"  {e:15s} {tag:14s} final {fm:9.1f} +/- {fc:7.1f} (n = {n})")
        lin_axis(ax, 0.0, xmax, "x")
        lin_axis(ax, lo_all, hi_all)
        ax.set_xlabel("Environment steps, millions")
        ax.set_ylabel("Training return")
    tags = [t for t in RL_ORDER if t in handles]
    fig_legend(fig, [handles[t] for t in tags], [RL_STYLE[t][0] for t in tags], ncol=3)
    panel_letters(fig, [list(axs[0])])
    save(fig, "figC_rl_learning_curves")

# ============================================================================
# 7) Run
# ============================================================================
for job in (tables_saz, tables_nz_block, tables_bits, tables_rl, diagnostics_report, figB_training, figC_rl):
    job()

with open(os.path.join(OUT, "appendix_tables.tex"), "w", encoding="utf-8") as fh:
    fh.write("% Generated by stage7_appendix.py. Requires \\newcommand{\\pmax}{p_{\\max}} in the preamble.\n\n")
    fh.write("\n".join(TEX))
log(f"\n  wrote appendix_tables.tex with {len(TEX)} tables")
open(os.path.join(OUT, "report.txt"), "w", encoding="utf-8").write("\n".join(LOG_LINES))
log(f"  outputs in {OUT}")
