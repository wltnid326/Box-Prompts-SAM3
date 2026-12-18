"""Figure: box-degradation curves (E2), gain over text-only vs box IoU with the oracle box.
Reads results/box_ablation_summary.json (analyze_box_ablation.py). Writes
figures/box_degradation.{png,pdf}."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
from project_paths import ANALYSIS
S = json.load(open(ANALYSIS / "box_ablation_summary.json"))
# coronary angiography (XCAD): same summary computed from its own result files
import sys
sys.path.insert(0, str(HERE))
from analyze_box_ablation import by_cond, paired  # noqa: E402
for _m in ("medicalsam3", "medsam3v1"):
    _rows = json.load(open(ANALYSIS / f"boxabl2d_{_m}_xcad_gt.json"))["per_case"]
    for _r in _rows:
        _r["unit"], _r["dice"] = _r["case"], _r["step1_dice"]
    _bc = by_cond(_rows)
    S[f"{_m}|xcad"] = {"conditions": {c: paired(_bc[c], _bc["none"]) for c in _bc if c != "none"}}
OUT = ANALYSIS.parent / "figures"
OUT.mkdir(exist_ok=True)
TASKS = [("vessel2d", "2D retinal", "#257de0", "gt-best"), ("lesion", "CT lesion", "#f47230", "oracle"),
         ("cardiac", "Cardiac MRI", "#00b894", "oracle"),
         ("xcad", "2D coronary", "#f2a600", "gt-best")]
MODELS = [("medicalsam3", "Medical-SAM3"), ("medsam3v1", "MedSAM3-v1")]
INK, SOFT, GRID = "#28313D", "#566070", "#D5DAE1"
TEXT_ONLY = {"medicalsam3": {"vessel2d": 58.6, "lesion": 12.0, "cardiac": 59.9, "xcad": 58.8},
             "medsam3v1": {"vessel2d": 45.8, "lesion": 5.2, "cardiac": 40.8, "xcad": 49.5}}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": SOFT,
                     "axes.labelcolor": INK, "xtick.color": SOFT, "ytick.color": SOFT})
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True)
for ax, (m, mname) in zip(axes, MODELS):
    ax.axhline(0, color=SOFT, lw=1, zorder=1)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    labels = []
    for task, tname, col, base in TASKS:
        c = S[f"{m}|{task}"]["conditions"]
        pts = [(1.0, c[base]["gain"], "o")]
        for k, v in c.items():
            if k.startswith(base + "-s"):
                pts.append((v["box_iou"], v["gain"], "s"))
            elif k.startswith(base + "-t"):
                pts.append((v["box_iou"], v["gain"], "t"))
        pts.sort()
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, lw=1.6, alpha=0.85, zorder=2)
        for x, y, kind in pts:
            mk = {"o": "*", "s": "o", "t": "^"}[kind]
            ax.scatter(x, y, marker=mk, s=150 if kind == "o" else 60, color=col,
                       edgecolor="white", linewidth=1.5, zorder=3)
        labels.append([c[base]["gain"], f"{tname} (text {TEXT_ONLY[m][task]:.1f})"])
    labels.sort()  # spread end labels so they never overlap (min gap 3 pp)
    for i in range(1, len(labels)):
        labels[i][0] = max(labels[i][0], labels[i - 1][0] + 3.2)
    for y, txt in labels:
        ax.text(1.04, y, txt, va="center", fontsize=10, color=INK)
    ax.set_title(mname, loc="left", fontsize=13, color=INK, fontweight="bold")
    ax.set_xlim(0, 1.03)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("Box IoU with the oracle box")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[0].set_ylabel("Dice gain over text only (pp)")
handles = [plt.Line2D([], [], marker="*", ls="", color=SOFT, ms=13, label="oracle box"),
           plt.Line2D([], [], marker="o", ls="", color=SOFT, ms=7, label="scaled (×0.5–×3)"),
           plt.Line2D([], [], marker="^", ls="", color=SOFT, ms=7, label="shifted (0.25–1.0 × box size)")]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.06, 0.92, 1), w_pad=9)
OUT.mkdir(exist_ok=True)
fig.savefig(OUT / "box_degradation.png", dpi=160, bbox_inches="tight", facecolor="white")
fig.savefig(OUT / "box_degradation.pdf", bbox_inches="tight", facecolor="white")
print("saved", OUT)
