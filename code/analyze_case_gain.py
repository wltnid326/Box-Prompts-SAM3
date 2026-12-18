"""
E1: case-level re-aggregation of the box effect.

Question: across individual cases (not task means), does the box gain depend on how well
text alone already works? Every unit = one image (2D vessel), one finding (3D lesion) or
one case x structure (3D cardiac). No new inference: reads the main-table result JSONs.

  T  = text-only Dice, N = + nnU-Net box, O = + oracle box (same model, same rule)
  gain_O = O - T, gain_N = N - T (pp)

Caveat printed with the results: gain = X - T shares T, and Dice is capped at 100, so a
negative slope of gain on T is partly mechanical (headroom). We therefore report, per T
bin, the share of units the box *harms* (gain < -1pp) -- harm is not produced by the cap
-- and the 2D vessel units separately, where harm is the main claim.

Usage:  python analyze_case_gain.py          (writes case_gain_units.json, case_gain_stats.json)
"""
import json
from collections import defaultdict

import nibabel as nib
import numpy as np

from project_paths import ANALYSIS, EXTERNAL_EVAL, REX_ROOT

CELLS = {
    ("Medical-SAM3", "vessel2d"): ("medicalsam3_hybrid_zs_Vessel.json", "medicalsam3_hybrid_zs_Vessel_oracletile.json"),
    ("MedSAM3-v1", "vessel2d"): ("medsam3v1_hybrid_zs_Vessel.json", "medsam3v1_hybrid_zs_Vessel_oracletile.json"),
    ("Medical-SAM3", "lesion3d"): ("rex_zeroshot_B0_3D_vocab.json", "rex_zeroshot_B0_3D_nnunetbox.json",
                                   "rex_zeroshot_B0_3D_oraclebox.json"),
    ("MedSAM3-v1", "lesion3d"): ("rex_zeroshot_B0_3D_vocab_medsam3v1.json", "rex_zeroshot_B0_3D_nnunetbox_medsam3v1.json",
                                 "rex_zeroshot_B0_3D_oraclebox_medsam3v1.json"),
    ("Medical-SAM3", "cardiac3d"): ("cardiac_zeroshot_B0_MnMs.json", "cardiac_zeroshot_Full_MnMs_nnunetbox.json",
                                    "cardiac_zeroshot_B0_MnMs_oraclebox.json"),
    ("MedSAM3-v1", "cardiac3d"): ("cardiac_zeroshot_B0_MnMs_medsam3v1.json", "cardiac_zeroshot_Full_MnMs_nnunetbox_medsam3v1.json",
                                  "cardiac_zeroshot_B0_MnMs_oraclebox_medsam3v1.json"),
}
BINS = [0, 10, 30, 50, 70, 101]
HARM = -1.0  # pp


def load(name):
    return json.load(open(ANALYSIS / name))


def units_2d(model, f_main, f_orc):
    main = load(f_main)["per_case"]
    orc = load(f_orc)["per_case"]
    T = {(r["dataset"], r["case"]): r for r in main if r["box_strategy"] == "none"}
    N = {(r["dataset"], r["case"]): r for r in main if r["box_strategy"] == "best"}
    O = {(r["dataset"], r["case"]): r for r in orc if r["box_strategy"] == "best"}
    out = []
    for k in sorted(set(T) & set(N) & set(O)):
        t = T[k]
        out.append({"model": model, "task": "vessel2d", "unit": f"{k[0]}/{k[1]}", "dataset": k[0],
                    "T": t["step1_dice"] * 100, "N": N[k]["step1_dice"] * 100, "O": O[k]["step1_dice"] * 100,
                    "size": t["area_gt"], "text_pred_area": t.get("area1")})
    return out


# Target sizes come from the released unit table when it is there, so this runs without the datasets.
_known = {}
if (ANALYSIS / "case_gain_units.json").exists():
    _known = {(u["task"], u["unit"]): u["size"] for u in json.load(open(ANALYSIS / "case_gain_units.json"))}

_rex_sizes = {}


def rex_size(case, fi):
    if ("lesion3d", f"{case}/{fi}") in _known:
        return _known["lesion3d", f"{case}/{fi}"]
    if (case, fi) not in _rex_sizes:
        seg = np.asanyarray(nib.load(REX_ROOT / "segmentations" / f"{case}.nii.gz").dataobj)
        seg = seg[None] if seg.ndim == 3 else seg
        for j in range(seg.shape[0]):
            _rex_sizes[(case, j)] = int((seg[j] > 0).sum())
    return _rex_sizes[(case, fi)]


_mnms_sizes = {}


def mnms_size(case, lab):
    if ("cardiac3d", f"{case}/{lab}") in _known:
        return _known["cardiac3d", f"{case}/{lab}"]
    if case not in _mnms_sizes:
        gt = np.rint(np.asanyarray(nib.load(EXTERNAL_EVAL / "MnMs" / "gt" / f"{case}.nii.gz").dataobj))
        _mnms_sizes[case] = {l: int((gt == l).sum()) for l in (1, 2, 3)}
    return _mnms_sizes[case][lab]


def units_3d(model, task, files):
    key = "per_finding" if task == "lesion3d" else "per_case"
    kf = (lambda r: (r["case"], r["finding_idx"])) if task == "lesion3d" else (lambda r: (r["case"], r["label"]))
    T, N, O = ({kf(r): r for r in load(f)[key]} for f in files)
    out = []
    for k in sorted(set(T) & set(N) & set(O)):
        size = rex_size(*k) if task == "lesion3d" else mnms_size(*k)
        u = {"model": model, "task": task, "unit": f"{k[0]}/{k[1]}",
             "T": T[k]["dice"] * 100, "N": N[k]["dice"] * 100, "O": O[k]["dice"] * 100, "size": size}
        if task == "cardiac3d":
            u["structure"] = T[k]["structure"]
        out.append(u)
    return out


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1]) if len(a) > 2 and ra.std() and rb.std() else float("nan")


def summarize(units):
    T = np.array([u["T"] for u in units])
    gO = np.array([u["O"] - u["T"] for u in units])
    gN = np.array([u["N"] - u["T"] for u in units])
    return {"n": len(units), "T_mean": float(T.mean()), "gainO_mean": float(gO.mean()), "gainN_mean": float(gN.mean()),
            "harmO_frac": float((gO < HARM).mean()), "helpO_frac": float((gO > -HARM).mean()),
            "harmN_frac": float((gN < HARM).mean()),
            "spearman_T_gainO": spearman(T, gO), "spearman_T_gainN": spearman(T, gN),
            "spearman_logsize_gainO": spearman(np.log10(np.array([u["size"] for u in units]) + 1), gO)}


def by_bin(units):
    rows = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        sel = [u for u in units if lo <= u["T"] < hi]
        if sel:
            s = summarize(sel)
            rows.append({"T_bin": f"[{lo},{min(hi, 100)}]" if hi > 100 else f"[{lo},{hi})", **{k: s[k] for k in
                         ("n", "T_mean", "gainO_mean", "gainN_mean", "harmO_frac", "helpO_frac", "harmN_frac")}})
    return rows


def main():
    units = []
    for (model, task), files in CELLS.items():
        units += units_2d(model, *files) if task == "vessel2d" else units_3d(model, task, files)

    stats = {"per_cell": {}, "bins_by_model": {}, "bins_pooled": by_bin(units), "harm_def_pp": HARM}
    print(f"{'cell':32s} {'n':>4s} {'T':>6s} {'gO':>7s} {'gN':>7s} {'harmO':>6s} {'helpO':>6s} {'rho(T,gO)':>9s}")
    for (model, task) in CELLS:
        sel = [u for u in units if u["model"] == model and u["task"] == task]
        s = summarize(sel)
        stats["per_cell"][f"{model}|{task}"] = s
        print(f"{model + ' ' + task:32s} {s['n']:4d} {s['T_mean']:6.1f} {s['gainO_mean']:+7.2f} {s['gainN_mean']:+7.2f} "
              f"{s['harmO_frac']:6.2f} {s['helpO_frac']:6.2f} {s['spearman_T_gainO']:+9.2f}")
    for model in ("Medical-SAM3", "MedSAM3-v1"):
        stats["bins_by_model"][model] = by_bin([u for u in units if u["model"] == model])
        print(f"\n[{model}] by text-only Dice bin (all tasks pooled)")
        for r in stats["bins_by_model"][model]:
            print(f"  T{r['T_bin']:9s} n={r['n']:4d} gO={r['gainO_mean']:+7.2f} gN={r['gainN_mean']:+7.2f} "
                  f"harmO={r['harmO_frac']:.2f} helpO={r['helpO_frac']:.2f}")
    # 2D observable: does the text-only prediction area (no GT needed) predict harm?
    v2 = [u for u in units if u["task"] == "vessel2d"]
    for model in ("Medical-SAM3", "MedSAM3-v1"):
        sel = [u for u in v2 if u["model"] == model]
        a = np.array([u["text_pred_area"] / max(u["size"], 1) for u in sel])
        g = np.array([u["O"] - u["T"] for u in sel])
        stats.setdefault("vessel2d_observable", {})[model] = {
            "spearman_predarea_over_gtarea_gainO": spearman(a, g),
            "spearman_predarea_gainO": spearman(np.array([u["text_pred_area"] for u in sel]), g)}
    print("\n2D observable:", json.dumps(stats["vessel2d_observable"]))
    json.dump(units, open(ANALYSIS / "case_gain_units.json", "w"), indent=1)
    json.dump(stats, open(ANALYSIS / "case_gain_stats.json", "w"), indent=2)
    print("saved -> case_gain_units.json, case_gain_stats.json")


if __name__ == "__main__":
    main()
