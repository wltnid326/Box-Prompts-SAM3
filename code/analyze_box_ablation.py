"""
Summaries for the box ablations E1-E3. Reads
boxabl2d_*.json / boxabl3d_*.json (or their .partial.json while the queue runs).

  E2  mean Dice and paired gain vs text-only for every box condition, with a paired
      bootstrap 95% CI (units resampled), plus mean box IoU vs the oracle box
  E3  2D box count (best / top4 / all / whole), 3D prompted slice (largest vs edge),
      3D propagation: Dice by |distance from the prompted slice| (24-slice window)
  E1  observable gate: use the box only when the TEXT-ONLY output looks weak, judged from
      the prompted slice/image without GT (max detection score, predicted area). Reported
      as a sweep, never tuned on the test set.

Usage:  python analyze_box_ablation.py            -> box_ablation_summary.json + stdout tables
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from project_paths import ANALYSIS

RNG = np.random.default_rng(0)
CELLS = [("medicalsam3", "vessel2d"), ("medsam3v1", "vessel2d"), ("medicalsam3", "lesion"),
         ("medsam3v1", "lesion"), ("medicalsam3", "cardiac"), ("medsam3v1", "cardiac")]
FILES = {("2d", m): f"boxabl2d_{m}_abl.json" for m in ("medicalsam3", "medsam3v1")}
FILES.update({(t, m): f"boxabl3d_{m}_{t}_{tag}.json" for m in ("medicalsam3", "medsam3v1")
              for t, tag in (("lesion", "abl"), ("cardiac", "abl_s3"), ("prop", "prop24"))})


def load(key):
    name = FILES[key]
    if key[0] == "prop":
        name = name.replace("_prop_", "_lesion_")
    p = ANALYSIS / name
    if not p.exists():
        p = p.with_suffix(".partial.json")
        if not p.exists():
            return None
        rows = json.load(open(p))
    else:
        d = json.load(open(p))
        rows = d.get("per_case") or d.get("per_unit")
    if key[0] == "2d":  # unify: unit id + dice = Step 1 (main-table metric)
        for r in rows:
            r["unit"] = f"{r['dataset']}/{r['case']}"
            r["dice"] = r["step1_dice"]
    return rows


def by_cond(rows):
    out = defaultdict(dict)
    for r in rows:
        out[r["cond"]][r["unit"]] = r
    return out


def paired(cond_rows, base_rows):
    keys = sorted(set(cond_rows) & set(base_rows))
    if not keys:
        return None
    g = np.array([cond_rows[k]["dice"] - base_rows[k]["dice"] for k in keys]) * 100
    boots = [g[RNG.integers(0, len(g), len(g))].mean() for _ in range(2000)]
    iou = [cond_rows[k].get("box_iou_vs_oracle") for k in keys]
    iou = [x for x in iou if x is not None]
    return {"n": len(keys), "dice": float(np.mean([cond_rows[k]["dice"] for k in keys]) * 100),
            "gain": float(g.mean()), "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "harm_frac": float((g < -1).mean()), "box_iou": float(np.mean(iou)) if iou else None}


def e2_e3_table(rows, base="none"):
    bc = by_cond(rows)
    if base not in bc:
        return {}
    res = {"none": {"n": len(bc[base]), "dice": float(np.mean([r["dice"] for r in bc[base].values()]) * 100)}}
    for cond in bc:
        if cond == base:
            continue
        b = "none@edge" if cond.endswith("@edge") and "none@edge" in bc else base
        p = paired(bc[cond], bc[b])
        if p:
            res[cond] = {**p, "vs": b}
    return res


def gate_sweep(rows, box_cond, task):
    """Policy: text-only output first; add the box only if the text-only output is weak."""
    bc = by_cond(rows)
    if "none" not in bc or box_cond not in bc:
        return None
    keys = sorted(set(bc["none"]) & set(bc[box_cond]))
    T = np.array([bc["none"][k]["dice"] for k in keys]) * 100
    B = np.array([bc[box_cond][k]["dice"] for k in keys]) * 100
    score = np.array([bc["none"][k].get("prompt_max_prob", bc["none"][k].get("max_prob", 0.0)) for k in keys])
    out = {"always_text": float(T.mean()), "always_box": float(B.mean()), "oracle_choice": float(np.maximum(T, B).mean()),
           "by_score_threshold": []}
    for tau in (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01):
        use = score < tau
        out["by_score_threshold"].append({"tau": tau, "box_share": float(use.mean()),
                                          "dice": float(np.where(use, B, T).mean())})
    s = np.argsort(np.argsort(score)).astype(float)
    g = np.argsort(np.argsort(B - T)).astype(float)
    out["spearman_textscore_gain"] = float(np.corrcoef(s, g)[0, 1])
    return out


def propagation(rows):
    """Dice per |slice offset from the prompted slice|, pooled over units (sum inter / sum sizes)."""
    res = {}
    for cond in ("none", "oracle"):
        acc = defaultdict(lambda: [0, 0, 0, 0])  # gt, pred, inter, n_slices_with_gt
        for r in rows:
            if r["cond"] != cond or "per_slice" not in r:
                continue
            for off, g, p, i in r["per_slice"]:
                if g == 0:
                    continue
                a = acc[min(abs(off), 8)]
                a[0] += g; a[1] += p; a[2] += i; a[3] += 1
        res[cond] = {d: {"dice": 200 * v[2] / (v[0] + v[1]) if (v[0] + v[1]) else 0, "n_slices": v[3]}
                     for d, v in sorted(acc.items())}
    return res


def main():
    summary = {}
    for model in ("medicalsam3", "medsam3v1"):
        for task, key in (("vessel2d", ("2d", model)), ("lesion", ("lesion", model)), ("cardiac", ("cardiac", model))):
            rows = load(key)
            if not rows:
                continue
            tab = e2_e3_table(rows)
            gates = {c: gate_sweep(rows, c, task) for c in (("nnunet-best", "gt-best") if task == "vessel2d" else ("nnunet", "oracle"))}
            summary[f"{model}|{task}"] = {"conditions": tab, "gate": gates}
            print(f"\n=== {model} {task} (text-only {tab.get('none', {}).get('dice', float('nan')):.2f}, n={tab.get('none', {}).get('n')}) ===")
            for c, v in tab.items():
                if c == "none" or v is None:
                    continue
                iou = f"{v['box_iou']:.2f}" if v.get("box_iou") is not None else "  - "
                print(f"  {c:16s} n={v['n']:4d} Dice={v['dice']:6.2f} gain={v['gain']:+6.2f} "
                      f"[{v['ci'][0]:+6.2f},{v['ci'][1]:+6.2f}] harm={v['harm_frac']:.2f} boxIoU={iou} vs {v['vs']}")
            for c, g in gates.items():
                if g:
                    best = max(g["by_score_threshold"], key=lambda x: x["dice"])
                    print(f"  gate[{c}] text={g['always_text']:.2f} box={g['always_box']:.2f} "
                          f"best-of-both={g['oracle_choice']:.2f} rho(score,gain)={g['spearman_textscore_gain']:+.2f} "
                          f"| sweep: " + " ".join(f"{x['tau']}:{x['dice']:.1f}({x['box_share']:.0%})" for x in g["by_score_threshold"]))
        rows = load(("prop", model))
        if rows:
            p = propagation(rows)
            summary[f"{model}|propagation"] = p
            print(f"\n=== {model} lesion propagation (24-slice window): Dice by |offset| ===")
            for d in sorted(set(p["none"]) | set(p["oracle"])):
                a, b = p["none"].get(d, {}), p["oracle"].get(d, {})
                print(f"  |d|={d}{'+' if d == 8 else ' '} text={a.get('dice', 0):6.2f} oracle={b.get('dice', 0):6.2f} "
                      f"gain={b.get('dice', 0) - a.get('dice', 0):+6.2f} slices={a.get('n_slices', 0)}")
    json.dump(summary, open(ANALYSIS / "box_ablation_summary.json", "w"), indent=1)
    print("\nsaved -> box_ablation_summary.json")


if __name__ == "__main__":
    main()
