"""Patient-level (cluster) bootstrap CIs for the paper's Tables 4 and 6, and the within-task numbers.
Patients: lesion = scan id without its reconstruction suffix, cardiac = M&Ms id, CHASE_DB1 = child (both eyes).
STARE and XCAD have no patient ids in our results, so images are the resampling unit.
Usage: python patient_ci.py [results_dir]   Output: patient_ci.json next to the results, and a printout."""
import json, sys
from pathlib import Path
import numpy as np
R = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "results"
L = lambda f: json.load(open(R / f))
B = 2000

def boot(g, cl, seed=0):
    g = np.asarray(g, float); ks = sorted(set(cl)); cl = np.asarray(cl)
    s = np.array([g[cl == k].sum() for k in ks]); n = np.array([(cl == k).sum() for k in ks])
    j = np.random.default_rng(seed).integers(0, len(ks), (B, len(ks)))
    return [float(x) for x in np.percentile(s[j].sum(1) / n[j].sum(1), [2.5, 97.5])], len(ks)

def pat(t, u):
    if t == "lesion": return "_".join(u.split("/")[0].split("_")[:2])
    if t == "cardiac": return u.split("/")[0].split("_")[0]
    d, c = u
    return d + c[:-1] if d == "CHASE_DB1" else d + c

out = {}
def table(name, t, rows, unit, dice):
    by = {}
    for r in rows: by.setdefault(r["cond"], {})[unit(r)] = 100 * r[dice]
    base = by["none"]
    for c, v in by.items():
        if c == "none" or "@" in c: continue
        us = sorted(u for u in v if u in base); g = [v[u] - base[u] for u in us]
        ci, n = boot(g, [pat(t, u) for u in us])
        out[f"{name}|{c}"] = dict(gain=float(np.mean(g)), ci=ci, n_units=len(us), n_patients=n)
    return by

for m in ("medicalsam3", "medsam3v1"):
    for t in ("lesion", "cardiac"):
        by = table(f"{m}|{t}", t, L(f"boxabl3d_{m}_{t}_abl{'_s3' if t == 'cardiac' else ''}.json")["per_unit"], lambda r: r["unit"], "dice")
        edges = ((0, 30), (30, 101)) if t == "lesion" else ((0, 10), (10, 30), (30, 60), (60, 80), (80, 101))
        for c in ("oracle", "oracle-s0.75", "oracle-s1.5", "oracle-t0.25", "oracle-s3.0"):
            for lo, hi in edges:
                us = sorted(u for u, x in by["none"].items() if lo <= x < hi)
                if not us: continue
                g = [by[c][u] - by["none"][u] for u in us]; ci, n = boot(g, [pat(t, u) for u in us])
                out[f"{m}|{t}|{c}|text {lo}-{hi}"] = dict(gain=float(np.mean(g)), ci=ci, n_units=len(us), n_patients=n, relative_pct=100 * float(np.sum(g)) / float(sum(by["none"][u] for u in us)))
    table(f"{m}|retina", "retina", L(f"boxabl2d_{m}_abl.json")["per_case"], lambda r: (r["dataset"], r["case"]), "step1_dice")
json.dump(out, open(R / "patient_ci.json", "w"), indent=1)
for k, v in out.items():
    print(f"{k:48s} {v['gain']:+6.1f} [{v['ci'][0]:+.1f}, {v['ci'][1]:+.1f}] n={v['n_units']}/{v['n_patients']}" + (f" rel {v['relative_pct']:+.0f}%" if "relative_pct" in v else ""))
