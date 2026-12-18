"""Recompute the paper's numbers from results/ and compare them with the printed values.
Needs only numpy. Exit code 1 if anything differs by more than rounding."""
import json, sys
import numpy as np
from project_paths import ANALYSIS

L = lambda f: json.load(open(ANALYSIS / f))
bad = []

def check(name, got, want, tol=0.0051):
    ok = abs(got - want) <= tol
    if not ok: bad.append(name)
    print(f"{'ok  ' if ok else 'DIFF'} {name:58s} {got:8.3f}  paper {want}")

M = ("medicalsam3", "medsam3v1")
# Table 2: retina, coronary, lesion, cardiac
T2 = {"medicalsam3": {"none": (63.06, 52.32, 58.78, 11.99, 58.19), "nnunet": (59.50, 42.62, 56.60, 14.82, 59.00), "oracle": (58.22, 44.30, 56.12, 22.27, 59.38)},
      "medsam3v1": {"none": (53.09, 35.65, 49.47, 5.19, 38.92), "nnunet": (53.98, 36.61, 49.33, 7.70, 43.11), "oracle": (54.15, 36.07, 49.47, 8.32, 43.21)}}
for m in M:
    suf = "" if m == "medicalsam3" else "_medsam3v1"
    main, orc = L(f"{m}_hybrid_zs_Vessel.json")["per_case"], L(f"{m}_hybrid_zs_Vessel_oracletile.json")["per_case"]
    gt, nn = L(f"boxabl2d_{m}_xcad_gt.json")["per_case"], L(f"boxabl2d_{m}_xcad_nn.json")["per_case"]
    mean = lambda rows, k, **kw: 100 * np.mean([r[k] for r in rows if all(r[a] == b for a, b in kw.items())])
    for arm in ("none", "nnunet", "oracle"):
        w = T2[m][arm]
        src, strat = (orc, "best") if arm == "oracle" else (main, "none" if arm == "none" else "best")
        for i, d in enumerate(("CHASE_DB1", "STARE")):
            check(f"Table 2 {m} {arm} {d}", mean(src, "step1_dice", dataset=d, box_strategy=strat), w[i])
        x = mean(nn, "step1_dice", cond="nnunet-best") if arm == "nnunet" else mean(gt, "step1_dice", cond="none" if arm == "none" else "gt-best")
        check(f"Table 2 {m} {arm} XCAD", x, w[2])
        r = {"none": "vocab", "nnunet": "nnunetbox", "oracle": "oraclebox"}[arm]
        check(f"Table 2 {m} {arm} CT lesion", mean(L(f"rex_zeroshot_B0_3D_{r}{suf}.json")["per_finding"], "dice"), w[3])
        c = {"none": "B0_MnMs", "nnunet": "Full_MnMs_nnunetbox", "oracle": "B0_MnMs_oraclebox"}[arm]
        check(f"Table 2 {m} {arm} cardiac", mean(L(f"cardiac_zeroshot_{c}{suf}.json")["per_case"], "dice"), w[4])

def gains(rows, unit, dice, base="none"):
    by = {}
    for r in rows: by.setdefault(r["cond"], {})[unit(r)] = 100 * r[dice]
    return {c: np.mean([v[u] - by[base][u] for u in v if u in by[base]]) for c, v in by.items()}

G = 0.051
PERT = ("", "-s0.5", "-s0.75", "-s1.5", "-s2.0", "-s3.0", "-t0.25", "-t0.5", "-t1.0")
T4 = {("medicalsam3", "lesion"): (10.2, 1.3, 5.8, 5.7, .9, -2.6, 5.9, 1.7, -3.2), ("medsam3v1", "lesion"): (3.1, .8, 1.8, 1.5, .9, .6, 1.6, .4, -.1),
      ("medicalsam3", "cardiac"): (1.0, -5.4, -6.5, -5.5, -10.7, -21.0, -3.7, -7.2, -13.6), ("medsam3v1", "cardiac"): (3.4, -2.7, -.1, -1.1, -2.1, -.4, 1.0, .2, -.8)}
for (m, t), w in T4.items():
    g = gains(L(f"boxabl3d_{m}_{t}_abl{'_s3' if t == 'cardiac' else ''}.json")["per_unit"], lambda r: r["unit"], "dice")
    for p, x in zip(PERT, w): check(f"Table 4 {m} {t} oracle{p}", g["oracle" + p], x, G)
EXTRA = ("gt-top4", "gt-all", "gt-whole")
T67 = {("abl", "medicalsam3"): (-6.2, -10.1, -8.7, -6.8, -9.2, -32.9, -7.7, -11.1, -17.1, -14.8, -39.4, -34.5),
       ("abl", "medsam3v1"): (.8, 2.7, 2.3, .5, -.9, -1.7, 1.1, .5, -.2, -2.8, -12.8, -1.8),
       ("xcad_gt", "medicalsam3"): (-2.7, -8.7, -5.6, -5.0, -8.2, -15.8, -6.0, -10.8, -19.6, -5.2, -9.0, 7.1),
       ("xcad_gt", "medsam3v1"): (0.0, -.6, .2, -.2, -1.0, -2.1, -.1, -.4, -2.1, -1.6, -3.1, -2.0)}
for (t, m), w in T67.items():
    rows = L(f"boxabl2d_{m}_{t}.json")["per_case"]
    if t == "xcad_gt": rows = rows + L(f"boxabl2d_{m}_xcad_nn.json")["per_case"]
    g = gains(rows, lambda r: (r["dataset"], r["case"]), "step1_dice")
    n = "Table 6" if t == "abl" else "Table 7"
    for p, x in zip(["gt-best" + p for p in PERT] + list(EXTRA), w): check(f"{n} {m} {p}", g[p], x, G)
    if t == "xcad_gt":
        for p, x in zip(("nnunet-best", "nnunet-top4", "nnunet-all", "nnunet-whole"), (-2.2, -6.3, -21.4, -11.1) if m == M[0] else (-.1, -1.3, -4.1, -3.3)):
            check(f"{n} {m} {p}", g[p], x, G)
print(f"\n{len(bad)} differences" + (": " + "; ".join(bad) if bad else ""))
sys.exit(bool(bad))
