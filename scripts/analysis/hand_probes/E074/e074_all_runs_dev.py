"""All 24 trained arms of E074's phase 2 on dev (a description, not a verdict: H74-C and H74-D are judged on the held-out scenes): geo's ideal bits, for every lambda and seed, of one arm against another
(per scene 100 x (B_ref - B_arm) / B_ref, positive = the arm codes fewer bits; mean +- SE over the 20 scenes, scenes above zero).

    python -I e074_all_runs_dev.py
"""
import json
import math
from pathlib import Path

OUT = Path("/workspace/3DGS-Compression/outputs")
NAMES = {"FM": "E069 FM", "G0": "G0 (MLP, no geometry)", "VM": "VM (MLP)", "VD": "VD (learnt dictionary)", "VR": "VR (fixed random dictionary)"}


def folder(arm, lam, seed):
    if arm == "FM":
        return OUT / "E069" / f"lmb{lam}" / f"FM_seed{seed}_80k"
    if lam == "0.0004" and seed == 0 and arm in ("G0", "VM"):      # trained in phase 1 (V* = G3e)
        return OUT / "E074" / "explore" / "lmb0.0004" / f"{'G0' if arm == 'G0' else 'G3e'}_seed0"
    return OUT / "E074" / "phase2" / f"lmb{lam}" / f"{arm}_seed{seed}"


def geo(arm, lam, seed):
    d = json.loads((folder(arm, lam, seed) / "results.json").read_text())
    rec = d.get("fcgs_geo") or d["fcgs"]
    return {sid: (r["geo"]["ideal"], r["geo"]["rows"]) for sid, r in rec["dev"].items()}


got = {(a, l, s): geo(a, l, s) for a in NAMES for l in ("0.0001", "0.0004", "0.0016") for s in (0, 1)}
scenes = sorted(got["FM", "0.0001", 0])
assert len(scenes) == 20 and all(sorted(g) == scenes and all(g[i][1] == got["FM", l, s][i][1] for i in scenes) for (a, l, s), g in got.items())
print("bits per Gaussian (all rows of dev's 20 scenes)")
rows = sum(got["FM", "0.0001", 0][i][1] for i in scenes)
for a, name in NAMES.items():
    print(f"  {name:30s}" + "  ".join(f"{sum(b for b, _ in got[a, l, s].values()) / rows:7.3f}" for l in ("0.0001", "0.0004", "0.0016") for s in (0, 1)))
for a, ref in (("VM", "G0"), ("VM", "VD"), ("VD", "VR"), ("VM", "FM"), ("VD", "FM"), ("G0", "FM")):
    print(f"\n{NAMES[a]} against {NAMES[ref]} (positive = {a} fewer bits)")
    for l in ("0.0001", "0.0004", "0.0016"):
        line = []
        for s in (0, 1):
            v = [100 * (got[ref, l, s][i][0] - got[a, l, s][i][0]) / got[ref, l, s][i][0] for i in scenes]
            m = sum(v) / len(v)
            line.append(f"seed {s} {m:+.3f} ± {math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v)):.3f} % ({sum(x > 0 for x in v)}/20)")
        print(f"  lambda {l}: " + "   ".join(line))
