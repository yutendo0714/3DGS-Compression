"""E085's trial check (scripts/train/queue_E085.sh, step 1; also run by hand after a hand-run trial): the trial S's
curve and peak; E084's M (seed 0) on dev's first scene with more than one part gives E084's final evaluation's bits
(variant M) and the hand probe's cross bits (variant MS); the trial S's coded bits near its ideal bits; the decode
check of two small parts.
    python scripts/train/e085_trial_check.py outputs/E085/_trial outputs/E084/phase1/lmb0.0004
"""
import json
import sys
from pathlib import Path

trial, e084 = Path(sys.argv[1]), Path(sys.argv[2])
streams = ("fea", "feq", "geo")
info = json.loads((trial / "S" / "results.json").read_text())["fcgs"]
curve = [json.loads(line) for line in (trial / "S" / "metrics.jsonl").read_text().splitlines() if line.strip()]
steps = [r for r in curve if "bits_per_gaussian" in r]
dev = [r for r in curve if "test_dev_bits" in r]
print("trial S:", info["train_seconds"], "s,", info["head_parameters"], "bits per Gaussian",
      round(steps[0]["bits_per_gaussian"], 3), "->", round(steps[-1]["bits_per_gaussian"], 3), "(FM",
      round(steps[-1]["fm_bits_per_gaussian"], 3), "), peak", steps[-1]["peak_gib"], "GiB, bank shares",
      {s: steps[-1][f"bank_share_{s}"] for s in streams}, "dev", dev[-1])
assert dev and dev[-1]["test_dev_bits"] > 0
# M's variant is E084's evaluation: its bits equal E084's final evaluation of the scene
ev = json.loads((trial / "eval_M" / "results.json").read_text())["fcgs"]["scenes"]
ref = json.loads((e084 / "M_seed0" / "results.json").read_text())["fcgs"]["dev"]
for sid, parts in ev.items():
    for s in streams:
        got = sum(st[k] for rec in parts.values() for st in rec[s]["stages"] for k in ("M",))
        fm = sum(st["fm"] for rec in parts.values() for st in rec[s]["stages"])
        assert abs(got - ref[sid][s]["ideal"]) <= 1e-9 * ref[sid][s]["ideal"], (sid, s, got, ref[sid][s]["ideal"])
        assert abs(fm - ref[sid][s]["fm"]) <= 1e-9 * ref[sid][s]["fm"], (sid, s, fm, ref[sid][s]["fm"])
    # MS: the hand probe's cross bits of the later parts
    probe = Path("scripts/analysis/hand_probes/E084/e084_crosspart_probe_M_seed0.json")
    cross = json.loads(probe.read_text())["scenes"][sid]
    for k, rec in cross.items():
        for s in streams:
            got = sum(st["MS"] for st in parts[k][s]["stages"])
            want = sum(st["cross"] for st in rec[s])
            assert abs(got - want) <= 1e-9 * want, (sid, k, s, got, want)
    print("trial eval M:", sid[:8], {k: {s: round(100 * (1 - sum(st[v] for st in rec[s]["stages"])
                                                            / sum(st["fm"] for st in rec[s]["stages"])), 3)
                                         for s in streams for v in ("M", "MS")} for k, rec in parts.items()})
es = json.loads((trial / "eval_S" / "results.json").read_text())["fcgs"]["scenes"]
for sid, parts in es.items():
    for k, rec in parts.items():
        coded = sum(st["S_coded"] for s in streams for st in rec[s]["stages"])
        ideal = sum(st["S"] for s in streams for st in rec[s]["stages"])
        print("trial eval S:", sid[:8], k, "coded / ideal", round(coded / ideal, 5), "peak", rec["peak_gib"], "GiB",
              rec["seconds"], "s")
        assert 0.99 <= coded / ideal < 1.05
check = json.loads((trial / "decode_S" / "results.json").read_text())["fcgs"]
print("trial decode check:", check["all_equal"], {sid: {k: {s: (v[s]["symbols_equal"], v[s]["memory_equal"], v[s]["bytes"])
                                                           for s in streams} for k, v in parts.items()}
                                                 for sid, parts in check["dev"].items()})
assert check["all_equal"]
