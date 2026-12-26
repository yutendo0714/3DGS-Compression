"""The whole-scene measurement (gsclab.fcgs_scene_errors.scene_record) of a small trial's checkpoint on the small trial's dev scene,
written to a file: run once with the code of an earlier commit on PYTHONPATH and once with the working tree's, the numbers must be
equal; `against` compares them. Not an experiment.

Usage (PYTHONPATH src): python e092_layout_check.py cap_gb checkpoint out.json          (then)  python e092_layout_check.py against a.json b.json
"""
import json
import sys
import time

import torch


def main() -> int:
    if sys.argv[1] == "against":
        a, b = (json.load(open(f)) for f in sys.argv[2:4])
        off = [(s, kind, k, v, b[s][kind][k]) for s in ("fea", "feq", "geo") for kind in ("ideal", "coded") for k, v in a[s][kind].items() if b[s][kind][k] != v]
        print("equal" if not off else f"{len(off)} numbers differ: {off[:6]}", f"; {a['seconds']} s and {b['seconds']} s")
        return bool(off)
    from gsclab import fcgs_bridge as fb
    from gsclab import fcgs_combined_train as CT
    from gsclab import fcgs_error_train as ET
    from gsclab import fcgs_scene_errors as SE
    from gsclab.fcgs_train import splits

    STEP, PARTS = 40_000, 3

    def cut(ply, device="cpu"):
        xyz, fea = fb.read_gaussians_cpu(ply)
        n = min(PARTS * STEP, xyz.shape[0])
        return xyz[:n].clone(), fea[:n].clone(), -(-n // STEP)

    cap, ckpt, out = float(sys.argv[1]), sys.argv[2], sys.argv[3]
    torch.cuda.set_per_process_memory_fraction(cap / 23.99)
    fb.STEP, SE.parts_of, ET.parts_of = STEP, cut, cut
    cfg = torch.load(ckpt, map_location="cpu", weights_only=False)["cfg"]
    names = [a.strip() for a in cfg["arms"].split(",")]
    readers, cfg = CT.load_readers(ckpt, names)
    memory, more = cfg["memory"], (CT.file_rows_of(cfg),) if hasattr(CT, "file_rows_of") else ()
    t0 = time.time()
    rec = SE.scene_record(*CT.frozen(memory, int(cfg["seed"])), readers, splits()["dev"][0], [memory, *names], memory, *more)
    json.dump(rec, open(out, "w"), indent=1)
    print(SE.__file__, f"{time.time() - t0:.0f} s, peak {rec['peak_gib']} GiB")
    for s in ("fea", "feq", "geo"):
        print(s, "coded over ideal:", {a: round(v / rec[s]["ideal"][a], 4) for a, v in rec[s]["coded"].items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
