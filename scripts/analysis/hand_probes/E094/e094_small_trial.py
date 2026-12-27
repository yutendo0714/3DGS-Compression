"""E094's path at a rate from the row files to the measurement, on scenes cut small (parts of 40,000 Gaussians, at most three a scene; not an experiment, no criterion): the row files of memory R of
four training scenes and one dev scene, 24 steps of E093's two forms and E092's full head on the same batches (gsclab.fcgs_refined_train's readers and answer), the coordinates of the learner's steps
(gsclab.fcgs_final), and the dev scene with every arm of configs/fcgs/e093_scenes.yaml for each form, ideal bits and the coder's. Everything that E094's queue runs, before its first real run.

Usage (PYTHONPATH src): python e094_small_trial.py cap_gb work_dir form lam=0.0016 [key=value of the config ...]
       (the scene is measured with one form's arms, or with EPADKGL.att alone: four learners at once do not fit into 3 GB; <form>:still,learning measures those two, as the queue does. The row files, the
       training and the coordinates are kept for the next run)
"""
import json
import math
import sys
import time
from pathlib import Path

import torch
import yaml

from gsclab import fcgs_bridge as fb
from gsclab import fcgs_combined_train as CT
from gsclab import fcgs_error_train as ET
from gsclab import fcgs_final as F
from gsclab import fcgs_memory_train as T
from gsclab import fcgs_passes, fcgs_refined_train
from gsclab import fcgs_scene_errors as SE

ROOT = Path("/workspace/3DGS-Compression")
STEP, PARTS, TRAIN = 40_000, 3, 4
FORMS, FULL = ["EPADKGL.att+AT", "VPADKGL.att+AT"], "EPADKGL.att"


def cut(ply, device="cpu"):
    xyz, fea = fb.read_gaussians_cpu(ply)
    n = min(PARTS * STEP, xyz.shape[0])
    return xyz[:n].clone(), fea[:n].clone(), -(-n // STEP)


def main() -> None:
    cap, work, (form, _, asked) = float(sys.argv[1]), Path(sys.argv[2]), sys.argv[3].partition(":")
    torch.cuda.set_per_process_memory_fraction(cap / 23.99)
    fb.STEP, CT.parts_of, SE.parts_of, ET.parts_of, F.READ = STEP, cut, cut, cut, cut
    CT.reader_of, fcgs_passes.answer = fcgs_refined_train.reader_of, fcgs_refined_train.answer       # (as fcgs_refined_train.main)
    ways = yaml.safe_load((ROOT / "configs/fcgs/e093_scenes.yaml").read_text())["runs"]
    cfg = T.load_config(str(ROOT / "configs/fcgs/e093.yaml"),
                        ["seed=0", "memory=R", f"arms={','.join([*FORMS, FULL])}", f"rows_dir={work / 'rows'}", "rows=4096", "steps=24", f"train_scenes={TRAIN}", "buffer_scenes=2",
                         "refresh_every=5", "log_every=4", "curve_every=12", "save_every=10", "curve_scenes=1", "dev_scenes=1", *sys.argv[4:]])
    t0 = time.time()
    CT.make_rows({**cfg, "split": "train", "scenes": TRAIN})
    CT.make_rows({**cfg, "split": "dev", "scenes": 1})
    print(f"row files at lambda {cfg['lam']}: {time.time() - t0:.0f} s, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
    out = work / "head"
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = str(out / "checkpoint.pt")
    if not (out / F.COORDINATES).exists():
        r = CT.train({**cfg, "data.model_path": str(out)})
        for line in (out / "metrics.jsonl").read_text().splitlines():
            if "test_dev_saving" in line:
                print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in json.loads(line).items()}, flush=True)
        print(f"trained: {time.time() - t0:.0f} s, peak {r['peak_gib']} GiB", flush=True)
        made = F.make_coordinates({**cfg, "arms": ",".join(FORMS), "checkpoint": checkpoint, "rows_dir": str(work / "rows" / "seed0"), "slopes": 0, "damping": 0.03, "coordinate_files": 4,
                                   "data.model_path": str(out)})
        white = torch.load(out / F.COORDINATES, map_location="cpu", weights_only=True)
        finite = all(torch.isfinite(t).all() for per in white.values() for layers in per.values() for t in tensors(layers))
        print("coordinates from", made["rows"], "rows; all finite:", finite, f"; {time.time() - t0:.0f} s", flush=True)
    F.install()
    F.READ = cut
    arms = [w.replace("{head}", form) for k, w in ways.items() if not asked or k in asked.split(",")] if form != FULL else [FULL]
    folder = work / f"scenes_{form.replace('+', '_')}_{asked.replace(',', '_') or 'all'}"
    folder.mkdir(exist_ok=True)
    rec = CT.scenes({**cfg, "data.model_path": str(folder), "scene_set": "dev", "limit": 1, "checkpoint": checkpoint, "arms": ",".join(arms), "coded": ",".join(["R", *arms]), "share": 0})
    (sid, s), = rec["scenes"].items()
    print(sid[:12], f"measured in {s['seconds']} s, peak {s['peak_gib']} GiB", flush=True)
    fm = sum(s[x]["ideal"]["FM"] for x in CT.STREAMS)
    for a in ["R", *arms]:
        ideal, coded = [s[x]["ideal"][a] for x in CT.STREAMS], [s[x]["coded"][a] for x in CT.STREAMS]
        print(f"{a[:110]:112s} {100 * (1 - sum(ideal) / fm):+7.3f} points of FM; coded over ideal", " ".join(f"{c / i:.4f}" for c, i in zip(coded, ideal)),
              "; finite", all(math.isfinite(v) and v > 0 for v in ideal + coded), flush=True)
    print(f"done, {time.time() - t0:.0f} s", flush=True)


def tensors(v):
    """All tensors in a nest of dicts, lists and tuples."""
    if isinstance(v, torch.Tensor):
        yield v
    elif isinstance(v, dict):
        for x in v.values():
            yield from tensors(x)
    elif isinstance(v, (list, tuple)):
        for x in v:
            yield from tensors(x)


if __name__ == "__main__":
    main()
