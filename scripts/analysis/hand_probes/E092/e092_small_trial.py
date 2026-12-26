"""E092's code from the row files to the measurement on scenes cut small (parts of 40,000 Gaussians, at most three a scene; not an
experiment, no criterion): the row files of a memory (S; M's as E091 makes them) of a few training scenes and one dev scene, the
training of four arms, the same training stopped after a save and resumed (the readers, the records and dev's bits must be
equal), the dev scene's bits with the coder's. The checkpoint serves the codec's round trip (e092_codec_roundtrip.py). With colours=true
and rows_from=<rows of an earlier trial of M> the row files are also made from those (fcgs_combined_train.with_colours) and compared.

Usage (PYTHONPATH src): python e092_small_trial.py cap_gb work_dir [memory [arms [key=value of the config ...]]]
"""
import json
import sys
import time
from pathlib import Path

import torch

from gsclab import fcgs_bridge as fb
from gsclab import fcgs_combined_train as CT
from gsclab import fcgs_error_train as ET
from gsclab import fcgs_memory_train as T
from gsclab import fcgs_scene_errors as SE

STEP, PARTS, TRAIN = 40_000, 3, 4
ARMS = "E.net,EPA.net,VP.att,EA.const"


def cut(ply, device="cpu"):
    xyz, fea = fb.read_gaussians_cpu(ply)
    n = min(PARTS * STEP, xyz.shape[0])
    return xyz[:n].clone(), fea[:n].clone(), -(-n // STEP)


def trained(work: Path, run) -> tuple:
    """Four arms trained; the same training stopped after a save and resumed; what both left compared."""
    whole = run("whole")

    class Cut(ET.RowBuffer):                                            # the machine stops in step 17: the last save is step 10's
        taken = 0

        def next(self):
            Cut.taken += 1
            if Cut.taken == 17:
                self.close()
                raise KeyboardInterrupt
            return super().next()

    buffer, ET.RowBuffer = ET.RowBuffer, Cut
    try:
        run("cut")
    except KeyboardInterrupt:
        pass
    ET.RowBuffer = buffer
    again = run("cut")
    equal = all(torch.equal(v, again[2][a][s][k]) for a, per in whole[2].items() for s, st in per.items() for k, v in st.items())
    print("resumed after step", again[0]["earlier_attempt"]["resumed_after_step"], "- readers equal:", equal, "records equal:", whole[1] == again[1],
          "dev's bits equal:", whole[0]["dev_rows"] == again[0]["dev_rows"], f"; peak {whole[0]['peak_gib']} GiB", flush=True)
    for line in whole[1]:
        if any(k.startswith("test_dev_saving") for k in line):
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in line.items()}, flush=True)
    return whole


def main() -> None:
    cap, work, memory = float(sys.argv[1]), Path(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "S"
    arms = sys.argv[4] if len(sys.argv) > 4 else ARMS
    torch.cuda.set_per_process_memory_fraction(cap / 23.99)
    fb.STEP, CT.parts_of, SE.parts_of, ET.parts_of = STEP, cut, cut, cut
    cfg = T.load_config("/workspace/3DGS-Compression/configs/fcgs/e091.yaml",
                        [f"memory={memory}", "seed=0", f"arms={arms}", f"rows_dir={work / 'rows'}", "rows=4096", "steps=24", "batch=1024", f"train_scenes={TRAIN}",
                         "buffer_scenes=2", "refresh_every=5", "log_every=4", "curve_every=12", "save_every=10", "curve_scenes=1", "dev_scenes=1", *sys.argv[5:]])
    before = cfg.pop("rows_from", None)
    make = ET.make_rows if memory == "M" and not cfg.get("colours") else CT.make_rows
    t0 = time.time()
    make({**cfg, "split": "train", "scenes": TRAIN})
    make({**cfg, "split": "dev", "scenes": 1})
    if before:                                                          # E091's files with the colours added against files made at once
        for split, scenes in (("train", TRAIN), ("dev", 1)):
            make({**cfg, "split": split, "scenes": scenes, "rows_dir": str(work / "added"), "rows_from": before})
        for f in sorted((work / "rows").rglob("*.pt")):
            a, b, c = (torch.load(d / f.relative_to(work / "rows"), weights_only=True, map_location="cpu") for d in (work / "rows", work / "added", Path(before)))
            same = [all(torch.equal(v, y[s]["f"][k]) for s in a for k, v in a[s]["f"].items() if k in y[s]["f"]) and all(torch.equal(a[s]["x"], y[s]["x"]) for s in a)
                    for y in (b, c)]
            print(f.name[:12], "made at once = colours added:", same[0] and a["geo"]["f"].keys() == b["geo"]["f"].keys(), "; = the earlier file:", same[1],
                  "; new keys:", sorted(a["geo"]["f"].keys() - c["geo"]["f"].keys()), flush=True)
    print(f"row files: {time.time() - t0:.0f} s, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)

    def run(name: str) -> tuple:
        out = work / name
        out.mkdir(parents=True, exist_ok=True)
        r = CT.train({**cfg, "data.model_path": str(out)})
        records = [{k: v for k, v in json.loads(line).items() if k != "seconds"} for line in (out / "metrics.jsonl").read_text().splitlines()]
        return r, records, torch.load(out / "checkpoint.pt", weights_only=False, map_location="cpu")["readers"]

    if (work / "whole" / "dev_rows.json").exists():                      # the training passed before: the measurement only
        whole = [json.loads((work / "whole" / "dev_rows.json").read_text())]
        print("the training's part passed before", flush=True)
    else:
        whole = trained(work, run)
        (work / "whole" / "dev_rows.json").write_text(json.dumps({"dev_rows": whole[0]["dev_rows"]}))
    (work / "scenes").mkdir(exist_ok=True)
    rec = CT.scenes({**cfg, "data.model_path": str(work / "scenes"), "scene_set": "dev", "limit": 1, "checkpoint": str(work / "whole" / "checkpoint.pt"),
                     "coded": f"{memory},{arms}"})
    (sid, r), = rec["scenes"].items()
    print(sid[:12], f"measured in {r['seconds']} s, peak {r['peak_gib']} GiB", flush=True)
    for s in CT.STREAMS:
        print(sid[:12], s, "coded over ideal:", {a: round(v / r[s]["ideal"][a], 4) for a, v in r[s]["coded"].items()}, flush=True)
    fm = sum(r[s]["ideal"]["FM"] for s in CT.STREAMS)                   # the whole scene against its drawn rows
    for a in arms.split(","):
        drawn = {k: sum(ET.main_bits(p, k) for p in whole[0]["dev_rows"][sid]) for k in ("FM", "M", a)}
        print(a, "less than the memory, points of FM's: every row", round(100 * sum(r[s]["ideal"][memory] - r[s]["ideal"][a] for s in CT.STREAMS) / fm, 3),
              "the drawn rows", round(100 * (drawn["M"] - drawn[a]) / drawn["FM"], 3), flush=True)
    print(f"done, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
