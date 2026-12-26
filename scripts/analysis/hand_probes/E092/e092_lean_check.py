"""gsclab.fcgs_lean (a part prepared and read with its latents on the CPU) against what the code before it gave; not an experiment, no criterion.
1. every tensor of fcgs_entropy.prepare on the first 400,000 rows of real parts;
2. the small trial of memory R (outputs/E092/_small/reach: parts cut to 40,000 rows, made before the change): its row files and its whole-scene
   measurement made again;
3. E091's row files of whole dev scenes (memory M, made before the change), made again: every tensor, and the peak at full size;
4. where the time of memory R's row files goes: whole training scenes under cProfile;
5. the row files of R and M from one pass (memory=R,M) on the small trial's scenes: R's are those of 2, M's those made alone.

Usage (PYTHONPATH src): python e092_lean_check.py cap_gb work_dir scenes [steps of the above, e.g. 13]
"""
import cProfile
import json
import pstats
import shutil
import sys
import time
from pathlib import Path

import torch

import e092_small_trial as small
from gsclab import fcgs_bridge as fb
from gsclab import fcgs_combined_train as CT
from gsclab import fcgs_error_train as ET
from gsclab import fcgs_lean as lean
from gsclab import fcgs_memory_train as T
from gsclab import fcgs_scene_errors as SE
from gsclab.fcgs_entropy import prepare
from gsclab.fcgs_train import scene_id, splits

ROOT = Path("/workspace/3DGS-Compression")


def unlike(a, b, at="") -> list[str]:
    """Where two files' contents differ."""
    if isinstance(a, dict):
        keys = [f"{at}/{k}: in one only" for k in a.keys() ^ b.keys()]
        return keys + [d for k in a.keys() & b.keys() for d in unlike(a[k], b[k], f"{at}/{k}")]
    if torch.is_tensor(a):
        return [] if a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.cpu(), b.cpu()) else [f"{at}: tensors differ"]
    return [] if a == b else [f"{at}: {a} and {b}"]


def peak() -> str:
    got = torch.cuda.max_memory_allocated() / 2 ** 30
    torch.cuda.reset_peak_memory_stats()
    return f"peak {got:.2f} GiB"


def files(old: Path, new: Path) -> list[str]:
    out = []
    for f in sorted(new.rglob("*.pt")):
        a, b = (torch.load(d / f.relative_to(new), weights_only=True, map_location="cpu") for d in (old, new))
        out += [f"{f.name[:12]}{d}" for d in unlike(a, b)]
        print(f"  {f.relative_to(new).parent}/{f.name[:12]}{f.name[-5:-3]}: {'equal' if not unlike(a, b) else unlike(a, b)[:3]}", flush=True)
    return out


def main() -> None:
    cap, work, scenes, which = float(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else "1234"
    torch.cuda.set_per_process_memory_fraction(cap / 23.99)
    shutil.rmtree(work, ignore_errors=True)                             # (this check's own folder)
    dev, bad, t0 = splits()["dev"], [], time.time()
    if "1" in which:
        model = CT.frozen("R", 0, {"file_rows": 8192, "memory": "R"})[0]
        for ply in dev[: scenes]:
            xyz, fea = fb.read_gaussians_cpu(ply)
            xyz, fea = xyz[:400_000].clone(), fea[:400_000].clone()
            peak()
            old = {k: v.cpu() if torch.is_tensor(v) else v for k, v in prepare(model, xyz.cuda(), fea.cuda()).items()}
            torch.cuda.empty_cache()
            before = peak()
            new = lean.prepared(model, xyz, fea)
            diff = unlike(old, {k: v.cpu() if torch.is_tensor(v) else v for k, v in new.items()})
            bad += diff
            print(f"1. {scene_id(ply)[:12]}: {old['n']} rows, {len(old['lat_q'])} of fea: {'equal' if not diff else diff[:4]}; {before} -> {peak()}, {time.time() - t0:.0f} s", flush=True)
            del old, new
            torch.cuda.empty_cache()
        del model
    if "2" in which:
        whole = fb.STEP, CT.parts_of, SE.parts_of, ET.parts_of
        fb.STEP, CT.parts_of, SE.parts_of, ET.parts_of = small.STEP, small.cut, small.cut, small.cut
        before = ROOT / "outputs" / "E092" / "_small" / "reach"
        cfg = torch.load(before / "whole" / "checkpoint.pt", weights_only=False, map_location="cpu")["cfg"]
        for split, count in (("train", small.TRAIN), ("dev", 1)):
            CT.make_rows({**cfg, "split": split, "scenes": count, "rows_dir": str(work / "small")})
        bad += files(before / "rows", work / "small")
        print("2. row files", peak(), f"{time.time() - t0:.0f} s", flush=True)
        (work / "scenes").mkdir(parents=True)
        rec = CT.scenes({**cfg, "data.model_path": str(work / "scenes"), "scene_set": "dev", "limit": 1, "checkpoint": str(before / "whole" / "checkpoint.pt"),
                         "coded": f"R,{cfg['arms']}"})["scenes"]
        old = {d["scene"]: d["record"] for d in map(json.loads, (before / "scenes" / "scenes.jsonl").read_text().splitlines())}
        (sid, r), = rec.items()
        kept = old[sid]
        diff = [d for s in CT.STREAMS for d in unlike(kept[s], r[s], s)]
        off = max((abs(kept[s][k][a] / r[s][k][a] - 1) for s in CT.STREAMS for k in ("ideal", "coded") for a in r[s][k]), default=0)
        print(f"2. whole scene {sid[:12]}: {'equal' if not diff else diff[:4]}, largest relative difference {off:.1e}; peak {r['peak_gib']} GiB, {r['seconds']} s", flush=True)
        bad += diff
        fb.STEP, CT.parts_of, SE.parts_of, ET.parts_of = whole
    if "3" in which:
        cfg = T.load_config(str(ROOT / "configs" / "fcgs" / "e091.yaml"), ["memory=M", "seed=0", f"rows_dir={work / 'rows'}", "split=dev", f"scenes={scenes}"])
        for k in ("give_way", "rows_from", "bare", "colours"):
            cfg.pop(k, None)
        peak()
        CT.make_rows(cfg)
        print("3. row files", peak(), f"{time.time() - t0:.0f} s", flush=True)
        bad += files(ROOT / "outputs" / "E091" / "rows", work / "rows")
    if "4" in which:
        cfg = T.load_config(str(ROOT / "configs" / "fcgs" / "e091.yaml"),
                            ["memory=R", "seed=0", f"rows_dir={work / 'reach'}", "split=train", f"scenes={scenes}", "bare=true", "colours=true", "file_rows=8192"])
        cfg.pop("give_way", None)
        run = cProfile.Profile()
        run.runcall(CT.make_rows, cfg)
        print("4. R's row files", peak(), f"{time.time() - t0:.0f} s", flush=True)
        pstats.Stats(run).sort_stats("cumulative").print_stats(45)
        pstats.Stats(run).sort_stats("tottime").print_stats(30)
    if "5" in which:
        whole = fb.STEP, CT.parts_of, SE.parts_of, ET.parts_of
        fb.STEP, CT.parts_of, SE.parts_of, ET.parts_of = small.STEP, small.cut, small.cut, small.cut
        before = ROOT / "outputs" / "E092" / "_small" / "reach"
        cfg = torch.load(before / "whole" / "checkpoint.pt", weights_only=False, map_location="cpu")["cfg"]
        for split, count in (("train", small.TRAIN), ("dev", 1)):
            for memory, folder in (("R,M", "both"), ("M", "alone")):
                CT.make_rows({**cfg, "split": split, "scenes": count, "memory": memory, "rows_dir": str(work / folder)})
        bad += files(before / "rows", work / "both" / "R")
        bad += files(work / "alone", work / "both" / "M")
        print("5. row files of both", peak(), f"{time.time() - t0:.0f} s", flush=True)
        fb.STEP, CT.parts_of, SE.parts_of, ET.parts_of = whole
    print("all equal" if not bad else f"{len(bad)} differences: {bad[:8]}", f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
