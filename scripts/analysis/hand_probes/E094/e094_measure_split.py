"""Where the time of a scene's measurement goes (gsclab.fcgs_final mode=scenes, as E093 and E094 run it): one scene with FM, the final head as it was trained and the head that goes on learning, on
a card that does nothing else, every kind of work timed with a wait for the card at both of its ends (so the sum is a little longer than the run without). Only the time is read here.

    e094_measure_split.py <out.json> [scene, default dev's smallest; `a+b`: both, and only b's time counts] [arms: still | learning | both] [fused: as gsclab.fcgs_fused does it]
"""
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
import yaml  # noqa: E402

from gsclab import fcgs_coded_sizes, fcgs_error_train as ET, fcgs_final, fcgs_head_learning as HL, fcgs_passes, fcgs_replay  # noqa: E402
from gsclab import fcgs_scene_errors as SE  # noqa: E402
from gsclab.fcgs_train import scene_id  # noqa: E402

out, scene, which, fused = sys.argv[1], (sys.argv[2:] or ["23a1c8101358"])[0], (sys.argv[3:] or ["both"])[0], sys.argv[4:] == ["fused"]
if fused:
    from gsclab import fcgs_fused  # noqa: E402
spent, calls, stack = {}, {}, []


def enter(key: str) -> None:
    torch.cuda.synchronize()
    now = time.perf_counter()
    if stack:
        spent[stack[-1][0]] = spent.get(stack[-1][0], 0.0) + now - stack[-1][1]
    stack.append([key, now])


def leave() -> None:
    torch.cuda.synchronize()
    now = time.perf_counter()
    key, since = stack.pop()
    spent[key], calls[key] = spent.get(key, 0.0) + now - since, calls.get(key, 0) + 1
    if stack:
        stack[-1][1] = now


def timed(owner, name: str, key) -> None:
    fn = getattr(owner, name)

    def run(*a, **k):
        enter(key if isinstance(key, str) else key(*a, **k))
        try:
            return fn(*a, **k)
        finally:
            leave()

    setattr(owner, name, run)


def pieces(*a, **k):
    it = searched(*a, **k)
    while True:
        enter("waiting for the search")
        try:
            got = next(it, None)
        finally:
            leave()
        if got is None:
            return
        yield got


searched, ET.searched = ET.searched, pieces
learns = lambda r: "learning" if hasattr(r, "follow") else "still"                               # noqa: E731
timed(SE.Stream, "rows", "FM: grids")
timed(SE.T, "base_components", "FM: networks")
timed(SE, "features", "the memory's features")
timed(SE, "told", "the cues")
timed(SE, "group_bits", "FM: bits")
timed(SE, "group_intervals", "coder: FM's intervals")
timed(SE.BlockFiles, "add", "coder: the heads' files, under the memory's mixture")
timed(SE.BlockFiles, "write", "coder: the heads' files, whole numbers")
timed(fcgs_coded_sizes.Sizes, "flush", "coder: FCGS's arithmetic coder")
timed(fcgs_passes.Answers, "_show", "heads: features into the graphs' tensors")
timed(fcgs_passes.Answers, "_replay", lambda self, reader, shown: f"heads: {learns(reader)}'s pass")
timed(fcgs_replay.ReplayingReader, "follow", "learning: steps")
timed(SE, "positions", "the memory's positions")
timed(SE, "cue_makers", "the cues' makers")
timed(SE.lean, "prepared", "FCGS's transform and symbols")
for key in ("bank_view", "earlier_record"):
    timed(SE, key, "the scene's bank")

names, plys_of, parts_of = scene.split("+"), fcgs_final.plys_of, fcgs_final.parts_of


def last_one(ply, *a, **k):
    """gsclab.fcgs_final.parts_of; every clock starts again at the last scene (what is compiled or loaded once is done by then)."""
    global begin
    if scene_id(ply).startswith(names[-1]):
        torch.cuda.synchronize()
        begin = time.perf_counter()
        spent.clear(), calls.clear()
        for level in stack:
            level[1] = begin
    return parts_of(ply, *a, **k)


fcgs_final.plys_of = lambda name: [p for n in names for p in plys_of(name) if scene_id(p).startswith(n)]
fcgs_final.parts_of = last_one
ways = yaml.safe_load((ROOT / "configs/fcgs/e093_scenes.yaml").read_text())["runs"]
arms = ",".join(ways[k].format(head="VPADKGL.att+AT") for k in (("still", "learning") if which == "both" else (which,)))
folder = Path(out).with_suffix("")
begin = time.perf_counter()
enter("the rest")
(fcgs_fused if fused else fcgs_final).main([str(ROOT / "configs/fcgs/e093.yaml"), f"data.model_path={folder}", "mode=scenes", "scene_set=dev", "seed=0", "lam=0.0004", "memory=R", f"arms={arms}",
                                            f"coded=R,{arms}", "share=0", f"checkpoint={ROOT}/outputs/E093/head/seed0/checkpoint.pt"])
leave()
total = time.perf_counter() - begin
rec = next(r for k, r in json.loads((folder / "results.json").read_text())["fcgs"]["scenes"].items() if k.startswith(names[-1]))
Path(out).write_text(json.dumps({"scene": names[-1], "fused": fused, "arms": arms, "gaussians": rec["gaussians"], "seconds": rec["seconds"], "total": total, "spent": spent, "calls": calls}, indent=1))
print(f"{names[-1]}: {rec['gaussians']:,} Gaussians, {rec['seconds']} s ({rec['seconds'] / rec['gaussians'] * 1e6:.0f} s a million), {total:.0f} s in all")
for key, s in sorted(spent.items(), key=lambda kv: -kv[1]):
    print(f"  {s:7.1f} s  {100 * s / sum(spent.values()):5.1f} %  {calls.get(key, 0):6d} x {1e3 * s / max(1, calls.get(key, 0)):8.2f} ms  {key}")
