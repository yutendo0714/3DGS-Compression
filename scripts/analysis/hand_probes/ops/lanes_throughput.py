"""How much of a scene's measurement the card does in an hour when 1, 2, 4 ... of them run side by side (gsclab.fcgs_final mode=scenes as E093 and E094 run it: the final head as it was trained and
the one that goes on learning): do the lanes get more out of the card, or do they only slow each other? On a card that nobody else uses. Only the time is read here.

Every lane measures the scenes that are named, one after the other; the last one is begun by all lanes at once, and its time counts (with gsclab.fcgs_fused the first scene's holds the loading of
the compiled kernels).

    lanes_throughput.py <out.json> [counts, default 1,2,4] [scenes, default dev's two smallest: 23a1c8101358+67eedb3b82b1] [module, default fcgs_final; fcgs_fused]
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
import yaml  # noqa: E402

from gsclab.launch import quiet_wait  # noqa: E402

out = Path(sys.argv[1]).resolve()
counts = [int(n) for n in (sys.argv[2:] or ["1,2,4"])[0].split(",")]
names = (sys.argv[3:] or ["23a1c8101358+67eedb3b82b1"])[0].split("+")
module = (sys.argv[4:] or ["fcgs_final"])[0]
CAP = 4 / 24
SPEED = "from gsclab.fcgs_times import speed; print(speed())"


def environment() -> dict:
    """What gsclab.launch and the queues give such a job."""
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "GSCLAB_GPU_FRACTION": f"{CAP:.3f}", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "PYTORCH_ALLOC_CONF": "expandable_segments:True",
           "OMP_WAIT_POLICY": "PASSIVE", "MALLOC_MMAP_THRESHOLD_": "4194304", "MALLOC_TRIM_THRESHOLD_": "134217728", "MALLOC_ARENA_MAX": "4", "GSCLAB_RAM_MARGIN": "5"}
    quiet = quiet_wait("evaluation")
    return {**env, "LD_PRELOAD": " ".join(filter(None, [quiet, env.get("LD_PRELOAD", "")]))} if quiet else env


ways = yaml.safe_load((ROOT / "configs/fcgs/e093_scenes.yaml").read_text())["runs"]
arms = ",".join(ways[k].format(head="VPADKGL.att+AT") for k in ("still", "learning"))
env, found = environment(), {"scenes": names, "module": module, "arms": arms, "counts": {}}
folder = out.with_suffix("")
folder.mkdir(parents=True, exist_ok=True)
LANE = """
import sys
import time
from importlib import import_module
from pathlib import Path
module = import_module("gsclab." + sys.argv[1])            # (first: gsclab.fcgs_fused says where the kernels are kept)
from gsclab import fcgs_final
from gsclab.fcgs_train import scene_id
from gsclab.scene_store import SceneStore
names, lanes, of, has = sys.argv[2].split("+"), [Path(p) for p in sys.argv[3].split("+")], fcgs_final.plys_of, SceneStore.has
fcgs_final.plys_of = lambda name: [p for n in names for p in of(name) if scene_id(p).startswith(n)]


def together(self, ply):
    if scene_id(ply).startswith(names[-1]):                # the last scene is begun by all lanes at once (or after half an hour, whatever became of the others)
        lanes[0].touch()
        end = time.time() + 1800
        while time.time() < end and not all(p.exists() for p in lanes):
            time.sleep(0.5)
    return has(self, ply)


SceneStore.has = together
raise SystemExit(module.main(sys.argv[4:]))
"""


def records(place: Path) -> list[dict]:
    """The scenes' records, in the order in which they were measured."""
    scenes = json.loads((place / "results.json").read_text())["fcgs"]["scenes"]
    return [next(r for k, r in scenes.items() if k.startswith(n)) for n in names]


for n in counts:
    before = float(subprocess.run([sys.executable, "-c", SPEED], env=env, capture_output=True, text=True, check=True).stdout)
    begin, jobs, marks = time.time(), [], [folder / f"{n}_{i}.at_last" for i in range(n)]
    for mark in marks:
        mark.unlink(missing_ok=True)
    for i in range(n):
        place = folder / f"{n}_{i}"
        jobs.append(subprocess.Popen([sys.executable, "-W", "ignore", "-c", LANE, module, "+".join(names), "+".join(str(m) for m in [marks[i], *marks]), str(ROOT / "configs/fcgs/e093.yaml"), f"data.model_path={place}", "mode=scenes",
                                      "scene_set=dev", "seed=0", "lam=0.0004", "memory=R", f"arms={arms}", f"coded=R,{arms}", "share=0", f"checkpoint={ROOT}/outputs/E093/head/seed0/checkpoint.pt"], env=env, cwd=ROOT,
                                     stdin=subprocess.DEVNULL, stdout=open(f"{place}.log", "w"), stderr=subprocess.STDOUT))
    codes = [j.wait() for j in jobs]
    whole = time.time() - begin
    recs = [records(folder / f"{n}_{i}") for i in range(n)] if not any(codes) else []
    rate = sum(r[-1]["gaussians"] / r[-1]["seconds"] for r in recs)     # Gaussians a second in the last scene, all lanes together (they begin it at the same time)
    found["counts"][n] = {"exit": codes, "seconds": [[s["seconds"] for s in r] for r in recs], "whole": whole, "speed_before": before, "gaussians_per_second": rate}
    out.write_text(json.dumps(found, indent=1))
    print(f"{module}, {n} side by side: {[[s['seconds'] for s in r] for r in recs]} s a scene ({whole:.0f} s with the start), together {rate:,.0f} Gaussians a second in the last; the card before it "
          f"{before} TFLOP/s; exit {codes}", flush=True)
raise SystemExit(any(any(c["exit"]) for c in found["counts"].values()))
