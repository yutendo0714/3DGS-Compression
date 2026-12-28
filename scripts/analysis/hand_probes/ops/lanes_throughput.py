"""How much of a scene's measurement the card does in an hour when 1, 2, 4 ... of them run side by side (gsclab.fcgs_final mode=scenes as E093 and E094 run it: the final head as it was trained and
the one that goes on learning, on dev's smallest scene): do the lanes get more out of the card, or do they only slow each other? On a card that nobody else uses. Only the time is read here.

    lanes_throughput.py <out.json> [counts, default 1,2,4] [scene, default dev's smallest]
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
scene = (sys.argv[3:] or ["23a1c8101358"])[0]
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
env, found = environment(), {"scene": scene, "arms": arms, "counts": {}}
folder = out.with_suffix("")
folder.mkdir(parents=True, exist_ok=True)
for n in counts:
    before = float(subprocess.run([sys.executable, "-c", SPEED], env=env, capture_output=True, text=True, check=True).stdout)
    begin, jobs = time.time(), []
    for i in range(n):
        place = folder / f"{n}_{i}"
        jobs.append(subprocess.Popen([sys.executable, "-W", "ignore", "-m", "gsclab.fcgs_final", str(ROOT / "configs/fcgs/e093.yaml"), f"data.model_path={place}", "mode=scenes", "scene_set=dev",
                                      f"scene={scene}", "seed=0", "lam=0.0004", "memory=R", f"arms={arms}", f"coded=R,{arms}", "share=0",
                                      f"checkpoint={ROOT}/outputs/E093/head/seed0/checkpoint.pt"], env=env, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=open(f"{place}.log", "w"), stderr=subprocess.STDOUT))
    codes = [j.wait() for j in jobs]
    whole = time.time() - begin
    recs = [next(iter(json.loads((folder / f"{n}_{i}" / "results.json").read_text())["fcgs"]["scenes"].values())) for i in range(n)] if not any(codes) else []
    rate = sum(r["gaussians"] / r["seconds"] for r in recs)             # Gaussians a second, all lanes together (they begin within seconds of each other)
    found["counts"][n] = {"exit": codes, "seconds": [r["seconds"] for r in recs], "whole": whole, "speed_before": before, "gaussians_per_second": rate}
    out.write_text(json.dumps(found, indent=1))
    print(f"{n} side by side: {[r['seconds'] for r in recs]} s a scene ({whole:.0f} s with the start), together {rate:,.0f} Gaussians a second; the card before it {before} TFLOP/s; exit {codes}", flush=True)
raise SystemExit(any(any(c["exit"]) for c in found["counts"].values()))
