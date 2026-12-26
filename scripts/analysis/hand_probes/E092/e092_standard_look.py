"""E091's hand probe 17: a head trained on DL3DV's scenes, asked on scenes of another kind. The three standard scenes that the plan leaves for development
(counter, kitchen, bonsai: the public 30,000-step models of 3DGS), every row in the decoder's order (gsclab.fcgs_scene_errors.scene_record): the main bits under FM,
E084's M and the head. Nothing is trained; the ten other standard scenes are not touched (they are for the last evaluation).

Usage (PYTHONPATH src): python e092_standard_look.py cap_gb checkpoint arm out.json [scenes]"""
import json
import sys
from pathlib import Path

import torch

from gsclab import fcgs_combined_train as CT
from gsclab import fcgs_scene_errors as SE
from gsclab.fcgs_error_memory import STREAMS
from gsclab.fcgs_passes import Answers
from gsclab.standard_scenes import model_ply

cap, checkpoint, arm, out = float(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
allowed = ("counter", "kitchen", "bonsai")
scenes = sys.argv[5].split(",") if len(sys.argv) > 5 else list(allowed)
assert set(scenes) <= set(allowed), scenes
torch.cuda.set_per_process_memory_fraction(cap / 23.99)
got = json.loads(out.read_text()) if out.exists() else {}


def points(rec: dict, name: str, over: str, streams=STREAMS) -> float:
    """What `name` takes off the ideal bits of `over`, in % of them."""
    return 100 * (1 - sum(rec[s]["ideal"][name] for s in streams) / sum(rec[s]["ideal"][over] for s in streams))


readers, cfg = CT.load_readers(checkpoint, [arm])
seed = int(cfg["seed"])
for memory in ("M", cfg["memory"]):
    todo = [s for s in scenes if memory not in got.get(s, {})]
    if not todo:
        continue
    model, extras, heads = CT.frozen(memory, seed, cfg)
    mine = readers if memory == cfg["memory"] else {}
    answers = Answers(bool(mine))
    for scene in todo:
        rec = SE.scene_record(model, extras, heads, mine, model_ply(scene), [memory, *mine], memory, CT.file_rows_of(cfg) if mine else SE.ET.PIECE, answers=answers)
        got.setdefault(scene, {})[memory] = rec
        out.write_text(json.dumps(got, indent=1))
        print(f"{scene} {memory}: {rec['gaussians']} Gaussians, {rec['parts']} parts, {rec['seconds']} s, peak {rec['peak_gib']} GiB", flush=True)
    del model, extras, heads, answers
    torch.cuda.empty_cache()
for scene in scenes:
    r, m = got[scene][cfg["memory"]], got[scene]["M"]
    for s in STREAMS:
        assert abs(r[s]["ideal"]["FM"] / m[s]["ideal"]["FM"] - 1) < 1e-4, (scene, s, "FM's bits differ between the two runs")
    bits = {s: r[s]["ideal"]["FM"] / r["gaussians"] for s in STREAMS}
    print(f"{scene}: FM {sum(bits.values()):.2f} bits a Gaussian ({', '.join(f'{s} {v:.2f}' for s, v in bits.items())}); less than FM: M {points(m, 'M', 'FM'):+.3f} %, "
          f"{arm} {points(r, arm, 'FM'):+.3f} % (" + ", ".join(f"{s} {points(r, arm, 'FM', [s]):+.2f}" for s in STREAMS) + ")", flush=True)
means = [sum(points(got[s][k], a, "FM") for s in scenes) / len(scenes) for k, a in (("M", "M"), (cfg["memory"], arm))]
print(f"mean of {len(scenes)} scenes: M {means[0]:+.3f} %, {arm} {means[1]:+.3f} %")
