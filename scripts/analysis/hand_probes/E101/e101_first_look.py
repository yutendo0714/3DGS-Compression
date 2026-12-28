"""The rapid codec (gsclab.fcgs_rapid) on a scene of the official test or a cut of it: whether what is read is what was written (and what FCGS's own preparation gives), the file's bytes by
section, the seconds of writing and of reading, and where they go (the card is waited for around each kind of work in one more round, whose total is not a time of the codec).

    .venv/bin/python scripts/analysis/hand_probes/E101/e101_first_look.py <scene id's beginning> [--set official] [--rows n] [--parts n] [--rounds 2] [--plain] [--learn] [--arm FM|F0] [--out x.json]
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

ARM, CHECKPOINT = "E092:R.VPADKGL.att+AT", ROOT / "outputs/E093/head/seed0/checkpoint.pt"
FM = ROOT / "outputs/E069/lmb0.0004/FM_seed0_80k/checkpoint.pt"
LEARN = "@head=1e-3+fm=1e-4+const=10+decay=300+ramp=64+mean=1+white=1+thin=262144+geo:thin=524288"


class Split:
    """Seconds by kind of work; pieces that call others count alone."""

    def __init__(self, torch, places):
        self.torch, self.places, self.seconds, self.inside, self.undo = torch, places, {}, False, []

    def __enter__(self):
        for owner, name, kind in self.places:
            work = getattr(owner, name)
            self.undo.append((owner, name, work, name in vars(owner)))
            setattr(owner, name, self._wrap(work, kind))
        return self

    def _wrap(self, work, kind):
        def counted(*a, **k):
            if self.inside:
                return work(*a, **k)
            self.inside = True
            self.torch.cuda.synchronize()
            t0 = time.time()
            try:
                return work(*a, **k)
            finally:
                self.torch.cuda.synchronize()
                self.seconds[kind] = self.seconds.get(kind, 0.0) + time.time() - t0
                self.inside = False
        return counted

    def __exit__(self, *_):
        for owner, name, work, own in reversed(self.undo):
            setattr(owner, name, work) if own else delattr(owner, name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--set", default="official")
    ap.add_argument("--rows", type=int)
    ap.add_argument("--parts", type=int)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--plain", action="store_true")
    ap.add_argument("--learn", action="store_true", help="the head goes on learning (E098's `learning`)")
    ap.add_argument("--arm", choices=("FM", "F0"), help="no head: FM's mixture alone, or that of FCGS's released networks")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    import os

    import torch

    from gsclab import fcgs_codec as C
    from gsclab import fcgs_rapid as RA
    from gsclab.fcgs_combined_train import plys_of
    from gsclab.fcgs_train import scene_id

    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    ply = next(p for p in plys_of(a.set) if scene_id(p).startswith(a.scene))
    parts = C.scene_parts(ply, a.rows)[: a.parts]
    n, t0 = sum(len(x) for x, _ in parts), time.time()
    arm = RA.load(a.arm, str(FM) if a.arm == "FM" else None, not a.plain, 4e-4) if a.arm else RA.load(ARM + (LEARN if a.learn else ""), str(CHECKPOINT), not a.plain)
    arm.identity()
    print(f"{scene_id(ply)[:12]}: {n} Gaussians in {len(parts)} parts; networks loaded in {time.time() - t0:.1f} s", flush=True)
    out = {"scene": scene_id(ply), "gaussians": n, "rounds": []}

    def one() -> dict:
        got = {}
        torch.cuda.synchronize()
        t = time.time()
        data, info = RA.encode_scene(arm, parts)
        got["encode"] = round(time.time() - t, 3)
        for k, d in enumerate(info["digests"]):
            wrong = [key for key in d["fcgs"] if d["fcgs"][key] != d["decoder"][key]]
            assert not wrong, ("the writer's own copy is not FCGS's", k, wrong)
        torch.cuda.synchronize()
        t = time.time()
        xyz, fea, back = RA.decode_scene(arm, data)
        got["decode"] = round(time.time() - t, 3)
        got.update(bytes=len(data), ledger=RA.unpack(data)["ledger"], share={k: round(v) for k, v in info["share"].items()}, seconds={"encode": info["seconds"], "decode": back["seconds"]},
                   exact=[d["fcgs"] for d in info["digests"]] == back["digests"], peak_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), taken_gib=round(torch.cuda.max_memory_reserved() / 2 ** 30, 2))
        return got

    for r in range(a.rounds):
        out["rounds"].append(one())
        print(f"round {r + 1}: {out['rounds'][-1]}", flush=True)
    places = [(RA.Finder, "__init__", "search"), (RA.Finder, "ids", "search"), (RA, "around", "positions' lie"), (RA.LiveGrids, "build", "grids"), (C, "_contexts", "grids"), (RA.Pass, "run", "passes"),
              (RA.Asked, "show", "candidates"), (RA, "side_tables", "sides"), (RA.Reading, "block", "sides"), (RA.Rapid, "colours", "colours"), (C, "decode_positions", "G-PCC"), (C, "part_digests", "digests"),
              (C, "encode_positions", "G-PCC"), (RA.Writing, "filed", "writer"), (RA.Writing, "bytes", "writer"), (RA.Writing, "file", "writer")]
    with Split(torch, places) as split:
        got = one()
    out["split"] = {**got, "kinds": {k: round(v, 3) for k, v in split.seconds.items()}}
    print(f"split (writing and reading together): {got['encode']}, {got['decode']}: {out['split']['kinds']}", flush=True)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
