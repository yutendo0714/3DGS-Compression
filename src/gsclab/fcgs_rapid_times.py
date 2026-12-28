"""How long the rapid codec (gsclab.fcgs_rapid) takes to write a scene and to read it back (docs/experiments/E101_fcgs_rapid.md): the clock, the scenes, the rounds and the checks of
gsclab.fcgs_times, on a card that does nothing else.

The ledger of a file gives the lanes' one stream by what stands in it (the mask, the hyperpriors, fea, feq, geo: their codes' lengths, rounded to bytes), and as `lanes` what is left of it: the 512
last states and the rounding. After the rounds of the smallest scene comes one more in which the card is waited for around each kind of work (`Split`): its shares say where the time goes, its total
is no time of the codec.

    python -m gsclab.launch --exp E101 --name times/rapid --module gsclab.fcgs_rapid_times --config configs/fcgs/e101.yaml --output outputs/E101/times/rapid --no-ledger --job-type time
"""
from __future__ import annotations

import time

import torch

from . import fcgs_codec as C
from . import fcgs_rapid as RA
from . import fcgs_times as T

PLACES = ((RA.Finder, "__init__", "search"), (RA.Finder, "ids", "search"), (RA, "around", "surroundings"), (RA.LiveGrids, "build", "grids"), (C, "_contexts", "grids"), (RA.Asked, "show", "candidates"),
          (RA.Pass, "run", "passes"), (RA, "side_tables", "sides"), (RA.Reading, "block", "sides"), (RA.Writing, "block", "sides"), (RA.Rapid, "colours", "colours"), (C, "encode_positions", "positions"),
          (C, "decode_positions", "positions"), (RA.Writing, "file", "writer"), (RA.Writing, "filed", "writer"), (RA.Writing, "bytes", "writer"))


class Rapid(T.Quick):
    """(A kind of T.Quick for T.run, which then runs the split round too.)"""

    def __init__(self, cfg: dict):
        asked = cfg["arms"][cfg["way"]]
        asked = asked if isinstance(asked, dict) else {"arm": asked, "checkpoint": cfg["checkpoint"]}
        self.arm = RA.load(str(asked["arm"]), str(asked["checkpoint"]))
        self.arm.identity()                                             # (a hash over all weights, kept)

    def write(self, parts: list) -> tuple:
        data, info = RA.encode_scene(self.arm, parts)
        ledger = RA.unpack(data)["ledger"]
        main, share = ledger.pop("main"), {k: round(v) for k, v in info["share"].items()}
        return data, len(data), info["digests"], {"ledger": {**ledger, **share, "lanes": main - sum(share.values())}, "steps": T.added(info["seconds"])}

    def read(self, data: bytes) -> tuple:
        xyz, fea, info = RA.decode_scene(self.arm, data)
        return xyz, fea, info["digests"], {"steps": T.added(info["seconds"])}


class Split:
    """Seconds by kind of work, the card waited for before and after every piece; pieces that call others count alone. (G-PCC's decoder runs in threads beside the rest: `positions` is what it
    worked, in part while the card did something else; `rest` is what no piece took, less that.)"""

    def __init__(self, way=None, places=PLACES):
        self.places, self.seconds, self.inside, self.undo = places, {}, False, []

    def __enter__(self):
        for owner, name, kind in self.places:
            self.undo.append((owner, name, vars(owner)[name]))
            setattr(owner, name, self._wrap(getattr(owner, name), kind))
        return self

    def _wrap(self, work, kind: str):
        def counted(*a, **k):
            if kind == "positions":                                     # (the processor's alone, in threads of its own)
                t0 = time.time()
                out = work(*a, **k)
                self.seconds[kind] = self.seconds.get(kind, 0.0) + time.time() - t0
                return out
            if self.inside:
                return work(*a, **k)
            self.inside = True
            torch.cuda.synchronize()
            t0 = time.time()
            try:
                return work(*a, **k)
            finally:
                torch.cuda.synchronize()
                self.seconds[kind] = self.seconds.get(kind, 0.0) + time.time() - t0
                self.inside = False
        return counted

    def __exit__(self, *_) -> None:
        for owner, name, work in reversed(self.undo):
            setattr(owner, name, work)
        self.undo = []

    def of(self, whole: float) -> dict:
        """{kind: seconds} of a call that took `whole` seconds."""
        got, self.seconds = self.seconds, {}
        return {**{k: round(v, 3) for k, v in got.items()}, "rest": round(whole - sum(got.values()), 3)}


def main(argv=None) -> int:
    T.way_of, T.Split = Rapid, Split
    return T.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
