"""A head that goes from scene to scene without being set back: files of the rapid codec whose learner begins a scene with what it has learnt on the scenes before it.

`fresh` of E093 begins every scene with weights that nothing has taught. Here the same learner, with the same rates and the same steps, begins so only once, with the first scene of a list; every later
scene it begins with the weights, the running mean and the Adam that the scene before left. Only what belongs to a scene goes with it: the decoded rows that the learner draws again (their candidates
are places in that scene's table). So the reading that is shared between scenes is made by the codec itself, and the list's n-th file says what n - 1 scenes of experience are worth.

A file can be read only by a decoder that has read the ones before it in the same order. Its header names the place in the list and a digest of what the learner knew when the scene began. Whatever the
learner knows after a scene is written beside the run (`states/<scenes>.pt`, the last two) before the scene's record is, so that a stopped run goes on where it was and gives the same files.

As gsclab.fcgs_rate_files with codec=rapid, whose settings it takes; `scene_set`: a list as there, with `:back` at its end in the opposite order.

    python -m gsclab.launch --exp E102 --name carried_seed0/encode --module gsclab.fcgs_carried --config configs/fcgs/e094_files.yaml --output <out> -- \\
        mode=encode codec=rapid arm=E092:R.VPADKGL.att+AT@head=1e-3+fm=1e-4+fresh=1+mean=1+replay=3+geo:head=3e-3 checkpoint=<c.pt> scene_set=heldout100f files=<folder>
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import torch

from . import fcgs_rate_files as F
from .fcgs_final import plys_of
from .fcgs_memory_train import load_config
from .fcgs_replay import ReplayingReader

BACK, KEPT = ":back", 2


def scenes_of(scene_set: str) -> list:
    return plys_of(scene_set.removesuffix(BACK))[::-1] if scene_set.endswith(BACK) else plys_of(scene_set)


class CarriedReader(ReplayingReader):
    """A ReplayingReader (one is turned into it: `carried`) whose scenes begin with `begun`, what it knew when `leave` was last called; None: as it was made. (The steps with which a process
    wakes CUDA's libraries end in `begin_scene` as well: they are taken back in the same way.)"""

    begun = None

    def tensors(self) -> tuple[list, list]:
        """The numbers that a step moves, and Adam's (none before the first step)."""
        return list(self.state_dict().values()), [t for state in self.opt.state.values() for t in state.values()]

    @torch.no_grad()
    def begin_scene(self, q: torch.Tensor | None = None) -> None:
        super().begin_scene(q)                                          # (nothing held, no rows to draw again, as made)
        if self.begun is None:
            return
        for here, left in zip(self.tensors(), (self.begun["weights"], self.begun["adam"])):
            assert len(here) in (0, len(left)), (len(here), len(left))                              # (a process that goes on has no Adam before its first step)
            for t, v in zip(here, left):
                t.copy_(v)
        self.taken = self.begun["taken"]                                # (how far the running mean looks back)

    @torch.no_grad()
    def leave(self) -> None:
        """The scene is over: the next one begins with what is known now."""
        assert not self.held, "a scene that is not whole"
        if not self.warmed:                                             # (no scene so far had a row for this head)
            return
        weights, adam = ([t.clone() for t in ts] for ts in self.tensors())
        self.begun = {"weights": weights, "adam": adam, "taken": self.taken}


def carried(reader: ReplayingReader) -> CarriedReader:
    assert type(reader) is ReplayingReader and not reader.apart and reader.steps == 0, getattr(reader, "way", reader)
    reader.__class__ = CarriedReader
    return reader


def digest_of(readers: dict) -> str:
    """What the learners will begin the next scene with, in short."""
    h = hashlib.sha256()
    for s, r in sorted(readers.items()):
        if r.begun is None:
            h.update(f"{s} as made".encode())
            continue
        h.update(f"{s} {r.begun['taken']}".encode())
        for t in (*r.begun["weights"], *r.begun["adam"]):
            h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


class Carrying(F.Rapid):
    """The rapid codec for a list of scenes, in this order. `folder`: where what the learners know is written after every scene."""

    def __init__(self, folder: Path, plys: list, ahead=None):
        super().__init__(ahead)
        self.folder, self.plys, self.behind, self.digest = Path(folder), list(plys), 0, None

    def load(self, arm: str, checkpoint: str | None, lam: float | None = None):
        out = super().load(arm, checkpoint, lam)
        self.take({s: p.learner.reader for s, p in out.passes.items()}, out.name)
        return out

    def take(self, readers: dict, name: str) -> None:
        self.readers, self.name = {s: carried(r) for s, r in readers.items()}, name
        self.digest = digest_of(self.readers)

    def named(self) -> str:
        """The arm's name in a file's header: with how many scenes lie behind it, and what the learners know at its beginning."""
        return f"{self.name}|{self.behind}|{self.digest}"

    def stand(self, behind: int) -> None:
        """What the learners knew after so many scenes of the list."""
        if behind != self.behind:
            got = torch.load(self.folder / f"{behind}.pt", map_location=next(iter(self.readers.values())).device, weights_only=True)
            for s, r in self.readers.items():
                r.begun = got["begun"][s]
            self.behind, self.digest = behind, digest_of(self.readers)
            assert self.digest == got["digest"], f"what was known after {behind} scenes was not written whole"

    def left(self) -> None:
        """A scene is over: what is known now goes to the disk, and what was known two scenes ago goes."""
        for r in self.readers.values():
            r.leave()
        self.behind, self.digest = self.behind + 1, digest_of(self.readers)
        self.folder.mkdir(parents=True, exist_ok=True)
        tmp = self.folder / "new.tmp"
        torch.save({"begun": {s: r.begun for s, r in self.readers.items()}, "digest": self.digest}, tmp)
        tmp.replace(self.folder / f"{self.behind}.pt")
        (self.folder / f"{self.behind - KEPT}.pt").unlink(missing_ok=True)

    def encode_scene(self, arm, ply: Path, out: Path) -> dict:
        self.stand(self.plys.index(ply))
        arm.name = self.named()
        info = super().encode_scene(arm, ply, out)
        self.left()
        return info

    def decode_scene(self, arm, data: bytes) -> tuple:
        name, behind, digest = self.codec.unpack(data)["arm"].rsplit("|", 2)
        self.stand(int(behind))
        assert (name, digest) == (self.name, self.digest), "another head, or one that has read other scenes before this one"
        arm.name = self.named()
        out = super().decode_scene(arm, data)
        self.left()
        return out


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    cfg = load_config(argv[0], argv[1:])
    assert str(cfg.get("codec")) == "rapid" and not cfg.get("scene"), "a list of scenes, by the rapid codec"
    F.plys_of = scenes_of
    F.Rapid = lambda: Carrying(Path(cfg["data.model_path"]) / "states", scenes_of(str(cfg["scene_set"])))
    return F.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
