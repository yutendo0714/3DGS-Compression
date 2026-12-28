"""gsclab.fcgs_final with the heads' passes as fused kernels (torch.compile, gsclab.fcgs_fused_kernels), for measurements of whole scenes.

The numbers differ from the plain kernels' in their last bits only, but a learner's path through its steps then is another one: a run is made with the one or with the other, never with both (the scene
store tells them apart by this module). A set whose first scenes the plain kernels have measured is finished here by a run of its own, from its n-th scene on (`scene_set=heldout100f@38`: `plys_of`), and
gsclab.analysis.scenes_joined puts the two together.

The names are gsclab.fcgs_final's, and so the results' keys: here every reader that learns takes fused steps, as if its words said `fuse=1` (gsclab.fcgs_replay), and all answers are fused.

Usage: python -m gsclab.launch --exp E094 --name ... --module gsclab.fcgs_fused --config configs/fcgs/<cfg>.yaml -- mode=scenes ... (as gsclab.fcgs_final)
       ... -- by=fcgs_without_fm mode=scenes ...      as that module (E099's heads without FM; spz_base: E100's on SPZ's symbols)
"""
from __future__ import annotations

import sys
from contextlib import nullcontext
from importlib import import_module
from pathlib import Path

from . import fcgs_fused_kernels as K  # (first: it says where the kernels are kept)

import torch  # noqa: E402

from . import fcgs_combined_train as CT  # noqa: E402
from . import fcgs_final as FN  # noqa: E402
from . import fcgs_passes, fcgs_replay, fcgs_third_stage  # noqa: E402

PLAINLY, PASS, WORDS = FN.install, fcgs_replay.ReplayingReader._pass, fcgs_replay.words_of


def plys_of(name: str) -> list[Path]:
    """gsclab.fcgs_final.plys_of (or what gsclab.fcgs_without_fm put in its place); `<set>@<n>`: the set's scenes from its n-th on, counted from 1; `<set>@<i>+<j>+<k>`: those three."""
    of, _, which = name.partition("@")
    if not which.replace("+", "").isdigit():
        return FN.plys_of(name)
    plys, asked = FN.plys_of(of), [int(n) for n in which.split("+")]
    return [plys[n - 1] for n in asked] if len(asked) > 1 else plys[asked[0] - 1 :]


class FusedAnswer:
    """gsclab.fcgs_third_stage.answer, compiled once for every reader. A reader that learns in between keeps its tensors, so its function goes on reading the right weights."""

    def __init__(self):
        self.made = {}

    def __call__(self, reader, f: dict, x: torch.Tensor, q: torch.Tensor) -> tuple:
        if reader not in self.made:
            self.made[reader] = torch.compile(lambda f, x, q: fcgs_third_stage.answer(reader, f, x, q), fullgraph=True, dynamic=False)
        with K.tensor_cores():
            return self.made[reader](f, x, q)


def words_of(learn: dict, stream: str) -> dict:
    """gsclab.fcgs_replay.words_of: a stream's words of an arm that learns, and the word for fused steps."""
    return {**WORDS(learn, stream), "fuse": 1}


def learnt(self) -> None:
    """A learner's pass (gsclab.fcgs_replay): with fused steps its matrix products, forward and back, on the tensor cores."""
    with K.tensor_cores() if self.fused is not None else nullcontext():
        PASS(self)


def fuse() -> None:
    """The fused parts in the place of the plain ones."""
    K.install()
    fcgs_passes.answer, fcgs_replay.ReplayingReader._pass, fcgs_replay.words_of = FusedAnswer(), learnt, words_of


def install() -> None:
    """gsclab.fcgs_final's parts, then the fused ones."""
    PLAINLY()
    fuse()
    CT.plys_of = plys_of


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    FN.install = install                                                 # (a measurement's main installs its parts itself, gsclab.fcgs_without_fm's by gsclab.fcgs_final's)
    module = import_module(f"{__package__}.{next((a[3:] for a in argv if a.startswith('by=')), 'fcgs_final')}")
    own = getattr(module, "install", None)
    if own not in (None, install):                                       # (gsclab.spz_base's own)
        module.install = lambda *given: (own(*given), fuse())
    return module.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
