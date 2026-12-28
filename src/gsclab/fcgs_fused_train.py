"""gsclab.fcgs_refined_train (and with it gsclab.fcgs_combined_train: heads with and without letters after a `+`) with the training's passes as fused kernels (torch.compile,
gsclab.fcgs_fused_kernels). The same steps on the same rows in the same order: the gradients differ from the plain kernels' in their last bits only, as they would on another card. The curve and
the measurement on dev's drawn rows stay with the plain kernels (they are a small part of a run, and every kind of pass takes minutes to compile).

A module of its own, apart from gsclab.fcgs_fused: a stopped training goes on only with the very modules it began with (gsclab.exact_resume), and the ways of measuring go on changing.

Usage: python -m gsclab.launch --exp E094 --name ... --module gsclab.fcgs_fused_train --config configs/fcgs/<cfg>.yaml -- mode=train arms=... (as gsclab.fcgs_refined_train)
       ... -- by=fcgs_without_fm mode=train ...       as that module (E099's heads without FM; spz_base: E100's on SPZ's symbols)
"""
from __future__ import annotations

import errno
import sys
import time
from importlib import import_module
from types import SimpleNamespace

from . import fcgs_fused_kernels as K  # (first: it says where the kernels are kept)

import torch  # noqa: E402

from . import fcgs_combined_train as CT  # noqa: E402
from . import fcgs_error_train as ET  # noqa: E402
from . import fcgs_passes  # noqa: E402

READERS = 16                                    # threads that read a row file (0.4 GB every ten steps, over a connection that gives each thread little: 4 threads 62-85 MB/s, 16 threads 117, 32 threads 139
                                                # beside two other trainings). With the fused kernels a training of one or two heads waits for its files, not for the card.
READ = ET.loaded


class FusedPasses(fcgs_passes.Passes):
    """Passes with every reader's bits compiled once."""

    def _pass(self, reader, s: str, into: torch.Tensor, lost: torch.Tensor) -> None:
        made = self.__dict__.setdefault("made", {})
        if reader not in made:
            made[reader] = SimpleNamespace(bits=torch.compile(reader.bits, fullgraph=True, dynamic=False))
        with K.tensor_cores():
            super()._pass(made[reader], s, into, lost)


def loaded(path, *args, **kw) -> dict:
    """A row file, read by READERS threads. While the machine is short of memory the connection to its disk refuses reads for a moment (OSError 12, which ended trainings on 12-27 and 12-28): they
    are asked for again."""
    kw = {"threads": READERS, **kw} if not args else kw
    for wait in (1, 2, 5, 10, 20, 30, 60, 60, 60, None):
        try:
            return READ(path, *args, **kw)
        except OSError as e:
            if e.errno != errno.ENOMEM or wait is None:
                raise
            print(f"[rows] {path}: {e}; again in {wait} s", flush=True)
            time.sleep(wait)


def install() -> None:
    K.install()
    CT.Passes = FusedPasses
    ET.loaded = loaded


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    install()
    return import_module(f"{__package__}.{next((a[3:] for a in argv if a.startswith('by=')), 'fcgs_refined_train')}").main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
