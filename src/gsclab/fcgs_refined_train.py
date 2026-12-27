"""gsclab.fcgs_combined_train for the variants of gsclab.fcgs_refined_reader: `arms=EPADKGL.att,EPADKGL.att+T,EPADKGL.att+AJT` trains them side by side, in the same order and on the
same rows, and measures dev's drawn rows (mode=train; the whole-scene measurement and the codec do not know the third stage yet).

Usage: python -m gsclab.launch --exp E092 --name _refined --module gsclab.fcgs_refined_train --config configs/fcgs/e092.yaml -- mode=train arms=... (as fcgs_combined_train)"""
from __future__ import annotations

import torch

from . import fcgs_combined_train as CT
from . import fcgs_passes
from .fcgs_refined_reader import RefinedReader

_reader_of, _answer = CT.reader_of, fcgs_passes.answer


def reader_of(name: str, stream: str, memory: str, seed: int, cfg: dict):
    """fcgs_combined_train.reader_of; with letters after a `+` the same head refined (its own weights start as they do there)."""
    plain, _, letters = name.partition("+")
    if not letters:
        return _reader_of(plain, stream, memory, seed, cfg)
    kind, form = plain.split(".")
    assert kind[0] in "EV" and {"P", "A", "D"} <= set(kind) and (kind[0] == "E" or "J" not in letters), name       # (J's judge reads the candidates' own errors)
    r = RefinedReader(stream, form, kind[0] == "E", True, letters, gaps=CT.GAPS[memory], seed=1000 * seed + CT.STREAMS.index(stream), hidden=int(cfg["hidden"]), rep=int(cfg["rep"]),
                      emb=int(cfg["emb"]), heads=int(cfg["heads"]), key_dim=int(cfg["key_dim"]), past=True, block=(cfg.get("blocks") or {}).get(stream), alone=True,
                      colour="K" in kind and stream == "geo", around="G" in kind, local="L" in kind)
    r.bare = bool(cfg.get("bare"))
    return r


def answer(reader, f: dict, x: torch.Tensor, q: torch.Tensor) -> tuple:
    """fcgs_passes.answer; the bits of a head with a third stage are that stage's (the edges stay the mixture's: they are read by a coder's count only, which mode=train does not make)."""
    bits, edges = _answer(reader, f, x, q)
    return (reader.bits(f, x), edges) if "T" in getattr(reader, "letters", "") else (bits, edges)


def main(argv=None) -> int:
    CT.reader_of, fcgs_passes.answer = reader_of, answer
    return CT.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
