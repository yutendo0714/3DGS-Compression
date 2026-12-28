"""E093's held-out scenes that are measured so far, out of the running measurements' stores (a description: the verdict waits for all 100 scenes of both seeds, gsclab.analysis.fcgs_learning_head).

    CUDA_VISIBLE_DEVICES= PYTHONPATH=src .venv/bin/python scripts/analysis/hand_probes/E093/e093_interim.py [seed]

Per scene and in the mean: what `learning` takes off `still` and off `fresh` (per cent of their coded bytes, and kB a stream), and the still head's saving against FM (ideal bits).
The scenes are measured in the set's order, which knows nothing of their sizes or their gains."""
import json
import sys

from gsclab.analysis import fcgs_learning_head as H
from gsclab.analysis.fcgs_posterior_source import STREAMS, cell, stats


def stored(path) -> dict:
    return {d["scene"]: d["record"] for d in map(json.loads, path.read_text().splitlines())} if path.exists() else {}


def main(seed: int = 0) -> None:
    names = H.arms()
    own, fresh = (stored(H.ROOT / folder / f"seed{seed}" / "scenes.jsonl") for folder in ("scenes", "fresh"))
    for sid, rec in fresh.items():
        for s in STREAMS if sid in own else ():
            assert rec[s]["rows"] == own[sid][s]["rows"]
            for kind in ("ideal", "coded"):
                own[sid][s][kind].update({a: b for a, b in rec[s][kind].items() if a not in own[sid][s][kind]})
    size = {sid: rec["gaussians"] / 1e6 for sid, rec in own.items()}
    print(f"seed {seed}: {len(own)} scenes with still and learning, {len(H.common(own, names['fresh']))} of them with fresh; {min(size.values()):.2f} to {max(size.values()):.2f} M Gaussians")
    for arm, ref, kind in (("still", "FM", "ideal"), ("learning", "FM", "ideal"), ("fresh", "FM", "ideal"), ("learning", "still", "coded"), ("fresh", "still", "coded"), ("learning", "fresh", "coded")):
        a, r = names.get(arm, arm), names.get(ref, ref)
        both = H.common(own, a, r, kind=kind)
        if len(both) < 2:
            continue
        table = [cell(stats(list(H.savings(both, r, a, kind, ss).values()))) for ss in (STREAMS, *((s,) for s in STREAMS))]
        print(f"{arm} vs {ref} ({kind}), {len(both)} scenes: main {table[0]} | fea {table[1]} | feq {table[2]} | geo {table[3]}")
        if kind == "coded":
            for sid, saved in H.savings(both, r, a).items():
                parts = [(H.total(both[sid], r, streams=(s,)) - H.total(both[sid], a, streams=(s,))) / 8e3 for s in STREAMS]
                rows = [both[sid][s]["rows"] / 1e6 for s in STREAMS]
                print(f"   {sid[:12]} {size[sid]:.2f} M: {saved:+.3f} %, {sum(parts):+.1f} kB (" + ", ".join(f"{s} {p:+.1f} of {n:.2f} M rows" for s, p, n in zip(STREAMS, parts, rows)) + ")")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:2]))
