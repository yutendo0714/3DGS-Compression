"""E084's phase 2 (docs/experiments/E084_fcgs_memory_form.md, section 第2段): a trained arm of phase 1 (F, R or L, from
its checkpoint) on every part of the named held-out set, with FM's own mixture coded beside the arm's in the same
pieces, channel groups and coder calls. Written 2026-12-19, after the external review of that day (docs/reviews/
2026-12-19_learnable_dictionary_review.txt, section 8), before phase 1 is read and before any phase-2 run:

  * fcgs_memory_train's mode=test reads E069's official test scenes (fcgs_train.splits()["test"]). Phase 2 is
    registered on heldout100d, so this module names its set and checks it before measuring anything (check_set):
    the set's file lists exactly the draw of its rule (gsclab.dl3dv_gs_heldout_more), 100 distinct scenes, none of
    them among E069's 500 (train and dev), FCGS's official test list or the earlier held-out sets the rule excludes,
    every ply present, and the fetch manifest records each scene's SHA-256 (the queue re-hashes the files with
    `python -m gsclab.dl3dv_gs_heldout_more verify <set>` before the runs).
  * fcgs_memory_train.stream_bits codes only the arm's mixture ("coded"). The registered description "F vs FM (real
    bytes)" needs FM's mixture coded in the same pieces: here each call of fcgs_memory_train.code_group (one piece of
    rows, one channel group) also codes FM's mixture of the same rows and group (mem None: FCGS's components and FM's
    fourth one, the mixture whose ideal bits are "fm"), summed per stream as "coded_fm". The arm's bits, its coded
    bytes and the verdict's quantities are those of fcgs_memory_train.evaluate, unchanged.

fcgs_memory_train is not changed (E084's queue still trains with it); its two functions are wrapped in this process
only, for the evaluation, and restored after it.

    python -m gsclab.launch --exp E084 --name phase2/<arm>_seed<s> --module gsclab.fcgs_memory_heldout \\
        --config <abs>/configs/fcgs/e084.yaml --output <dir> -- arm=<arm> seed=<s> \\
        checkpoint=<phase-1 run>/checkpoint.pt scene_set=heldout100d
"""
import contextlib
import json
import os
import sys
from pathlib import Path

import torch

from . import fcgs_memory_train as T
from .scene_store import SceneStore


def check_ids(ids: list[str], rule: list[str], others: dict[str, set[str]], count: int = 100) -> None:
    """The set's scene ids against its rule's draw and the sets it must not touch (AssertionError otherwise)."""
    assert len(ids) == count, f"{len(ids)} scenes, not {count}"
    assert len(set(ids)) == count, "a scene is listed twice"
    assert ids == rule, "the set's file is not its rule's draw (scenes or order)"
    for name, other in others.items():
        common = sorted(set(ids) & other)
        assert not common, f"{len(common)} scenes also in {name}: {common[:3]}"


def check_files(ids: list[str], plys: list[Path], manifest: dict) -> None:
    """Every ply present and recorded with its SHA-256 in the fetch manifest (AssertionError otherwise)."""
    missing = [str(p) for p in plys if not p.exists()]
    assert not missing, f"{len(missing)} plys missing: {missing[:3]}"
    unhashed = [i for i in ids if not manifest.get("scenes", {}).get(i, {}).get("ply_sha256")]
    assert not unhashed, f"{len(unhashed)} scenes without a SHA-256 in the manifest: {unhashed[:3]}"


def check_set(name: str) -> list[Path]:
    """The named held-out set's plys (in its file's order), after check_ids and check_files."""
    from . import dl3dv_gs_heldout_more as H
    from .dl3dv_gs import official
    from .dl3dv_gs_heldout import COUNT, E069_MANIFEST, draw

    rows = json.loads(H.path_of(name).read_text())["scenes"]
    ids = [r["scene_id"] for r in rows]
    rule = [r["scene_id"] for r in draw(H.pool(name), COUNT, H.DRAWS[name][0])]
    others = {"E069's 500 (train and dev)": {r["scene_id"] for r in json.loads(E069_MANIFEST.read_text())["train"]},
              "FCGS's official test list": {scene for _, scene in official("test")}}
    for prev in H.DRAWS[name][1]:
        others[prev] = {r["scene_id"] for r in H.picked(prev)}
    check_ids(ids, rule, others, COUNT)
    plys = H.plys(name)
    check_files(ids, plys, json.loads(H.manifest_of(name).read_text()))
    return plys


@contextlib.contextmanager
def fm_coded_beside():
    """Within the block, fcgs_memory_train.stream_bits also returns "coded_fm" when it codes: the bits FCGS's coder
    writes for FM's mixture, one call per call of code_group (the same rows, group, stream, stage and piece)."""
    code_group, stream_bits = T.code_group, T.stream_bits
    fm = {"bits": 0}

    def both(x, q, sub, mem, stream, g, i, j):
        fm["bits"] += code_group(x, q, sub, None, stream, g, i, j)
        return code_group(x, q, sub, mem, stream, g, i, j)

    def bits(model, extra, head, p, s, arm, cfg, part_key, coded):
        fm["bits"] = 0
        out = stream_bits(model, extra, head, p, s, arm, cfg, part_key, coded)
        if coded:
            out["coded_fm"] = fm["bits"]
        return out

    T.code_group, T.stream_bits = both, bits
    try:
        yield
    finally:
        T.code_group, T.stream_bits = code_group, stream_bits


def scenes_of(cfg: dict) -> tuple[str, list[Path]]:
    """(the set's name, its plys): a named held-out set (checked) or dev (the trial); `scene` keeps the scenes whose
    id starts with it and `limit` the first ones (the trial only)."""
    name = str(cfg.get("scene_set", "heldout100d"))
    scenes = T.splits()["dev"] if name == "dev" else check_set(name)
    if cfg.get("scene"):
        scenes = [p for p in scenes if T.scene_id(p).startswith(str(cfg["scene"]))]
    if cfg.get("limit"):
        scenes = scenes[: int(cfg["limit"])]
    missing = [str(p) for p in scenes if not p.exists()]
    assert scenes and not missing, f"{name}: no scenes or missing plys {missing[:3]}"
    return name, scenes


def heldout(cfg: dict) -> dict:
    """The trained arm on every part of the set: per scene and stream the ideal bits with the head ("ideal") and FM's
    own ("fm"), "rows", the bits FCGS's coder writes for the arm's mixture ("coded") and for FM's ("coded_fm")."""
    name, scenes = scenes_of(cfg)
    model, extras, heads = T.trained_heads(cfg)
    store = SceneStore(cfg["data.model_path"], cfg, scenes, [cfg["checkpoint"]])
    with fm_coded_beside():
        out = T.evaluate(model, extras, heads, scenes, cfg["arm"], cfg, coded=True, peaks=True, store=store)
    return {"arm": cfg["arm"], "lam": 0.0004, "seed": int(cfg["seed"]), "checkpoint": str(cfg["checkpoint"]),
            "set": name, "scenes": out, "scenes_kept_from_earlier_attempts": store.reused}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    cfg = T.load_config(argv[0], argv[1:])
    fraction = os.environ.get("GSCLAB_GPU_FRACTION")
    if fraction:
        torch.cuda.set_per_process_memory_fraction(float(fraction))
    out = Path(cfg["data.model_path"])
    out.mkdir(parents=True, exist_ok=True)
    info = heldout(cfg)
    (out / "results.json").write_text(json.dumps({"fcgs": info}, indent=1))
    (out / "per_view.json").write_text(json.dumps({"fcgs": {}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
