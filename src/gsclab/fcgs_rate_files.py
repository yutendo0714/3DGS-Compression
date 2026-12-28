"""The real files of E094 (docs/experiments/E094_fcgs_combined_rates.md): a set of scenes written by the quick codec (gsclab.fcgs_quick_codec) with a trained head,
and read again by another process.

    mode=encode   every scene's file into <files>/<scene id>.bin: `len(scene.bin)`, its ledger (the components add up to it), the digests of the symbols, the seconds
    mode=decode   every one of these files decoded; whether each part's positions, mask, symbols, colours and geometry equal the encoder's copy of the decoder's
                  state ("all_equal") and FCGS's own ("fcgs_equal"), by their digests

One process a mode codes all the scenes with one loaded network, as a codec would be used; the first scene's seconds hold the capturing of its graphs. Scenes are kept
as they are done (gsclab.scene_store): a stopped run goes on. As a guest beside the queues (`give_way`: its reservation's name) it leaves between two scenes when a queue
has let go of the card (exit 75, hand_probes/ops/give_way.py).

    python -m gsclab.launch --exp E094 --name files/lmb0.0004/encode --module gsclab.fcgs_rate_files --config configs/fcgs/e094_files.yaml --output <out> -- \\
        mode=encode arm=E092:R.EPADKG.att checkpoint=<c.pt> scene_set=official files=<folder>          (official/10: every tenth scene of the list, from its first)
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch

from . import fcgs_quick_codec as Q
from .fcgs_error_train import AGAIN, guest
from .fcgs_final import plys_of
from .fcgs_memory_train import load_config
from .fcgs_train import scene_id
from .scene_store import SceneStore


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encoded(arm, ply: Path, file: Path) -> dict:
    t0 = time.time()
    tmp = file.with_suffix(".tmp")
    info = Q.encode_scene(arm, ply, tmp)
    assert info["bytes"] == tmp.stat().st_size == sum(v for k, v in info["ledger"].items() if k != "total"), info["ledger"]
    tmp.replace(file)
    return {**{k: info[k] for k in ("gaussians", "bytes", "ledger", "digests", "seconds", "peak_gib")}, "sha256": sha(file.read_bytes()), "wall_seconds": round(time.time() - t0, 1)}


def equal(enc: dict, dec: dict) -> dict:
    """gsclab.fcgs_codec.check's comparison: {"all_equal", "fcgs_equal"}."""
    return {name: len(enc["digests"]) == len(dec["digests"]) and all(e[side][k] == d[k] for e, d in zip(enc["digests"], dec["digests"]) for k in e[side])
            for name, side in (("all_equal", "decoder"), ("fcgs_equal", "fcgs"))}


def decoded(arm, file: Path, written: dict) -> dict:
    data = file.read_bytes()
    assert (len(data), sha(data)) == (written["bytes"], written["sha256"]), f"{file} is not the file that was written"
    xyz, _, info = Q.decode_scene(arm, data)
    assert len(xyz) == written["gaussians"], (len(xyz), written["gaussians"])
    return {**{k: info[k] for k in ("bytes", "seconds", "decode_seconds", "peak_gib")}, **equal(written, info), "sha256": written["sha256"]}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    cfg = load_config(argv[0], argv[1:])
    out, files, mode = Path(cfg["data.model_path"]), Path(cfg["files"]), cfg["mode"]
    for folder in (out, files):
        folder.mkdir(parents=True, exist_ok=True)
    plys = plys_of(str(cfg["scene_set"]))
    if cfg.get("scene"):
        plys = [p for p in plys if scene_id(p).startswith(tuple(str(cfg["scene"]).split(",")))]
    plys = plys[: int(cfg["limit"])] if cfg.get("limit") else plys
    if cfg.get("fast", True):                                           # two of the codec's loops as one kernel each: the same files, the same symbols (gsclab.fcgs_fast_codec)
        from . import fcgs_fast_codec

        fcgs_fast_codec.install()
    written = None
    if mode == "decode":                                                # what the encoder's run wrote down
        written = json.loads(Path(cfg["written"]).read_text())["fcgs"]["scenes"]
        assert set(written) >= {scene_id(p) for p in plys}, "scenes without a file"
    way, arm = guest(cfg), Q.load(str(cfg["arm"]), str(cfg["checkpoint"]))
    store = SceneStore(out, cfg, plys, [cfg["checkpoint"]])
    for k, ply in enumerate(plys, 1):
        if store.has(ply):
            continue
        if way is not None and way.gone():
            print(f"giving way: {', '.join(way.gone())} let go of the card", flush=True)
            return AGAIN
        sid = scene_id(ply)
        file = files / f"{sid}.bin"
        rec = encoded(arm, ply, file) if mode == "encode" else decoded(arm, file, written[sid])
        store.keep(ply, rec)
        said = "" if mode == "encode" else f", equal {rec['all_equal']} (FCGS's own {rec['fcgs_equal']})"
        print(f"[files] {mode} {sid[:12]}: {rec['bytes']} bytes, parts' seconds {[round(sum(s.values()), 1) for s in rec['seconds']]}, peak {rec['peak_gib']:.2f} GiB{said}", flush=True)
        with (out / "metrics.jsonl").open("a") as f:
            f.write(json.dumps({"iteration": k, "test_file_bytes": rec["bytes"]}) + "\n")
    records = store.records_of(plys)
    summary = {"mode": mode, "arm": cfg["arm"], "checkpoint": str(cfg["checkpoint"]), "set": cfg["scene_set"], "scenes": records}
    if mode == "decode":
        summary["all_equal"], summary["fcgs_equal"] = (all(r[k] for r in records.values()) for k in ("all_equal", "fcgs_equal"))
        print(f"[files] {len(records)} files: all symbols equal {summary['all_equal']}, FCGS's own {summary['fcgs_equal']}", flush=True)
    (out / "results.json").write_text(json.dumps({"fcgs": summary}, indent=1))
    (out / "per_view.json").write_text(json.dumps({"fcgs": {}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
