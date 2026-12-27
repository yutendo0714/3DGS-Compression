"""gsclab.fcgs_combined_train for the heads that came after E092's: the refined ones (gsclab.fcgs_refined_reader: letters after a `+`), their third stage in whole scenes too
(gsclab.fcgs_third_stage), and the ways of learning while decoding of gsclab.fcgs_replay (the words after an `@`):

    EPADKGL.att+T                                              a refined head as it was trained;
    EPADKGL.att+T@head=1e-3+fm=1e-4+ramp=64+replay=3           the same, going on learning on the rows that are decoded, three more steps on earlier rows for each step on new ones;
    ...+fresh=1                                                the same steps from weights that no other scene has taught;
    ...+white=1                                                steps in the coordinates that mode=coordinates made of the training rows (COORDINATES, beside the checkpoint);
    ...+white=1+geo:white=0+geo:head=1e-3                      geo in a way of its own.

E092's modules stay as they are while its runs last (their files' digests are in its results), so what is new is put in their place here (`install`), for this module's runs
and for gsclab.fcgs_combined_codec's and fcgs_quick_codec's arms.

Usage: python -m gsclab.launch --exp E093 --name ... --module gsclab.fcgs_final --config configs/fcgs/<cfg>.yaml -- mode=... (as fcgs_combined_train; or mode=coordinates
       checkpoint=... arms=... rows_dir=... [coordinate_files=24] [damping=0.03] [slopes=1])
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch

from . import fcgs_combined_train as CT
from . import fcgs_error_train as ET
from . import fcgs_passes, fcgs_replay, fcgs_third_stage, main_memory
from . import fcgs_scene_errors as SE
from . import fcgs_train as T
from .fcgs_error_memory import LIVE, STREAMS, unpack
from .fcgs_head_learning import split
from .fcgs_refined_train import reader_of


COORDINATES = "coordinates.pt"                                 # beside a checkpoint: {arm: {stream: fcgs_replay.coordinates(...)}}
SETS, READ = CT.plys_of, SE.parts_of
PER_MILLION = 1.8                                              # GB of main memory that a scene's measurement takes for a million Gaussians (dev's scene of 4.48 M: 9.9 GB, 2 before it)
KEPT_ROWS = 6.3                                                # and what the rows that learners with replay draw from again take, from the first scene on (131,072 a stream, whatever the scene's size)
WANTED = {"rows": 0.0}                                         # asked for with the first scene


def plys_of(name: str) -> list[Path]:
    """fcgs_combined_train.plys_of; `<set>/<n>`: every n-th scene of the set, from its first (the draws are listed by the scenes' hashes: such a part is as good as a draw)."""
    name, _, every = name.partition("/")
    return SETS(name)[:: int(every or 1)]


def coordinates_of(checkpoint: str, arm: str) -> dict | None:
    """What mode=coordinates left beside the checkpoint for the arm."""
    path = Path(checkpoint).with_name(COORDINATES)
    return torch.load(path, map_location="cpu", weights_only=True)[arm] if path.exists() else None


def make_coordinates(cfg: dict) -> dict:
    """mode=coordinates: the coordinates in which the trained readers of a checkpoint learn while decoding, from every fourth row of `coordinate_files` of the run's training files."""
    from .fcgs_codec import _steps

    arms = str(cfg["arms"]).split(",")
    trained, own = CT.load_readers(str(cfg["checkpoint"]), arms)
    model, extras, _ = CT.frozen(own["memory"], int(own["seed"]), own)
    fe, geo = _steps(model, 1, 1)
    files = sorted((Path(cfg["rows_dir"]) / "train").glob("*.pt"))
    files = files[:: max(1, len(files) // int(cfg.get("coordinate_files", 24)))]
    rows = {s: [] for s in STREAMS}
    for p in files:
        item = ET.loaded(p)
        for s in STREAMS:
            rows[s].append(({k: v[::4].clone() for k, v in item[s]["f"].items()}, item[s]["x"][::4].clone()))
    out, counts = {}, {s: sum(len(x) for _, x in rows[s]) for s in STREAMS}
    for a in arms:
        out[a] = {}
        for s in STREAMS:
            device = next(trained[a][s].parameters()).device
            q = {"fea": torch.ones(1, len(LIVE["fea"])), "feq": fe[:, LIVE["feq"]], "geo": geo[:, LIVE["geo"]]}[s][0].to(device).float()
            learner = fcgs_replay.ReplayingReader(trained[a][s], {"head": 1e-3, "fm": 1e-4}, CT.file_rows_of(own), heads_out=extras[s].heads_out, graphs=False)
            learner.begin_stream(0, q)
            moved = ((unpack({k: v.to(device) for k, v in f.items()}, str(device)), x.to(device).float()) for f, x in rows[s])
            out[a][s] = fcgs_replay.coordinates(fcgs_replay.moments_of(learner, moved, slopes=bool(int(cfg.get("slopes", 1)))), float(cfg.get("damping", 0.03)))
    torch.save(out, Path(cfg["checkpoint"]).with_name(COORDINATES))
    return {"files": [p.name for p in files], "rows": counts, "layers": {a: {s: len(v) for s, v in per.items()} for a, per in out.items()}}


def asked_readers(path: str, arms: list[str], everywhere: list[str], share: int, extras_of) -> tuple[dict, dict, object]:
    """fcgs_combined_train.asked_readers for the ways of learning of gsclab.fcgs_replay too."""
    names = {a: split(a) for a in arms}
    trained, cfg = CT.load_readers(path, list(dict.fromkeys(base for base, _ in names.values())))
    frozen = extras_of(cfg)
    out, known = {}, {s: fcgs_replay.stores() for s in STREAMS}         # (the decoded rows, once for all arms)
    WANTED["rows"] = KEPT_ROWS * any(fcgs_replay.words_of(learn, s).get("replay") is not None for _, learn in names.values() if learn for s in STREAMS)
    for a, (base, learn) in names.items():
        assert not learn or not share or a in everywhere, f"{a} learns on every file: it cannot be measured on a share of them"
        out[a] = learning(trained[base], learn, frozen[1], cfg, base, known, coordinates_of(path, base) if fcgs_replay.in_white(learn) else None) if learn else trained[base]
    return out, cfg, frozen


def learning(readers: dict, learn: dict, extras: dict, cfg: dict, base: str, known: dict | None = None, white: dict | None = None) -> dict:
    """The trained readers of the arm `base` as readers that go on learning."""
    def fresh(stream: str):
        r = reader_of(base, stream, cfg["memory"], int(cfg["seed"]), cfg)
        return r.to(next(readers[stream].parameters()).device).eval().requires_grad_(False)

    return fcgs_replay.learning(readers, learn, extras, cfg, CT.file_rows_of(cfg), fresh, known, white)


def parts_of(ply: Path, device: str = "cuda") -> tuple:
    """fcgs_train.parts_of once the main memory has room for the scene (248 bytes a Gaussian in its file)."""
    main_memory.wait_for(PER_MILLION * ply.stat().st_size / 248e6 + WANTED["rows"], T.scene_id(ply)[:12])
    WANTED["rows"] = 0.0
    return READ(ply, device=device)


def install() -> None:
    CT.reader_of, CT.asked_readers, CT.plys_of, SE.parts_of, fcgs_passes.answer = reader_of, asked_readers, plys_of, parts_of, fcgs_third_stage.answer


def main(argv=None) -> int:
    install()
    argv = sys.argv[1:] if argv is None else argv
    cfg = T.load_config(argv[0], argv[1:])
    if cfg["mode"] != "coordinates":
        return CT.main(argv)
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    out = Path(cfg["data.model_path"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"fcgs": make_coordinates(cfg)}, indent=1))
    (out / "per_view.json").write_text(json.dumps({"fcgs": {}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
