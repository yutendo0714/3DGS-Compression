"""E074 phase 2 (docs/experiments/E074_fcgs_geo_context.md, section 第2段, fixed 12-14 12:45 before any comparison of
phase 1): the extra component's forms on V*'s query, trained as in phase 1 (gsclab.fcgs_geo_train), and the final
evaluation on the 100 held-out scenes (configs/fcgs/heldout100.json, gsclab.dl3dv_gs_heldout). Runs under
gsclab.launch:

    python -m gsclab.launch --exp E074 --name phase2/lmb0.0001/VD_seed0 --module gsclab.fcgs_geo_heldout \
        --config <abs path>/configs/fcgs/e074.yaml --output outputs/E074/phase2/lmb0.0001/VD_seed0 --no-ledger \
        -- arm=VD v_star=G3 lam=0.0001 seed=0

Arms (v_star= the context arm phase 1's rule chose; its channel groups and geometry features):
  G0  phase 1's G0 (E069's query, MLP);
  VM  V*'s query, MLP (phase 1's V* run itself at lambda 4e-4, seed 0);
  VD  V*'s query, the learnt dictionary (E069's FD form: 128 entries, 8 heads);
  VR  V*'s query, the dictionary with its table frozen at its random start (E069's FDr form).
The MLP has as many parameters as the attention and its table (gsclab.fcgs_geo.GeoExtra).
Modes:
  train         gsclab.fcgs_geo_train.run (phase 1's steps, scenes and draws);
  decode_check  gsclab.fcgs_geo_train.decode_checks (the trial's check of VD);
  heldout       checkpoint= the arm's run: geo's ideal bits and the bits FCGS's arithmetic coder writes, on every part
                of the 100 held-out scenes (the geometry features computed from the part's positions, as a decoder
                computes them);
  heldout_fm    checkpoint= E069's FM run at this lambda and seed (80,000 steps): E069's FM on the same parts, every
                stream, ideal and coded (fea and feq enter every arm's quantity; FM's geo is a description);
                both count by gsclab.fcgs_counted_bits since 2026-12-27 (value-neutral: the same bits as
                fcgs_geo_train.evaluate's and fcgs_train.evaluate's, without their waits for the GPU);
  decode_time   checkpoint= the arm's run, reference_checkpoint= G0's at the same lambda and seed: geo coded, then
                decoded from the files alone as a decoder would (`code_decode`), on the first part of the first
                `dev_scenes` dev scenes; the decoder's wall time, the two arms alternating over `repeats` rounds
                after one untimed warm-up each (both share the GPU with the other queues: alternating spreads their
                load over both).
`scene_set=dev limit=1` points heldout and heldout_fm at the first dev scene (the trial: the same code at full size,
no held-out scene read).
"""
import json
import statistics
import sys
import time
from pathlib import Path

import torch
from torch import nn

from . import fcgs_counted_bits as counted
from . import fcgs_geo_train as base
from .fcgs_dict import ROW_CHUNK, STREAMS, fcgs_components
from .fcgs_entropy import Grids, prepare
from .fcgs_geo import CODER_CHUNK, GROUPS, geo_rows
from .fcgs_train import parts_of, scene_id, splits
from .paths import ROOT
from .scene_store import SceneStore

FORMS = {"VM": "mlp", "VD": "dict", "VR": "dict_frozen"}
CONTEXT_ARMS = ("G1", "G1e", "G2", "G3", "G3e")


def arms(v_star: str) -> dict[str, tuple[str, str, bool]]:
    """Phase 2's arms: (form, channel groups, geometry features) on V*'s query, and G0."""
    if v_star not in CONTEXT_ARMS:
        raise ValueError(f"v_star: one of {CONTEXT_ARMS}, not {v_star!r}")
    _, groups, use_geometry = base.ARMS[v_star]
    return {"G0": base.ARMS["G0"], **{arm: (form, groups, use_geometry) for arm, form in FORMS.items()}}


def register(cfg: dict):
    """Phase 2's arms in gsclab.fcgs_geo_train's table, in this process only (phase 1's arms stay as they are)."""
    if cfg.get("v_star") is not None:
        base.ARMS.update(arms(str(cfg["v_star"])))


def scene_list(cfg: dict) -> list[Path]:
    from .dl3dv_gs_heldout import plys

    which = cfg.get("scene_set", "heldout")
    scenes = {"heldout": plys, "dev": lambda: splits()["dev"]}[which]()
    if cfg.get("limit"):
        scenes = scenes[: int(cfg["limit"])]
    missing = [str(p) for p in scenes if not p.exists()]
    assert not missing, f"scenes missing: {missing}"
    return scenes


def totals(per_scene: dict) -> dict:
    """Sums over scenes of every number in the per-scene records (one level of streams)."""
    out: dict = {}
    for record in per_scene.values():
        for key, value in record.items():
            if isinstance(value, dict):
                into = out.setdefault(key, {})
                for k, v in value.items():
                    into[k] = into.get(k, 0) + v
            else:
                out[key] = out.get(key, 0) + value
    return out


def train(cfg: dict) -> dict:
    info = base.run(cfg)
    info["v_star"] = cfg.get("v_star")
    return info


def heldout(cfg: dict) -> dict:
    model, extra = base.trained(cfg)
    use_geometry = base.arm_spec(cfg)[2]
    scenes = scene_list(cfg)
    store = SceneStore(cfg["data.model_path"], cfg, scenes, [cfg["checkpoint"]])
    result = counted.evaluate(model, {"geo": extra}, scenes, ("geo",), use_geometry, cfg["threads"], store, ROOT / "outputs/E074/_geometry")
    return {"arm": cfg["arm"], "v_star": cfg.get("v_star"), "lam": float(cfg["lam"]), "seed": int(cfg["seed"]),
            "checkpoint": str(cfg["checkpoint"]), "scene_set": cfg.get("scene_set", "heldout"),
            "total": totals(result), "heldout": result, "scenes_kept_from_earlier_attempts": store.reused}


def heldout_fm(cfg: dict) -> dict:
    from . import fcgs_train as ft

    model, extras = ft.trained(dict(cfg, arm="FM"))
    scenes = scene_list(cfg)
    store = SceneStore(cfg["data.model_path"], cfg, scenes, [cfg["checkpoint"]])
    result = counted.evaluate(model, extras, scenes, STREAMS, store=store)
    return {"arm": "FM", "lam": float(cfg["lam"]), "seed": int(cfg["seed"]), "checkpoint": str(cfg["checkpoint"]),
            "scene_set": cfg.get("scene_set", "heldout"), "total": totals(result), "heldout": result,
            "scenes_kept_from_earlier_attempts": store.reused}


# ---------------------------------------------------------------- the decoder, timed

def group_output(extra: nn.Module, r: dict, j: int) -> tuple:
    """The extra component's (mean, scale, logit) for channel group j alone: GeoExtra.forward's group j, which reads
    only the groups before j (a decoder computes each group once, when it is next)."""
    q = extra.query(r, j)
    x = extra.post(extra.read(extra.pre(extra.inp(q))))
    y = torch.cat([extra.skip(q), x], -1)
    k = len(extra.groups[j])
    return (extra.heads_out["mean"](y)[:, :k], nn.functional.softplus(extra.heads_out["scale"](y)[:, :k]) + 1e-6,
            extra.heads_out["logit"](y)[:, :k])


def group_mixture(fcgs: list, extra: nn.Module | None, r: dict, j: int, cols: torch.Tensor) -> tuple:
    """The coder's lists (means, scales, weights; one flat tensor per component) for channel group j's symbols."""
    comps = [(m[:, cols], s[:, cols], lg[:, cols]) for m, s, lg in fcgs]
    if extra is not None:
        comps.append(group_output(extra, r, j))
    probs = torch.softmax(torch.stack([c[2] for c in comps], -1), -1)
    return ([c[0].contiguous().view(-1) for c in comps], [c[1].contiguous().view(-1) for c in comps],
            [probs[..., k].contiguous().view(-1) for k in range(len(comps))])


def chunks(grids: Grids):
    """(spatial group, first row, rows, spatial context) chunk by chunk. A group's grids are built when its first
    chunk is asked for, so a decoder that has filled the earlier groups' symbols by then reads its own."""
    for gi in range(4):
        lo, hi = grids.cum[gi], grids.cum[gi + 1]
        if hi <= lo:
            continue
        built = grids.build(gi) if gi > 0 else None
        for i in range(lo, hi, ROW_CHUNK):
            rows = torch.arange(i, min(i + ROW_CHUNK, hi), device=grids.xyz.device)
            ctx = (grids.read(built, grids.xyz[rows]) if built is not None
                   else grids.xyz.new_zeros(len(rows), 12 * grids.width))
            yield gi, i, rows, torch.cat([ctx, grids.freq[rows]], -1)
        del built


@torch.no_grad()
def code_decode(model, p: dict, extra: nn.Module | None, xyz: torch.Tensor, threads: int) -> dict:
    """geo coded with the mixture (FCGS's spatial and hyperprior components and the extra one; one file per chunk and
    channel group), then decoded from the files alone: the decoder computes the geometry features from its positions,
    builds each spatial group's grids from the symbols it has decoded, computes FCGS's components once per chunk and
    the extra component's channel groups in order. Its wall time (CUDA synchronised; the geometry features' share
    apart), whether its symbols equal the coded ones, the bytes written."""
    import tempfile

    from model.encodings_cuda import decoder_gaussian_mixed_chunk, encoder_gaussian_mixed_chunk

    groups = extra.groups if extra is not None else GROUPS["none"]
    use_geometry = extra is not None and extra.use_geometry
    x, q = p["geo_q"], p["q_geo"]
    cols = [torch.tensor(c, device=x.device) for c in groups]
    written, files = 0, 0
    with tempfile.TemporaryDirectory() as folder:
        name = lambda gi, i, j: str(Path(folder) / f"geo_{gi}_{i}_{j}.b")          # noqa: E731
        g = base.part_geometry(xyz, threads) if use_geometry else None
        grids = Grids(model, p, "geo")
        for gi, i, rows, ctx in chunks(grids):
            r = geo_rows(p, grids, rows, ctx, g)
            fcgs = fcgs_components(model, "geo", r)
            for j, c in enumerate(cols):
                means, scales, probs = group_mixture(fcgs, extra, r, j, c)
                written += encoder_gaussian_mixed_chunk(
                    x=x[rows][:, c].contiguous().view(-1), mean_list=means, scale_list=scales, prob_list=probs,
                    Q=q[rows][:, c].contiguous().view(-1), file_name=name(gi, i, j), chunk_size=CODER_CHUNK)
                files += 1
        del grids, g
        torch.cuda.synchronize()
        start = time.perf_counter()
        g = base.part_geometry(xyz.clone(), threads) if use_geometry else None
        geometry_seconds = time.perf_counter() - start
        dec = dict(p)
        xdec = torch.zeros_like(x)
        dec["geo_q"] = xdec                                # filled in place below (the grids read it)
        grids = Grids(model, dec, "geo")
        for gi, i, rows, ctx in chunks(grids):
            r = geo_rows(dec, grids, rows, ctx, g)
            fcgs = fcgs_components(model, "geo", r)
            for j, c in enumerate(cols):
                means, scales, probs = group_mixture(fcgs, extra, r, j, c)
                values = decoder_gaussian_mixed_chunk(mean_list=means, scale_list=scales, prob_list=probs,
                                                      Q=q[rows][:, c].contiguous().view(-1), file_name=name(gi, i, j),
                                                      chunk_size=CODER_CHUNK)
                xdec[rows[:, None], c[None, :]] = values.view(len(rows), len(c)).to(xdec.dtype)
                r["x"] = xdec[rows]                        # the decoded groups, for the next group's prefix
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        del grids
    return {"symbols_equal": bool(torch.equal(xdec, x)), "seconds": seconds, "geometry_seconds": geometry_seconds,
            "bytes": written / 8, "files": files}


def decode_time(cfg: dict) -> dict:
    subjects = {cfg["arm"]: base.trained(cfg)}
    reference = str(cfg.get("reference_arm", "G0"))
    subjects[reference] = base.trained(dict(cfg, arm=reference, checkpoint=cfg["reference_checkpoint"]))
    parts = []
    for ply in splits()["dev"][: cfg["dev_scenes"]]:
        xyz, fea, _ = parts_of(ply, device="cpu")
        rows = base.part_rows(xyz, 0)
        parts.append((scene_id(ply), xyz[rows].clone(), fea[rows].clone()))

    def once(name: str, xyz: torch.Tensor, fea: torch.Tensor) -> dict:
        model, extra = subjects[name]
        p = prepare(model, xyz.cuda(), fea.cuda())
        out = code_decode(model, p, extra, xyz, cfg["threads"])
        del p
        torch.cuda.empty_cache()
        return out

    for name in subjects:                                  # warm-up, untimed
        once(name, parts[0][1], parts[0][2])
    runs: dict = {name: {sid: [] for sid, _, _ in parts} for name in subjects}
    order = list(subjects)
    for k in range(int(cfg.get("repeats", 3))):
        for sid, xyz, fea in parts:
            for name in (order if k % 2 == 0 else order[::-1]):
                runs[name][sid].append(once(name, xyz, fea))
    out = {}
    for name, per in runs.items():
        scenes = {sid: {"seconds": statistics.median(r["seconds"] for r in rs),
                        "geometry_seconds": statistics.median(r["geometry_seconds"] for r in rs),
                        "bytes": rs[0]["bytes"], "files": rs[0]["files"],
                        "symbols_equal": all(r["symbols_equal"] for r in rs),
                        "all_seconds": [r["seconds"] for r in rs]} for sid, rs in per.items()}
        out[name] = {"seconds": sum(v["seconds"] for v in scenes.values()),
                     "geometry_seconds": sum(v["geometry_seconds"] for v in scenes.values()), "dev": scenes}
    ratio = out[cfg["arm"]]["seconds"] / out[reference]["seconds"]
    return {"arm": cfg["arm"], "reference_arm": reference, "v_star": cfg.get("v_star"), "lam": float(cfg["lam"]),
            "seed": int(cfg["seed"]), "repeats": int(cfg.get("repeats", 3)), "ratio": ratio,
            "all_equal": all(v["symbols_equal"] for o in out.values() for v in o["dev"].values()), "subjects": out}


def main(argv=None) -> int:
    """GSCLAB_GPU_FRACTION caps the process's GPU memory (beside the other queues), as the COSA modules do."""
    import os

    argv = sys.argv[1:] if argv is None else argv
    fraction = os.environ.get("GSCLAB_GPU_FRACTION")
    if fraction:
        torch.cuda.set_per_process_memory_fraction(float(fraction))
    cfg = base.load_config(argv[0], argv[1:])
    register(cfg)
    out = Path(cfg["data.model_path"])
    mode = cfg.get("mode", "train")
    info = {"train": train, "decode_check": base.decode_checks, "heldout": heldout, "heldout_fm": heldout_fm,
            "decode_time": decode_time}[mode](cfg)
    (out / "results.json").write_text(json.dumps({"fcgs_geo": info}, indent=1))
    (out / "per_view.json").write_text(json.dumps({"fcgs_geo": {}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
