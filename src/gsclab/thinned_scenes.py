"""Thinned copies of DL3DV's 3DGS (docs/experiments/E096_fcgs_thinned_scenes.md): of every scene the share of its Gaussians that its training pictures need most ("top0.5"), or as many drawn at random
("random0.5"). Nothing is fitted again, and what stays is written as it was, in the file's order.

How much the pictures need a Gaussian: the sum over all pixels of all training views of its blending weight (its opacity there times what the Gaussians in front of it let through). 3DGS's rasteriser gives
it as a gradient: with one number per Gaussian as its colour, the derivative of the pixels' sum by that number.

    python -m gsclab.thinned_scenes official/5 top0.5,top0.25,random0.5 [--limit 1]          # one pass over a scene's training views; finished files are kept

A set of scenes in this shape has a name of its own, `<rule>:<set>` (`plys_of`), for the measurement of gsclab.fcgs_final, the pictures of gsclab.fcgs_rate_quality, the real files of
gsclab.fcgs_rate_files and FCGS's own bits of gsclab.fcgs_base_bits, which `by=` names:

    python -m gsclab.launch --exp E096 --name ... --module gsclab.thinned_scenes --config configs/fcgs/e093.yaml --output ... -- by=fcgs_final mode=scenes scene_set=top0.5:official/5 ..."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

from .paths import ROOT

FOLDER = ROOT / "outputs" / "E096" / "thinned"
TAIL = ("point_cloud", "iteration_30000", "point_cloud.ply")


def rule_of(rule: str) -> tuple[str, float]:
    m = re.fullmatch(r"(top|random)(0\.\d+)", rule)
    assert m, f"{rule}: top<share> or random<share>"
    return m[1], float(m[2])


def path_of(rule: str, ply: Path) -> Path:
    """Where a scene's thinned copy is: the same folders as the dataset's (subset, scene), so that its views are found."""
    rule_of(rule)
    return FOLDER / rule / ply.parents[3].name / ply.parents[2].name / Path(*TAIL)


def raw_rows(ply: Path) -> tuple[bytes, np.ndarray]:
    """(the header, the rows [N, columns] as the file holds them) of a 3DGS ply: single-precision numbers only."""
    with ply.open("rb") as f:
        head = b""
        while not head.endswith(b"end_header\n"):
            line = f.readline()
            assert line, f"{ply}: no header"
            head += line
        names = re.findall(rb"property (\w+) \w+", head)
        assert b"binary_little_endian" in head and set(names) == {b"float"}, f"{ply}: not 3DGS's own format"
        rows = np.fromfile(f, dtype="<f4").reshape(-1, len(names))
    assert len(rows) == int(re.search(rb"element vertex (\d+)", head)[1]), f"{ply}: cut short"
    return head, rows


def kept(rule: str, need: np.ndarray, sid: str) -> np.ndarray:
    """The rows that stay, in the file's order: the share with the largest need (ties by the file's order), or as many drawn by a generator of the scene's own."""
    kind, share = rule_of(rule)
    count = math.ceil(share * len(need))
    if kind == "random":
        seed = int.from_bytes(hashlib.sha256(sid.encode()).digest()[:8], "little")
        return np.sort(np.random.default_rng(seed).choice(len(need), count, replace=False))
    return np.sort(np.argsort(-need, kind="stable")[:count])


def needs(xyz, fea, views: list) -> np.ndarray:
    """[N] the sum of each Gaussian's blending weights over all pixels of the views."""
    import torch
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

    from . import fcgs_render as fr

    device, total = "cuda", torch.zeros(len(xyz), dtype=torch.float64)
    x = xyz.to(device)
    geo = fea[:, 48:56].to(device)
    opacity, scales, turns = torch.sigmoid(geo[:, :1]), torch.exp(geo[:, 1:4]), torch.nn.functional.normalize(geo[:, 4:8])
    means2d, black = torch.zeros_like(x), torch.zeros(3, device=device)
    for v in views:
        wv, full, centre = fr.matrices(v, device)
        settings = GaussianRasterizationSettings(
            image_height=v.height, image_width=v.width, tanfovx=math.tan(v.fovx * 0.5), tanfovy=math.tan(v.fovy * 0.5), bg=black, scale_modifier=1.0,
            viewmatrix=wv, projmatrix=full, sh_degree=0, campos=centre, prefiltered=False, debug=False)
        colour = torch.zeros((len(x), 3), device=device, requires_grad=True)
        out = GaussianRasterizer(raster_settings=settings)(means3D=x, means2D=means2d, shs=None, colors_precomp=colour, opacities=opacity, scales=scales, rotations=turns, cov3D_precomp=None)
        (out[0] if isinstance(out, tuple) else out)[0].sum().backward()
        total += colour.grad[:, 0].double().cpu()
    return total.numpy()


def make(ply: Path, rules: list[str]) -> dict:
    """A scene's thinned copies (the ones that are not there yet) and what is known of them."""
    from . import dl3dv_imgs as di
    from . import fcgs_bridge as fb
    from . import fcgs_render as fr
    from . import main_memory

    todo = [r for r in rules if not path_of(r, ply).with_suffix(".json").exists()]
    if not todo:
        return {}
    main_memory.wait_for(ply.stat().st_size / 248e6, f"the thinning of {ply.parents[2].name[:12]}")
    t0, sid = time.time(), ply.parents[2].name
    vs = fr.views(di.scene_dir(ply.parents[3].name, sid), "train")
    need = needs(*fb.read_gaussians_cpu(ply), vs)
    head, rows = raw_rows(ply)
    assert len(rows) == len(need) and np.isfinite(need).all() and need.min() >= 0, sid
    out = {}
    for rule in todo:
        stay, path = kept(rule, need, sid), path_of(rule, ply)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.with_suffix(".tmp").open("wb") as f:
            f.write(re.sub(rb"element vertex \d+", b"element vertex %d" % len(stay), head))
            rows[stay].tofile(f)
        os.replace(path.with_suffix(".tmp"), path)
        out[rule] = {"gaussians": len(rows), "kept": len(stay), "need_kept": float(need[stay].sum() / need.sum()), "never_seen": int((need == 0).sum()), "views": len(vs)}
        path.with_suffix(".json").write_text(json.dumps({"rule": rule, "scene": sid, "from": str(ply), **out[rule]}))
    print(f"[thinned] {sid[:12]}: {len(rows)} Gaussians, {len(vs)} views; " + "; ".join(f"{r} keeps {o['kept']} with {100 * o['need_kept']:.2f} % of the weight" for r, o in out.items())
          + f"; {time.time() - t0:.0f} s", flush=True)
    return out


def plys_of(name: str) -> list[Path]:
    """gsclab.fcgs_final's sets; `<rule>:<set>`: their thinned copies."""
    from . import fcgs_final as FN

    rule, _, of = name.rpartition(":")
    plys = SETS(of) if SETS else FN.plys_of(of)
    return [path_of(rule, p) for p in plys] if rule else plys


SETS = None                                                    # (fcgs_final.plys_of itself, once `run` has put this module's in its place)


def run(argv: list[str]) -> int:
    """gsclab.<by>'s main (the config, then key=value) for sets of thinned scenes too."""
    global SETS
    from importlib import import_module

    from . import fcgs_combined_train as CT
    from . import fcgs_final as FN

    by = [a.partition("=")[2] for a in argv if a.startswith("by=")]
    assert len(by) == 1 and by[0] in ("fcgs_final", "fcgs_fused", "fcgs_rate_files", "fcgs_rate_quality", "fcgs_base_bits"), by
    SETS, module = FN.plys_of, import_module(f"gsclab.{by[0]}")
    FN.plys_of = CT.plys_of = plys_of
    if hasattr(module, "plys_of"):
        module.plys_of = plys_of
    return module.main([a for a in argv if not a.startswith("by=")])


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[0].endswith(".yaml"):
        return run(argv)
    import torch

    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    rules = argv[1].split(",")
    for r in rules:
        rule_of(r)
    limit = int(argv[argv.index("--limit") + 1]) if "--limit" in argv else None
    for ply in plys_of(argv[0])[:limit]:
        make(ply, rules)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
