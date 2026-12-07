"""Probe (E067, docs/experiments/E067_anchor_pruning.md; Set's next form without training; descriptive): how much an
encoder could gain by not sending the anchors whose rendered contribution is the smallest for their bits, on a
finished O3 run. No training.

COSA's attribute contexts are per anchor (the coordinate MLP and the anchor's own latent hyperprior), so leaving an
anchor out removes exactly its own attribute bits, and the geometry stream loses one point. COSA's training already
drops the anchors whose mask has no active slot, but its rate term weighs neither the geometry stream (8-13% of the
file) nor the exact RD trade-off of a whole anchor. Per anchor a:
  - bits_a: the coder bits of its coded elements (features, Gaussian scaling, active offsets;
    gsclab.probes.coder_rate) plus an equal share of the streams coded per anchor that are not counted per element
    here (anchor latents, position scaling, mask) and of the geometry stream (from the run's ledger);
  - dSSE_a: a gate g_a on the anchor's neural opacities (the opacity MLP's outputs times g_a; g = 1 is the trained
    model), over every 4th training view with the decoded attributes: dSSE_a = -dSSE/dg_a + ||dI/dg_a||^2, the
    quadratic model of the squared error when the anchor's contribution is removed (the second term by Hutchinson
    draws, as gsclab.probes.step_oracle.sensitivities).
The anchors sorted by dSSE_a / bits_a: removing the first p% (p = 0.5, 1, 2, 4, 8) predicts a PSNR change on those
training views (the summed dSSE as a change of their MSE) and the bits saved; the predicted net gain at matched size
is dPSNR - k ln(size ratio), k the local slope of the run's own curve (its scene and seed's three lambdas).
--exact P (repeatable): the anchors are removed (the first P% of the order) and O3's official container is written, decoded by
a fresh decoder (the decoded anchors checked against the kept ones) and evaluated on the test views (8-bit renders,
PSNR), against the same pipeline without removal (whose container is the run's scene.bin, byte for byte).
Writes outputs/E067/explore/<the run's path under outputs/>/anchor_pruning.json.

    python -m gsclab.capped --gpu-fraction 0.1875 --threads 4 gsclab.probes.anchor_pruning <runs...> --exact 1 --exact 4
"""
import argparse
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from ..paths import OUTPUTS, ROOT, ensure_cosa_importable

EXP = "E067"
FRACTIONS = (0.005, 0.01, 0.02, 0.04, 0.08)
DRAWS = 2
UNIFORM_STREAMS = ("anchor_latent", "position_scaling", "offset_mask", "geom")
PER_ANCHOR = ("anchor_feat", "offset", "offset_mask_logits", "log_position_scaling", "log_gaussian_scaling",
              "anchor_latents")


def output_path(run: Path) -> Path:
    return OUTPUTS / EXP / "explore" / run.resolve().relative_to(OUTPUTS.resolve()) / "anchor_pruning.json"


def own_slope(run: Path) -> float:
    """The local slope dPSNR / d ln(bytes) of the run's own curve at its lambda (the scene and seed's three runs, the
    same directory names with the other lambdas)."""
    from ..analysis import two_seeds as ts
    lambdas = ts.LAMBDAS[ts.DATASET]
    this = next(lam for lam in lambdas if f"lmb{lam}_" in run.name)
    curve = []
    for lam in lambdas:
        r = run.parent / run.name.replace(f"lmb{this}_", f"lmb{lam}_")
        stored = next(iter(json.loads((r / "results.json").read_text()).values()))
        curve.append({"bytes": (r / "scene.bin").stat().st_size, "PSNR": float(stored["PSNR"])})
    return ts.slopes(curve)[lambdas.index(this)]


def removal_estimates(model, attrs, cameras, seed: int = 0, parts: bool = False):
    """(dSSE per anchor over the views (float64), the views' SSE, their sample count[, dSSE/dg, ||dI/dg||^2])."""
    from scaffold_codec.renderer import prefilter_voxel, render
    pipe, background = SimpleNamespace(debug=False), torch.zeros(3, device="cuda")
    n = model.anchor.shape[0]
    gate = torch.ones(n, device="cuda", requires_grad=True)
    now = {}
    handle = model.mlp_opacity.register_forward_hook(
        lambda module, inputs, output: output * gate[now["visible"]][:, None])
    first = torch.zeros(n, dtype=torch.float64, device="cuda")
    second = torch.zeros_like(first)
    sse_total, samples = 0.0, 0
    generator = torch.Generator(device="cuda").manual_seed(seed)
    try:
        for camera in cameras:
            with torch.no_grad():
                visible = prefilter_voxel(camera, model, pipe, background, attrs)
            now["visible"] = visible
            image = render(camera, model, pipe, background, attrs=attrs, visible_mask=visible)["render"]
            target = camera.original_image.cuda()
            sse = (image.clamp(0.0, 1.0) - target).square().sum()
            grad, = torch.autograd.grad(sse, gate, retain_graph=True, allow_unused=True)
            if grad is not None:
                first += grad.double()
            inside = ((image > 0.0) & (image < 1.0)).float()
            for draw in range(DRAWS):
                signs = torch.randint(0, 2, image.shape, generator=generator, device="cuda").float() * 2.0 - 1.0
                grad, = torch.autograd.grad((signs * inside * image).sum(), gate, retain_graph=draw < DRAWS - 1,
                                            allow_unused=True)
                if grad is not None:
                    second += grad.double().square() / DRAWS
            sse_total += float(sse.detach())
            samples += image.numel()
            del image, target, sse, inside
    finally:
        handle.remove()
    if parts:
        return second - first, sse_total, samples, first, second
    return second - first, sse_total, samples


def group_curvature(model, attrs, cameras, group, eps: float = 0.01) -> float:
    """||sum over the group of dI/dg||^2 over the views, by a finite difference of the gate (the group's quadratic term
    with the cross terms between its anchors, which the per-anchor estimate leaves out)."""
    n = model.anchor.shape[0]
    from scaffold_codec.renderer import prefilter_voxel, render
    pipe, background = SimpleNamespace(debug=False), torch.zeros(3, device="cuda")
    ones = torch.ones(n, device="cuda")
    moved = ones.clone()
    moved[group] = 1.0 - eps
    now = {"gate": ones}
    handle = model.mlp_opacity.register_forward_hook(
        lambda module, inputs, output: output * now["gate"][now["visible"]][:, None])
    total = 0.0
    try:
        with torch.no_grad():
            for camera in cameras:
                now["visible"] = prefilter_voxel(camera, model, pipe, background, attrs)
                images = []
                for gate in (ones, moved):
                    now["gate"] = gate
                    images.append(render(camera, model, pipe, background, attrs=attrs,
                                         visible_mask=now["visible"])["render"].double())
                inside = ((images[0] > 0.0) & (images[0] < 1.0)).double()
                total += float((inside * (images[0] - images[1]) / eps).square().sum())
    finally:
        handle.remove()
    return total


def anchor_bits(model, elements, ledger: dict) -> tuple[torch.Tensor, float]:
    """(bits per anchor, the equal share of each anchor in UNIFORM_STREAMS)."""
    from .coder_rate import coder_element_bits as rate
    n = model.anchor.shape[0]
    bits = torch.zeros(n, dtype=torch.float64, device="cuda")
    for e in elements.values():
        bits.index_add_(0, e["anchor"], rate(e, torch.zeros_like(e["x"])).double())
    shared = 8.0 * sum(ledger[s] for s in UNIFORM_STREAMS) / n
    return bits + shared, shared


@torch.no_grad()
def keep_anchors(model, keep: torch.Tensor) -> None:
    """Leave out the anchors where `keep` is False (every per-anchor tensor; the order, Morton's, is kept)."""
    for name in PER_ANCHOR:
        p = getattr(model, name)
        setattr(model, name, nn.Parameter(p.detach()[keep].contiguous(), requires_grad=False))
    model.set_anchor(model.anchor.detach()[keep])
    model.hard_offset_mask = model.hard_offset_mask[keep]
    model.anchor_coords = model.anchor_coords[keep].contiguous()
    model.initialize_anchor_buffers()


@torch.no_grad()
def exact(run: Path, cfg, keep, cameras) -> dict:
    """O3's container of the trained state with only the kept anchors: its size, and the test PSNR of its decode."""
    from .. import reco_recode as rr
    from ..models import cosa_orbit
    from .step_oracle import test_psnr
    model = rr.trained(run, cosa_orbit, cfg)
    if keep is not None:
        keep_anchors(model, keep)
    kept = model.anchor.detach().clone()
    data = model.compress()
    del model
    torch.cuda.empty_cache()
    decoder = cosa_orbit.CompressedGaussianModel(cfg.model).cuda()
    decoder.decompress(data)
    decoder.eval()
    same = bool(torch.equal(decoder.anchor, kept))
    psnr = test_psnr(decoder, cameras, decoder.raw_attrs())
    del decoder
    torch.cuda.empty_cache()
    return {"bytes": len(data), "test_psnr": psnr, "anchors_as_kept": same}


def probe(run: Path, exact_percents=()) -> dict:
    ensure_cosa_importable()
    from .. import reco_recode as rr
    from ..models import cosa_orbit
    from .step_oracle import attributes, coded_elements, load_cameras

    start = time.time()
    cfg = cosa_orbit.load_config(str(run / "config.yaml"))
    model = rr.trained(run, cosa_orbit, cfg)
    train_cameras, test_cameras, _ = load_cameras(cfg)
    elements, lps = coded_elements(model)
    zero = {s: torch.zeros_like(e["x"]) for s, e in elements.items()}
    attrs = attributes(model, elements, lps, zero)
    ledger = json.loads((run / "ledger.json").read_text())
    file_bits = 8.0 * (run / "scene.bin").stat().st_size
    bits, shared = anchor_bits(model, elements, ledger)
    dsse, sse, samples = removal_estimates(model, attrs, train_cameras)
    n = model.anchor.shape[0]
    del model, elements, attrs, zero
    torch.cuda.empty_cache()
    k = own_slope(run)
    order = torch.argsort(dsse / bits)
    mse = sse / samples
    report = {"run": str(run.relative_to(ROOT)), "anchors": n, "file_bytes": file_bits / 8, "slope": k,
              "train_views": len(train_cameras), "train_mse": mse, "shared_bits_per_anchor": shared,
              "mean_bits_per_anchor": float(bits.mean()), "removal_improves": int((dsse <= 0).sum()),
              "predicted": {}}
    for p in FRACTIONS:
        removed = order[:round(p * n)]
        saved = float(bits[removed].sum())
        d_sse = float(dsse[removed].sum())
        d_psnr = -10.0 * math.log10(1.0 + d_sse / sse)
        ratio = 1.0 - saved / file_bits
        report["predicted"][str(p)] = {"anchors": int(removed.numel()), "bits_saved_share": saved / file_bits,
                                       "d_psnr_train": d_psnr, "net": d_psnr - k * math.log(ratio)}
    if exact_percents:
        reference = exact(run, cfg, None, test_cameras)
        reference["reproduces_scene_bin"] = reference["bytes"] == round(file_bits / 8)
        report["exact"] = {"reference": reference}
        for percent in exact_percents:
            keep = torch.ones(n, dtype=torch.bool, device="cuda")
            keep[order[:round(percent / 100 * n)]] = False
            r = exact(run, cfg, keep, test_cameras)
            r["d_psnr_test"] = r["test_psnr"] - reference["test_psnr"]
            r["size_ratio"] = r["bytes"] / reference["bytes"]
            r["net"] = r["d_psnr_test"] - k * math.log(r["size_ratio"])
            report["exact"][str(percent)] = r
    report["seconds"] = round(time.time() - start, 1)
    return report


def gated_sse(model, attrs, cameras, gate) -> list[float]:
    """Per view, the SSE with the anchors' neural opacities times `gate` (0: the anchor left out, as removal does in
    the renderer: its Gaussians fail the opacity > 0 selection)."""
    from scaffold_codec.renderer import prefilter_voxel, render
    pipe, background = SimpleNamespace(debug=False), torch.zeros(3, device="cuda")
    now = {}
    handle = model.mlp_opacity.register_forward_hook(
        lambda module, inputs, output: output * gate[now["visible"]][:, None])
    values = []
    try:
        with torch.no_grad():
            for camera in cameras:
                now["visible"] = prefilter_voxel(camera, model, pipe, background, attrs)
                image = render(camera, model, pipe, background, attrs=attrs, visible_mask=now["visible"])["render"]
                values.append(float((image.clamp(0.0, 1.0) - camera.original_image.cuda()).square().sum()))
    finally:
        handle.remove()
    return values


def clustered(coords: torch.Tensor, group: torch.Tensor, radius: int) -> float:
    """The share of the group's anchors with another member within `radius` voxels (Chebyshev, on the anchor grid)."""
    cells = {tuple(c) for c in coords[group].tolist()}
    span = range(-radius, radius + 1)
    near = 0
    for x, y, z in cells:
        near += any((x + i, y + j, z + k) in cells for i in span for j in span for k in span if (i, j, k) != (0, 0, 0))
    return near / max(len(cells), 1)


def spread(order: torch.Tensor, coords: torch.Tensor, count: int, radius: int) -> torch.Tensor:
    """The first `count` anchors of the order, skipping any within `radius` voxels (Chebyshev) of one already picked."""
    taken, picked = set(), []
    span = range(-radius, radius + 1)
    points = coords.tolist()
    for a in order.tolist():
        x, y, z = points[a]
        if (x, y, z) in taken:
            continue
        picked.append(a)
        if len(picked) == count:
            break
        taken.update((x + i, y + j, z + k) for i in span for j in span for k in span)
    return torch.tensor(picked, device=order.device)


def check(run: Path, singles: int = 12) -> dict:
    """Diagnosis of the estimate (descriptive; E067's notes): on the same training views, the predicted dSSE against
    the exact one (the gate set to 0) for groups (the first 0.5% and 1% of the order, the same spread 1, 2 and 4
    voxels apart, a random 0.5%, the last 0.5%, and the anchors with the smallest contribution ||dI/dg||^2 per bit) and
    single anchors (from the head of the order, around dSSE = 0, at random); for some groups the quadratic estimate
    with the cross terms between their anchors (group_curvature); and the training-view SSE of the decoded container
    with the first 0.5% removed (the probe's exact path) against the gate's."""
    ensure_cosa_importable()
    from scaffold_codec.renderer import prefilter_voxel
    from .. import reco_recode as rr
    from ..models import cosa_orbit
    from .step_oracle import attributes, coded_elements, load_cameras

    start = time.time()
    cfg = cosa_orbit.load_config(str(run / "config.yaml"))
    model = rr.trained(run, cosa_orbit, cfg)
    cameras, _, _ = load_cameras(cfg)
    elements, lps = coded_elements(model)
    attrs = attributes(model, elements, lps, {s: torch.zeros_like(e["x"]) for s, e in elements.items()})
    ledger = json.loads((run / "ledger.json").read_text())
    bits, _ = anchor_bits(model, elements, ledger)
    dsse, sse, _, first, second = removal_estimates(model, attrs, cameras, parts=True)
    n = model.anchor.shape[0]
    order = torch.argsort(dsse / bits)
    contribution = torch.argsort(second / bits)
    ones = torch.ones(n, device="cuda")
    base = gated_sse(model, attrs, cameras, ones)
    pipe, background = SimpleNamespace(debug=False), torch.zeros(3, device="cuda")
    with torch.no_grad():
        visible = torch.stack([prefilter_voxel(c, model, pipe, background, attrs) for c in cameras])
    generator = torch.Generator(device="cuda").manual_seed(0)
    report = {"run": str(run.relative_to(ROOT)), "anchors": n, "train_sse": sse, "sum_check": sum(base),
              "zero_estimates": int((dsse == 0).sum()), "never_visible": int((~visible.any(0)).sum()), "groups": {}}
    count = round(0.005 * n)
    coords = model.anchor_coords
    groups = {"first 0.5%": order[:count], "first 1%": order[:2 * count], "last 0.5%": order[-count:],
              "random 0.5%": torch.randperm(n, generator=generator, device="cuda")[:count]}
    groups.update({f"first 0.5%, {r} voxels apart": spread(order, coords, count, r) for r in (1, 2, 4)})
    groups.update({f"least contribution {p:g}%": contribution[:round(p / 100 * n)] for p in (0.25, 0.5, 1, 2)})
    with_cross = ("first 0.5%", "random 0.5%", "least contribution 0.5%")
    for name, group in groups.items():
        gate = ones.clone()
        gate[group] = 0.0
        exact_sse = sum(gated_sse(model, attrs, cameras, gate))
        report["groups"][name] = {"anchors": int(group.numel()), "predicted": float(dsse[group].sum()),
                                  "exact": exact_sse - sum(base), "bits": float(bits[group].sum()),
                                  "near_1": clustered(coords, group, 1), "near_2": clustered(coords, group, 2),
                                  "last_rank": int(torch.argsort(order)[group].max())}
        if name in with_cross:
            report["groups"][name]["predicted_with_cross_terms"] = (
                -float(first[group].sum()) + group_curvature(model, attrs, cameras, group))
    crossing = int(torch.searchsorted((dsse / bits)[order].contiguous(), torch.zeros(1, device="cuda", dtype=dsse.dtype)))
    picks = {"head": order[:singles], "around zero": order[max(crossing - singles // 2, 0):crossing + singles // 2],
             "random": torch.randperm(n, generator=generator, device="cuda")[:singles]}
    report["singles"] = {}
    for name, anchors in picks.items():
        rows = []
        for a in anchors.tolist():
            views = visible[:, a].nonzero()[:, 0].tolist()
            gate = ones.clone()
            gate[a] = 0.0
            after = gated_sse(model, attrs, [cameras[v] for v in views], gate)
            rows.append({"anchor": a, "views": len(views), "predicted": float(dsse[a]),
                         "exact": sum(after) - sum(base[v] for v in views), "bits": float(bits[a])})
        report["singles"][name] = rows
    del model, elements, attrs
    torch.cuda.empty_cache()
    keep = torch.ones(n, dtype=torch.bool, device="cuda")
    keep[groups["first 0.5%"]] = False
    for name, kept in (("codec, nothing removed", None), ("codec, first 0.5% removed", keep)):
        model = rr.trained(run, cosa_orbit, cfg)
        if kept is not None:
            keep_anchors(model, kept)
        data = model.compress()
        del model
        decoder = cosa_orbit.CompressedGaussianModel(cfg.model).cuda()
        decoder.decompress(data)
        decoder.eval()
        report["groups"][name] = {"bytes": len(data),
                                  "sse": sum(gated_sse(decoder, decoder.raw_attrs(), cameras,
                                                       torch.ones(decoder.anchor.shape[0], device="cuda")))}
        del decoder
        torch.cuda.empty_cache()
    report["seconds"] = round(time.time() - start, 1)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--exact", type=float, action="append", default=[],
                        help="a percentage of anchors to remove and evaluate exactly (repeat the option)")
    parser.add_argument("--check", action="store_true",
                        help="the estimate against exact removals on the same training views (check.json)")
    args = parser.parse_args(argv)
    if args.check:
        for run in args.runs:
            run = run.resolve()
            report = check(run)
            out = output_path(run).with_name("check.json")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(report, indent=1))
            print(json.dumps({k: v for k, v in report.items() if k != "singles"}, indent=1), flush=True)
            for name, rows in report["singles"].items():
                print(name, [(r["views"], round(r["predicted"], 4), round(r["exact"], 4)) for r in rows], flush=True)
        return
    for run in args.runs:
        run = run.resolve()
        out = output_path(run)
        report = probe(run, tuple(args.exact))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=1))
        cells = ", ".join(f"{100 * float(p):g}%: {v['bits_saved_share'] * 100:.2f}% bits, {v['d_psnr_train']:+.4f} dB, "
                          f"net {v['net']:+.4f}" for p, v in report["predicted"].items())
        exact_cells = "; ".join(f"exact {p}%: {v['size_ratio'] - 1:+.3%} size, {v['d_psnr_test']:+.4f} dB, net {v['net']:+.4f}"
                                for p, v in report.get("exact", {}).items() if p != "reference")
        print(f"[anchor_pruning] {report['run']}: {report['anchors']:,} anchors, {report['removal_improves']:,} predicted "
              f"to improve when removed; predicted {cells}" + (f"; {exact_cells}" if exact_cells else "")
              + f"; {report['seconds']:.0f} s", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
