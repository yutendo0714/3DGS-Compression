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


def removal_estimates(model, attrs, cameras, seed: int = 0):
    """(dSSE per anchor over the views (float64), the views' SSE, their sample count)."""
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
    return second - first, sse_total, samples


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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--exact", type=float, action="append", default=[],
                        help="a percentage of anchors to remove and evaluate exactly (repeat the option)")
    args = parser.parse_args(argv)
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
