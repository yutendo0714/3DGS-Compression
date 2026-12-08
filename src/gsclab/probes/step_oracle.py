"""Probe (E024): headroom of per-anchor quantisation steps on a trained float run, with an oracle allocation.

ReCo-S (E022) learned almost no spatial allocation (std of ln g 0.03-0.07). This probe asks how much a per-anchor
allocation of the steps could save at all. On a finished float run (official, or Orbit-T folded into the official
coordinates as its compress() does), with the fp16 networks and the entropy model the encoder used, nothing
retrained:

1. sensitivity of every coded element j of the offsets, the Gaussian scaling and the features: the Gauss-Newton
   diagonal of the rendered training views (every 4th) at the decoded attributes, H_jj = sum over pixels of
   (dI/dx_j)^2, estimated with Rademacher projections (E[(d sum(eps * I) / dx_j)^2] = H_jj; pixels that the
   evaluation clamps are left out); the anchor's sensitivity in stream k is the mean over its coded elements, w_ik;
2. the oracle allocation l_ik = clip(alpha * (ln w_ik - m_k) / 2, -R, R) + beta, with m_k stream k's
   element-weighted mean of ln w_ik over anchors with w > 0 (anchors no training view sees get -R): the high-rate
   optimum at alpha = 1 (equal slopes, step^2 proportional to 1/w), coded as ReCo-S codes its factors
   (step 1/(s e^l), scale index + l/Delta, eval rounding), beta common to the three streams;
3. the three streams' bits under the trained entropy model (exact discretised Gaussians) and the test PSNR of the
   requantised attributes (COSA's evaluation: clamp, 8-bit rounding, mean over views).

For each oracle, beta is solved so that the three streams' bits equal the trained point's (alpha = 0, beta = 0);
the PSNR gain at equal bits becomes an equal-PSNR saving of the whole file through the local slope of the same
model's uniform curve (alpha = 0, beta = +-0.1, all three steps scaled together). The high-rate prediction of
the same allocation (bits change by l / ln 2 per element, distortion by w e^(-2l), beta matching the distortion)
is reported beside it. The oracle uses sensitivities the decoder does not have, and sending them is not charged:
an upper bound for allocations on the trained model, not for ones the training could adapt to.

    python -m gsclab.probes.step_oracle outputs/E013/mipnerf360/room/orbit_lmb0.002_rotsteps_seed0 ...
    python -m gsclab.probes.step_oracle --validate-only <run>     # the alpha = 0 reproduction checks only
"""
import argparse
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from ..bitstream import model_and_config_loader
from ..paths import OUTPUTS, ROOT, ensure_cosa_importable

EXP = "E024"
STREAMS = ("offset", "gaussian_scaling", "feat")
MODULES = ("scaffold_codec.train", "gsclab.models.cosa_orbit",    # official float, Orbit-T
           "gsclab.models.cosa_shared_prior",                     # E041's PD and E045's P (Orbit-L; E050)
           "gsclab.models.cosa_shared_film")                      # E042's SBF: the shared render MLP + FiLM (E070)
ORACLES = ((0.5, 2.0), (1.0, 2.0), (1.0, 4.0))                  # (alpha, R); R = 2 is ReCo-S's range
SLOPE_BETA = 0.1
TRAIN_EVERY = 4
DRAWS = 2
LOG2 = math.log(2.0)


# ---------------------------------------------------------------- loading

def load_cameras(cfg):
    """(training cameras, every TRAIN_EVERY-th; test cameras; 3DGS cameras_extent), images kept on the CPU."""
    from scene.dataset_readers import sceneLoadTypeCallbacks
    from utils.camera_utils import cameraList_from_camInfos

    data = cfg.data
    info = sceneLoadTypeCallbacks["Colmap"](data.source_path, data.images, data.eval, data.lod)
    args = SimpleNamespace(resolution=data.resolution, data_device="cpu")
    return (cameraList_from_camInfos(info.train_cameras[::TRAIN_EVERY], 1.0, args),
            cameraList_from_camInfos(info.test_cameras, 1.0, args), float(info.nerf_normalization["radius"]))


def load_model(run: Path):
    """The trained model as its compress() codes it: Orbit's gauge folded, networks rounded to fp16, eval mode."""
    ensure_cosa_importable()
    module = json.loads((run / "launch.json").read_text()).get("module", "")
    assert module in MODULES, f"{run}: {module!r} (official float, Orbit-T, shared-prior or shared-film runs only)"
    model_class, load_config = model_and_config_loader(run, int_codec=False)
    cfg = load_config(str(run / "config.yaml"))
    model = model_class(cfg.model).cuda()
    model.restore_model_state(torch.load(run / "checkpoints" / "final.pt", map_location="cpu", weights_only=False))
    model.eval()
    with torch.no_grad():
        if getattr(model, "orbit_active", False):
            model.fold_gauge()                    # the official coordinates (Q = I, d = 1), as compress() codes
        model.load_coded_model_state(model.coded_model_state())
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return cfg, model


@torch.no_grad()
def coded_elements(model):
    """({stream: x, mean, index, scale, anchor, flat} for every element the encoder codes, decoded log position
    scaling), from COSA's own rate pass in eval mode (`flat` indexes the attribute tensor)."""
    captured = {}
    bits_fn, quantise_fn = model.compute_attr_bits, model.quantize_position_scaling

    def capture_bits(*args):
        captured["args"] = args
        return bits_fn(*args)

    def capture_quantise(*args, **kwargs):
        out = quantise_fn(*args, **kwargs)
        captured["log_position_scaling"] = out[1]
        return out

    model.compute_attr_bits, model.quantize_position_scaling = capture_bits, capture_quantise
    try:
        model(1)
    finally:
        del model.compute_attr_bits, model.quantize_position_scaling
    (_, _, offset_mean, offset_index, gs_mean, gs_index, feat_mean, feat_index, offset_mask, anchor_mask,
     offset_scale, gs_scale, *_) = captured["args"]
    n = model.anchor.shape[0]
    anchors = torch.arange(n, device=model.anchor.device)
    coded = (anchor_mask > 0.5) if torch.is_tensor(anchor_mask) else torch.ones_like(anchors, dtype=torch.bool)
    elements = {}

    def add(stream, x, mean, index, scale, mask):
        flat = mask.reshape(-1).nonzero()[:, 0]
        owner = anchors.view(-1, *[1] * (x.dim() - 1)).expand_as(x).reshape(-1)[flat]
        elements[stream] = {"x": x.reshape(-1)[flat].float(), "mean": mean.reshape(-1)[flat].float(),
                            "index": index.reshape(-1)[flat].float(), "scale": scale.float(), "anchor": owner,
                            "flat": flat}

    add("offset", model.offset, offset_mean, offset_index, offset_scale,
        (offset_mask > 0.5)[:, :, None].expand_as(model.offset))
    add("gaussian_scaling", model.log_gaussian_scaling, gs_mean, gs_index, gs_scale,
        coded[:, None].expand_as(model.log_gaussian_scaling))
    add("feat", model.anchor_feat, feat_mean, feat_index, model.log_feat_coding_scale.exp() + 1e-8,
        coded[:, None].expand_as(model.anchor_feat))
    return elements, captured["log_position_scaling"]


# ---------------------------------------------------------------- coding at per-element step factors

def index_step() -> float:
    from scaffold_codec.entropy import GAUSSIAN_SCALE_LEVELS, GAUSSIAN_SCALE_MAX, GAUSSIAN_SCALE_MIN

    return math.log(GAUSSIAN_SCALE_MAX / GAUSSIAN_SCALE_MIN) / (GAUSSIAN_SCALE_LEVELS - 1)


def element_bits(e, log_step) -> torch.Tensor:
    """-log2 p of every element's symbol with steps 1/(s e^l) and the scale index shifted by l/Delta (ReCo-S)."""
    from scaffold_codec.entropy import gaussian_log_prob, indexed_gaussian_scale

    symbols = ((e["x"] - e["mean"]) * e["scale"] * log_step.exp()).round()
    index = (e["index"] + log_step / index_step()).round()
    return -gaussian_log_prob(symbols, indexed_gaussian_scale(index)) / LOG2


def requantised(e, log_step) -> torch.Tensor:
    step = e["scale"] * log_step.exp()
    return e["mean"] + ((e["x"] - e["mean"]) * step).round() / step


def per_element(elements, anchor_log_steps, beta):
    """{stream: l per coded element} from per-anchor factors ({stream: (N,)} or None for 0) plus beta."""
    out = {}
    for stream, e in elements.items():
        base = torch.zeros_like(e["x"]) if anchor_log_steps is None else anchor_log_steps[stream][e["anchor"]].float()
        out[stream] = base + beta
    return out


def stream_bits(elements, log_steps) -> dict:
    return {stream: float(element_bits(e, log_steps[stream]).double().sum()) for stream, e in elements.items()}


def attributes(model, elements, log_position_scaling, log_steps):
    """The attributes the decoder reconstructs at these step factors, as raw_attrs() orders them."""
    tensors = {"feat": model.anchor_feat.detach().clone(), "offset": model.offset.detach().clone(),
               "gaussian_scaling": model.log_gaussian_scaling.detach().clone()}
    for stream, e in elements.items():
        tensors[stream].view(-1)[e["flat"]] = requantised(e, log_steps[stream]).to(tensors[stream].dtype)
    return tensors["feat"], tensors["offset"], log_position_scaling, tensors["gaussian_scaling"]


# ---------------------------------------------------------------- rendering

@torch.no_grad()
def test_psnr(model, cameras, attrs) -> float:
    from scaffold_codec.renderer import prefilter_voxel, render
    from utils.image_utils import psnr

    pipe, background = SimpleNamespace(debug=False), torch.zeros(3, device="cuda")
    values = []
    for camera in cameras:
        visible = prefilter_voxel(camera, model, pipe, background, attrs)
        image = render(camera, model, pipe, background, attrs=attrs, visible_mask=visible)["render"].clamp(0.0, 1.0)
        image = (image * 255).round() / 255
        values.append(psnr(image, camera.original_image.cuda()).mean())
    return float(torch.stack(values).mean())


def sensitivities(model, attrs, cameras, seed: int = 0) -> dict:
    """{stream: Gauss-Newton diagonal of the rendered views per element of the attribute tensor (flattened)}."""
    from scaffold_codec.renderer import prefilter_voxel, render

    pipe, background = SimpleNamespace(debug=False), torch.zeros(3, device="cuda")
    feat, offset, log_position_scaling, gaussian_scaling = (a.detach().clone() for a in attrs)
    leaves = {"feat": feat.requires_grad_(True), "offset": offset.requires_grad_(True),
              "gaussian_scaling": gaussian_scaling.requires_grad_(True)}
    accumulated = {name: torch.zeros(leaf.numel(), dtype=torch.float64, device="cuda") for name, leaf in leaves.items()}
    generator = torch.Generator(device="cuda").manual_seed(seed)
    for camera in cameras:
        graph_attrs = (leaves["feat"], leaves["offset"], log_position_scaling, leaves["gaussian_scaling"])
        with torch.no_grad():
            visible = prefilter_voxel(camera, model, pipe, background, tuple(a.detach() for a in graph_attrs))
        image = render(camera, model, pipe, background, attrs=graph_attrs, visible_mask=visible)["render"]
        inside = ((image > 0.0) & (image < 1.0)).float()
        for draw in range(DRAWS):
            signs = torch.randint(0, 2, image.shape, generator=generator, device="cuda").float() * 2.0 - 1.0
            grads = torch.autograd.grad((signs * inside * image).sum(), list(leaves.values()),
                                        retain_graph=draw < DRAWS - 1, allow_unused=True)
            for name, grad in zip(leaves, grads):
                if grad is not None:
                    accumulated[name] += grad.reshape(-1).double().square()
        del image, inside
    return {name: value / (len(cameras) * DRAWS) for name, value in accumulated.items()}


# ---------------------------------------------------------------- the oracle

def anchor_sensitivity(e, h, n):
    """(per-anchor mean sensitivity of the coded elements, coded element count per anchor)."""
    values = h[e["flat"]]
    total = torch.zeros(n, dtype=torch.float64, device=values.device).index_add_(0, e["anchor"], values)
    count = torch.zeros(n, dtype=torch.float64, device=values.device).index_add_(0, e["anchor"], torch.ones_like(values))
    return total / count.clamp_min(1.0), count


def oracle_log_steps(w, count, alpha, bound):
    """Per-anchor l = clip(alpha (ln w - m) / 2, +-R); anchors with w = 0 get -R; m over coded anchors with w > 0."""
    seen = (count > 0) & (w > 0)
    log_w = torch.where(seen, w.clamp_min(1e-300).log(), torch.zeros_like(w))
    m = (count[seen] * log_w[seen]).sum() / count[seen].sum()
    ell = (alpha * 0.5 * (log_w - m)).clamp(-bound, bound)
    return torch.where(seen, ell, torch.full_like(ell, -bound))


def solve_beta(elements, anchor_log_steps, target_bits, low=-2.0, high=2.0, iterations=32) -> float:
    for _ in range(iterations):
        middle = 0.5 * (low + high)
        if sum(stream_bits(elements, per_element(elements, anchor_log_steps, middle)).values()) > target_bits:
            high = middle
        else:
            low = middle
    return 0.5 * (low + high)


def high_rate_saving_bits(elements, h, anchor_log_steps) -> float:
    """High-rate prediction: bits saved by the allocation at the uniform allocation's distortion."""
    distortion0, distortion, ell_sum = 0.0, 0.0, 0.0
    for stream, e in elements.items():
        w = h[stream][e["flat"]] / float(e["scale"]) ** 2
        ell = anchor_log_steps[stream][e["anchor"]]
        distortion0 += float(w.sum())
        distortion += float((w * torch.exp(-2.0 * ell)).sum())
        ell_sum += float(ell.sum())
    beta = 0.5 * math.log(distortion / distortion0)
    count = sum(e["x"].numel() for e in elements.values())
    return -(ell_sum + beta * count) / LOG2


def spread(w, count) -> dict:
    """Spread of the unclipped high-rate optimum (ln w - m)/2 over coded anchors with w > 0."""
    seen = (count > 0) & (w > 0)
    half = 0.5 * w[seen].log()
    weights = count[seen] / count[seen].sum()
    mean = (weights * half).sum()
    q = torch.quantile((half - mean).float().cpu(), torch.tensor([0.05, 0.5, 0.95]))
    return {"std": float(((weights * (half - mean) ** 2).sum()).sqrt()), "p5": float(q[0]), "p50": float(q[1]),
            "p95": float(q[2]), "unseen_share": float(1.0 - seen.sum() / (count > 0).sum())}


# ---------------------------------------------------------------- per run

def probe(run: Path, validate_only: bool) -> dict:
    start = time.time()
    cfg, model = load_model(run)
    train_cameras, test_cameras, extent = load_cameras(cfg)
    model.distance_scale = extent
    elements, log_position_scaling = coded_elements(model)
    ledger = json.loads((run / "ledger.json").read_text())
    results = json.loads((run / "results.json").read_text())
    reported_psnr = next(iter(results.values()))["PSNR"]
    zero = per_element(elements, None, 0.0)
    bits0 = stream_bits(elements, zero)
    psnr0 = test_psnr(model, test_cameras, attributes(model, elements, log_position_scaling, zero))
    report = {"run": str(run.relative_to(ROOT)) if run.is_relative_to(ROOT) else str(run),
              "total_bytes": ledger["total"], "anchors": int(model.anchor.shape[0]), "distance_scale": extent,
              "validation": {"psnr": psnr0, "reported_psnr": reported_psnr,
                             "streams": {s: {"model_bytes": bits0[s] / 8, "actual_bytes": ledger[s]} for s in STREAMS}},
              "elements": {s: int(e["x"].numel()) for s, e in elements.items()}}
    if validate_only:
        report["seconds"] = time.time() - start
        return report

    total0 = sum(bits0.values())

    def whole_file_log(bits):
        return math.log(ledger["total"] + (bits - total0) / 8.0)

    slope_points = []
    for beta in (-SLOPE_BETA, SLOPE_BETA):
        log_steps = per_element(elements, None, beta)
        bits = sum(stream_bits(elements, log_steps).values())
        slope_points.append((whole_file_log(bits), test_psnr(model, test_cameras,
                                                             attributes(model, elements, log_position_scaling, log_steps))))
    slope = (slope_points[1][1] - slope_points[0][1]) / (slope_points[1][0] - slope_points[0][0])   # dB per ln(size)
    report["uniform_slope_db_per_ln_size"] = slope
    report["uniform_points"] = [{"beta": b, "ln_size_change": p[0] - math.log(ledger["total"]), "d_psnr": p[1] - psnr0}
                                for b, p in zip((-SLOPE_BETA, SLOPE_BETA), slope_points)]

    h = sensitivities(model, attributes(model, elements, log_position_scaling, zero), train_cameras)
    n = model.anchor.shape[0]
    anchor_w = {s: anchor_sensitivity(e, h[s], n) for s, e in elements.items()}
    report["optimum_spread"] = {s: spread(*anchor_w[s]) for s in STREAMS}
    report["oracles"] = []
    for alpha, bound in ORACLES:
        ell = {s: oracle_log_steps(*anchor_w[s], alpha, bound) for s in STREAMS}
        beta = solve_beta(elements, ell, total0)
        log_steps = per_element(elements, ell, beta)
        bits = stream_bits(elements, log_steps)
        psnr = test_psnr(model, test_cameras, attributes(model, elements, log_position_scaling, log_steps))
        gain = psnr - psnr0
        shifted = {s: ell[s] + beta for s in STREAMS}
        report["oracles"].append({
            "alpha": alpha, "range": bound, "beta": beta, "bytes_change": (sum(bits.values()) - total0) / 8.0,
            "stream_bytes_change": {s: (bits[s] - bits0[s]) / 8.0 for s in STREAMS},
            "d_psnr": gain, "equal_psnr_saving": 1.0 - math.exp(-gain / slope),
            "high_rate_saving": high_rate_saving_bits(elements, h, shifted) / 8.0 / ledger["total"],
            "clipped_share": {s: float((ell[s].abs() >= bound - 1e-6)[anchor_w[s][1] > 0].float().mean()) for s in STREAMS}})
    report["seconds"] = time.time() - start
    return report


def print_report(report: dict):
    v = report["validation"]
    print(report["run"], f"({report['anchors']:,} anchors, {report['total_bytes']:,} B)")
    print(f"  PSNR at the trained steps: {v['psnr']:.3f} (results.json {v['reported_psnr']:.3f})")
    for s, row in v["streams"].items():
        print(f"  {s:17s} model {row['model_bytes']:>11,.0f} B, actual {row['actual_bytes']:>9,} B "
              f"({100 * (row['model_bytes'] / row['actual_bytes'] - 1):+.2f}%)")
    if "oracles" not in report:
        return
    print(f"  uniform slope: {report['uniform_slope_db_per_ln_size']:.3f} dB per ln(size)")
    for s, row in report["optimum_spread"].items():
        print(f"  {s:17s} optimum (ln w - m)/2: std {row['std']:.3f}, 5/50/95% {row['p5']:+.2f} / {row['p50']:+.2f} / "
              f"{row['p95']:+.2f}, unseen {100 * row['unseen_share']:.1f}%")
    for o in report["oracles"]:
        print(f"  oracle alpha {o['alpha']}, R {o['range']}: dPSNR {o['d_psnr']:+.4f} dB at {o['bytes_change']:+,.0f} B -> "
              f"equal-PSNR saving {100 * o['equal_psnr_saving']:.2f}% (high-rate prediction {100 * o['high_rate_saving']:.2f}%)")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)
    for run in args.runs:
        run = (run if run.is_absolute() else ROOT / run).resolve()
        report = probe(run, args.validate_only)
        print_report(report)
        if not args.validate_only:
            out = OUTPUTS / EXP / run.relative_to(OUTPUTS) / "step_oracle.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(report, indent=2))
            print(f"  wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
