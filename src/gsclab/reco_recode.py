"""E060 (docs/experiments/E060_reco_posthoc.md): ReCo-P. A finished O3 run is coded again from its trained state with
per-anchor quantisation steps from a predictor that the encoder fits after training (no training). Per run:

  1. the trained state (checkpoints/final.pt; the header's distance scale) in gsclab.models.cosa_reco_posthoc with
     the step head at zero, Orbit's gauge folded and the networks rounded to fp16 as compress() codes them;
  2. the coded elements of the offsets, the Gaussian scaling and the features with their coder bits
     (gsclab.probes.step_oracle.coded_elements, gsclab.probes.coder_rate), and the Gauss-Newton sensitivities of
     the training views (every 4th) at the decoded attributes (step_oracle.sensitivities, E024-E029's); per stream,
     an anchor's ln w is the mean over its coded elements, fitted where w > 0;
  3. per stream, ridge regression of ln w (E029's: penalty 1e-2 x rows, design [x, x^2, 1]) on the head's inputs
     x, the standardised [fused context c (24), dequantised log position scaling, active offsets]; the head
     l = clamp(ALPHA/2 (y_hat - m), +-RANGE) + beta, m the element-weighted mean of y_hat over the fitted anchors,
     beta common to the three streams and solved (bisection) so that their coder bits do not exceed the trained
     point's; every head number rounded to fp16 as compress() codes it, beta solved after the rounding;
  4. the container (ReCo-P), decoded by a fresh decoder of the class. The decoded geometry, anchor latents, mask and
     position scaling must be identical to COSA's decode of the run's scene.bin, and the decoder must derive the
     encoder's step factors exactly. The decoded offsets, Gaussian scaling and features must be within half of
     their per-anchor step of the encoder's values. The ledger's components must sum to the container's size;
  5. the test views of the ReCo-P decode and of the reference, COSA's decode of the run's scene.bin (its size is the
     reference's; ReCo-P's size includes the head): COSA's evaluate_views' PSNR, SSIM and LPIPS with its operations,
     in two passes (render_pass with the model on the GPU, lpips_pass after it is freed: LPIPS on a 1.6K view takes
     about 3 GB of the probe's 4.5 GB);
  6. descriptive, without a container: the test PSNR at equal bits of the requantised attributes with the head's
     factors (it should equal step 5's) and with the oracle w(0.5) (the true sensitivities, anchors no training view
     sees at -RANGE, the same beta rule), the prediction R^2 (in sample, and cross-fitted as E029), and the spread
     of the factors.

outputs/E060/<the run's path under outputs/>/: scene_recop.bin, reco_recode.json. Each run also gets a W&B
analysis run (group E060) and a line in docs/experiments/runs.jsonl.

    python -m gsclab.capped --gpu-fraction 0.1875 --threads 4 gsclab.reco_recode outputs/E023/mipnerf360/counter/...
    python -m gsclab.reco_recode --trial outputs/E023/...   # the zero head's container vs the run's, then one run
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .mask_recode import SOURCE_MODULES, source_module
from .paths import OUTPUTS, ROOT, ensure_cosa_importable

EXP = "E060"
STREAMS = ("offset", "gaussian_scaling", "feat")     # the head's columns, in this order
ALPHA = 0.5                                          # E029's best form on the development scenes: pred(0.5)
RANGE = 2.0                                          # ReCo-S's range, E024-E029's R
RIDGE = 1e-2                                         # E029's penalty (times the fitted rows)
TOLERANCE = 0.5 + 1e-3                               # half a step, in steps
ATTRIBUTE = {"offset": "offset", "gaussian_scaling": "log_gaussian_scaling", "feat": "anchor_feat"}
EXACT = ("anchor", "anchor_latents", "mask", "log_position_scaling")   # decoded exactly as COSA decodes scene.bin


def output_dir(run: Path) -> Path:
    return OUTPUTS / EXP / run.resolve().relative_to(OUTPUTS.resolve())


# ---------------------------------------------------------------- the fit (pure; tested on the CPU)

def standardiser(f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(mean, scale) of the head's inputs over the anchors, as fp16 values (what the container carries)."""
    mean = f.double().mean(0)
    scale = f.double().std(0).clamp_min(1e-3)
    return mean.half().float(), scale.half().float()


def ridge(design: torch.Tensor, target: torch.Tensor, fit: torch.Tensor, penalty: float = RIDGE) -> torch.Tensor:
    """Coefficients of target ~ design on the rows `fit` (float64), with penalty x rows x I (E029's ridge)."""
    a, y = design[fit].double(), target[fit].double()
    eye = torch.eye(a.shape[1], dtype=a.dtype, device=a.device)
    return torch.linalg.solve(a.T @ a + penalty * a.shape[0] * eye, a.T @ y)


def head_from_fit(coef: torch.Tensor, prediction: torch.Tensor, count: torch.Tensor, fit: torch.Tensor,
                  alpha: float = ALPHA) -> tuple[torch.Tensor, torch.Tensor]:
    """(weights, bias) of one stream's row, l = alpha/2 (y_hat - m) before the clamp: the design's last column is the
    constant; m is the element-weighted mean of the prediction over the fitted anchors."""
    m = (count[fit] * prediction[fit]).sum() / count[fit].sum()
    return 0.5 * alpha * coef[:-1], 0.5 * alpha * (coef[-1] - m)


MLP_HIDDEN, MLP_STEPS = 16, 1000                     # E063's P3/P4: one small MLP per stream


def train_mlp(x: torch.Tensor, y: torch.Tensor, fit: torch.Tensor, seed: int = 0, hidden: int = MLP_HIDDEN,
              steps: int = MLP_STEPS):
    """A small MLP (hidden units, GELU) trained by MSE on the rows `fit` (full batch, Adam lr 1e-2, weight decay 1e-4,
    the target's mean added to the output): (w1 (hidden, inputs), b1, w2 (hidden,), b2 with the mean, predictions)."""
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], hidden), torch.nn.GELU(), torch.nn.Linear(hidden, 1)).to(x.device)
    optimiser = torch.optim.Adam(net.parameters(), lr=1e-2, weight_decay=1e-4)
    xs, ys = x[fit].float(), y[fit].float()
    mean = ys.mean()
    with torch.enable_grad():
        for _ in range(steps):
            optimiser.zero_grad()
            loss = (net(xs)[:, 0] + mean - ys).square().mean()
            loss.backward()
            optimiser.step()
    with torch.no_grad():
        prediction = (net(x.float())[:, 0] + mean).double()
        return (net[0].weight.detach().clone(), net[0].bias.detach().clone(), net[2].weight[0].detach().clone(),
                (net[2].bias[0] + mean).detach().clone(), prediction)


def r_squared(target, prediction, fit) -> float:
    residual = (target - prediction)[fit]
    return float(1.0 - residual.square().mean() / (target[fit] - target[fit].mean()).square().mean())


def solve_shift(elements: dict, per_anchor: dict, target_bits: float, rate, low=-2.0, high=2.0,
                iterations=40) -> float:
    """The common shift beta: the largest in [low, high] with the streams' bits at most target_bits (bisection)."""
    def bits(beta):
        return sum(float(rate(e, per_anchor[s][e["anchor"]].float() + beta).double().sum()) for s, e in elements.items())

    for _ in range(iterations):
        middle = 0.5 * (low + high)
        if bits(middle) > target_bits:
            high = middle
        else:
            low = middle
    return low


def spread(ell: torch.Tensor, e: dict) -> dict:
    """The element-weighted spread of one stream's factors and the share of elements at the clamp."""
    per_element = ell[e["anchor"]].double()
    centred = per_element - per_element.mean()
    return {"std": float(centred.square().mean().sqrt()), "min": float(per_element.min()),
            "max": float(per_element.max())}


# ---------------------------------------------------------------- one run

def trained(run: Path, recop, cfg):
    """The trained state in the ReCo-P class with the head at zero, folded and rounded as compress() codes it."""
    model = recop.CompressedGaussianModel(cfg.model).cuda()
    checkpoint = torch.load(run / "checkpoints" / "final.pt", map_location="cpu", weights_only=False)
    state = checkpoint["model_state"]
    for name, parameter in model.named_parameters():                   # the head is not in an O3 checkpoint
        if name.startswith("reco_"):
            assert name not in state, f"{run}: {name} in the checkpoint"
            state[name] = parameter.detach().cpu().clone()
    model.restore_model_state(checkpoint)
    model.eval()
    header = (run / "scene.bin").read_bytes()[:64]
    at = 24 + (16 if cfg.model.physical_voxel_size == 0 else 0)
    model.distance_scale = float(np.frombuffer(header[at:at + 4], dtype=np.float32)[0])
    with torch.no_grad():
        if model.orbit_active:
            model.fold_gauge()                    # the official coordinates, as compress() codes
        model.load_coded_model_state(model.coded_model_state())
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def decoded(model) -> dict:
    return {"anchor": model.anchor.detach().clone(), "anchor_latents": model.anchor_latents.detach().clone(),
            "mask": model.hard_offset_mask.detach().clone(),
            "log_position_scaling": model.log_position_scaling.detach().clone(),
            **{s: getattr(model, a).detach().clone() for s, a in ATTRIBUTE.items()}}


def recode(run: Path, test_cameras=None) -> tuple[dict, bytes]:
    ensure_cosa_importable()
    from .bitstream import components, ledger
    from .models import cosa_orbit, cosa_reco_posthoc as recop
    from .probes.coder_rate import coder_element_bits as rate
    from .probes.step_oracle import (attributes, coded_elements, load_cameras, oracle_log_steps, requantised,
                                     sensitivities, test_psnr)
    from .probes.step_sources import anchor_values, cross_fitted

    start = time.time()
    cfg = recop.load_config(str(run / "config.yaml"))
    cfg.model.reco_step_streams = list(STREAMS)
    model = trained(run, recop, cfg)
    train_cameras, cameras, _ = load_cameras(cfg)
    test_cameras = cameras if test_cameras is None else test_cameras
    elements, log_position_scaling = coded_elements(model)
    n = model.anchor.shape[0]
    zero = {s: torch.zeros_like(e["x"]) for s, e in elements.items()}
    bits0 = {s: float(rate(e, zero[s]).double().sum()) for s, e in elements.items()}
    target = sum(bits0.values())
    stored_ledger = json.loads((run / "ledger.json").read_text())
    report = {"streams": {s: {"model_bytes": bits0[s] / 8, "actual_bytes": stored_ledger[s]} for s in STREAMS}}

    # the head's inputs as compress() will hand them over, standardised with fp16 numbers
    context, lps, active = model.encoder_head_inputs()
    assert torch.equal(lps, log_position_scaling), "the head's position scaling is not the coded one"
    f = torch.cat([context.float(), lps.float().reshape(n, -1), active.float()[:, None]], 1)
    mean, scale = standardiser(f)
    streams = len(STREAMS)
    model.set_reco_head(mean, scale, torch.zeros(streams, 2 * f.shape[1]), torch.zeros(streams), 0.0)
    with torch.no_grad():
        phi = model.reco_features(context, lps, active)
    design = torch.cat([phi, torch.ones_like(phi[:, :1])], 1).double()

    # the sensitivities at the trained point, the fit per stream
    h = sensitivities(model, attributes(model, elements, log_position_scaling, zero), train_cameras)
    weights, biases, fit, oracle = [], [], {}, {}
    for s in STREAMS:
        e = elements[s]
        w, count = anchor_values(e, h[s][e["flat"]], n)
        seen = (count > 0) & (w > 0)
        log_w = torch.where(seen, w.clamp_min(1e-300).log(), torch.zeros_like(w))
        coef = ridge(design, log_w, seen)
        prediction = design @ coef
        wk, bk = head_from_fit(coef, prediction, count, seen)
        weights.append(wk)
        biases.append(bk)
        _, r2_cross = cross_fitted(design, log_w, seen)
        fit[s] = {"fitted_anchors": int(seen.sum()), "coded_anchors": int((count > 0).sum()),
                  "r2_in_sample": r_squared(log_w, prediction, seen), "r2_cross_fitted": r2_cross}
        oracle[s] = oracle_log_steps(w, count, ALPHA, RANGE)
    del h
    model.set_reco_head(mean, scale, torch.stack(weights), torch.stack(biases), 0.0)
    with torch.no_grad():
        model.load_coded_model_state(model.coded_model_state())       # the fp16 numbers compress() will code
        clamped = model.reco_log_steps(context, lps, active, shift=0.0)
    per_anchor = {s: clamped[:, i] for i, s in enumerate(STREAMS)}
    beta = solve_shift(elements, per_anchor, target, rate)
    with torch.no_grad():
        model.reco_step_shift.fill_(beta)
        model.load_coded_model_state(model.coded_model_state())
        ell = model.reco_log_steps(context, lps, active)                # what compress() will compute
    steps = {s: ell[:, i][elements[s]["anchor"]] for i, s in enumerate(STREAMS)}
    bits = {s: float(rate(e, steps[s]).double().sum()) for s, e in elements.items()}
    for i, s in enumerate(STREAMS):
        fit[s].update(spread(ell[:, i], elements[s]), stream_bytes_change=(bits[s] - bits0[s]) / 8)
    beta_oracle = solve_shift(elements, oracle, target, rate)
    oracle_steps = {s: oracle[s][e["anchor"]].float() + beta_oracle for s, e in elements.items()}
    with torch.no_grad():
        equal_bits = {"psnr_zero": test_psnr(model, test_cameras, attributes(model, elements, log_position_scaling, zero)),
                      "psnr_head": test_psnr(model, test_cameras, attributes(model, elements, log_position_scaling, steps)),
                      "psnr_oracle": test_psnr(model, test_cameras,
                                               attributes(model, elements, log_position_scaling, oracle_steps)),
                      "beta": float(model.reco_step_shift), "beta_oracle": beta_oracle,
                      "bits_zero": target, "bits_head": sum(bits.values())}
    report.update(fit=fit, equal_bits=equal_bits)

    with torch.no_grad():
        t0 = time.perf_counter()
        data = model.compress()
        report["encode_seconds"] = round(time.perf_counter() - t0, 1)
        checks = {"encoder_steps": bool(torch.equal(model._reco_log_steps, ell))}
        # what the decode check needs per coded element, on the CPU: where, the encoder's value, its requantised
        # value, 1 / step
        held = {s: tuple(t.cpu() for t in (elements[s]["flat"], elements[s]["x"], requantised(elements[s], steps[s]),
                                           elements[s]["scale"] * steps[s].exp())) for s in STREAMS}
        ell = ell.cpu()
        head_bytes = sum(p.numel() for p in model.reco_head_parameters()) * 2
        # nothing of the encoder stays on the GPU: the renders and LPIPS on a 1.6K view (about 3 GB) need the rest of
        # the probe's 4.5 GB (12-07 03:08 and 03:13: out of memory in LPIPS with the encoder's or the checks' tensors
        # still there)
        del model, context, lps, active, phi, design, elements, steps, zero, oracle, oracle_steps, per_anchor, clamped
        del log_position_scaling, f, mean, scale, weights, biases, w, count, seen, log_w, coef, prediction, wk, bk
        torch.cuda.empty_cache()
        white = cfg.data.white_background
        # the reference: COSA's decode of the run's scene.bin, rendered, then freed before ReCo-P's decoder exists
        source = (run / "scene.bin").read_bytes()
        reference = cosa_orbit.CompressedGaussianModel(cosa_orbit.load_config(str(run / "config.yaml")).model).cuda()
        reference.decompress(source)
        expected = {k: v.cpu() for k, v in decoded(reference).items() if k in EXACT}
        reference.eval()
        t0 = time.perf_counter()
        rendered_ref = render_pass(reference, test_cameras, white)
        seconds = time.perf_counter() - t0
        del reference
        torch.cuda.empty_cache()
        # ReCo-P: a fresh decoder, the checks (on the CPU), then its renders
        decoder = recop.CompressedGaussianModel(cfg.model).cuda()
        t0 = time.perf_counter()
        decoder.decompress(data)
        report["decode_seconds"] = round(time.perf_counter() - t0, 1)
        got = {k: v.cpu() for k, v in decoded(decoder).items()}
        checks["decoder_steps"] = bool(torch.equal(decoder._reco_log_steps.cpu(), ell))
        for k in EXACT:
            checks[k] = bool(torch.equal(expected[k], got[k]))
        errors, requantised_gap = {}, {}
        for s, (flat, x, values, step_scale) in held.items():
            value = got[s].reshape(-1)[flat].float()
            errors[s] = float(((value - x).abs() * step_scale).max())
            requantised_gap[s] = float(((value - values).abs() * step_scale).max())
        checks["max_error_in_steps"] = errors
        checks["requantised_gap_in_steps"] = requantised_gap
        counted = ledger(data, decoder)
        checks["ledger"] = counted["total"] == len(data) == sum(components(counted).values())
        report["ledger"] = {**components(counted), "total": counted["total"]}
        report["checks"] = checks
        del expected, got, held
        decoder.eval()
        t0 = time.perf_counter()
        rendered_new = render_pass(decoder, test_cameras, white)
        del decoder
        torch.cuda.empty_cache()
        report["gpu_gb_before_lpips"] = round(torch.cuda.memory_allocated() / 2**30, 3)
        metrics_ref, metrics_new = lpips_pass([rendered_ref, rendered_new], test_cameras)
        report["evaluate_seconds"] = round(seconds + time.perf_counter() - t0, 1)
        torch.cuda.empty_cache()
    report["reference"] = {"bytes": len(source), **metrics_ref}
    report["recop"] = {"bytes": len(data), "head_bytes": head_bytes, **metrics_new}
    report["per_view_psnr"] = {name: [a, b] for name, a, b in zip(rendered_ref["names"], rendered_ref["psnr_values"],
                                                                   rendered_new["psnr_values"])}
    report["seconds"] = round(time.time() - start, 1)
    return report, data


# ---------------------------------------------------------------- COSA's evaluation in two passes

@torch.no_grad()
def render_pass(model, cameras, white_background) -> dict:
    """The first half of COSA's evaluate_views (scaffold_codec.compress_and_evaluate), the same operations: every
    test view rendered, clamped and rounded to 8 bits, its PSNR and SSIM against the target; the 8-bit renders kept on
    the CPU (as uint8: k / 255 is what the rounding gives) for LPIPS after the model is freed."""
    from types import SimpleNamespace
    from scaffold_codec.renderer import prefilter_voxel, render
    from utils.image_utils import psnr
    from utils.loss_utils import ssim

    pipe = SimpleNamespace(debug=False)
    background = torch.tensor([1.0, 1.0, 1.0] if white_background else [0.0] * 3, device="cuda")
    attrs = model.raw_attrs()
    out = {"names": [], "psnr": [], "ssim": [], "renders": []}
    for camera in cameras:
        visible = prefilter_voxel(camera, model, pipe, background, attrs)
        prediction = render(camera, model, pipe, background, attrs=attrs, visible_mask=visible)["render"].clamp(0.0, 1.0)
        target = camera.original_image.to(prediction.device)
        levels = (prediction * 255).round()
        quantized = levels / 255
        out["names"].append(camera.image_name)
        out["psnr"].append(psnr(quantized, target).mean())          # scalars stay on the GPU: the means below are
        out["ssim"].append(ssim(quantized, target))                 # then evaluate_views' own reductions
        out["renders"].append(levels.to(torch.uint8).cpu())
        del prediction, target, levels, quantized, visible
    out["psnr_values"] = [float(v) for v in out["psnr"]]
    return out


@torch.no_grad()
def lpips_pass(rendered: list, cameras) -> list:
    """The second half: LPIPS (VGG) of every kept render against its target, with the GPU free of models; the means
    over the views as evaluate_views returns them (torch.stack(...).mean())."""
    import lpips

    model = lpips.LPIPS(net="vgg").cuda().eval()
    out = []
    for r in rendered:
        values = []
        for levels, camera in zip(r["renders"], cameras):
            quantized = levels.cuda().float() / 255
            target = camera.original_image.to(quantized.device)
            values.append(model(quantized.unsqueeze(0), target.unsqueeze(0)).mean())
            del quantized, target
        out.append({"PSNR": torch.stack(r["psnr"]).mean().item(), "SSIM": torch.stack(r["ssim"]).mean().item(),
                    "LPIPS": torch.stack(values).mean().item()})
    del model
    return out


def ok(report: dict) -> bool:
    c = report["checks"]
    return (all(c[k] for k in ("encoder_steps", "decoder_steps", "anchor", "anchor_latents", "mask",
                               "log_position_scaling", "ledger"))
            and all(v <= TOLERANCE for v in c["max_error_in_steps"].values())
            and all(v <= 1e-3 for v in c["requantised_gap_in_steps"].values()))


# ---------------------------------------------------------------- the trial

def trial(run: Path) -> bool:
    """The zero head's container against the run's scene.bin: the same bytes but the head's (fp16 zeros, ones) in the
    model state, which a header-and-model-state-agnostic comparison of the tails shows; and the decode identical."""
    ensure_cosa_importable()
    from .models import cosa_orbit, cosa_reco_posthoc as recop

    cfg = recop.load_config(str(run / "config.yaml"))
    cfg.model.reco_step_streams = list(STREAMS)
    model = trained(run, recop, cfg)
    head_bytes = sum(p.numel() for p in model.reco_head_parameters()) * 2
    with torch.no_grad():
        data = model.compress()
    source = (run / "scene.bin").read_bytes()
    reference = cosa_orbit.CompressedGaussianModel(cosa_orbit.load_config(str(run / "config.yaml")).model).cuda()
    tail = len(source) - reference.coded_model_bits() // 8 - 64
    same_length = len(data) == len(source) + head_bytes
    same_tail = data[-tail:] == source[-tail:]
    zero_steps = bool(torch.all(model._reco_log_steps == 0))
    print(f"[reco_recode] trial {run.relative_to(ROOT)}: {len(data):,} B = {len(source):,} + {head_bytes} (head): "
          f"{same_length}; streams after the model state identical: {same_tail}; zero factors: {zero_steps}", flush=True)
    return same_length and same_tail and zero_steps


# ---------------------------------------------------------------- main

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--trial", action="store_true", help="the zero head's container check, then the first run "
                        "without W&B into outputs/E060/_trial")
    args = parser.parse_args(argv)
    ensure_cosa_importable()
    if args.trial:
        run = args.runs[0].resolve()
        if not trial(run):                     # SystemExit: gsclab.capped does not pass main()'s return value on
            print("[reco_recode] trial FAILED (zero head)", flush=True)
            raise SystemExit(1)
        report, _ = recode(run)
        (OUTPUTS / EXP / "_trial").mkdir(parents=True, exist_ok=True)
        (OUTPUTS / EXP / "_trial" / "reco_recode.json").write_text(json.dumps(report, indent=1))
        print(f"[reco_recode] trial run: {json.dumps({k: report[k] for k in ('reference', 'recop', 'equal_bits')})}; "
              f"checks {'OK' if ok(report) else 'FAILED'} {report['checks']}", flush=True)
        if not ok(report):
            raise SystemExit(1)
        return 0
    for run in args.runs:
        run = run.resolve()
        out = output_dir(run)
        if (out / "reco_recode.json").exists() and not args.force:
            print(f"[reco_recode] {out.relative_to(ROOT)}: done before", flush=True)
            continue
        module = source_module(run)
        assert module in SOURCE_MODULES, f"{run}: {module!r} (O3 runs only)"
        out.mkdir(parents=True, exist_ok=True)
        report, data = recode(run)
        (out / "scene_recop.bin").write_bytes(data)
        stored = next(iter(json.loads((run / "results.json").read_text()).values()))
        result = {"source_run": str(run.relative_to(ROOT.resolve())), "stored": {k: stored[k] for k in ("PSNR", "SSIM", "LPIPS")},
                  "alpha": ALPHA, "range": RANGE, "ridge": RIDGE, **report, "all_ok": ok(report)}
        if not args.no_wandb:
            import wandb
            from .launch import WANDB_PROJECT, git_revision, upsert_registry
            name = "/".join(out.relative_to(OUTPUTS).parts)
            wb = wandb.init(project=WANDB_PROJECT, group=EXP, job_type="analysis", name=name, dir=str(ROOT),
                            tags=["reco-recode", *out.relative_to(OUTPUTS).parts[1:3]],
                            config={"source_run": result["source_run"], "alpha": ALPHA, "range": RANGE, "ridge": RIDGE})
            summary = {"checks/ok": result["all_ok"]}
            for which in ("reference", "recop"):
                summary.update({f"{which}/{k}": v for k, v in result[which].items()})
            summary.update({f"equal_bits/{k}": v for k, v in result["equal_bits"].items()})
            summary.update({f"fit/{s}/{k}": v for s, d in result["fit"].items() for k, v in d.items()})
            wb.summary.update(summary)
            result["wandb"] = {"id": wb.id, "url": wb.url}
            (out / "reco_recode.json").write_text(json.dumps(result, indent=1))
            artifact = wandb.Artifact(f"reco-recode-{wb.id}", type="analysis")
            artifact.add_file(str(out / "reco_recode.json"), name="reco_recode.json")
            wb.log_artifact(artifact)
            upsert_registry({"exp": EXP, "name": name, "status": "finished" if result["all_ok"] else "failed-check",
                             "output": str(out.relative_to(ROOT)), "wandb": wb.url, "wandb_id": wb.id,
                             "source_run": result["source_run"], "project_commit": git_revision(ROOT)["commit"],
                             "wall_seconds": result["seconds"]})
            wb.finish()
        else:
            (out / "reco_recode.json").write_text(json.dumps(result, indent=1))
        ref, new = result["reference"], result["recop"]
        print(f"[reco_recode] {out.relative_to(ROOT)}: {new['bytes']:,} B ({100 * (new['bytes'] / ref['bytes'] - 1):+.3f}%), "
              f"PSNR {new['PSNR'] - ref['PSNR']:+.4f} dB (equal bits: head "
              f"{result['equal_bits']['psnr_head'] - result['equal_bits']['psnr_zero']:+.4f}, oracle "
              f"{result['equal_bits']['psnr_oracle'] - result['equal_bits']['psnr_zero']:+.4f}), SSIM "
              f"{new['SSIM'] - ref['SSIM']:+.4f}, LPIPS {new['LPIPS'] - ref['LPIPS']:+.4f}, checks "
              f"{'OK' if result['all_ok'] else 'FAILED'}, {result['seconds']:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
