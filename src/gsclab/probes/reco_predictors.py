"""Probe (E063's exploration, descriptive): richer predictors of ReCo-P's per-anchor step factors. No container;
measured at equal bits by the test PSNR of the requantised attributes, net of the head's extra bytes.

Per run (a finished O3 run or an A stage of one), with gsclab.reco_recode's loading, sensitivities and rule
l = clamp(alpha/2 (y_hat - m), +-2) + beta (beta for the trained bits; the feature row never reads what depends on
the mask, as in E062's container), predictors of ln w from what the decoder holds before the attributes:
  P0  ridge on [x, x^2], x the standardised [c, log position scaling, active offsets] (E062's ReCo-P/s);
  P1  P0 plus the mean of x over the anchors in the 26 grid neighbours and their count (ridge);
  P2  P0 plus the normalised anchor position, its squares and its pairwise products (ridge);
  P3  one small MLP per stream on x (hidden 16, GELU; Adam 1,000 steps, seed 0, weight decay 1e-4);
  P4  P3 on P1's inputs;
  P5  P0 fitted to the sensitivities of every training view (four passes over the views of step 4);
  P0 with alpha 0.75 and 1.0.
The net gain subtracts the head's extra bytes over P0's (fp16 numbers) converted along the model's own uniform curve
(the three streams' steps scaled by e^{+-0.1}). Writes outputs/E063/explore/<the run's path under outputs/>/
predictors.json and, at the end, a summary with one W&B analysis run.

    python -m gsclab.capped --gpu-fraction 0.1875 --threads 4 gsclab.probes.reco_predictors <runs...>
"""
import argparse
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from ..paths import OUTPUTS, ROOT, ensure_cosa_importable

EXP = "E063"
HIDDEN = 16
STEPS = 1000
SLOPE_BETA = 0.1
MASK_FREE = ("feat",)


def output_path(run: Path) -> Path:
    return OUTPUTS / EXP / "explore" / run.resolve().relative_to(OUTPUTS.resolve()) / "predictors.json"


from ..models.cosa_reco_posthoc import neighbour_means          # noqa: E402  (one implementation, the codec's)


def standardised(f: torch.Tensor) -> torch.Tensor:
    from .. import reco_recode as rr
    mean, scale = rr.standardiser(f)
    return (f - mean) / scale


def fit_mlp(x: torch.Tensor, y: torch.Tensor, fit: torch.Tensor, seed: int = 0, hidden: int = HIDDEN) -> torch.Tensor:
    """Predictions of a small MLP (GELU) trained by MSE on the rows `fit` (gsclab.reco_recode.train_mlp)."""
    from .. import reco_recode as rr
    return rr.train_mlp(x, y, fit, seed=seed, hidden=hidden, steps=STEPS)[-1]


def mlp_numbers(inputs: int, hidden: int = HIDDEN) -> int:
    return inputs * hidden + hidden + hidden + 1


def probe(run: Path, hidden_sizes=None) -> dict:
    """E063's variants (hidden_sizes None), or E065's: P0, and P3(h), P4(h) for each h in hidden_sizes."""
    ensure_cosa_importable()
    from .. import reco_recode as rr
    from ..models import cosa_reco_posthoc as recop
    from .coder_rate import coder_element_bits as rate
    from .step_oracle import attributes, coded_elements, load_cameras, sensitivities, test_psnr
    from .step_sources import anchor_values

    start = time.time()
    cfg = recop.load_config(str(run / "config.yaml"))
    cfg.model.reco_step_streams = list(rr.STREAMS)
    model = rr.trained(run, recop, cfg)
    train_cameras, test_cameras, _ = load_cameras(cfg)
    elements, lps0 = coded_elements(model)
    n = model.anchor.shape[0]
    zero = {s: torch.zeros_like(e["x"]) for s, e in elements.items()}
    target = sum(float(rate(e, zero[s]).double().sum()) for s, e in elements.items())
    total_bytes = len((run / "scene.bin").read_bytes())
    psnr = lambda steps: test_psnr(model, test_cameras, attributes(model, elements, lps0, steps))   # noqa: E731
    with torch.no_grad():
        psnr0 = psnr(zero)
        lo = psnr({s: torch.full_like(e["x"], -SLOPE_BETA) for s, e in elements.items()})
        hi = psnr({s: torch.full_like(e["x"], SLOPE_BETA) for s, e in elements.items()})
    bits_lo = sum(float(rate(e, torch.full_like(e["x"], -SLOPE_BETA)).double().sum()) for s, e in elements.items())
    bits_hi = sum(float(rate(e, torch.full_like(e["x"], SLOPE_BETA)).double().sum()) for s, e in elements.items())
    slope = (hi - lo) / (math.log(total_bytes + (bits_hi - target) / 8) - math.log(total_bytes + (bits_lo - target) / 8))

    # inputs, as the decoder holds them
    context, lps, active = model.encoder_head_inputs()
    f0 = torch.cat([context.float(), lps.float().reshape(n, -1), active.float()[:, None]], 1)
    inputs = f0.shape[1]
    x = standardised(f0)
    mask_cols = torch.zeros(inputs, dtype=torch.bool, device=x.device)
    mask_cols[inputs - 1] = True                                          # the active count
    nbr, nbr_count = neighbour_means(model.anchor_coords, x)
    position = model.normalize_coord(model.anchor).float()
    pairs = torch.stack([position[:, 0] * position[:, 1], position[:, 0] * position[:, 2],
                         position[:, 1] * position[:, 2]], 1)
    designs = {   # (columns, which columns depend on the mask)
        "P0": (torch.cat([x, x.square()], 1), torch.cat([mask_cols, mask_cols])),
        "P1": (torch.cat([x, x.square(), nbr, standardised(nbr_count[:, None])], 1),
               torch.cat([mask_cols, mask_cols, mask_cols, torch.zeros(1, dtype=torch.bool, device=x.device)])),
        "P2": (torch.cat([x, x.square(), standardised(torch.cat([position, position.square(), pairs], 1))], 1),
               torch.cat([mask_cols, mask_cols, torch.zeros(9, dtype=torch.bool, device=x.device)])),
    }
    mlp_inputs = {"P3": (x, mask_cols),
                  "P4": (torch.cat([x, nbr, standardised(nbr_count[:, None])], 1),
                         torch.cat([mask_cols, mask_cols, torch.zeros(1, dtype=torch.bool, device=x.device)]))}

    h = sensitivities(model, attributes(model, elements, lps0, zero), train_cameras)
    targets = {}
    for s in rr.STREAMS:
        e = elements[s]
        w, count = anchor_values(e, h[s][e["flat"]], n)
        seen = (count > 0) & (w > 0)
        targets[s] = (torch.where(seen, w.clamp_min(1e-300).log(), torch.zeros_like(w)), count, seen)
    del h
    # P5's targets: every training view, in the four passes of step 4
    from .step_oracle import TRAIN_EVERY
    from scene.dataset_readers import sceneLoadTypeCallbacks
    from utils.camera_utils import cameraList_from_camInfos
    data = cfg.data
    info = sceneLoadTypeCallbacks["Colmap"](data.source_path, data.images, data.eval, data.lod)
    h_all = None
    for phase in range(TRAIN_EVERY if hidden_sizes is None else 0):      # P5's passes: E063 only
        cams = cameraList_from_camInfos(info.train_cameras[phase::TRAIN_EVERY], 1.0,
                                        SimpleNamespace(resolution=data.resolution, data_device="cpu"))
        part = sensitivities(model, attributes(model, elements, lps0, zero), cams, seed=phase)
        h_all = part if h_all is None else {k: h_all[k] + part[k] for k in part}
        del cams, part
    targets_all = {}
    for s in (rr.STREAMS if hidden_sizes is None else ()):
        e = elements[s]
        w, count = anchor_values(e, h_all[s][e["flat"]] / TRAIN_EVERY, n)
        seen = (count > 0) & (w > 0)
        targets_all[s] = (torch.where(seen, w.clamp_min(1e-300).log(), torch.zeros_like(w)), count, seen)
    del h_all

    def centred_half(prediction, count, seen, alpha):
        m = (count[seen] * prediction[seen]).sum() / count[seen].sum()
        return (0.5 * alpha * (prediction - m)).clamp(-rr.RANGE, rr.RANGE)

    def ridge_predictions(columns, dependent, tgt):
        out = {}
        for s in rr.STREAMS:
            keep = ~dependent if s in MASK_FREE else torch.ones_like(dependent)
            design = torch.cat([columns[:, keep], torch.ones_like(columns[:, :1])], 1).double()
            log_w, count, seen = tgt[s]
            coef = rr.ridge(design, log_w, seen)
            out[s] = design @ coef
        return out

    def mlp_predictions(columns, dependent, tgt, hidden=HIDDEN):
        out = {}
        for s in rr.STREAMS:
            keep = ~dependent if s in MASK_FREE else torch.ones_like(dependent)
            log_w, count, seen = tgt[s]
            out[s] = fit_mlp(columns[:, keep], log_w, seen, hidden=hidden)
        return out

    def measure(predictions, tgt, alpha, numbers):
        per_anchor = {s: centred_half(predictions[s], tgt[s][1], tgt[s][2], alpha) for s in rr.STREAMS}
        beta = rr.solve_shift(elements, per_anchor, target, rate)
        steps = {s: per_anchor[s][e["anchor"]].float() + beta for s, e in elements.items()}
        with torch.no_grad():
            gain = psnr(steps) - psnr0
        r2 = {s: rr.r_squared(tgt[s][0], predictions[s], tgt[s][2]) for s in rr.STREAMS}
        return {"d_psnr": gain, "beta": beta, "head_numbers": numbers, "r2_in_sample": r2}

    # the head's numbers (fp16) per form: standardisers, rows (mask-free rows narrower), shift
    def ridge_numbers(columns, dependent):
        width = columns.shape[1]
        free = int((~dependent).sum())
        return 2 * inputs + sum(free if s in MASK_FREE else width for s in rr.STREAMS) + len(rr.STREAMS) + 1

    variants = {}
    for name, (columns, dependent) in designs.items():
        if hidden_sizes is not None and name != "P0":
            continue
        variants[name] = measure(ridge_predictions(columns, dependent, targets), targets, rr.ALPHA,
                                 ridge_numbers(columns, dependent) + (columns.shape[1] - 2 * inputs) * 2)
    for hidden in (hidden_sizes or (HIDDEN,)):
        for name, (columns, dependent) in mlp_inputs.items():
            numbers = 2 * columns.shape[1] + sum(mlp_numbers(int((~dependent).sum()) if s in MASK_FREE else columns.shape[1],
                                                             hidden) for s in rr.STREAMS) + 1
            label = name if hidden_sizes is None else f"{name}({hidden})"
            variants[label] = measure(mlp_predictions(columns, dependent, targets, hidden), targets, rr.ALPHA, numbers)
    if hidden_sizes is None:
        variants["P5"] = measure(ridge_predictions(*designs["P0"], targets_all), targets_all, rr.ALPHA,
                                 variants["P0"]["head_numbers"])
        for alpha in (0.75, 1.0):
            variants[f"P0(alpha {alpha:g})"] = measure(ridge_predictions(*designs["P0"], targets), targets, alpha,
                                                        variants["P0"]["head_numbers"])
    base = variants["P0"]
    for v in variants.values():
        extra = 2 * (v["head_numbers"] - base["head_numbers"])
        v["extra_bytes"] = extra
        v["net_over_p0"] = (v["d_psnr"] - base["d_psnr"]) - slope * math.log(1 + extra / total_bytes)
    return {"run": str(run.relative_to(ROOT)), "anchors": n, "bytes": total_bytes, "slope_db_per_ln_size": slope,
            "psnr_zero": psnr0, "variants": variants, "seconds": round(time.time() - start, 1)}


def summary(reports: list) -> dict:
    """Per variant: the mean net gain over P0, its positive count, the mean equal-bit gain, and the mean net gain per
    lambda (E065's rule)."""
    import numpy as np
    out = {}
    lam = lambda r: r["run"].split("_lmb")[1].split("_")[0]                     # noqa: E731
    for name in reports[0]["variants"]:
        net = [r["variants"][name]["net_over_p0"] for r in reports]
        gain = [r["variants"][name]["d_psnr"] for r in reports]
        by = {}
        for r, v in zip(reports, net):
            by.setdefault(lam(r), []).append(v)
        out[name] = {"mean_net_over_p0": float(np.mean(net)), "positive_over_p0": int(sum(g > 0 for g in net)),
                     "mean_d_psnr": float(np.mean(gain)),
                     "mean_net_by_lambda": {k: float(np.mean(v)) for k, v in sorted(by.items())}}
    return out


def main(argv=None):
    global EXP                                   # --exp sets where the outputs and the W&B group go
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--hidden", type=int, nargs="+", help="E065: P0 and P3(h), P4(h) for these hidden sizes")
    parser.add_argument("--exp", default=EXP, help="the experiment the outputs go to (E063; E065 with --hidden)")
    args = parser.parse_args(argv)
    EXP = args.exp
    reports = []
    for run in args.runs:
        run = run.resolve()
        out = output_path(run)
        if out.exists() and not args.force:
            print(f"[reco_predictors] {out.relative_to(ROOT)}: done before", flush=True)
            reports.append(json.loads(out.read_text()))
            continue
        report = probe(run, args.hidden)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=1))
        reports.append(report)
        line = ", ".join(f"{k} {v['d_psnr']:+.4f} (net {v['net_over_p0']:+.4f})" for k, v in report["variants"].items())
        print(f"[reco_predictors] {report['run']}: {line}; {report['seconds']:.0f} s", flush=True)
        torch.cuda.empty_cache()
    result = {"runs": [r["run"] for r in reports], "summary": summary(reports)}
    path = OUTPUTS / EXP / "explore" / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not args.no_wandb:
        import wandb
        from ..launch import WANDB_PROJECT, git_revision, upsert_registry
        wb = wandb.init(project=WANDB_PROJECT, group=EXP, job_type="analysis", name=f"{EXP}/explore", dir=str(ROOT),
                        tags=["reco-predictors", "explore"], config={"runs": result["runs"]})
        wb.summary.update({f"{k}/{m}": v for k, d in result["summary"].items() for m, v in d.items()})
        result["wandb"] = {"id": wb.id, "url": wb.url}
        path.write_text(json.dumps(result, indent=1))
        artifact = wandb.Artifact(f"reco-predictors-explore-{wb.id}", type="analysis")
        artifact.add_file(str(path), name="summary.json")
        for r in reports:
            artifact.add_file(str(output_path(ROOT / r["run"])), name=r["run"].replace("/", "__") + ".json")
        wb.log_artifact(artifact)
        upsert_registry({"exp": EXP, "name": f"{EXP}/explore", "status": "finished", "output": str(path.relative_to(ROOT)),
                         "wandb": wb.url, "wandb_id": wb.id, "project_commit": git_revision(ROOT)["commit"]})
        wb.finish()
    else:
        path.write_text(json.dumps(result, indent=1))
    for name, d in result["summary"].items():
        print(f"[reco_predictors] summary {name}: {json.dumps(d)}", flush=True)


if __name__ == "__main__":
    main()
