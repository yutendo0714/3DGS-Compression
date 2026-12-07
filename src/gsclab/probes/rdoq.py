"""Probe (E061's exploration, descriptive): rate-distortion optimised quantisation (RDOQ) of O3's attributes, with
and without ReCo-P's per-anchor steps (E060). No training, no container. Measured at equal bits by the test PSNR
of the reconstructed attributes.

In video coding (H.264/HEVC), the encoder picks each coefficient's level among the nearest ones by D + lambda R.
The decoder is unchanged and nothing is sent. E025 found that half of its Lagrangian oracle was the luck of the
actual rounding (the steps were chosen by the error they happened to leave), and E024 found that at low rates the
dead zone (0 or not) matters more than the step. RDOQ uses exactly this freedom, element by element, with the
sensitivities the encoder knows.

Per run (a finished O3 run, or an A stage of one), with gsclab.reco_recode's loading, sensitivities and fit:
- the elements of the offsets, the Gaussian scaling and the features, their coder bits (gsclab.probes.coder_rate)
  and their Gauss-Newton sensitivities w_j of the training views (every 4th, step_oracle.sensitivities);
- lambda* = -dD/dR of the model's uniform curve (all three steps scaled by e^{+-0.1}, nearest rounding), D the
  w-weighted squared error of the attributes, R the coder bits: the trade-off the trained point already makes;
- RDOQ: each element's symbol is the one of minimal w (x - x_hat(q))^2 + f lambda* bits(q) among floor and ceil
  of its scaled residual (form "2"), or those and 0 (form "3"); f = 0.5, 1, 2;
- a common shift beta of the log steps (as ReCo-P's) is solved for every variant so that the three streams' bits
  equal the trained point's (bisection, the symbols chosen again at every beta);
- variants: o3 (the trained point), recop (E060's head), rdoq(f, form) on O3's steps, recop+rdoq(f, form).
Writes outputs/E061/explore/<the run's path under outputs/>/rdoq.json.

    python -m gsclab.capped --gpu-fraction 0.1875 --threads 4 gsclab.probes.rdoq <runs...>
"""
import argparse
import json
import time
from pathlib import Path

import torch

from ..paths import OUTPUTS, ROOT, ensure_cosa_importable

EXP = "E061"
FACTORS = (0.5, 1.0, 2.0)
FORMS = ("2", "3")
SLOPE_BETA = 0.1


def output_path(run: Path) -> Path:
    return OUTPUTS / EXP / "explore" / run.resolve().relative_to(OUTPUTS.resolve()) / "rdoq.json"


def levels_of(e, log_step):
    from scaffold_codec.entropy import GAUSSIAN_SCALE_LEVELS
    from .step_oracle import index_step
    return (e["index"] + log_step / index_step()).round().clamp(0, GAUSSIAN_SCALE_LEVELS - 1)


def nearest(e, log_step):
    """(symbols, scale levels, reconstruction) with the official rounding at steps 1 / (s e^l)."""
    s = e["scale"] * log_step.exp()
    q = ((e["x"] - e["mean"]) * s).round()
    return q, levels_of(e, log_step), e["mean"] + q / s


def rdoq(e, log_step, w, lam, form):
    """(symbols, scale levels, reconstruction) of minimal w (x - x_hat)^2 + lam bits among the candidates."""
    from .coder_rate import symbol_bits
    s = e["scale"] * log_step.exp()
    r = (e["x"] - e["mean"]) * s
    level = levels_of(e, log_step)
    candidates = [r.floor(), r.ceil()] + ([torch.zeros_like(r)] if form == "3" else [])
    cost = torch.stack([w * ((r - q) / s).square() + lam * symbol_bits(q, level) for q in candidates])
    q = torch.stack(candidates).gather(0, cost.argmin(0)[None])[0]
    return q, level, e["mean"] + q / s


def coded(elements, per_anchor, beta, choose):
    """{stream: (symbols, levels, reconstruction)} at log steps per_anchor[s][anchor] + beta."""
    out = {}
    for s, e in elements.items():
        log_step = (per_anchor[s][e["anchor"]].float() if per_anchor is not None else torch.zeros_like(e["x"])) + beta
        out[s] = choose(s, e, log_step)
    return out


def total_bits(result) -> float:
    from .coder_rate import symbol_bits
    return sum(float(symbol_bits(q, level).double().sum()) for q, level, _ in result.values())


def equal_bits(elements, per_anchor, choose, target, low=-1.0, high=1.0, iterations=30):
    """(beta, coded) with the largest beta whose bits do not exceed the target (bisection)."""
    for _ in range(iterations):
        middle = 0.5 * (low + high)
        if total_bits(coded(elements, per_anchor, middle, choose)) > target:
            high = middle
        else:
            low = middle
    return low, coded(elements, per_anchor, low, choose)


def attributes_from(model, elements, log_position_scaling, result):
    tensors = {"feat": model.anchor_feat.detach().clone(), "offset": model.offset.detach().clone(),
               "gaussian_scaling": model.log_gaussian_scaling.detach().clone()}
    for s, e in elements.items():
        tensors[s].view(-1)[e["flat"]] = result[s][2].to(tensors[s].dtype)
    return tensors["feat"], tensors["offset"], log_position_scaling, tensors["gaussian_scaling"]


def probe(run: Path) -> dict:
    ensure_cosa_importable()
    from .. import reco_recode as rr
    from ..models import cosa_reco_posthoc as recop
    from .step_oracle import coded_elements, load_cameras, sensitivities, test_psnr
    from .step_sources import anchor_values

    start = time.time()
    cfg = recop.load_config(str(run / "config.yaml"))
    cfg.model.reco_step_streams = list(rr.STREAMS)
    model = rr.trained(run, recop, cfg)
    train_cameras, test_cameras, _ = load_cameras(cfg)
    elements, lps = coded_elements(model)
    n = model.anchor.shape[0]
    zero = {s: torch.zeros(n, device=model.anchor.device) for s in rr.STREAMS}
    plain = lambda s, e, log_step: nearest(e, log_step)                                  # noqa: E731
    base = coded(elements, zero, 0.0, plain)
    target = total_bits(base)
    h = sensitivities(model, attributes_from(model, elements, lps, base), train_cameras)
    w = {s: h[s][e["flat"]].float() for s, e in elements.items()}

    # ReCo-P's head, fitted as gsclab.reco_recode does (in sample, alpha 0.5, R 2), before beta
    context, lps_hat, active = model.encoder_head_inputs()
    f = torch.cat([context.float(), lps_hat.float().reshape(n, -1), active.float()[:, None]], 1)
    mean, scale = rr.standardiser(f)
    model.set_reco_head(mean, scale, torch.zeros(3, 2 * f.shape[1]), torch.zeros(3), 0.0)
    with torch.no_grad():
        phi = model.reco_features(context, lps_hat, active)
    design = torch.cat([phi, torch.ones_like(phi[:, :1])], 1).double()
    weights, biases = [], []
    for s in rr.STREAMS:
        e = elements[s]
        wa, count = anchor_values(e, h[s][e["flat"]], n)
        seen = (count > 0) & (wa > 0)
        log_w = torch.where(seen, wa.clamp_min(1e-300).log(), torch.zeros_like(wa))
        coef = rr.ridge(design, log_w, seen)
        wk, bk = rr.head_from_fit(coef, design @ coef, count, seen)
        weights.append(wk)
        biases.append(bk)
    model.set_reco_head(mean, scale, torch.stack(weights), torch.stack(biases), 0.0)
    with torch.no_grad():
        model.load_coded_model_state(model.coded_model_state())
        clamped = model.reco_log_steps(context, lps_hat, active, shift=0.0)
    head = {s: clamped[:, i] for i, s in enumerate(rr.STREAMS)}
    del h, design, phi, f, context

    # lambda*: the uniform curve's trade-off at the trained point
    def d_and_r(beta):
        result = coded(elements, zero, beta, plain)
        d = sum(float((w[s] * (elements[s]["x"] - result[s][2]).square()).double().sum()) for s in rr.STREAMS)
        return d, total_bits(result)
    (d_lo, r_lo), (d_hi, r_hi) = d_and_r(-SLOPE_BETA), d_and_r(SLOPE_BETA)
    lam = (d_lo - d_hi) / (r_hi - r_lo)

    with torch.no_grad():
        psnr = lambda result: test_psnr(model, test_cameras, attributes_from(model, elements, lps, result))  # noqa: E731
        report = {"run": str(run.relative_to(ROOT)), "anchors": n, "lambda_star": lam, "bits": target,
                  "variants": {"o3": {"psnr": psnr(base), "beta": 0.0}}}
        beta, result = equal_bits(elements, head, plain, target)
        report["variants"]["recop"] = {"psnr": psnr(result), "beta": beta}
        for factor in FACTORS:
            for form in FORMS:
                choose = lambda s, e, log_step: rdoq(e, log_step, w[s], factor * lam, form)   # noqa: E731
                for name, per_anchor in (("rdoq", zero), ("recop+rdoq", head)):
                    beta, result = equal_bits(elements, per_anchor, choose, target)
                    changed = sum(int((result[s][0] != nearest(elements[s], (per_anchor[s][elements[s]["anchor"]]
                                                                              + beta))[0]).sum()) for s in rr.STREAMS)
                    report["variants"][f"{name}({factor:g},{form})"] = {
                        "psnr": psnr(result), "beta": beta, "changed_symbols": changed,
                        "zeros": sum(int((result[s][0] == 0).sum()) for s in rr.STREAMS)}
    zero_psnr = report["variants"]["o3"]["psnr"]
    for v in report["variants"].values():
        v["d_psnr"] = v["psnr"] - zero_psnr
    report["elements"] = sum(e["x"].numel() for e in elements.values())
    report["seconds"] = round(time.time() - start, 1)
    return report


def summary(reports: list) -> dict:
    """Per variant: the mean equal-bit PSNR gain over the runs, and over recop for the recop+rdoq variants."""
    import numpy as np
    out = {}
    for name in reports[0]["variants"]:
        gains = [r["variants"][name]["d_psnr"] for r in reports]
        out[name] = {"mean_d_psnr": float(np.mean(gains)), "positive": int(sum(g > 0 for g in gains))}
        if name.startswith("recop+rdoq"):
            extra = [r["variants"][name]["psnr"] - r["variants"]["recop"]["psnr"] for r in reports]
            out[name].update(mean_over_recop=float(np.mean(extra)), positive_over_recop=int(sum(g > 0 for g in extra)))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args(argv)
    reports = []
    for run in args.runs:
        run = run.resolve()
        out = output_path(run)
        if out.exists() and not args.force:
            print(f"[rdoq] {out.relative_to(ROOT)}: done before", flush=True)
            reports.append(json.loads(out.read_text()))
            continue
        report = probe(run)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=1))
        reports.append(report)
        line = ", ".join(f"{k} {v['d_psnr']:+.4f}" for k, v in report["variants"].items() if k != "o3")
        print(f"[rdoq] {report['run']}: lambda* {report['lambda_star']:.3g}; {line}; {report['seconds']:.0f} s", flush=True)
        torch.cuda.empty_cache()
    result = {"runs": [r["run"] for r in reports], "summary": summary(reports)}
    path = OUTPUTS / EXP / "explore" / "summary.json"
    if not args.no_wandb:
        import wandb
        from ..launch import WANDB_PROJECT, git_revision, upsert_registry
        wb = wandb.init(project=WANDB_PROJECT, group=EXP, job_type="analysis", name=f"{EXP}/explore", dir=str(ROOT),
                        tags=["rdoq", "explore"], config={"runs": result["runs"], "factors": list(FACTORS),
                                                           "forms": list(FORMS)})
        wb.summary.update({f"{k}/{m}": v for k, d in result["summary"].items() for m, v in d.items()})
        result["wandb"] = {"id": wb.id, "url": wb.url}
        path.write_text(json.dumps(result, indent=1))
        artifact = wandb.Artifact(f"rdoq-explore-{wb.id}", type="analysis")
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
        print(f"[rdoq] summary {name}: {json.dumps(d)}", flush=True)


if __name__ == "__main__":
    main()
