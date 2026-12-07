"""E062 (docs/experiments/E062_stack.md, descriptive): every training-free coder in one container. A finished O3
run is coded from its trained state with E057's context-coded coordinates, E059's snapped anchors (the L that E059's
encoder chose for the run), E056's features-first mask and ReCo-P's steps (E060) whose feature row does not weigh
the active count (ReCo-P/s; gsclab.models.cosa_stack). Per run:

  1. the trained state in gsclab.models.cosa_stack (gsclab.reco_recode.trained: head at zero, gauge folded, networks
     rounded), the anchors snapped with E059's L (gsclab.models.context_octree.snap);
  2. on the snapped state, as gsclab.reco_recode: the coded elements and their coder bits, the Gauss-Newton
     sensitivities of the training views, the ridge fits (the feature row without the active count and its square:
     those weights stay 0), the head (alpha 0.5, R 2), beta solved after the fp16 rounding so that the three streams'
     bits do not exceed the snapped trained point's;
  3. the container (O3's with the steps and E057's coordinates, then E056's transcoding), decoded by a fresh
     decoder: the decoder's factors equal to the encoder's; the geometry, anchor latents, mask and position scaling
     identical to the decode of E059's container for that L (side); the attributes within half of their per-anchor
     step of the encoder's values; the ledger's components summing to the size;
  4. side and stack evaluated as gsclab.reco_recode does (COSA's evaluate_views' metrics in two passes);
  5. descriptive, without a container: the test PSNR at equal bits with the zero head (side's point), with ReCo-P/s and
     with a head whose feature row weighs the count (E060's form), and the oracle w(0.5).
outputs/E062/<the run's path under outputs/>/: scene_stack.bin, stack_recode.json. Each run also gets a W&B analysis
run (group E062) and a line in docs/experiments/runs.jsonl.

    python -m gsclab.capped --gpu-fraction 0.1875 --threads 4 gsclab.stack_recode outputs/E023/mipnerf360/counter/...
    python -m gsclab.stack_recode --head p4 <runs...>      # E063: the head is P4 (per-stream MLPs with grid neighbours)
    python -m gsclab.stack_recode --head p3 <runs...>      # E065: the head is P3(8) (per-stream MLPs on x, hidden 8)
    python -m gsclab.stack_recode --head p3 --exp E066 <runs...>   # E066: E053's O3 and GM A stages, P3(8)
    python -m gsclab.stack_recode --head p3 --exp E068 <runs...>   # E068: the final evaluation's O3 + A runs

With --head p4 (E063, docs/experiments/E063_reco_predictors.md) the container's head is E063's P4: one MLP per stream
(hidden 16, GELU; gsclab.reco_recode.train_mlp) on x, its grid neighbours' mean and their standardised count, the
feature MLP without the inputs that depend on the mask; written to outputs/E063/ (W&B group E063), compared there
with E062's container (P0). The P0 head's equal-bit PSNR is measured beside it (no container).

The container's classes follow the run's training module (`arm_of`): O3 (gsclab.models.cosa_orbit) is coded with
gsclab.models.cosa_stack, GM and the other geometric-context arms (gsclab.models.cosa_orbit_geo; E066,
docs/experiments/E066_stack_on_gm.md) with gsclab.models.cosa_stack_geo. A run that E059 did not code (E066: E053's
A stages) gets its L by E059's rule here: the side container (E057's coordinates, E056's mask) for L = 0, 1 and 2,
the smallest kept (scene_L<L>.bin and side_choice.json beside the report; no evaluation of the other L).
"""
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from . import reco_recode as rr
from .paths import OUTPUTS, ROOT, ensure_cosa_importable

EXP = "E062"
EXPS = {"p0": "E062", "p4": "E063", "p3": "E065"}
MLP_HEADS = {"p4": (True, 16), "p3": (False, 8)}      # (grid neighbours, hidden units): E063's P4, E065's P3(8)
MASK_FREE = ("feat",)
P3_EXPS = ("E066", "E068")      # the final container (head P3(8)) on other runs: E066 (E053's A stages), E068 (final evaluation)


def output_dir(run: Path, exp: str = EXP) -> Path:
    return OUTPUTS / exp / run.resolve().relative_to(OUTPUTS.resolve())


def arm_of(run: Path) -> SimpleNamespace:
    """The classes that code a finished run, by its training module: `stack` (the container's module), `side`
    (E059's container class) and `base` (whose load_config reads the run for `side`, and whose class's compress()
    writes COSA's order with our geometry)."""
    from .mask_recode import source_module
    module = source_module(run)
    if module == "gsclab.models.cosa_orbit":
        from .models import cosa_orbit, cosa_orbit_side, cosa_stack
        return SimpleNamespace(name="O3", stack=cosa_stack, side=cosa_orbit_side.CompressedGaussianModel,
                               base=cosa_orbit)
    if module == "gsclab.models.cosa_orbit_geo":
        from .models import cosa_orbit_geo, cosa_stack_geo
        return SimpleNamespace(name="geo", stack=cosa_stack_geo, side=cosa_stack_geo.Side, base=cosa_orbit_geo)
    raise ValueError(f"{run}: {module!r} (O3 and cosa_orbit_geo runs only)")


def choose_levels(run: Path, arm, out: Path) -> tuple[int, Path, dict]:
    """E059's rule for a run E059 did not code: the side container (E057's coordinates, E056's mask) of the trained
    state snapped with L = 0, 1, 2 (gsclab.snap_recode's steps, without its checks and evaluation); the smallest is
    kept. Writes out/scene_L<L>.bin and out/side_choice.json."""
    from . import snap_recode
    from .models.context_octree import snap
    from .models.features_first_mask import transcode
    variants = {}
    for levels in snap_recode.LEVELS:
        cfg = arm.base.load_config(str(run / "config.yaml"))
        model = snap_recode.trained(run, arm.side, cfg)
        moved = snap(model, levels) if levels else {}
        with torch.no_grad():
            official = arm.base.CompressedGaussianModel.compress(model)       # COSA's order, with our geometry
            data, mask_report = transcode(arm.side, cfg.model, official, "cuda")
        (out / f"scene_L{levels}.bin").write_bytes(data)
        variants[str(levels)] = {"bytes": len(data), "mask_form": mask_report["form"], **({"snap": moved} if moved else {})}
        del model, official
        torch.cuda.empty_cache()
    chosen = min(snap_recode.LEVELS, key=lambda L: variants[str(L)]["bytes"])
    report = {"chosen": chosen, "variants": variants}
    (out / "side_choice.json").write_text(json.dumps(report, indent=1))
    return chosen, out / f"scene_L{chosen}.bin", report


def side_of(run: Path, arm=None, out: Path | None = None) -> tuple[int, Path, dict]:
    """(The chosen L, its side container, the report): E059's for the runs E059 coded, else chosen here."""
    rel = run.resolve().relative_to(OUTPUTS.resolve())
    path = OUTPUTS / "E059" / rel / "snap_recode.json"
    if not path.exists():
        return choose_levels(run, arm, out)
    report = json.loads(path.read_text())
    levels = int(report["chosen"])
    return levels, OUTPUTS / "E059" / rel / f"scene_L{levels}.bin", report


def fit_heads(design, elements, h, n, inputs: int):
    """Per stream: ReCo-P/s's (weights, bias) (the mask-free rows without the active count and its square) and the
    full form's (every column), the fit report, and the oracle w(0.5)'s per-anchor factors."""
    from .probes.step_oracle import oracle_log_steps
    from .probes.step_sources import anchor_values, cross_fitted
    free = torch.ones(design.shape[1], dtype=torch.bool, device=design.device)
    free[[inputs - 1, 2 * inputs - 1]] = False
    stack, full, fit, oracle = ([], []), ([], []), {}, {}
    for s in rr.STREAMS:
        e = elements[s]
        w, count = anchor_values(e, h[s][e["flat"]], n)
        seen = (count > 0) & (w > 0)
        log_w = torch.where(seen, w.clamp_min(1e-300).log(), torch.zeros_like(w))
        coef_full = rr.ridge(design, log_w, seen)
        if s in MASK_FREE:
            coef = torch.zeros_like(coef_full)
            coef[free] = rr.ridge(design[:, free], log_w, seen)
        else:
            coef = coef_full
        for target, c in ((stack, coef), (full, coef_full)):
            wk, bk = rr.head_from_fit(c, design @ c, count, seen)
            target[0].append(wk)
            target[1].append(bk)
        _, r2_cross = cross_fitted(design if s not in MASK_FREE else design[:, free], log_w, seen)
        fit[s] = {"fitted_anchors": int(seen.sum()), "r2_in_sample": rr.r_squared(log_w, design @ coef, seen),
                  "r2_cross_fitted": r2_cross, "r2_in_sample_full": rr.r_squared(log_w, design @ coef_full, seen)}
        oracle[s] = oracle_log_steps(w, count, rr.ALPHA, rr.RANGE)
    return stack, full, fit, oracle


def fit_p4(model, z, elements, h, n, inputs: int):
    """E063's P4 per stream: an MLP on z (the feature row without the mask's columns), folded with alpha/2 and the
    centring into the head's numbers; the fit report and the oracle w(0.5)'s per-anchor factors."""
    from .probes.step_oracle import oracle_log_steps
    from .probes.step_sources import anchor_values
    mask_columns = model.reco_mask_columns()
    hidden, width = model.cfg.reco_step_hidden, z.shape[1]
    w1 = torch.zeros(len(rr.STREAMS), hidden, width, device=z.device)
    b1 = torch.zeros(len(rr.STREAMS), hidden, device=z.device)
    w2 = torch.zeros(len(rr.STREAMS), hidden, device=z.device)
    b2 = torch.zeros(len(rr.STREAMS), device=z.device)
    fit, oracle = {}, {}
    for i, s in enumerate(rr.STREAMS):
        e = elements[s]
        w, count = anchor_values(e, h[s][e["flat"]], n)
        seen = (count > 0) & (w > 0)
        log_w = torch.where(seen, w.clamp_min(1e-300).log(), torch.zeros_like(w))
        keep = torch.ones(width, dtype=torch.bool, device=z.device)
        if s in MASK_FREE:
            keep[mask_columns] = False
        first, first_bias, second, second_bias, prediction = rr.train_mlp(z[:, keep], log_w, seen,
                                                                          hidden=hidden)
        m = (count[seen] * prediction[seen]).sum() / count[seen].sum()
        w1[i][:, keep] = first
        b1[i] = first_bias
        w2[i] = 0.5 * rr.ALPHA * second
        b2[i] = 0.5 * rr.ALPHA * (second_bias - m)
        fit[s] = {"fitted_anchors": int(seen.sum()), "r2_in_sample": rr.r_squared(log_w, prediction, seen)}
        oracle[s] = oracle_log_steps(w, count, rr.ALPHA, rr.RANGE)
    return (w1, b1, w2, b2), fit, oracle


def recode(run: Path, head: str = "p0", exp: str | None = None) -> tuple[dict, bytes]:
    ensure_cosa_importable()
    from .bitstream import components, ledger
    from .models.context_octree import snap
    from .probes.coder_rate import coder_element_bits as rate
    from .probes.step_oracle import attributes, coded_elements, load_cameras, requantised, sensitivities, test_psnr

    start = time.time()
    exp = exp or EXPS[head]
    arm = arm_of(run)
    cosa_stack = arm.stack
    levels, side_path, side_report = side_of(run, arm, output_dir(run, exp))
    cfg = cosa_stack.load_config(str(run / "config.yaml"))
    cfg.model.reco_step_streams = list(rr.STREAMS)
    cfg.model.reco_step_mask_free = list(MASK_FREE)
    if head in MLP_HEADS:
        cfg.model.reco_step_head = "mlp"
        cfg.model.reco_step_neighbours, cfg.model.reco_step_hidden = MLP_HEADS[head]
    model = rr.trained(run, cosa_stack, cfg)
    if levels:
        snap(model, levels)
    train_cameras, test_cameras, _ = load_cameras(cfg)
    elements, log_position_scaling = coded_elements(model)
    n = model.anchor.shape[0]
    zero = {s: torch.zeros_like(e["x"]) for s, e in elements.items()}
    bits0 = {s: float(rate(e, zero[s]).double().sum()) for s, e in elements.items()}
    target = sum(bits0.values())
    report = {"levels": levels, "stream_bits_zero": bits0, "head": head, "arm": arm.name}

    context, lps, active = model.encoder_head_inputs()
    assert torch.equal(lps, log_position_scaling), "the head's position scaling is not the coded one"
    f = torch.cat([context.float(), lps.float().reshape(n, -1), active.float()[:, None]], 1)
    inputs = f.shape[1]
    mean, scale = rr.standardiser(f)
    if head == "p0":
        model.set_reco_head(mean, scale, torch.zeros(3, 2 * inputs), torch.zeros(3), 0.0)
        numbers = lambda fitted: (mean, scale, torch.stack(fitted[0]), torch.stack(fitted[1]), 0.0)   # noqa: E731
    else:
        counts = ()
        if model.cfg.reco_step_neighbours:
            from .models.cosa_reco_posthoc import neighbour_means
            _, neighbours = neighbour_means(model.anchor_coords, f)
            counts = rr.standardiser(neighbours[:, None])
        hidden, width = model.cfg.reco_step_hidden, model.reco_mlp_inputs
        model.set_reco_head(mean, scale, *counts, torch.zeros(3, hidden, width), torch.zeros(3, hidden),
                            torch.zeros(3, hidden), torch.zeros(3), 0.0)
        numbers = lambda fitted: (mean, scale, *counts, *fitted, 0.0)                                 # noqa: E731
    with torch.no_grad():
        phi = model.reco_features(context, lps, active)
    # P0's ridge design on x (for p4: the first `inputs` columns are x): the container's head (p0) or a description
    x = phi[:, :inputs]
    design = torch.cat([x, x.square(), torch.ones_like(x[:, :1])], 1).double()
    h = sensitivities(model, attributes(model, elements, log_position_scaling, zero), train_cameras)
    stack, full, fit, oracle = fit_heads(design, elements, h, n, inputs)
    if head in MLP_HEADS:
        p4, fit, oracle = fit_p4(model, phi, elements, h, n, inputs)
    del h

    def factors(fitted):
        """The head's per-anchor factors and per-element steps with beta solved after the fp16 rounding."""
        model.set_reco_head(*numbers(fitted))
        with torch.no_grad():
            model.load_coded_model_state(model.coded_model_state())
            clamped = model.reco_log_steps(context, lps, active, shift=0.0)
        beta = rr.solve_shift(elements, {s: clamped[:, i] for i, s in enumerate(rr.STREAMS)}, target, rate)
        with torch.no_grad():
            model.reco_step_shift.fill_(beta)
            model.load_coded_model_state(model.coded_model_state())
            ell = model.reco_log_steps(context, lps, active)
        return ell, {s: ell[:, i][elements[s]["anchor"]] for i, s in enumerate(rr.STREAMS)}

    psnr = lambda steps: test_psnr(model, test_cameras, attributes(model, elements, log_position_scaling, steps))  # noqa: E731

    def p0_steps(fitted):
        """P0's factors computed directly (for p4's description: the container's head is the MLP)."""
        per_anchor = {}
        for i, s in enumerate(rr.STREAMS):
            r = design[:, :-1].float() @ fitted[0][i].float() + float(fitted[1][i])
            per_anchor[s] = r.clamp(-rr.RANGE, rr.RANGE)
        beta = rr.solve_shift(elements, per_anchor, target, rate)
        return {s: per_anchor[s][e["anchor"]] + beta for s, e in elements.items()}

    if head == "p0":
        ell_full, steps_full = factors(full)                              # descriptive: E060's form
        with torch.no_grad():
            psnr_full = psnr(steps_full)
        del ell_full, steps_full
        ell, steps = factors(stack)                                       # ReCo-P/s: what the container codes
        alternatives = {"psnr_full": psnr_full}
    else:
        with torch.no_grad():
            alternatives = {"psnr_p0": psnr(p0_steps(stack))}            # E062's P0, here without a container
        ell, steps = factors(p4)                                          # P4: what the container codes
    assert bool((model.active_input_weights("feat") == 0).all())
    bits = {s: float(rate(e, steps[s]).double().sum()) for s, e in elements.items()}
    for i, s in enumerate(rr.STREAMS):
        fit[s].update(rr.spread(ell[:, i], elements[s]), stream_bytes_change=(bits[s] - bits0[s]) / 8)
    beta_oracle = rr.solve_shift(elements, oracle, target, rate)
    with torch.no_grad():
        report["equal_bits"] = {
            "psnr_zero": psnr(zero), "psnr_stack": psnr(steps), **alternatives,
            "psnr_oracle": psnr({s: oracle[s][e["anchor"]].float() + beta_oracle for s, e in elements.items()}),
            "beta": float(model.reco_step_shift), "bits_zero": target, "bits_stack": sum(bits.values())}
    report["fit"] = fit

    with torch.no_grad():
        t0 = time.perf_counter()
        data = model.compress()
        report["encode_seconds"] = round(time.perf_counter() - t0, 1)
        report["mask_form"] = model.mask_report["form"]
        checks = {"encoder_steps": bool(torch.equal(model._reco_log_steps, ell))}
        held = {s: tuple(t.cpu() for t in (elements[s]["flat"], elements[s]["x"], requantised(elements[s], steps[s]),
                                           elements[s]["scale"] * steps[s].exp())) for s in rr.STREAMS}
        snapped_anchor = model.anchor.detach().cpu()
        ell = ell.cpu()
        head_bytes = sum(p.numel() for p in model.reco_head_parameters()) * 2
        del model, context, lps, active, phi, design, elements, steps, zero, oracle, log_position_scaling, f, mean, scale
        torch.cuda.empty_cache()
        white = cfg.data.white_background
        side_bytes = side_path.read_bytes()
        side = arm.side(arm.base.load_config(str(run / "config.yaml")).model).cuda()
        side.decompress(side_bytes)
        expected = {k: v.cpu() for k, v in rr.decoded(side).items() if k in rr.EXACT}
        side.eval()
        t0 = time.perf_counter()
        rendered_side = rr.render_pass(side, test_cameras, white)
        seconds = time.perf_counter() - t0
        del side
        torch.cuda.empty_cache()
        decoder = cosa_stack.CompressedGaussianModel(cfg.model).cuda()
        t0 = time.perf_counter()
        decoder.decompress(data)
        report["decode_seconds"] = round(time.perf_counter() - t0, 1)
        got = {k: v.cpu() for k, v in rr.decoded(decoder).items()}
        checks["decoder_steps"] = bool(torch.equal(decoder._reco_log_steps.cpu(), ell))
        for k in rr.EXACT:
            checks[k] = bool(torch.equal(expected[k], got[k]))
        checks["anchors_where_snapped"] = bool(torch.equal(got["anchor"], snapped_anchor))
        errors, gaps = {}, {}
        for s, (flat, x, values, step_scale) in held.items():
            value = got[s].reshape(-1)[flat].float()
            errors[s] = float(((value - x).abs() * step_scale).max())
            gaps[s] = float(((value - values).abs() * step_scale).max())
        checks["max_error_in_steps"] = errors
        checks["requantised_gap_in_steps"] = gaps
        counted = ledger(data, decoder)
        checks["ledger"] = counted["total"] == len(data) == sum(components(counted).values())
        report["ledger"] = {**components(counted), "total": counted["total"]}
        report["checks"] = checks
        del expected, got, held
        decoder.eval()
        t0 = time.perf_counter()
        rendered_stack = rr.render_pass(decoder, test_cameras, white)
        del decoder
        torch.cuda.empty_cache()
        metrics_side, metrics_stack = rr.lpips_pass([rendered_side, rendered_stack], test_cameras)
        report["evaluate_seconds"] = round(seconds + time.perf_counter() - t0, 1)
        torch.cuda.empty_cache()
    stored = next(iter(json.loads((run / "results.json").read_text()).values()))
    report["o3"] = {"bytes": len((run / "scene.bin").read_bytes()), **{k: float(stored[k]) for k in ("PSNR", "SSIM", "LPIPS")}}
    report["side"] = {"bytes": len(side_bytes), **metrics_side,
                      "e059": {k: v for k, v in side_report["variants"][str(levels)].items()
                               if k in ("bytes", "PSNR", "SSIM", "LPIPS")}}
    report["stack"] = {"bytes": len(data), "head_bytes": head_bytes, **metrics_stack}
    if head in MLP_HEADS and exp in ("E063", "E065"):                    # E062's runs: its P0 stack beside
        e062 = json.loads((output_dir(run, "E062") / "stack_recode.json").read_text())
        report["p0"] = {k: e062["stack"][k] for k in ("bytes", "head_bytes", "PSNR", "SSIM", "LPIPS")}
    report["per_view_psnr"] = {name: [a, b] for name, a, b in zip(rendered_side["names"], rendered_side["psnr_values"],
                                                                   rendered_stack["psnr_values"])}
    report["seconds"] = round(time.time() - start, 1)
    return report, data


def ok(report: dict) -> bool:
    c = report["checks"]
    return (all(c[k] for k in ("encoder_steps", "decoder_steps", *rr.EXACT, "anchors_where_snapped", "ledger"))
            and all(v <= rr.TOLERANCE for v in c["max_error_in_steps"].values())
            and all(v <= 1e-3 for v in c["requantised_gap_in_steps"].values()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--head", choices=tuple(EXPS), default="p0", help="p0: E062's container; p4: E063's; p3: E065's")
    parser.add_argument("--exp", choices=(*EXPS.values(), *P3_EXPS), default=None,
                        help="the experiment (outputs/<exp>/, the W&B group); default: the head's (E066, E068: --head p3)")
    args = parser.parse_args(argv)
    ensure_cosa_importable()
    exp = args.exp or EXPS[args.head]
    assert exp == EXPS[args.head] or (exp in P3_EXPS and args.head == "p3"), f"{exp} with --head {args.head}"
    for run in args.runs:
        run = run.resolve()
        out = output_dir(run, exp)
        if (out / "stack_recode.json").exists() and not args.force:
            print(f"[stack_recode] {out.relative_to(ROOT)}: done before", flush=True)
            continue
        out.mkdir(parents=True, exist_ok=True)
        report, data = recode(run, args.head, exp)
        (out / "scene_stack.bin").write_bytes(data)
        result = {"source_run": str(run.relative_to(ROOT.resolve())), **report, "all_ok": ok(report)}
        if not args.no_wandb:
            import wandb
            from .launch import WANDB_PROJECT, git_revision, upsert_registry
            name = "/".join(out.relative_to(OUTPUTS).parts)
            wb = wandb.init(project=WANDB_PROJECT, group=exp, job_type="analysis", name=name, dir=str(ROOT),
                            tags=["stack-recode", result["arm"], *out.relative_to(OUTPUTS).parts[1:3]],
                            config={"source_run": result["source_run"], "levels": result["levels"]})
            summary = {"checks/ok": result["all_ok"], "mask_form": result["mask_form"]}
            for which in ("o3", "side", "stack"):
                summary.update({f"{which}/{k}": v for k, v in result[which].items() if not isinstance(v, dict)})
            summary.update({f"equal_bits/{k}": v for k, v in result["equal_bits"].items()})
            wb.summary.update(summary)
            result["wandb"] = {"id": wb.id, "url": wb.url}
            (out / "stack_recode.json").write_text(json.dumps(result, indent=1))
            artifact = wandb.Artifact(f"stack-recode-{wb.id}", type="analysis")
            artifact.add_file(str(out / "stack_recode.json"), name="stack_recode.json")
            wb.log_artifact(artifact)
            upsert_registry({"exp": exp, "name": name, "status": "finished" if result["all_ok"] else "failed-check",
                             "output": str(out.relative_to(ROOT)), "wandb": wb.url, "wandb_id": wb.id,
                             "source_run": result["source_run"], "project_commit": git_revision(ROOT)["commit"],
                             "wall_seconds": result["seconds"]})
            wb.finish()
        else:
            (out / "stack_recode.json").write_text(json.dumps(result, indent=1))
        side, stack, o3, eq = result["side"], result["stack"], result["o3"], result["equal_bits"]
        other = "full" if "psnr_full" in eq else "p0"
        versus = (f"; vs E062's P0 {stack['PSNR'] - result['p0']['PSNR']:+.4f} dB at "
                  f"{100 * (stack['bytes'] / result['p0']['bytes'] - 1):+.3f}%" if "p0" in result else "")
        print(f"[stack_recode] {out.relative_to(ROOT)}: L={result['levels']}, mask form {result['mask_form']}: stack "
              f"{stack['bytes']:,} B ({100 * (stack['bytes'] / side['bytes'] - 1):+.3f}% vs side, "
              f"{100 * (stack['bytes'] / o3['bytes'] - 1):+.3f}% vs O3), PSNR {stack['PSNR'] - side['PSNR']:+.4f} dB vs side "
              f"({stack['PSNR'] - o3['PSNR']:+.4f} vs O3); equal bits: stack {eq['psnr_stack'] - eq['psnr_zero']:+.4f}, "
              f"{other} {eq['psnr_' + other] - eq['psnr_zero']:+.4f}, oracle {eq['psnr_oracle'] - eq['psnr_zero']:+.4f}"
              f"{versus}; side's metrics as E059's: {abs(side['PSNR'] - side['e059'].get('PSNR', side['PSNR'])) < 1e-9}; checks "
              f"{'OK' if result['all_ok'] else 'FAILED'}, {result['seconds']:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
