"""Decoder consistency of a finished float-codec run, checked on the CPU without re-decoding.

COSA's final evaluation saves the trained state that is compressed (`checkpoints/final.pt`) and,
after decoding `scene.bin` on the GPU, the decoded attributes (`point_cloud/decoded.ply` and
`decoded_mask.pt`). (Re-decoding a float bitstream on another device is not a valid check: the
rounded scale index may differ across platforms.) Anchors are matched by their integer grid
coordinate; every decoded value must lie within half a quantisation step of the trained value:

- features, Gaussian scaling, position scaling: element-wise;
- masks: identical patterns;
- offsets: element-wise in slot order, and (for runs whose decoder order is a canonical slot
  order that can postdate final.pt, E014/E015) each decoded active offset against the nearest
  trained active offset of the same anchor.

Orbit-T runs (E011-E013, E018) code the folded features y·s/s0 = (f Qᵀ)·s/s0 (gsclab.models.cosa_orbit),
KLT runs (E020) the same with Q = exp(A − Aᵀ) B, Orbit-L runs (E021) z = f (exp(G) B)ᵀ; their trained
features are folded the same way before the comparison (step 1/s0). ReCo-S runs (gsclab.models.cosa_reco_steps, and
ReCo-S2's gsclab.models.cosa_reco_steps2) quantise the adapted streams with per-anchor steps 1/(s·g); g is recomputed
from the trained state on the GPU.

    python -m gsclab.analysis.decode_check outputs/E014/deep_blending/playroom/set_lmb0.001_canonical_seed0 ...
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import yaml
from plyfile import PlyData

TOLERANCE = 0.5 + 1e-3     # half a quantisation step (float noise allowed)


def decoded_attributes(run: Path) -> dict:
    ply = PlyData.read(str(run / "point_cloud" / "decoded.ply")).elements[0]
    columns = lambda prefix: np.stack([np.asarray(ply[p.name]) for p in ply.properties if p.name.startswith(prefix)], 1)
    offset = columns("f_offset_")
    offset = offset.reshape(offset.shape[0], 3, -1).transpose(0, 2, 1)          # saved as offset.transpose(1, 2).flatten(1)
    scale = columns("scale_")                                                  # [log position scaling x3, log Gaussian scaling x3]
    return {"anchor": np.stack([np.asarray(ply[c]) for c in "xyz"], 1), "offset": offset, "anchor_feat": columns("f_anchor_feat_"),
            "log_position_scaling": scale[:, :1], "log_gaussian_scaling": scale[:, 3:6],
            "mask": torch.load(run / "point_cloud" / "decoded_mask.pt").numpy().astype(bool)}


def folded_features(state: dict) -> torch.Tensor:
    """The features an Orbit-T model writes into the official container: (f Qᵀ)·s/s0 (CompressedGaussianModel.fold_gauge)."""
    a = state["orbit_generator"].double()
    q = torch.linalg.matrix_exp(a - a.T)
    if "orbit_klt_basis" in state:              # gsclab.models.cosa_orbit_klt: Q = exp(A − Aᵀ) B
        q = q @ state["orbit_klt_basis"].double()
    log_s0 = state["log_feat_coding_scale"].double()
    d = (torch.exp(log_s0 + state["orbit_log_channel_scale"].double()) + 1e-8) / (torch.exp(log_s0) + 1e-8)
    folded = (state["anchor_feat"].double() @ q.T) * d
    if "orbit_linear_generator" in state:       # gsclab.models.cosa_orbit_gl: z = exp(G) B f (A = 0, d = 1 there)
        folded = folded @ torch.linalg.matrix_exp(state["orbit_linear_generator"].double()).T
    return folded


def reco_log_steps(run: Path) -> dict:
    """ReCo-S runs (gsclab.models.cosa_reco_steps): {stream: per-anchor log step factor, in the checkpoint's anchor
    order}, recomputed from the trained state on the GPU with the networks rounded to fp16 as COSA's compress does
    (the factors the encoder used). Other runs: {}."""
    config = yaml.safe_load((run / "config.yaml").read_text())
    streams = config["model"].get("reco_step_streams") or []
    if not streams:
        return {}
    from ..bitstream import ensure_cosa_importable, model_and_config_loader

    ensure_cosa_importable()
    model_class, load_config = model_and_config_loader(run, int_codec=False)
    model = model_class(load_config(str(run / "config.yaml")).model).cuda()
    model.restore_model_state(torch.load(run / "checkpoints" / "final.pt", map_location="cpu", weights_only=False))
    model.eval()
    with torch.no_grad():
        model.load_coded_model_state(model.coded_model_state())     # the fp16 networks the encoder used (COSA's compress)
        model(0)                    # eval pass: the fused context, and for ReCo-S2's decoder inputs the position scaling
    return {stream: model.anchor_log_steps(stream).double().cpu().numpy() for stream in streams}


def check(run: Path) -> dict:
    state = torch.load(run / "checkpoints" / "final.pt", map_location="cpu", weights_only=False)["model_state"]
    decoded = decoded_attributes(run)
    grid = float(yaml.safe_load((run / "config.yaml").read_text())["model"]["anchor_grid_size"])
    integer = lambda xyz: np.round(xyz / grid).astype(np.int64)
    trained_order = np.lexsort(integer(state["anchor"].numpy()).T)
    decoded_order = np.lexsort(integer(decoded["anchor"]).T)
    trained = {name: state[name].numpy()[trained_order] for name in
               ("anchor", "anchor_feat", "log_position_scaling", "log_gaussian_scaling", "offset")}
    if "orbit_generator" in state:
        trained["anchor_feat"] = folded_features(state).numpy()[trained_order]
    trained["mask"] = state["hard_offset_mask"].numpy()[trained_order].astype(bool)
    decoded = {name: value[decoded_order] for name, value in decoded.items()}
    log_steps = {k: v[trained_order] for k, v in reco_log_steps(run).items()}
    shapes = {"feat": (-1, 1), "gaussian_scaling": (-1, 1), "position_scaling": (-1, 1), "offset": (-1, 1, 1)}

    def step(name):     # the global step, or per anchor (broadcastable) where ReCo-S adapts the stream
        base = float(1.0 / (np.exp(float(state[f"log_{name}_coding_scale"])) + 1e-8))
        return base / np.exp(log_steps[name]).reshape(shapes[name]) if name in log_steps else base

    result = {"run": str(run), "anchors": len(trained_order),
              "coordinates": bool(integer(trained["anchor"]).shape == integer(decoded["anchor"]).shape
                                  and (integer(trained["anchor"]) == integer(decoded["anchor"])).all())}
    if not result["coordinates"]:
        result["ok"] = False
        return result
    for name, coding in (("anchor_feat", "feat"), ("log_gaussian_scaling", "gaussian_scaling"),
                         ("log_position_scaling", "position_scaling")):
        result[name] = float((np.abs(trained[name] - decoded[name]) / step(coding)).max())
    result["mask"] = bool((trained["mask"] == decoded["mask"]).all())
    s = np.broadcast_to(step("offset"), (len(trained_order), 1, 1))[:, :, 0]      # (N, 1): per anchor
    both = trained["mask"] & decoded["mask"]
    result["offset_slot_order"] = float((np.abs(trained["offset"] - decoded["offset"]).max(-1) / s)[both].max(initial=0.0))
    nearest = 0.0
    for a, d, ma, md, sa in zip(trained["offset"], decoded["offset"], trained["mask"], decoded["mask"], s):
        if md.any():
            nearest = max(nearest, float((np.abs(d[md][:, None] - a[ma][None]).max(-1).min(1) / sa[0]).max()))
    result["offset_nearest"] = nearest
    result["ok"] = (result["mask"] and result["offset_nearest"] <= TOLERANCE
                    and all(result[n] <= TOLERANCE for n in ("anchor_feat", "log_gaussian_scaling", "log_position_scaling")))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args(argv)
    failures = 0
    for run in args.runs:
        r = check(run)
        failures += not r["ok"]
        if not r["coordinates"]:
            print(f"{run}: anchor coordinates differ -> FAIL")
            continue
        print(f"{run}: {'OK' if r['ok'] else 'FAIL'}  (max |error| / step: feat {r['anchor_feat']:.3f}, "
              f"gaussian scaling {r['log_gaussian_scaling']:.3f}, position scaling {r['log_position_scaling']:.3f}, "
              f"offset {r['offset_slot_order']:.3f} in slot order / {r['offset_nearest']:.3f} nearest; masks identical {r['mask']})")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
