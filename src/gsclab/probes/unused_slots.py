"""Probe (descriptive, Set's next form): how many of a finished O3 run's active neural Gaussians (anchor slots whose
offset is coded) no training view ever renders, and what their offsets cost. No training, no container.

COSA renders a slot in a view only if its anchor passes the view's voxel prefilter and the opacity MLP gives it a
positive opacity there (scaffold_codec.renderer.generate_neural_gaussians, eval mode: neural_opacity > 0 and the
offset mask). A slot that no training view renders is coded but invisible to the training: the set of an anchor's
Gaussians can lose it at no training-view cost. This measures, per run:
  - the share of active slots never rendered in any training view (every view), and of those never rendered in
    any test view either;
  - the coder bits of their offsets (gsclab.probes.coder_rate) as a share of the file;
  - the test PSNR with those slots' mask bits off (the rest unchanged), against the trained point's.
Writes outputs/E064/explore/<the run's path under outputs/>/unused_slots.json.

    python -m gsclab.capped --gpu-fraction 0.125 --threads 4 gsclab.probes.unused_slots <runs...>
"""
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from ..paths import OUTPUTS, ROOT, ensure_cosa_importable

EXP = "E064"


def output_path(run: Path) -> Path:
    return OUTPUTS / EXP / "explore" / run.resolve().relative_to(OUTPUTS.resolve()) / "unused_slots.json"


@torch.no_grad()
def rendered_slots(model, cameras) -> torch.Tensor:
    """(N, K) bool: slots with a positive opacity in at least one of the views where their anchor is visible."""
    from scaffold_codec.renderer import prefilter_voxel
    pipe, background = SimpleNamespace(debug=False), torch.zeros(3, device="cuda")
    attrs = model.raw_attrs()
    n, k = model.anchor.shape[0], model.cfg.n_offsets
    used = torch.zeros(n, k, dtype=torch.bool, device="cuda")
    for camera in cameras:
        visible = prefilter_voxel(camera, model, pipe, background, attrs)
        feat = attrs[0][visible]
        anchor = model.anchor[visible]
        view = anchor - camera.camera_center
        distance = view.norm(dim=1, keepdim=True)
        view = view / distance
        parts = [feat, view] + ([distance / model.distance_scale] if model.cfg.add_opacity_dist else [])
        opacity = model.mlp_opacity(torch.cat(parts, 1)).reshape(-1, k)
        used[visible] |= opacity > 0.0
    return used


def probe(run: Path) -> dict:
    ensure_cosa_importable()
    from .. import reco_recode as rr
    from ..models import cosa_reco_posthoc as recop
    from .coder_rate import coder_element_bits as rate
    from .step_oracle import attributes, coded_elements, test_psnr
    from scene.dataset_readers import sceneLoadTypeCallbacks
    from utils.camera_utils import cameraList_from_camInfos

    start = time.time()
    cfg = recop.load_config(str(run / "config.yaml"))
    model = rr.trained(run, recop, cfg)
    data = cfg.data
    info = sceneLoadTypeCallbacks["Colmap"](data.source_path, data.images, data.eval, data.lod)
    load = lambda infos: cameraList_from_camInfos(infos, 1.0, SimpleNamespace(resolution=data.resolution,  # noqa: E731
                                                                                   data_device="cpu"))
    test = load(info.test_cameras)
    active = model.offset_mask().bool()
    used_train = torch.zeros_like(active)
    for first in range(0, len(info.train_cameras), 40):              # the images in chunks: only the poses are used
        chunk = load(info.train_cameras[first:first + 40])
        used_train |= rendered_slots(model, chunk)
        del chunk
    used_test = rendered_slots(model, test)
    unused = active & ~used_train
    elements, lps = coded_elements(model)
    e = elements["offset"]
    bits = rate(e, torch.zeros_like(e["x"]))
    slot_of = (e["flat"] // 3) % cfg.model.n_offsets                       # offset elements: (anchor, slot, axis)
    unused_element = unused[e["anchor"], slot_of]
    total_bytes = len((run / "scene.bin").read_bytes())
    zero = {s: torch.zeros_like(x["x"]) for s, x in elements.items()}
    with torch.no_grad():
        psnr0 = test_psnr(model, test, attributes(model, elements, lps, zero))
        saved_mask = model.hard_offset_mask.clone()
        model.hard_offset_mask = (saved_mask.bool() & ~unused).to(saved_mask.dtype)
        psnr_pruned = test_psnr(model, test, attributes(model, elements, lps, zero))
        model.hard_offset_mask = saved_mask
    return {"run": str(run.relative_to(ROOT)), "anchors": int(active.shape[0]), "active_slots": int(active.sum()),
            "unused_in_training_views": int(unused.sum()), "unused_share": float(unused.sum() / active.sum()),
            "unused_in_test_views_too": int((unused & ~used_test).sum()),
            "offset_bytes_of_unused": float(bits[unused_element].double().sum() / 8),
            "offset_bytes": float(bits.double().sum() / 8), "file_bytes": total_bytes,
            "share_of_file": float(bits[unused_element].double().sum() / 8 / total_bytes),
            "test_psnr": psnr0, "test_psnr_pruned": psnr_pruned, "d_psnr": psnr_pruned - psnr0,
            "seconds": round(time.time() - start, 1)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args(argv)
    for run in args.runs:
        run = run.resolve()
        out = output_path(run)
        report = probe(run)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=1))
        print(f"[unused_slots] {report['run']}: {report['unused_in_training_views']:,} of {report['active_slots']:,} active slots "
              f"({100 * report['unused_share']:.2f}%) never rendered in a training view ({report['unused_in_test_views_too']:,} "
              f"in no test view either); their offsets {report['offset_bytes_of_unused']:,.0f} B = "
              f"{100 * report['share_of_file']:.2f}% of the file; test PSNR with them off {report['d_psnr']:+.4f} dB; "
              f"{report['seconds']:.0f} s", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
