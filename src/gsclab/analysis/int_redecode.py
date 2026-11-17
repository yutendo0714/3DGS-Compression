"""Bit-exact re-decode check for integer-codec runs (E019's descriptive check).

COSA's integer codec is meant to decode bit-identically on any machine. For a finished run, this decodes
`scene.bin` again in this (fresh) process with the **official** integer decoder class
(`scaffold_codec_int.CompressedGaussianModel`, not the class the run was trained with), writes the decoded
model with COSA's own `save_ply`, and compares it byte for byte with what the training process wrote after
its final decode: `point_cloud/decoded.ply`, the three render-MLP state dicts and `decoded_mask.pt`
(tensors compared exactly). The official integer ops are CUDA kernels (`int_nn_ops`), so a CPU decode is not
possible with the official decoder: the check is a second decode on the GPU, in another process.

    python -m gsclab.analysis.int_redecode outputs/E019/mipnerf360/room/orbit_int_lmb0.002_rotsteps_round_seed0 ...
"""
import argparse
import tempfile
from pathlib import Path

import torch

from ..bitstream import ensure_cosa_importable, model_and_config_loader

SIDE_FILES = ("decoded_opacity_mlp.pt", "decoded_cov_mlp.pt", "decoded_color_mlp.pt", "decoded_mask.pt")


def same_tensors(a, b) -> bool:
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same_tensors(a[k], b[k]) for k in a)
    return a == b


def redecode(run: Path, device: str) -> dict:
    ensure_cosa_importable()
    from scaffold_codec_int import CompressedGaussianModel as OfficialIntModel

    _, load_config = model_and_config_loader(run, int_codec=True)
    cfg = load_config(str(run / "config.yaml"))
    model = OfficialIntModel(cfg.model).to(device)
    model.decompress((run / "scene.bin").read_bytes())
    result = {"run": str(run), "device": device}
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "decoded.ply"
        model.save_ply(path)
        result["ply"] = path.read_bytes() == (run / "point_cloud" / "decoded.ply").read_bytes()
        for name in SIDE_FILES:
            ours = torch.load(Path(scratch) / name, map_location="cpu", weights_only=False)
            theirs = torch.load(run / "point_cloud" / name, map_location="cpu", weights_only=False)
            result[name] = same_tensors(ours, theirs)
    result["ok"] = all(value for key, value in result.items() if key not in ("run", "device"))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args(argv)
    torch.set_num_threads(4)
    failures = 0
    for run in args.runs:
        r = redecode(run, "cuda")
        failures += not r["ok"]
        parts = ", ".join(f"{k.removeprefix('decoded_').removesuffix('.pt')} {'=' if v else '≠'}"
                          for k, v in r.items() if k not in ("run", "device", "ok"))
        print(f"{run}: {'BIT-EXACT' if r['ok'] else 'DIFFERS'} ({parts})", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
