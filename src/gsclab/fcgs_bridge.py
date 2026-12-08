"""FCGS (third_party/FCGS, ICLR 2025; Apache-2.0, non-commercial) as a library: the dictionary theme's codec with a
shared latent space (docs/RESEARCH_PLAN.md §7, 2026-12-07). The pinned submodule is used unchanged.

Positions: FCGS voxelises them to a 16-bit grid, sorts the voxels in Morton order and codes them losslessly with
G-PCC (tmc3); its encoder and decoder both work on the devoxelised positions. By default the stubs below keep
exactly those positions in a side file (`xyz.npy`) in place of the G-PCC bitstream, so the decoder sees the same
positions, and the position bits are left out (they are the same in every arm of the theme's comparisons, which
change only the probability model of the attributes). With --gpcc (gpcc=True), FCGS's own G-PCC path runs with the
tmc3 built by scripts/setup/04_build_gpcc.sh (release v23.0-rc2), so the counts include the positions.

    python -m gsclab.fcgs_bridge <scene.ply> --lambdas 0.0001 0.0016 --out outputs/fcgs_check/<name> [--gpcc]
"""
import os
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .paths import OUTPUTS, ROOT

FCGS_ROOT = ROOT / "third_party" / "FCGS"
LAMBDAS = (1e-4, 2e-4, 4e-4, 8e-4, 16e-4)
STEP = 1_000_000                                   # Gaussians per independently coded part (FCGS's encoder script)
CHUNKS = [2_000_000, 1_000_000, 1_000_000]         # the arithmetic coder's chunk sizes (fea, feq, geo); smaller
                                                   # chunks only split the bitstream more (less GPU memory)
MIB_BITS = 8 * 1024 * 1024                         # FCGS reports sizes in bits / (8 * 1024 * 1024)
PARTS = ("total", "xyz", "mask", "fea", "fea_main", "fea_hyp", "feq", "feq_main", "feq_hyp", "geo", "geo_main",
         "geo_hyp")


def _keep_positions(gaussian_params, bin_path, gpcc_codec_path="tmc3"):
    """In place of G-PCC's encoder: keep the (devoxelised, Morton-sorted) positions the decoder will get."""
    np.save(Path(bin_path).with_name("xyz.npy"), gaussian_params.detach().cpu().numpy().astype(np.float32))
    return (None, {"file_size": {"total": 0.0}})


def _read_positions(bin_path, gpcc_codec_path="tmc3"):
    """In place of G-PCC's decoder."""
    means = np.load(Path(bin_path).with_name("xyz.npy"))
    return torch.from_numpy(means).cuda(), None, None, None


TMC3 = ROOT / "build" / "tmc13" / "cmake-build" / "tmc3" / "tmc3"
_GPCC = {}


def fcgs(gpcc: bool | None = None):
    """FCGS's model module, with G-PCC replaced by the side file (the default, set at the first import), or with
    gpcc=True FCGS's own G-PCC path on tmc3; gpcc=None leaves the current choice."""
    if str(FCGS_ROOT) not in sys.path:
        sys.path.insert(0, str(FCGS_ROOT))
    import model.FCGS_model as fm
    if not _GPCC:
        _GPCC.update(compress=fm.compress_gaussian_params, decompress=fm.decompress_gaussian_params)
        gpcc = bool(gpcc)
    if gpcc is None:
        return fm
    if gpcc:
        assert TMC3.exists(), f"{TMC3} missing: scripts/setup/04_build_gpcc.sh"
        os.environ["PATH"] = f"{TMC3.parent}{os.pathsep}{os.environ.get('PATH', '')}"
        fm.compress_gaussian_params, fm.decompress_gaussian_params = _GPCC["compress"], _GPCC["decompress"]
    else:
        fm.compress_gaussian_params, fm.decompress_gaussian_params = _keep_positions, _read_positions
    return fm


def codec(lam: float, gpcc: bool = False):
    """The released network for one lambda, as FCGS's encoder script builds it (3D grids 70/80/90, radius 3)."""
    fm = fcgs(gpcc)
    model = fm.FCGS(Q=1, resolutions_list=[300, 400, 500], resolutions_list_3D=[70, 80, 90], norm_radius=3).cuda()
    state = torch.load(FCGS_ROOT / "checkpoints" / f"checkpoint_{lam}.pkl", map_location="cuda", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval()


def read_gaussians(ply: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """(positions [N, 3], attributes [N, 56] = DC 3, rest 45, opacity 1, scale 3, rotation 4) as FCGS reads them."""
    fcgs()
    from gaussian_renderer import GaussianModel

    with torch.no_grad():
        g = GaussianModel(3)
        g.load_ply(path=str(ply))
    n = g._xyz.shape[0]
    fea = torch.cat([g._features_dc.detach().reshape(n, -1), g._features_rest.detach().reshape(n, -1),
                     g._opacity.detach(), g._scaling.detach(), g._rotation.detach()], dim=-1)
    return g._xyz.detach(), fea


def read_gaussians_cpu(ply: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """The same arrays as `read_gaussians`, read on the CPU without FCGS's GaussianModel (for loader threads):
    rest[:, 3 k + c] = f_rest_(15 c + k), as load_ply's (N, 3, 15) -> (N, 15, 3) transpose lays them out."""
    from plyfile import PlyData

    v = PlyData.read(str(ply)).elements[0].data
    n = len(v)
    col = lambda name: np.asarray(v[name], dtype=np.float32)                     # noqa: E731
    xyz = np.stack([col(c) for c in "xyz"], 1)
    dc = np.stack([col(f"f_dc_{i}") for i in range(3)], 1)
    rest = np.stack([col(f"f_rest_{i}") for i in range(45)], 1).reshape(n, 3, 15).transpose(0, 2, 1).reshape(n, 45)
    fea = np.concatenate([dc, rest, col("opacity")[:, None], np.stack([col(f"scale_{i}") for i in range(3)], 1),
                          np.stack([col(f"rot_{i}") for i in range(4)], 1)], 1)
    return torch.from_numpy(np.ascontiguousarray(xyz)), torch.from_numpy(np.ascontiguousarray(fea))


def file_bits(folder: Path) -> int:
    """The attribute files (*.b) and, when G-PCC ran, the positions' file."""
    return 8 * sum(p.stat().st_size for p in [*folder.glob("*.b"), *folder.glob("xyz_gpcc.bin")])


@torch.no_grad()
def encode(ply: Path, lam: float, out: Path, determ: bool = True, check: bool = True, chunks=CHUNKS,
           gpcc: bool = False) -> dict:
    """Code one scene; per part the reported bits and the coded files' bits; with `check`, decode and compare."""
    model = codec(lam, gpcc)
    xyz, fea = read_gaussians(ply)
    n = xyz.shape[0]
    report = {"ply": str(ply), "lambda": lam, "gaussians": n, "chunks": list(chunks), "gpcc": gpcc, "parts": []}
    t0 = time.time()
    for s in range(int(np.ceil(n / STEP))):
        folder = out / f"{lam}" / f"{s}"
        folder.mkdir(parents=True, exist_ok=True)
        rows = slice(s * STEP, (s + 1) * STEP)
        result = model.compress(xyz[rows], fea[rows], root_path=str(folder), chunk_size_list=list(chunks),
                                determ_codec=determ)
        part = {"gaussians": int(xyz[rows].shape[0]), "bits": {k: float(v) * MIB_BITS for k, v in zip(PARTS, result[3:])},
                "file_bits": file_bits(folder), "mask_on": int(result[2].sum().item())}
        if check:
            dec_xyz, dec_fea = model.decomprss(root_path=str(folder), chunk_size_list=list(chunks))
            part["decoded_equal"] = bool(torch.equal(dec_fea, result[1]) and torch.equal(dec_xyz, result[0]))
            part["decoded_max_error"] = float((dec_fea - result[1]).abs().max())
        report["parts"].append(part)
    report["seconds"] = round(time.time() - t0, 1)
    report["attribute_bits"] = sum(p["file_bits"] for p in report["parts"])        # with positions when gpcc
    report["ply_bytes"] = ply.stat().st_size
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ply", type=Path)
    parser.add_argument("--lambdas", type=float, nargs="+", default=list(LAMBDAS))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-check", action="store_true")
    parser.add_argument("--chunks", type=int, nargs=3, default=CHUNKS, help="the coder's chunk sizes (fea, feq, geo)")
    parser.add_argument("--gpcc", action="store_true", help="code the positions with FCGS's G-PCC path (tmc3)")
    args = parser.parse_args(argv)
    out = args.out if args.out.is_absolute() else ROOT / args.out
    for lam in args.lambdas:
        report = encode(args.ply, lam, out, check=not args.no_check, chunks=args.chunks, gpcc=args.gpcc)
        (out / f"report_{lam}.json").write_text(json.dumps(report, indent=1))
        parts = report["parts"]
        print(f"[fcgs] lambda {lam}: {report['gaussians']:,} Gaussians, files {report['attribute_bits'] / 8:,.0f} B "
              f"(positions {sum(p['bits']['xyz'] for p in parts) / 8:,.0f}) "
              f"(mask {sum(p['bits']['mask'] for p in parts) / 8:,.0f}, fea {sum(p['bits']['fea'] for p in parts) / 8:,.0f}, "
              f"feq {sum(p['bits']['feq'] for p in parts) / 8:,.0f}, geo {sum(p['bits']['geo'] for p in parts) / 8:,.0f}), "
              f"ply {report['ply_bytes']:,} B, decoded equal: {[p.get('decoded_equal') for p in parts]}, "
              f"{report['seconds']} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
