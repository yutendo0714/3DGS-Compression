"""What the symbols of SPZ (Niantic's open format for 3DGS: fixed steps, then gzip or zstd; https://github.com/nianticlabs/spz, src/cc/load-spz.cc, read on 2026-12-28) cost as the format codes them, as
the best of the general compressors here codes them, and under every channel's own histogram: is there room for a head that reads the scene's own decoded rows on a base that nobody trained?

    spz.py <out.json> <dev scene prefix,...>

The symbols of versions 3 and 4 with their defaults: opacity, colour and log scales in 8 bits, the rotation's three smallest numbers in 10 bits and which was the largest, the spherical harmonics in steps
of 8/128 (degree 1) and 16/128 (degrees 2 and 3), the positions in steps of 1/4096. `colorScale` 0.15 is from memory of that file (the page was cut before its definition).
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))
from gsclab import fcgs_bridge as F  # noqa: E402
from gsclab.fcgs_train import scene_id, splits  # noqa: E402


def byte(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def symbols(ply: Path) -> dict:
    """{name: [n, channels]}, in the order of the .ply."""
    xyz, fea = (t.numpy() for t in F.read_gaussians_cpu(ply))
    sh, op, sc, ro = fea[:, :48], fea[:, 48:49], fea[:, 49:52], fea[:, 52:56]
    out = {"positions": np.round(xyz.astype(np.float64) * 4096).astype(np.int32), "alphas": byte(255 / (1 + np.exp(-op))), "colors": byte(sh[:, :3] * 0.15 * 255 + 127.5), "scales": byte((sc + 10) * 16)}
    q = ro[:, [1, 2, 3, 0]] / np.maximum(np.linalg.norm(ro, axis=1, keepdims=True), 1e-12)        # (x, y, z, w)
    big = np.abs(q).argmax(1)
    q = q * np.where(q[np.arange(len(q)), big] < 0, -1.0, 1.0)[:, None]
    rest = np.stack([np.delete(np.arange(4), k) for k in range(4)])[big]
    three = np.take_along_axis(q, rest, 1)
    out["rotations"] = np.concatenate([big[:, None], np.where(three < 0, -1, 1) * np.floor(511 * np.abs(three) / np.sqrt(0.5) + 0.5)], 1).astype(np.int16)
    bucket = np.where(np.arange(45) < 9, 8, 16)
    v = np.round(sh[:, 3:] * 128).astype(np.int32) + 128
    out["sh"] = np.clip((v + bucket // 2) // bucket * bucket, 0, 255).astype(np.uint8)
    return out


def packed(name: str, x: np.ndarray) -> bytes:
    """The attribute's bytes as the format lays them out: point after point."""
    if name == "positions":
        return x.astype("<i4").view(np.uint8).reshape(len(x), 3, 4)[:, :, :3].tobytes()
    if name == "rotations":
        word = x[:, 0].astype(np.uint32)
        for c in range(1, 4):
            word = (word << np.uint32(10)) | ((x[:, c] < 0).astype(np.uint32) << np.uint32(9)) | np.abs(x[:, c]).astype(np.uint32)
        return word.astype("<u4").tobytes()
    return x.tobytes()


def compressed(command: list, data: bytes) -> int:
    return len(subprocess.run(command, input=data, capture_output=True, check=True).stdout)


def histograms(x: np.ndarray) -> list:
    out = []
    for c in x.T:
        n = np.unique(c, return_counts=True)[1].astype(np.float64)
        out.append(float(-(n * np.log2(n / n.sum())).sum()))
    return out


def main() -> None:
    from general import morton

    out, names, found = Path(sys.argv[1]), sys.argv[2].split(","), {}
    torch.set_num_threads(2)
    plys = {scene_id(p)[:12]: p for p in splits()["dev"]}
    for name in names:
        (key, ply), = [(k, p) for k, p in plys.items() if k.startswith(name)]
        t0, x = time.time(), symbols(ply)
        n, near = len(x["alphas"]), morton(x["positions"].astype(np.float64))
        whole = b"".join(packed(k, x[k]) for k in ("positions", "alphas", "colors", "scales", "rotations", "sh"))
        rec = {"gaussians": n, "ply": ply.stat().st_size, "spz3 (gzip, all in one)": compressed(["gzip", "-6", "-c"], whole), "attributes": {}}
        for k, v in x.items():
            one = {"raw": len(packed(k, v)), "zstd -3": compressed(["zstd", "-3", "-q", "-c"], packed(k, v)), "zstd -3, Morton order": compressed(["zstd", "-3", "-q", "-c"], packed(k, v[near])),
                   "xz, Morton order": compressed(["xz", "-6", "-T1", "-c"], packed(k, v[near]))}
            h = histograms(v)
            rec["attributes"][k] = {**one, "histograms": sum(h) / 8, "bits a channel": [round(b / n, 2) for b in h]}
        found[key] = rec
        out.write_text(json.dumps(found, indent=1))
        print(key, n, f"{time.time() - t0:.0f} s", "spz3", round(rec["spz3 (gzip, all in one)"] / n, 2), "bytes a Gaussian;",
              {k: {a: round(b / n, 2) for a, b in r.items() if a != "bits a channel"} for k, r in rec["attributes"].items()}, flush=True)
        print("   bits a channel", {k: r["bits a channel"] for k, r in rec["attributes"].items()}, flush=True)


main()
