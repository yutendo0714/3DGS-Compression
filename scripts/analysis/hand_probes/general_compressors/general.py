"""FCGS's own symbols of whole scenes in general-purpose compressors (xz, zstd, bzip2, 7-Zip's PPMd), next to what FCGS's context models (F0, FM) need for the same symbols: how much of the gain could a
compressor have that knows nothing of 3DGS and learns only from the file itself? Nothing is trained or drawn. The rows go in the Morton order of the positions, which the decoder knows (they are decoded first).

    general.py layouts <lambda> <out.json> <scene prefix,...>          every layout with every compressor on dev scenes: which layout each compressor is given
    general.py test <lambda> <out.json> <scene prefix,...>             on scenes of the official test, beside E069's records of F0 and FM

The symbols: as FCGS makes them (its mask, its encoder, its steps), on the CPU. Layouts: `planes`: channel after channel, a stream's low bytes, then its high ones; `rows`: a row's channels together.
"""
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
from gsclab import fcgs_bridge as F  # noqa: E402
from gsclab.fcgs_error_memory import LIVE  # noqa: E402
from gsclab.fcgs_train import scene_id, splits  # noqa: E402

TOOLS = {"xz": ["xz", "-9e", "-T1", "-c"], "zstd": ["zstd", "--ultra", "-22", "-T1", "-q", "-c"], "bzip2": ["bzip2", "-9", "-c"]}
PPMD = ["7z", "a", "-t7z", "-m0=PPMd:o=8:mem=512m", "-mx=9", "-mmt=1", "-bso0", "-bsp0"]


def network(state: dict, name: str, last) -> torch.nn.Sequential:
    """One of FCGS's plain networks (linear layers with leaky rectifiers between them) from its checkpoint."""
    layers, w = [], {k.removeprefix(name + "."): v for k, v in state.items() if k.startswith(name + ".")}
    places = sorted({int(k.split(".")[0]) for k in w})
    for j, k in enumerate(places):
        layer = torch.nn.Linear(w[f"{k}.weight"].shape[1], w[f"{k}.weight"].shape[0])
        layer.weight.data, layer.bias.data = w[f"{k}.weight"], w[f"{k}.bias"]
        layers += [layer, *([torch.nn.LeakyReLU()] if j < len(places) - 1 else [last] if last else [])]
    return torch.nn.Sequential(*layers).eval()


def morton(xyz: np.ndarray, bits: int = 16) -> np.ndarray:
    """The rows' order along the Morton curve of their positions on a grid of 2^bits an axis."""
    low, high = xyz.min(0), xyz.max(0)
    v = np.clip(np.round((xyz - low) / np.maximum(high - low, 1e-12) * (2 ** bits - 1)), 0, 2 ** bits - 1).astype(np.uint64)
    key = np.zeros(len(v), np.uint64)
    for b in range(bits):
        for a in range(3):
            key |= ((v[:, a] >> np.uint64(b)) & np.uint64(1)) << np.uint64(3 * b + a)
    return np.argsort(key, kind="stable")


@torch.no_grad()
def symbols(ply: Path, lam: float) -> dict:
    """{stream: int16 [its rows, its channels that ever move]}, the rows in Morton order."""
    state = torch.load(F.FCGS_ROOT / "checkpoints" / f"checkpoint_{lam}.pkl", map_location="cpu", weights_only=True)
    base = {"fe": 0.001, "op": 0.001, "sc": 0.01, "ro": 0.00001}
    step = {k: float((v * state[f"ad_{k}"][0, 0] + state[f"ad_{k}"][0, 1]) * (1 + torch.tanh(state[f"ad_{k}"][0, 2]))) for k, v in base.items()}
    xyz, fea = F.read_gaussians_cpu(ply)
    fea = fea[torch.from_numpy(morton(xyz.numpy().astype(np.float64)))]
    mask = torch.cat([network(state, "Encoder_mask", torch.nn.Sigmoid())(c)[:, 0] > 0.01 for c in fea.split(100_000)])
    net = network(state, "Encoder_fea", None)
    lat = torch.cat([torch.round(net(c)) for c in fea[mask].split(100_000)])
    live = torch.tensor(list(LIVE["fea"]))
    dead = torch.ones(lat.shape[1], dtype=torch.bool)
    dead[live] = False
    assert not lat[:, dead].any(), "a channel moves that never did"
    of = torch.tensor([step["op"]] + [step["sc"]] * 3 + [step["ro"]] * 4)
    out = {"fea": lat[:, live], "feq": torch.round(fea[~mask, :48] / step["fe"]), "geo": torch.round(fea[:, 48:] / of)}
    return {s: v.clamp(-32768, 32767).to(torch.int16).numpy() for s, v in out.items()}


def laid(x: np.ndarray, layout: str) -> bytes:
    small = -128 <= x.min() and x.max() <= 127
    x = x.T if layout == "planes" else x
    if small:
        return x.astype(np.int8).tobytes()
    v = np.ascontiguousarray(x, dtype="<i2").view(np.uint8).reshape(*x.shape, 2)
    return np.ascontiguousarray(np.moveaxis(v, -1, 0)).tobytes()       # (the low bytes, then the high ones)


def size(tool: str, data: bytes) -> int:
    if tool != "ppmd":
        return len(subprocess.run(TOOLS[tool], input=data, capture_output=True, check=True).stdout)
    with tempfile.TemporaryDirectory() as d:
        Path(d, "x").write_bytes(data)
        subprocess.run([*PPMD, "x.7z", "x"], cwd=d, check=True, stdin=subprocess.DEVNULL)
        return Path(d, "x.7z").stat().st_size


def marginal(x: np.ndarray) -> float:
    """Bits under every channel's own histogram, which costs nothing here (no code that looks at one symbol alone does better)."""
    bits = 0.0
    for c in x.T:
        n = np.unique(c, return_counts=True)[1].astype(np.float64)
        bits -= float((n * np.log2(n / n.sum())).sum())
    return bits


def main() -> None:
    mode, lam, out, names = sys.argv[1], float(sys.argv[2]), Path(sys.argv[3]), sys.argv[4].split(",")
    torch.set_num_threads(2)
    plys = {scene_id(p)[:12]: p for p in splits()["dev" if mode == "layouts" else "test"]}
    found = json.loads(out.read_text()) if out.exists() else {}
    if mode == "test":
        chosen = json.loads(out.with_name("layouts.json").read_text())["chosen"]
        known = {a: json.loads((ROOT / f"outputs/E069/test/lmb{lam:g}/{a}/results.json").read_text())["fcgs"]["test"] for a in ("F0", "FM_seed0_80k")}
    for name in names:
        (key, ply), = [(k, p) for k, p in plys.items() if k.startswith(name)]
        if key in found:
            continue
        t0, x, rec = time.time(), symbols(ply, lam), {}
        for s, v in x.items():
            rec[s] = {"rows": len(v), "histograms": marginal(v)}
            for layout in ("planes", "rows"):
                for tool in (*TOOLS, "ppmd"):
                    if mode == "layouts" or chosen[s][tool] == layout:
                        rec[s][f"{tool} {layout}" if mode == "layouts" else tool] = 8 * size(tool, laid(v, layout))
            if mode == "test":
                (sid,), = [[k for k in known["F0"] if k.startswith(key)]]
                rec[s].update({a: known[k][sid][s]["ideal"] for a, k in (("F0", "F0"), ("FM", "FM_seed0_80k"))})
                assert known["F0"][sid][s]["rows"] == len(v), (key, s, known["F0"][sid][s]["rows"], len(v))
        found[key] = rec
        out.write_text(json.dumps(found, indent=1))
        print(key, f"{time.time() - t0:.0f} s", {s: {k: round(b / r["rows"], 2) for k, b in r.items() if k != "rows"} for s, r in rec.items()}, flush=True)
    if mode == "layouts":
        found["chosen"] = {s: {t: min(("planes", "rows"), key=lambda y: sum(r[s][f"{t} {y}"] for k, r in found.items() if k != "chosen")) for t in (*TOOLS, "ppmd")} for s in ("fea", "feq", "geo")}
        out.write_text(json.dumps(found, indent=1))
        print("chosen", found["chosen"])


if __name__ == "__main__":
    main()
