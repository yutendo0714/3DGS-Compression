"""Probe (E033): how much a context model of typical local structures, learned on other scenes, saves on COSA's
anchor-geometry stream. Nothing of the 3DGS model is retrained.

COSA codes the anchor coordinates with an octree whose occupancy bytes are coded with one histogram per level and
no context (scaffold_codec.octree). For every run:

- the geometry stream of scene.bin is extracted (gsclab.bitstream's layout) and decoded: the exact coded integer
  coordinates;
- the octree is rebuilt as the encoder builds it (parents = unique(coords >> 1) until fewer than the threshold
  remain, the rest coded as raw coordinates);
- COSA's cost: per level, the rANS cost of the quantised histogram plus its 255-entry CDF table, the coarse part as
  coded (reproduction check against the ledger's geom bytes);
- a context model's cost: for every node coded at level l, -log2 p(occupancy byte | context), the context being the
  occupancy of the node's neighbours at the same level (every node of level l is decoded before their children
  are, so this context is free for the decoder) and the node's depth above the finest level.

Context models (gsclab.probes.geom_prior.MODELS), trained by cross-entropy:
- "mlp26":  the 26 neighbours (3^3 - 1), an MLP;
- "mlp124": the 124 neighbours (5^3 - 1), an MLP;
- "dict124": the 124 neighbours, the same MLP widths plus DCAE's block (Lu et al., CVPR 2025): a learned dictionary
  of typical-structure entries queried by cross-attention from the hidden features, added back through a small FFN.
Each is trained on the runs of the other scenes (leave one scene out) and on the scene's own runs at the other rates
(an in-scene reference, which a codec would have to transmit). A scene-adaptive coder without any learned model
(counts conditioned on the 6 face neighbours and the depth, Krichevsky-Trofimov estimator, in coding order) is the
classical reference.

    python -m gsclab.capped --gpu-fraction 0.12 --threads 4 gsclab.probes.geom_prior
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..bitstream import ensure_cosa_importable, ledger_for_run
from ..paths import OUTPUTS, ROOT

THRESHOLD = 512                  # scaffold_codec.config.ModelConfig.octree_base_node_threshold
DEPTHS = 16                      # depth above the finest level, one-hot (clipped)
MODELS = ("mlp26", "mlp124", "dict124")
HIDDEN = 256
ENTRIES = 128                    # DCAE's dictionary size
EPOCHS = 4
BATCH = 65536
OUT = OUTPUTS / "E033"


# ------------------------------------------------------------------ data

def run_population() -> dict[str, list[Path]]:
    """{dataset/scene: [O3 runs at the three rates, seed 0]}: the 13 benchmark scenes."""
    from ..analysis.heldout import HELDOUT, LAMBDAS, run_dir

    runs = {}
    for dataset, scenes in HELDOUT.items():
        for scene in scenes:
            runs[f"{dataset}/{scene}"] = [run_dir(dataset, scene, "O3", lam) for lam in LAMBDAS[dataset]]
    for scene, lams in (("room", LAMBDAS["mipnerf360"]), ("garden", LAMBDAS["mipnerf360"])):
        runs[f"mipnerf360/{scene}"] = [OUTPUTS / "E013" / "mipnerf360" / scene / f"orbit_lmb{lam}_rotsteps_seed0" for lam in lams]
    runs["deep_blending/drjohnson"] = [OUTPUTS / "E013" / "deep_blending" / "drjohnson" / f"orbit_lmb{lam}_rotsteps_seed0"
                                       for lam in ("0.001", "0.004", "0.016")]
    runs["deep_blending/playroom"] = [OUTPUTS / "E011" / "deep_blending" / "playroom" / f"orbit_lmb{lam}_rotsteps"
                                      for lam in ("0.001", "0.004", "0.016")]
    return runs


def geometry(run: Path) -> tuple[torch.Tensor, int]:
    """(integer anchor coordinates as coded, the geom stream's bytes) of a finished float run."""
    ensure_cosa_importable()
    from scaffold_codec import octree

    parts = ledger_for_run(run, int_codec=False)
    blob = (run / "scene.bin").read_bytes()
    position = sum(parts[k] for k in ("header", "entropy_model", "render_mlp", "coding_scales", "offset_mask_cdf"))
    length = int.from_bytes(blob[position:position + 4], "little")
    assert length == parts["geom"], f"{run}: geometry stream {length} B, ledger {parts['geom']} B"
    return octree.decode_anchor_coord(blob[position + 4:position + 4 + length]).long(), length


def octree_levels(coords: torch.Tensor, threshold: int = THRESHOLD):
    """([(nodes (M, 3) at a level, their occupancy bytes (M,)) from the finest level up], coarse coordinates)."""
    levels, c = [], coords.long()
    while c.shape[0] >= threshold:
        parents, inverse = torch.unique_consecutive(c >> 1, dim=0, return_inverse=True)
        child = ((c[:, 0] & 1) << 2) | ((c[:, 1] & 1) << 1) | (c[:, 2] & 1)
        symbols = torch.zeros(parents.shape[0], dtype=torch.long).scatter_add_(0, inverse, 1 << child)
        levels.append((parents, symbols))
        c = parents
    return levels, c


def cosa_bits(levels, coarse) -> float:
    """Bits of COSA's octree coder for these levels: per-level quantised histograms + CDF tables + the coarse part."""
    ensure_cosa_importable()
    from scaffold_codec.entropy import quantize_categorical

    def histogram_bits(symbols, size):
        counts = torch.bincount(symbols, minlength=size)
        freq = quantize_categorical(counts.float().log()[None])[0].double()
        return float(-(torch.log2(freq[symbols] / 65536.0)).sum()) + 2 * 8 * (len(counts) - 1)

    bits = sum(histogram_bits(symbols, 256) for _, symbols in levels)
    return bits + histogram_bits(coarse.reshape(-1), 1) + 8 * 10       # + the 10-byte header


def offsets_cube(radius: int) -> torch.Tensor:
    r = torch.arange(-radius, radius + 1)
    grid = torch.stack(torch.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
    return grid[(grid != 0).any(1)]


def neighbour_bits(nodes: torch.Tensor, radius: int, device="cpu") -> torch.Tensor:
    """(M, (2r+1)^3 - 1) uint8 on the CPU: whether each neighbour cell of every node is a node of the same level."""
    nodes = nodes.to(device)
    lo = nodes.min(0).values - radius
    span = nodes.max(0).values - lo + radius + 1
    key = lambda c: ((c[:, 0] - lo[0]) * span[1] + (c[:, 1] - lo[1])) * span[2] + (c[:, 2] - lo[2])
    table = torch.sort(key(nodes)).values
    out = []
    for d in offsets_cube(radius).to(device):
        k = key(nodes + d)
        at = torch.searchsorted(table, k).clamp_max(len(table) - 1)
        out.append((table[at] == k).to(torch.uint8))
    return torch.stack(out, 1).cpu()


def run_samples(run: Path, device="cpu") -> dict:
    """The coded nodes of a run with their contexts, and COSA's bits (with the reproduction check)."""
    coords, geom_bytes = geometry(run)
    levels, coarse = octree_levels(coords)
    rows = {"n26": [], "n124": [], "depth": [], "symbol": [], "face": []}
    face = torch.tensor([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
    for depth, (nodes, symbols) in enumerate(levels):
        n124 = neighbour_bits(nodes, 2, device)
        cube = offsets_cube(2)
        inner = ((cube.abs() <= 1).all(1)).nonzero()[:, 0]
        faces = torch.stack([(cube == f).all(1).nonzero()[0, 0] for f in face])
        rows["n124"].append(n124)
        rows["n26"].append(n124[:, inner])
        rows["face"].append((n124[:, faces].long() << torch.arange(6)).sum(1))
        rows["depth"].append(torch.full((len(nodes),), min(depth, DEPTHS - 1), dtype=torch.long))
        rows["symbol"].append(symbols)
    data = {k: torch.cat(v) for k, v in rows.items()}
    data.update(run=str(run.relative_to(ROOT)), geom_bytes=geom_bytes, anchors=int(coords.shape[0]),
                cosa_bits=cosa_bits(levels, coarse),
                coarse_bits=cosa_bits([], coarse),        # the coarse coordinates and the header: kept as COSA codes them
                total_bytes=json.loads((run / "ledger.json").read_text())["total"])
    return data


# ------------------------------------------------------------------ models

class ContextModel(nn.Module):
    def __init__(self, inputs: int, dictionary: bool):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(inputs + DEPTHS, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, HIDDEN), nn.GELU())
        self.dictionary = dictionary
        if dictionary:                                   # DCAE's block: Q = hW_Q, K = DW_K, V = D, softmax over entries
            self.entries = nn.Parameter(torch.randn(ENTRIES, HIDDEN) * 0.02)
            self.w_q = nn.Linear(HIDDEN, HIDDEN, bias=False)
            self.w_k = nn.Linear(HIDDEN, HIDDEN, bias=False)
            self.log_tau = nn.Parameter(torch.tensor(math.log(math.sqrt(HIDDEN))))
            self.ffn = nn.Sequential(nn.Linear(HIDDEN, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, HIDDEN))
        self.out = nn.Sequential(nn.Linear(HIDDEN, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, 255))

    def forward(self, bits, depth):
        h = self.inp(torch.cat((bits.float(), nn.functional.one_hot(depth, DEPTHS).float()), 1))
        if self.dictionary:
            attention = torch.softmax(self.w_q(h) @ self.w_k(self.entries).T / self.log_tau.exp(), -1)
            h = h + self.ffn(attention @ self.entries)
        return self.out(h)                               # logits over occupancy bytes 1..255


def model_inputs(data, name):
    return data["n26"] if name == "mlp26" else data["n124"]


def fit(train: list[dict], name: str, device, seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    x = torch.cat([model_inputs(d, name) for d in train])
    depth = torch.cat([d["depth"] for d in train])
    y = torch.cat([d["symbol"] for d in train]) - 1
    model = ContextModel(x.shape[1], name.startswith("dict")).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    steps = EPOCHS * math.ceil(len(y) / BATCH)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=2e-3, total_steps=steps)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(EPOCHS):
        order = torch.randperm(len(y), generator=generator)
        for i in range(0, len(y), BATCH):
            idx = order[i:i + BATCH]
            logits = model(x[idx].to(device), depth[idx].to(device))
            loss = nn.functional.cross_entropy(logits, y[idx].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
    return model.eval()


@torch.no_grad()
def model_bits(model, data, name, device) -> float:
    x, depth, y = model_inputs(data, name), data["depth"], data["symbol"] - 1
    total = 0.0
    for i in range(0, len(y), BATCH):
        logits = model(x[i:i + BATCH].to(device), depth[i:i + BATCH].to(device))
        p = torch.softmax(logits.double(), -1).clamp_min(2.0 ** -16)          # a 16-bit coder's floor
        total += float(-torch.log2(p.gather(1, y[i:i + BATCH, None].to(device))).sum())
    return total


def adaptive_bits(data) -> float:
    """Scene-adaptive coder without a learned model: KT counts per (6-face-neighbour pattern, depth), in coding order."""
    context = data["face"] * DEPTHS + data["depth"]
    symbols = data["symbol"]
    bits = 0.0
    counts = {}
    for c, s in zip(context.tolist(), symbols.tolist()):
        table = counts.setdefault(c, [0, {}])
        n_s = table[1].get(s, 0)
        bits -= math.log2((n_s + 0.5) / (table[0] + 0.5 * 255))
        table[0] += 1
        table[1][s] = n_s + 1
    return bits


# ------------------------------------------------------------------ the probe

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--scenes", nargs="*", default=None, help="restrict the population (implementation checks only)")
    parser.add_argument("--out", type=Path, default=OUT / "geom_prior.json")
    args = parser.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    start = time.time()
    population = run_population()
    if args.scenes:
        population = {k: v for k, v in population.items() if k in args.scenes}
    samples = {scene: [run_samples(r, device) for r in runs] for scene, runs in population.items()}
    print(f"samples ready in {time.time() - start:.0f} s: " + ", ".join(
        f"{k} {sum(len(d['symbol']) for d in v):,}" for k, v in samples.items()), flush=True)
    report = {"runs": [], "models": args.models, "threshold": THRESHOLD, "epochs": EPOCHS}
    for scene, runs in samples.items():
        others = [d for s, rs in samples.items() if s != scene for d in rs]
        cross = {name: fit(others, name, device) for name in args.models}
        for i, d in enumerate(runs):
            own = [r for j, r in enumerate(runs) if j != i]
            row = {"scene": scene, "run": d["run"], "anchors": d["anchors"], "total_bytes": d["total_bytes"],
                   "geom_bytes": d["geom_bytes"], "cosa_bytes": d["cosa_bits"] / 8,
                   "coarse_bytes": d["coarse_bits"] / 8, "adaptive_bytes": (adaptive_bits(d) + d["coarse_bits"]) / 8}
            for name, model in cross.items():
                row[f"cross_{name}_bytes"] = (model_bits(model, d, name, device) + d["coarse_bits"]) / 8
            in_scene = fit(own, "mlp124", device)
            row["in_scene_mlp124_bytes"] = (model_bits(in_scene, d, "mlp124", device) + d["coarse_bits"]) / 8
            report["runs"].append(row)
            print(json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    report["seconds"] = time.time() - start
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
