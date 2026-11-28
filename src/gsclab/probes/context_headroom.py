"""Probe (E034): how many bits a richer context model could save on COSA, ingredient by ingredient, stream by stream.

COSA's priors read one context per anchor, c = fuse(MLP(xyz), decoded anchor latent): nothing from neighbouring
anchors, nothing from the anchor's own earlier streams (features), no channel autoregression in the features. The
dictionary theme (docs/RESEARCH_PLAN.md section 7) needs to know which extra information or capacity the context
model can use before training forms 2-4. On a finished run (Orbit-T folded into the official coordinates, as its
compress() codes; networks in fp16; nothing retrained), every coded element keeps its value and its coding step,
and only the prior (mean, scale index) is refitted:

    V0   COSA's own inputs (features c; offsets and Gaussian scaling c and the decoded position scaling;
         position scaling c; latent channel k the geometry context and the decoded channels < k), hidden 64
    V1   the same inputs, hidden 256 and one more layer (capacity)
    V2   + the anchor's own decoded earlier streams (features: position scaling, mask, offsets, Gaussian scaling;
         Gaussian scaling: mask, offsets; offsets: mask)
    V3   + neighbours (8 nearest anchors by decoded position): local geometry (mean relative position, mean
         distance, PCA eigenvalues, normal n n^T) and the mean of their decoded context and earlier streams
    V4   two passes (about half of the anchors each, by a hash of the grid coordinates): the second pass also
         reads the first pass's decoded values of the same stream at its 8 nearest first-pass anchors
         (inverse-distance mean, nearest, distance)
    V5   features only: four channel groups of 8 (ordered by their bits under COSA), each reading the decoded groups
         before it
    V6   V0's inputs through a DCAE dictionary block (64 entries x 16, cross-attention, FFN 32, added to the
         inputs); V6c the same with an MLP block of about the same size instead of the dictionary
    V7   V2 + V3 in the first pass, V2 + V3 + V4 in the second

Every head is a correction of COSA's own prior B0 (mean = B0's mean + the head's first output, scale index = B0's
index + its second; the last layer starts at zero, so every head starts at B0 and learns what its inputs add; a
head fitted from scratch had not reached B0 after 8,000 steps on counter's features). It is fitted to the relaxed
rate (COSA's discretised Gaussian with uniform noise) and evaluated with the rANS coder's real cost
(gsclab.probes.coder_rate) at the rounded symbols and scale indices. Fitting is 2-fold over anchors (each anchor
is coded by a head that did not see it; a tenth of the fitting half is held out for early stopping), so a head
cannot memorise the scene; network bytes are not charged (a shared module would not send them; a per-scene one
would). V4 and V7 count their first pass with the V0 and V2 + V3 heads. B0 must reproduce the ledger's streams.

The measured gains are for fixed attributes: realisable as they are (the same values, coded with the refitted
prior), and blind to what training could add by reshaping the attributes around the new context (2026-11-10).

    python -m gsclab.capped --gpu-fraction 0.06 --threads 4 gsclab.probes.context_headroom [--runs ...] [--steps N]
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
from scipy.spatial import cKDTree
from torch import nn

from ..paths import OUTPUTS, ROOT
from .coder_rate import symbol_bits
from .step_oracle import load_model

EXP = "E034"
SCENES = ("counter", "kitchen", "bonsai")
LAMBDAS = ("0.0006", "0.002", "0.008")
LEVELS = 128
NEIGHBOURS = 8
GROUPS = 4
HIDDEN, HIDDEN_BIG = 64, 256
STEPS, BATCH, LR, CHECK = 2000, 8192, 2e-3, 250
COLLAPSED = 1e3             # bits: a latent channel this cheap has collapsed (its bytes are the stream's framing)
LOG2 = math.log(2.0)
LEDGER = {"feat": "feat", "offset": "offset", "gaussian_scaling": "gaussian_scaling",
          "position_scaling": "position_scaling", **{f"latent{k}": f"anchor_latent_{k}" for k in range(4)}}


def default_runs() -> list[Path]:
    return [OUTPUTS / "E023" / "mipnerf360" / scene / f"orbit_lmb{lam}_rotsteps_seed0"
            for scene in SCENES for lam in LAMBDAS]


def report_path(run: Path) -> Path:
    """outputs/E034/<dataset>/<scene>/<run>/context_headroom.json for an E023 run."""
    return OUTPUTS / EXP / run.resolve().relative_to(OUTPUTS / "E023") / "context_headroom.json"


# ---------------------------------------------------------------- what the decoder has, element by element

@torch.no_grad()
def extract(run: Path) -> dict:
    """Decoded per-anchor tensors and, per stream, the coded values, the coding step and COSA's prior (B0)."""
    _, model = load_model(run)
    captured = {}
    fuse, quantise_latent = model.fuse_anchor_latent, model.quantize_anchor_latent
    bits_fn, quantise_ps = model.compute_attr_bits, model.quantize_position_scaling

    def fuse_hook(context, latent):
        out = fuse(context, latent)
        captured.update(g=context, z=latent, c=out)
        return out

    def latent_hook(context):
        out = quantise_latent(context)
        captured["latent"] = out[2]
        return out

    def bits_hook(*args):
        captured["args"] = args
        return bits_fn(*args)

    def ps_hook(*args, **kwargs):
        out = quantise_ps(*args, **kwargs)
        captured["ps_mean"], captured["p"] = args[1], out[1]
        return out

    model.fuse_anchor_latent, model.quantize_anchor_latent = fuse_hook, latent_hook
    model.compute_attr_bits, model.quantize_position_scaling = bits_hook, ps_hook
    try:
        model(1)
    finally:
        for name in ("fuse_anchor_latent", "quantize_anchor_latent", "compute_attr_bits", "quantize_position_scaling"):
            delattr(model, name)
    (_, ps_index, offset_mean, offset_index, gs_mean, gs_index, feat_mean, feat_index, offset_mask, _,
     offset_scale, gs_scale, *_) = captured["args"]
    n = model.anchor.shape[0]
    mask = (offset_mask > 0.5).float()
    ones = lambda k: torch.ones(n, k, dtype=torch.bool, device=mask.device)  # noqa: E731
    latent_scale = float(model.log_anchor_latent_coding_scale.exp() + 1e-8)
    streams = {
        "feat": (model.anchor_feat, ones(32), float(model.log_feat_coding_scale.exp() + 1e-8), feat_mean, feat_index),
        "offset": (model.offset.reshape(n, -1), mask.bool()[:, :, None].expand(-1, -1, 3).reshape(n, -1),
                   float(offset_scale), offset_mean.reshape(n, -1), offset_index.reshape(n, -1)),
        "gaussian_scaling": (model.log_gaussian_scaling, ones(3), float(gs_scale), gs_mean, gs_index),
        "position_scaling": (model.log_position_scaling, ones(1), float(model.log_position_scaling_coding_scale.exp()
                                                                         + 1e-8), captured["ps_mean"], ps_index),
    }
    for k, (mean, index) in enumerate(captured["latent"]):
        streams[f"latent{k}"] = (model.anchor_latents[:, k:k + 1], ones(1), latent_scale, mean, index)
    data = {"streams": {}}
    decoded = {}
    for name, (x, coded, scale, mean, index) in streams.items():
        x, mean, index = x.float(), mean.float(), index.float()
        symbols = ((x - mean) * scale).round()
        data["streams"][name] = {"target": x * scale, "coded": coded, "scale": scale,
                                 "mean0": mean * scale, "index0": index}
        decoded[name] = torch.where(coded, mean + symbols / scale, torch.zeros_like(x))
    grid = model.anchor / model.anchor_grid_size
    data.update(xyz=grid.float(), voxel=grid.round().long(), g=captured["g"].float(), z=captured["z"].float(),
                c=captured["c"].float(), p=captured["p"].float(), m=mask, o=decoded["offset"],
                s=decoded["gaussian_scaling"], f=decoded["feat"])
    return data


def b0_check(run: Path, data: dict) -> dict:
    """COSA's own prior under the coder's cost, against the ledger's stream bytes."""
    ledger = json.loads((run / "ledger.json").read_text())
    out = {}
    for name, s in data["streams"].items():
        bits = element_bits(s["target"], s["mean0"], s["index0"])[s["coded"]].double().sum().item()
        out[name] = {"bits": bits, "ledger_bits": 8 * ledger[LEDGER[name]],
                     "error_pct": 100 * (bits / (8 * ledger[LEDGER[name]]) - 1)}
    return out


def element_bits(target, mean, index) -> torch.Tensor:
    return symbol_bits((target - mean).round(), index.round().clamp(0, LEVELS - 1))


# ---------------------------------------------------------------- context ingredients

def neighbours(xyz: torch.Tensor, query: torch.Tensor | None = None, k: int = NEIGHBOURS):
    """(distances, indices) of the k nearest points of xyz to each query point (the points themselves excluded
    when query is None)."""
    tree = cKDTree(xyz.cpu().numpy())
    own = query is None
    points = (xyz if own else query).cpu().numpy()
    d, i = tree.query(points, k=k + own, workers=4)
    d, i = (torch.from_numpy(a.reshape(len(points), -1)[:, own:]).to(xyz.device) for a in (d, i))
    return d.float(), i.long()


def geometry(xyz: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Local geometry of the neighbours in anchor-grid units: mean relative position (3), mean distance (1), PCA
    eigenvalues normalised (3), n n^T of the normal (6)."""
    rel = xyz[index] - xyz[:, None]
    centred = rel - rel.mean(1, keepdim=True)
    covariance = (centred.transpose(1, 2) @ centred / index.shape[1]).double().cpu()
    eigenvalues, vectors = (t.float().to(xyz.device) for t in torch.linalg.eigh(covariance))   # 3 x 3, batched
    normal = vectors[:, :, 0]
    nn_t = (normal[:, :, None] * normal[:, None, :])[:, [0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]]
    return torch.cat([rel.mean(1), rel.norm(dim=2).mean(1, keepdim=True),
                      eigenvalues / eigenvalues.sum(1, keepdim=True).clamp_min(1e-9), nn_t], 1)


def split(voxel: torch.Tensor) -> torch.Tensor:
    """First pass: about half of the anchors, by a hash of their grid coordinates (the decoder has them)."""
    h = (voxel[:, 0] * 73856093) ^ (voxel[:, 1] * 19349663) ^ (voxel[:, 2] * 83492791)
    return ((h >> 11) & 1) == 0


def ingredients(data: dict) -> dict:
    """Per-anchor input blocks for every variant, and the two-pass split."""
    xyz, n = data["xyz"], data["xyz"].shape[0]
    _, near = neighbours(xyz)
    first = split(data["voxel"])
    second = ~first
    distance, pass_near = neighbours(xyz[first], xyz[second])
    first_index = first.nonzero()[:, 0]
    pass_near = first_index[pass_near]                     # second-pass anchors' nearest first-pass anchors
    weight = 1.0 / (distance + 0.5)
    weight = weight / weight.sum(1, keepdim=True)

    def from_first_pass(values: torch.Tensor) -> torch.Tensor:
        """For second-pass anchors: inverse-distance mean, nearest value, nearest distance (zeros in pass 1)."""
        out = torch.zeros(n, 2 * values.shape[1] + 1, device=values.device)
        out[second] = torch.cat([(weight[:, :, None] * values[pass_near]).sum(1), values[pass_near[:, 0]],
                                 distance[:, :1]], 1)
        return out

    mean_near = lambda t: t[near].mean(1)  # noqa: E731
    m_count = data["m"].sum(1, keepdim=True)
    blocks = {
        "geometry": geometry(xyz, near),
        "near_c": mean_near(data["c"]), "near_z": mean_near(data["z"]), "near_p": mean_near(data["p"]),
        "near_m": mean_near(m_count), "near_s": mean_near(data["s"]),
        "own_m": data["m"], "own_o": data["o"], "own_s": data["s"], "own_p": data["p"],
    }
    for k in range(4):
        blocks[f"near_z{k}"] = mean_near(data["z"][:, :k]) if k else None
    passes = {"feat": data["f"], "offset": torch.cat([data["o"], data["m"]], 1), "gaussian_scaling": data["s"],
              "position_scaling": data["p"], "latent": data["z"]}
    for name, values in passes.items():
        blocks[f"pass_{name}"] = from_first_pass(values)
    return {"blocks": blocks, "first": first, "second": second}


def base_inputs(data: dict, stream: str) -> list[torch.Tensor]:
    """COSA's own inputs for the stream (V0)."""
    if stream in ("feat", "position_scaling"):
        return [data["c"]]
    if stream in ("offset", "gaussian_scaling"):
        return [data["c"], data["p"]]
    k = int(stream[-1])
    return [data["g"], data["z"][:, :k]]


def variant_inputs(data: dict, ing: dict, stream: str, variant: str) -> list[torch.Tensor]:
    """Input blocks of a (first-pass or single-pass) variant; V4/V7's second pass adds pass_inputs()."""
    b = ing["blocks"]
    x = base_inputs(data, stream)
    if variant in ("V2", "V7"):
        x += {"feat": [b["own_p"], b["own_m"], b["own_o"], b["own_s"]], "gaussian_scaling": [b["own_m"], b["own_o"]],
              "offset": [b["own_m"]]}.get(stream, [])
    if variant in ("V3", "V7"):
        x += [b["geometry"]]
        if stream.startswith("latent"):
            k = int(stream[-1])
            x += [b[f"near_z{k}"]] if k else []
        else:
            x += [b["near_c"], b["near_z"]]
            x += {"feat": [b["near_p"], b["near_m"], b["near_s"]], "gaussian_scaling": [b["near_p"], b["near_m"]],
                  "offset": [b["near_p"], b["near_m"]]}.get(stream, [])
    return [t for t in x if t is not None and t.shape[1] > 0]


def pass_inputs(ing: dict, stream: str) -> list[torch.Tensor]:
    return [ing["blocks"]["pass_" + ("latent" if stream.startswith("latent") else stream)]]


# ---------------------------------------------------------------- heads

class Dictionary(nn.Module):
    """DCAE's block on the (standardised) inputs: x + FFN(softmax(x W_Q (D W_K)^T / tau) D)."""

    def __init__(self, width: int, entries: int = 64, dim: int = 16, hidden: int = 32):
        super().__init__()
        self.table = nn.Parameter(torch.randn(entries, dim) * dim ** -0.5)
        self.query, self.key = nn.Linear(width, dim, bias=False), nn.Linear(dim, dim, bias=False)
        self.log_tau = nn.Parameter(torch.tensor(0.5 * math.log(dim)))
        self.ffn = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, width))

    def forward(self, x):
        attention = torch.softmax(self.query(x) @ self.key(self.table).T / self.log_tau.exp(), -1)
        return x + self.ffn(attention @ self.table)


class Residual(nn.Module):
    """V6c: an MLP block of about the dictionary block's size, x + MLP(x)."""

    def __init__(self, width: int, hidden: int = 40):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, width))

    def forward(self, x):
        return x + self.mlp(x)


class Head(nn.Module):
    def __init__(self, width: int, outputs: int, hidden: int, layers: int, block: str | None):
        super().__init__()
        self.block = {"dict": Dictionary, "residual": Residual}[block](width) if block else nn.Identity()
        sizes = [width] + [hidden] * layers
        body = []
        for a, b in zip(sizes, sizes[1:]):
            body += [nn.Linear(a, b), nn.LeakyReLU()]
        self.body = nn.Sequential(*body)
        self.out = nn.Linear(sizes[-1], 2 * outputs)
        nn.init.zeros_(self.out.weight)

    def forward(self, x):
        return self.out(self.body(self.block(x))).chunk(2, 1)


def relaxed_bits(target, mean, index, coded, noise):
    from scaffold_codec.entropy import gaussian_log_prob, indexed_gaussian_scale

    bits = -gaussian_log_prob(target - mean + noise, indexed_gaussian_scale(index)) / LOG2
    return (bits * coded).sum() / coded.sum().clamp_min(1)


def fit_and_code(x: torch.Tensor, stream: dict, fit: torch.Tensor, code: torch.Tensor, columns=None, *,
                 hidden=HIDDEN, layers=2, block=None, steps=STEPS, seed=0, make_head=None) -> float:
    """Fit a head on the anchors `fit` and return the coder's bits of the anchors `code` (columns: the stream's
    elements this head predicts). The head corrects COSA's prior: mean = B0's mean + its first output, scale index
    = B0's index + its second, both 0 at the start, so every head starts from B0 and learns what its inputs add.
    A tenth of `fit` is held out for early stopping: the head kept is the one with the fewest coder bits there
    (checked every CHECK steps, the start included). `make_head(inputs, outputs)` builds another correction module
    (E050's calibrations) in place of Head; it ends holding the kept state."""
    target, coded, mean0, index0 = stream["target"], stream["coded"], stream["mean0"], stream["index0"]
    if columns is not None:
        target, coded, mean0, index0 = (t[:, columns] for t in (target, coded, mean0, index0))
    torch.manual_seed(seed)
    mu, sd = x[fit].mean(0), x[fit].std(0).clamp_min(1e-6)
    x = (x - mu) / sd
    if make_head is None:
        head = Head(x.shape[1], target.shape[1], hidden, layers, block).to(x.device)
    else:
        head = make_head(x.shape[1], target.shape[1]).to(x.device)
    optimiser = torch.optim.Adam(head.parameters(), lr=LR)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=LR, total_steps=steps)
    generator = torch.Generator(device=x.device).manual_seed(seed)
    fit_index = fit.nonzero()[:, 0]
    fit_index = fit_index[torch.randperm(len(fit_index), device=x.device, generator=generator)]
    held, fit_index = fit_index[:len(fit_index) // 10], fit_index[len(fit_index) // 10:]

    @torch.no_grad()
    def bits_of(anchors: torch.Tensor) -> float:
        total = 0.0
        for chunk in anchors.split(65536):
            d_mean, d_index = head(x[chunk])
            bits = element_bits(target[chunk], mean0[chunk] + d_mean, index0[chunk] + d_index)
            total += bits[coded[chunk]].double().sum().item()
        return total

    best, best_state = bits_of(held), {k: v.clone() for k, v in head.state_dict().items()}
    for step in range(1, steps + 1):
        batch = fit_index[torch.randint(len(fit_index), (BATCH,), device=x.device, generator=generator)]
        d_mean, d_index = head(x[batch])
        noise = torch.rand(d_mean.shape, device=x.device, generator=generator) - 0.5
        loss = relaxed_bits(target[batch], mean0[batch] + d_mean, index0[batch] + d_index, coded[batch].float(), noise)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        schedule.step()
        if step % CHECK == 0 or step == steps:
            held_bits = bits_of(held)
            if held_bits < best:
                best, best_state = held_bits, {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    return bits_of(code.nonzero()[:, 0])


def cross_fitted(x, stream, anchors, folds, columns=None, **kw) -> float:
    """Bits of `anchors`, each coded by the head fitted on the other fold."""
    return sum(fit_and_code(x, stream, anchors & (folds != f), anchors & (folds == f), columns, seed=f, **kw)
               for f in (0, 1))


# ---------------------------------------------------------------- one run

VARIANTS = ("V0", "V1", "V2", "V3", "V4", "V5", "V6", "V6c", "V7")


def probe(run: Path, steps: int = STEPS, variants=VARIANTS, streams=None) -> dict:
    """{stream: {variant: coder bits}} for one run. V4 and V7 fit each pass on its own anchors, so they are
    compared with V0split (V0 fitted the same way); a collapsed latent channel (B0 < COLLAPSED bits) is not
    refitted, and the latent channels skip V2, V5-V7."""
    start = time.time()
    data = extract(run)
    check = b0_check(run, data)
    ing = ingredients(data)
    n = data["xyz"].shape[0]
    folds = torch.randperm(n, generator=torch.Generator().manual_seed(0)).to(data["xyz"].device) % 2
    everyone = torch.ones(n, dtype=torch.bool, device=folds.device)
    first, second = ing["first"], ing["second"]
    file_bits = 8 * len((run / "scene.bin").read_bytes())
    report = {"run": str(run.relative_to(ROOT)), "anchors": n, "file_bits": file_bits, "b0": check,
              "second_pass_share": float(second.float().mean()), "steps": steps, "streams": {}}
    cat = lambda blocks: torch.cat(blocks, 1)  # noqa: E731
    for name, stream in data["streams"].items():
        if streams and name not in streams:
            continue
        row = {"B0": check[name]["bits"]}
        latent = name.startswith("latent")
        if row["B0"] < COLLAPSED:
            report["streams"][name] = row
            continue
        wanted = [v for v in variants if not (latent and v in ("V2", "V5", "V6", "V6c", "V7"))]
        fitted = lambda x, anchors, **kw: cross_fitted(x, stream, anchors, folds, steps=steps, **kw)  # noqa: E731
        base = cat(variant_inputs(data, ing, name, "V0"))
        row["V0"] = fitted(base, everyone)
        if {"V4", "V7"} & set(wanted):
            v0_first = fitted(base, first)
            row["V0split"] = v0_first + fitted(base, second)
        if "V1" in wanted:
            row["V1"] = fitted(base, everyone, hidden=HIDDEN_BIG, layers=3)
        if "V2" in wanted and name in ("feat", "offset", "gaussian_scaling"):
            row["V2"] = fitted(cat(variant_inputs(data, ing, name, "V2")), everyone)
        if "V3" in wanted:
            row["V3"] = fitted(cat(variant_inputs(data, ing, name, "V3")), everyone)
        if "V4" in wanted:
            row["V4"] = v0_first + fitted(cat([base] + pass_inputs(ing, name)), second)
        if "V5" in wanted and name == "feat":
            per_channel = element_bits(stream["target"], stream["mean0"], stream["index0"]).sum(0)
            groups = per_channel.argsort(descending=True).chunk(GROUPS)
            row["V5"] = sum(fitted(cat([base] + [data["f"][:, g] for g in groups[:j]]), everyone, columns=columns)
                            for j, columns in enumerate(groups))
        if "V6" in wanted:
            row["V6"] = fitted(base, everyone, block="dict")
        if "V6c" in wanted:
            row["V6c"] = fitted(base, everyone, block="residual")
        if "V7" in wanted:
            rich = variant_inputs(data, ing, name, "V7")
            row["V7"] = fitted(cat(rich), first) + fitted(cat(rich + pass_inputs(ing, name)), second)
        report["streams"][name] = row
        print(f"  {name}: " + "  ".join(f"{k} {v / 8e3:.1f} KB" for k, v in row.items()), flush=True)
    report["seconds"] = time.time() - start
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="*", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--variants", nargs="*", default=None)
    parser.add_argument("--streams", nargs="*", default=None)
    parser.add_argument("--out", type=Path, default=None,
                        help="one report for all the runs (a test); default: one per run, finished runs skipped")
    args = parser.parse_args(argv)
    runs = [Path(r).resolve() for r in args.runs] if args.runs else default_runs()
    reports = []
    for run in runs:
        out = args.out or report_path(run)
        if args.out is None and out.exists():
            continue
        print(f"[{time.strftime('%H:%M:%S', time.gmtime())}] {run.relative_to(ROOT)}", flush=True)
        kw = {"steps": args.steps, "streams": args.streams}
        if args.variants:
            kw["variants"] = tuple(args.variants)
        report = probe(run, **kw)
        reports.append(report)
        print(f"  done in {report['seconds']:.0f} s", flush=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"exp": EXP, "runs": reports} if args.out else {"exp": EXP, **report}
        out.write_text(json.dumps(payload, indent=1))
    print("tables: python -m gsclab.analysis.context_headroom")


if __name__ == "__main__":
    main()
