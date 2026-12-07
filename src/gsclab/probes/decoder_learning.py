"""Preliminary measurement for candidate 22 (docs/RESEARCH_PLAN.md §7, 2026-12-07; descriptive, not a pre-registered
test): can the decoder learn COSA's probability model from the anchors it has already decoded, instead of receiving
it (39,008 B in every run)? On one trained run, with the coded values fixed (bits only, as E034 and E055: a model with
other means would move the decoded values by less than half a step; a real test renders, see the plan's caveat):

  sent    the run's own networks as compress() codes them (Orbit's gauge folded, fp16), the coder's cost of every
          stream (checked against the ledger)
  refit   fresh copies of the same networks (COSA's 11 entropy modules, 19,504 numbers), fitted on every anchor and
          coding them (in-sample: how close the architecture gets from the decoded data alone)
  2-fold  fitted on one half of the anchors (a fixed random split), coding the other half
  online  the anchors in a fixed random order (both sides know the seed), in chunks of growing size; chunk k is coded
          with the networks fitted on chunks < k (the first chunk with the start), then the networks train on all the
          anchors decoded so far; starts: another development scene's sent networks (same lambda, seed), and a random
          initialisation
Streams: the 4 anchor latent channels, position scaling, offsets (where the mask is on), Gaussian scaling, features.
The mask is coded apart (E056's head) and the geometry before; neither is counted. Inputs, as COSA's decoder has them:
the anchors' normalised coordinates, the decoded latents and the decoded log position scaling (the sent model's
decoded values, kept fixed).

    python -m gsclab.capped --gpu-fraction 0.09 --threads 4 gsclab.probes.decoder_learning <run> [--start <run>]
"""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch
from torch import nn

from ..paths import OUTPUTS
from .context_headroom import LEDGER, element_bits, extract
from .step_oracle import load_model

MODULES = ("anchor_coord_encoder", "anchor_latent_entropy", "anchor_latent_context", "anchor_latent_fusion",
           "position_scaling_entropy", "position_scaling_encoder", "offset_prior_fusion",
           "gaussian_scaling_prior_fusion", "offset_entropy", "gaussian_scaling_entropy", "feat_context_entropy")
STREAMS = ("latent0", "latent1", "latent2", "latent3", "position_scaling", "offset", "gaussian_scaling", "feat")
REFIT_STEPS, CHUNK_STEPS, BATCH, LR = 6000, 600, 16384, 2e-3
FIRST_CHUNK = 0.005                      # the first chunk's share of the anchors; each next chunk doubles, to the end
LOG2 = math.log(2.0)
REPORTS = OUTPUTS / "prelim" / "decoder_learning"


class Prior(nn.Module):
    """COSA's probability model (the entropy networks of scaffold_codec.model) as a function of what the decoder has:
    (normalised coordinates, decoded latents, decoded log position scaling) -> {stream: (mean, scale index)}, the
    means in the stream's own units (not multiplied by its coding scale)."""

    def __init__(self, model, fresh: bool = False, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        for name in MODULES:
            module = copy.deepcopy(getattr(model, name)).float()
            if fresh:
                for layer in module.modules():
                    if isinstance(layer, nn.Linear):
                        layer.reset_parameters()
            module.requires_grad_(True)
            setattr(self, name, module)
        self.latent_channels = model.cfg.anchor_latent_channels

    def forward(self, coords, latent, log_ps):
        g = self.anchor_coord_encoder(coords)
        out = {}
        for stage in range(self.latent_channels):
            mean, index = self.anchor_latent_entropy[stage](torch.cat((g, latent[:, :stage]), 1)).chunk(2, 1)
            out[f"latent{stage}"] = (mean, index)
        c = self.anchor_latent_fusion(torch.cat((g, self.anchor_latent_context(latent)), 1))
        out["position_scaling"] = self.position_scaling_entropy(c).chunk(2, 1)
        prior = self.position_scaling_encoder(log_ps)
        out["offset"] = self.offset_entropy(c + self.offset_prior_fusion(prior)).chunk(2, 1)
        out["gaussian_scaling"] = self.gaussian_scaling_entropy(c + self.gaussian_scaling_prior_fusion(prior)).chunk(2, 1)
        out["feat"] = self.feat_context_entropy(c).chunk(2, 1)
        return out


def inputs(run: Path) -> dict:
    """The decoder's inputs and every stream's coded values for one run (on the GPU)."""
    data = extract(run)
    _, model = load_model(run)
    coords = model.normalize_coord(model.anchor).float()
    s = data["streams"]
    latent = torch.cat([(s[f"latent{k}"]["mean0"] + (s[f"latent{k}"]["target"] - s[f"latent{k}"]["mean0"]).round())
                        / s[f"latent{k}"]["scale"] for k in range(model.cfg.anchor_latent_channels)], 1)
    out = {"model": model, "coords": coords, "latent": latent.float(), "log_ps": data["p"].float(),
           "streams": {name: {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in s[name].items()}
                       for name in STREAMS}}
    assert torch.allclose(out["latent"], data["z"].float(), atol=1e-4), "decoded latents differ from COSA's"
    return out


def stream_bits(prior_out: dict, d: dict, rows=None, relaxed=False, noise=None) -> dict:
    """Per stream: the coder's cost (or, relaxed, the training objective with uniform noise) of `rows`."""
    from scaffold_codec.entropy import gaussian_log_prob, indexed_gaussian_scale

    out = {}
    for name in STREAMS:
        s, (mean, index) = d["streams"][name], prior_out[name]
        target, coded = s["target"], s["coded"]
        if rows is not None:
            target, coded = target[rows], coded[rows]
        mean = mean * s["scale"]
        if relaxed:
            bits = -gaussian_log_prob(target - mean + noise[name], indexed_gaussian_scale(index)) / LOG2
            out[name] = (bits * coded).sum()
        else:
            out[name] = element_bits(target, mean, index)[coded].double().sum()
    return out


@torch.no_grad()
def code(prior: Prior, d: dict, rows: torch.Tensor) -> dict:
    """The coder's cost of every stream on `rows` (chunked)."""
    total = {name: 0.0 for name in STREAMS}
    for chunk in rows.split(65536):
        o = prior(d["coords"][chunk], d["latent"][chunk], d["log_ps"][chunk])
        for name, b in stream_bits(o, d, chunk).items():
            total[name] += b.item()
    return total


def fit(prior: Prior, d: dict, rows: torch.Tensor, steps: int, seed: int = 0) -> Prior:
    """Adam on the relaxed bits of all streams (uniform noise on the symbols, as COSA trains), cosine decay."""
    prior.train()
    optimiser = torch.optim.Adam(prior.parameters(), lr=LR)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    for _ in range(steps):
        batch = rows[torch.randint(len(rows), (min(BATCH, len(rows)),), device="cuda", generator=generator)]
        o = prior(d["coords"][batch], d["latent"][batch], d["log_ps"][batch])
        noise = {name: torch.rand(d["streams"][name]["target"][batch].shape, device="cuda", generator=generator) - 0.5
                 for name in STREAMS}
        loss = sum(stream_bits(o, d, batch, relaxed=True, noise=noise).values()) / len(batch)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        schedule.step()
    return prior.eval()


def chunks(n: int, first: float = FIRST_CHUNK, seed: int = 0) -> list[torch.Tensor]:
    """A fixed random order of the anchors, cut into chunks of growing size (first, first, 2 first, 4 first, ...)."""
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    sizes, size = [], max(1, round(first * n))
    while sum(sizes) < n:
        sizes.append(min(size, n - sum(sizes)))
        if len(sizes) > 1:
            size *= 2
    return list(order.split(sizes))


def online(start: Prior, d: dict, steps: int = CHUNK_STEPS) -> dict:
    """Chunk k coded with the networks fitted on chunks < k; returns the bits per chunk and per stream."""
    prior, seen, per_chunk = start, None, []
    total = {name: 0.0 for name in STREAMS}
    for k, rows in enumerate(chunks(d["coords"].shape[0])):
        rows = rows.cuda()
        bits = code(prior, d, rows)
        per_chunk.append({"anchors": len(rows), "bits": sum(bits.values())})
        for name in STREAMS:
            total[name] += bits[name]
        seen = rows if seen is None else torch.cat((seen, rows))
        if len(seen) < d["coords"].shape[0]:
            prior = fit(prior, d, seen, steps, seed=k)
    return {"streams": total, "chunks": per_chunk}


def measure(run: Path, start_run: Path | None) -> dict:
    t0 = time.time()
    d = inputs(run)
    model, n = d["model"], d["coords"].shape[0]
    ledger = json.loads((run / "ledger.json").read_text())
    sent = Prior(model)
    report = {"run": str(run.relative_to(OUTPUTS)), "anchors": n, "file_bytes": ledger["total"],
              "sent_model_bytes": ledger["entropy_model"],
              "ledger_bits": {name: 8 * ledger[LEDGER[name]] for name in STREAMS}}
    everyone = torch.arange(n, device="cuda")
    report["sent"] = code(sent, d, everyone)
    b0 = {name: element_bits(t["target"], t["mean0"], t["index0"])[t["coded"]].double().sum().item()
          for name, t in d["streams"].items()}
    report["sent_vs_b0"] = max(abs(report["sent"][name] / b0[name] - 1) for name in STREAMS)   # the copy is exact
    report["refit"] = code(fit(Prior(model, fresh=True), d, everyone, REFIT_STEPS), d, everyone)
    half = torch.randperm(n, generator=torch.Generator().manual_seed(1)).cuda()
    folds = (half[: n // 2], half[n // 2:])
    two = {name: 0.0 for name in STREAMS}
    for a, b in (folds, folds[::-1]):
        part = code(fit(Prior(model, fresh=True), d, a, REFIT_STEPS), d, b)
        for name in STREAMS:
            two[name] += part[name]
    report["two_fold"] = two
    report["online_random"] = online(Prior(model, fresh=True), d)
    if start_run is not None:
        _, other = load_model(start_run)
        report["start_run"] = str(start_run.relative_to(OUTPUTS))
        report["online_other"] = online(Prior(other), d)
        report["other_as_is"] = code(Prior(other), d, everyone)
        del other
    report["seconds"] = round(time.time() - t0)
    return report


def summary(report: dict) -> list[str]:
    file_bits, model_bits = 8 * report["file_bytes"], 8 * report["sent_model_bytes"]
    sent = sum(report["sent"].values())
    lines = [f"{report['run']}: {report['anchors']:,} anchors, file {report['file_bytes']:,} B, sent model "
             f"{report['sent_model_bytes']:,} B ({100 * model_bits / file_bits:.2f}% of the file); "
             f"copied networks vs COSA's B0: {report['sent_vs_b0']:.1e}",
             "  sent vs ledger (streams): " + ", ".join(
                 f"{name} {100 * (report['sent'][name] / report['ledger_bits'][name] - 1):+.2f}%" for name in STREAMS)]
    for key in ("refit", "two_fold", "online_random", "online_other", "other_as_is"):
        if key not in report:
            continue
        streams = report[key]["streams"] if "streams" in report[key] else report[key]
        bits = sum(streams.values())
        lines.append(f"  {key:>14}: streams {100 * (bits / sent - 1):+.2f}% of the sent model's stream bits; "
                     f"file without the sent model {100 * (bits - sent - model_bits) / file_bits:+.3f}%")
    return lines


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--start", type=Path, help="another run whose sent networks start the online fit")
    args = parser.parse_args(argv)
    run = args.run.resolve()
    report = measure(run, args.start.resolve() if args.start else None)
    path = REPORTS / (run.relative_to(OUTPUTS).as_posix().replace("/", "__") + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1))
    print("\n".join(summary(report)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
