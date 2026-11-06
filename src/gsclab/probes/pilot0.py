"""E002 Pilot 0: headroom of Orbit-GS, ReCo-GS and SetCOSA on one finished COSA-GS int run.

Measured on decoder-side quantities: the run's scene.bin is decoded by the official
integer decoder while the entropy coder's (scale level, symbol) pairs are recorded.
The checkpoint's unquantised attributes are used only where a quantity is defined by
them (quantisation error, per-attribute distortion budget). Nothing is written into
the run directory.

    python -m gsclab.probes.pilot0 --run outputs/E001/deep_blending/playroom/int_lmb0.004
"""
import argparse
import json
import math
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ..bitstream import components, ledger, model_and_config_loader
from ..paths import OUTPUTS, ROOT, ensure_cosa_importable

LOG2 = math.log(2.0)


# ---------------------------------------------------------------- loading

@contextmanager
def recorded_decoding():
    """Record (scale level, symbol) of every Gaussian-coded stream, in decode order."""
    import scaffold_codec_int.model as int_model

    original = int_model.IntegerGaussianCoder
    calls = []

    class RecordingCoder(original):
        def decode(self, stream, index):
            symbols = super().decode(stream, index)
            levels = torch.from_numpy(self.indices(index).astype(np.int64)).reshape(index.shape)
            calls.append((levels, symbols.cpu().long()))
            return symbols

    int_model.IntegerGaussianCoder = RecordingCoder
    try:
        yield calls
    finally:
        int_model.IntegerGaussianCoder = original


def load_run(run_dir: Path):
    ensure_cosa_importable()
    CompressedGaussianModel, load_config = model_and_config_loader(run_dir, int_codec=True)

    cfg = load_config(str(run_dir / "config.yaml"))
    bitstream = (run_dir / "scene.bin").read_bytes()
    decoded = CompressedGaussianModel(cfg.model).cuda()
    # decompress() keeps only the symbols of decode_integer_attributes' output; keep the
    # integer means too by shadowing the bound method on this instance.
    integer_attributes = {}
    decode = decoded.decode_integer_attributes

    def capture(*args, **kwargs):
        out = decode(*args, **kwargs)
        integer_attributes.update(out)
        return out

    decoded.decode_integer_attributes = capture
    with recorded_decoding() as calls:
        result = decoded.decompress(bitstream)
    result["integer"] = integer_attributes
    names = [f"anchor_latent_{i}" for i in range(cfg.model.anchor_latent_channels)]
    names += ["position_scaling", "offset", "gaussian_scaling", "feat"]
    assert len(calls) == len(names), (len(calls), names)
    streams = {name: {"levels": levels, "symbols": symbols}
               for name, (levels, symbols) in zip(names, calls)}

    encoder = CompressedGaussianModel(cfg.model).cuda()
    checkpoint = torch.load(run_dir / "checkpoints" / "final.pt", map_location="cuda",
                            weights_only=False)
    encoder.restore_model_state(checkpoint)
    encoder.distance_scale = decoded.distance_scale
    assert torch.equal(encoder.anchor_coords, decoded.anchor_coords), "anchor order differs"
    encoder.eval()
    decoded.eval()
    return cfg, bitstream, encoder, decoded, result, streams


def load_test_cameras(cfg):
    ensure_cosa_importable()
    from scene.dataset_readers import sceneLoadTypeCallbacks
    from utils.camera_utils import cameraList_from_camInfos

    data = cfg.data
    info = sceneLoadTypeCallbacks["Colmap"](data.source_path, data.images, data.eval, data.lod)
    args = SimpleNamespace(resolution=data.resolution, data_device="cuda")
    return cameraList_from_camInfos(info.test_cameras, 1.0, args)


# ---------------------------------------------------------------- generic helpers

def model_bits(symbols: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
    """-log2 p(symbol) under COSA's discretised Gaussian for each scale level."""
    from scaffold_codec.entropy import gaussian_log_prob, indexed_gaussian_scale

    scale = indexed_gaussian_scale(levels.float().cuda())
    return -gaussian_log_prob(symbols.float().cuda(), scale) / LOG2


def entropy_bits(values: torch.Tensor) -> float:
    """Empirical entropy (bits per sample) of a 1-D integer tensor."""
    _, counts = torch.unique(values, return_counts=True)
    p = counts.double() / counts.sum()
    return float(-(p * p.log2()).sum())


def gaussian_tc_bits(x: torch.Tensor) -> float:
    """Total correlation of a Gaussian with x's covariance, bits per vector (shrunk)."""
    x = x.double()
    cov = torch.cov(x.T)
    cov = 0.999 * cov + 0.001 * torch.eye(len(cov), dtype=cov.dtype, device=cov.device) \
        * cov.trace() / len(cov)
    sign, logdet = torch.linalg.slogdet(cov)
    assert sign > 0
    return float(0.5 * (cov.diagonal().log().sum() - logdet) / LOG2)


@torch.no_grad()
def render_psnr(model, cameras, attrs) -> float:
    from scaffold_codec.renderer import prefilter_voxel, render
    from utils.image_utils import psnr

    pipe = SimpleNamespace(debug=False)
    background = torch.zeros(3, device="cuda")
    values = []
    for camera in cameras:
        visible = prefilter_voxel(camera, model, pipe, background, attrs)
        image = render(camera, model, pipe, background, attrs=attrs,
                       visible_mask=visible)["render"].clamp(0.0, 1.0)
        image = (image * 255).round() / 255
        values.append(psnr(image, camera.original_image.cuda()).mean())
    return float(torch.stack(values).mean())


# ---------------------------------------------------------------- common

def stream_report(parts, streams, n_anchors):
    report = {}
    for name, stream in streams.items():
        bits = model_bits(stream["symbols"], stream["levels"])
        actual = parts[name] * 8
        report[name] = {
            "symbols": int(stream["symbols"].numel()),
            "actual_bytes": parts[name],
            "model_bits": float(bits.sum()),
            "actual_over_model": actual / max(float(bits.sum()), 1.0),
            "actual_bits_per_anchor": actual / n_anchors,
            "zero_symbol_fraction": float((stream["symbols"] == 0).double().mean()),
        }
    return report


def distortion_budget(decoded, encoder, cameras):
    """PSNR when one decoded attribute is replaced by the encoder's unquantised value.

    Both renders use the decoded model (fp16 rendering MLPs), so each delta isolates the
    quantisation of one attribute stream.
    """
    names = ("anchor_feat", "offset", "log_position_scaling", "log_gaussian_scaling")
    decoded_attrs = decoded.raw_attrs()
    encoder_attrs = tuple(a.detach() for a in encoder.raw_attrs())
    base = render_psnr(decoded, cameras, decoded_attrs)
    report = {"decoded_psnr": base}
    for index, name in enumerate(names):
        attrs = list(decoded_attrs)
        attrs[index] = encoder_attrs[index]
        report[f"unquantised_{name}_psnr_gain_db"] = render_psnr(decoded, cameras, tuple(attrs)) - base
    report["all_unquantised_psnr_gain_db"] = render_psnr(decoded, cameras, encoder_attrs) - base
    return report


# ---------------------------------------------------------------- Orbit-GS

def feature_sensitivity(model, cameras, probes: int = 2, anchor_weight=None):
    """Hutchinson estimate of diag(J^T J) per anchor/channel and sum_i J_i^T J_i (C x C).

    J is the Jacobian of the rendered (unclamped) image w.r.t. one anchor's features,
    summed over the given views. E_u[(u^T J)^2] = diag(J^T J) for Rademacher u.
    `anchor_weight` (per anchor) weights each anchor's term of the C x C sum.
    """
    from scaffold_codec.renderer import prefilter_voxel, render

    pipe = SimpleNamespace(debug=False)
    background = torch.zeros(3, device="cuda")
    feat, *rest = model.raw_attrs()
    feat = feat.detach().clone().requires_grad_(True)
    attrs = (feat, *(a.detach() for a in rest))
    diag = torch.zeros_like(feat)
    block = torch.zeros(feat.shape[1], feat.shape[1], device="cuda", dtype=torch.float64)
    generator = torch.Generator(device="cuda").manual_seed(0)
    for camera in cameras:
        visible = prefilter_voxel(camera, model, pipe, background, attrs)
        image = render(camera, model, pipe, background, attrs=attrs, visible_mask=visible)["render"]
        for probe in range(probes):
            u = torch.randint(0, 2, image.shape, device="cuda", generator=generator).float() * 2 - 1
            (gradient,) = torch.autograd.grad((u * image).sum(), feat,
                                              retain_graph=probe < probes - 1)
            diag += gradient.square() / probes
            g = gradient.double() if anchor_weight is None else gradient.double() * anchor_weight[:, None].sqrt()
            block += (g.T @ g) / probes
    return diag.detach(), block


def orbit_report(cfg, encoder, decoded, result, streams, cameras, parts):
    from scaffold_codec.entropy import indexed_gaussian_scale

    feat = streams["feat"]
    symbols, levels = feat["symbols"].cuda().double(), feat["levels"].cuda()
    sigma = indexed_gaussian_scale(levels.float()).double()
    bits = model_bits(feat["symbols"], feat["levels"])
    n, channels = symbols.shape
    coding_scale = 1.0 / coding_step(encoder, "feat")
    error = (decoded.anchor_feat - encoder.anchor_feat).detach().double()

    diag, block = feature_sensitivity(decoded, cameras)
    diag = diag.double()
    # Expected squared image error from feature quantisation, per channel (diagonal approx).
    distortion = (diag * error.square()).sum(0)
    uniform = diag.sum(0) / (12 * coding_scale ** 2)
    rate = bits.sum(0).double()
    share = distortion / distortion.sum()
    high_rate = sigma > 2.0  # channels/anchors where the uniform-noise model applies
    am_gm = float(distortion.mean() / distortion.log().mean().exp())
    eig = torch.linalg.eigvalsh(block)
    return {
        "feat_stream_share_of_total": parts["feat"] / parts["total"],
        "feat_bits_per_anchor": float(bits.sum() / n),
        "coding_scale": coding_scale,
        "tc_standardised_residual_bits_per_anchor": gaussian_tc_bits(symbols / sigma),
        "tc_raw_symbol_residual_bits_per_anchor": gaussian_tc_bits(symbols),
        "tc_decoded_features_bits_per_anchor": gaussian_tc_bits(decoded.anchor_feat.detach()),
        "sigma_symbols_median": float(sigma.median()),
        "fraction_sigma_above_2": float(high_rate.double().mean()),
        "per_channel": {
            "model_bits_per_anchor": (rate / n).tolist(),
            "sigma_median": sigma.median(0).values.tolist(),
            "zero_symbol_fraction": (symbols == 0).double().mean(0).tolist(),
            "quantisation_error_rms_in_steps": (error.square().mean(0).sqrt() * coding_scale).tolist(),
            "sensitivity_sum": diag.sum(0).tolist(),
            "distortion_share": share.tolist(),
            "distortion_over_uniform_model": (distortion / uniform).tolist(),
        },
        "distortion_share_max_over_min": float(share.max() / share.min()),
        "distortion_am_over_gm": am_gm,
        # High-rate bound for re-allocating per-channel steps at fixed total distortion.
        "high_rate_step_allocation_gain_bits_per_anchor": 0.5 * channels * math.log2(am_gm),
        "sensitivity_eigen_condition": float(eig.max() / eig.clamp_min(1e-30).min()),
    }


# ---------------------------------------------------------------- ReCo-GS

def kmeans(x: torch.Tensor, clusters: int, iterations: int = 25, seed: int = 0):
    generator = torch.Generator(device=x.device).manual_seed(seed)
    centroids = x[torch.randperm(len(x), generator=generator, device=x.device)[:clusters]].clone()
    for _ in range(iterations):
        assign = torch.cdist(x, centroids).argmin(1)
        sums = torch.zeros_like(centroids).index_add_(0, assign, x)
        counts = torch.bincount(assign, minlength=clusters).clamp_min(1)[:, None]
        centroids = torch.where(counts > 1, sums / counts, centroids)
    return centroids, torch.cdist(x, centroids).argmin(1)


def reco_report(cfg, encoder, decoded, result, streams, parts, block_sizes=(4, 8, 16, 32)):
    """Encoder-only oracle: prototype mean shifts on COSA's feature residuals.

    The decoder would need the centroid table (fp16) and each index, which are charged.
    Distortion is unchanged in expectation (same rounding step, shifted grid).
    """
    feat = streams["feat"]
    levels = feat["levels"].cuda()
    residual = feature_residual(encoder, result).float()
    assert torch.equal(residual.round().long().cpu(), feat["symbols"]), "residual/symbol mismatch"
    base_bits = float(model_bits(feat["symbols"], feat["levels"]).sum())
    coords = decoded.anchor_coords.long()
    n, channels = residual.shape
    report = {"feat_model_bits": base_bits, "blocks": {}, "prototypes": {}}
    for size in block_sizes:
        key = coords // size
        _, block_id, counts = torch.unique(key, dim=0, return_inverse=True, return_counts=True)
        report["blocks"][str(size)] = {
            "blocks": int(len(counts)), "anchors_per_block_mean": float(counts.double().mean()),
            "anchors_per_block_max": int(counts.max())}
    for clusters in (16, 64, 256):
        centroids, assign = kmeans(residual, clusters)
        shifted = (residual - centroids[assign]).round()
        new_bits = float(model_bits(shifted, levels).sum())
        dictionary_bits = clusters * channels * 16
        per_anchor_index = entropy_bits(assign) * n
        entry = {"feat_bits": new_bits, "dictionary_bits": dictionary_bits,
                 "index_bits_per_anchor_assignment": per_anchor_index,
                 "net_saving_bits_per_anchor_assignment":
                     base_bits - new_bits - per_anchor_index - dictionary_bits}
        for size in (8, 16):
            # One prototype per block, chosen to minimise that block's coded feature bits.
            _, block_id = torch.unique(coords // size, dim=0, return_inverse=True)
            cost = torch.stack([model_bits((residual - c).round(), levels).sum(1) for c in centroids], 1)
            block_cost = torch.zeros(int(block_id.max()) + 1, clusters, device="cuda").index_add_(
                0, block_id, cost)
            choice = block_cost.argmin(1)
            block_bits = float(block_cost.gather(1, choice[:, None]).sum())
            index_bits = entropy_bits(choice) * len(choice)
            entry[f"block{size}_feat_bits"] = block_bits
            entry[f"block{size}_index_bits"] = index_bits
            entry[f"block{size}_net_saving_bits"] = base_bits - block_bits - index_bits - dictionary_bits
        for name in list(entry):
            if name.endswith("net_saving_bits") or name.endswith("net_saving_bits_per_anchor_assignment"):
                entry[name.replace("_bits", "_pct_of_total")] = 100 * entry[name] / (8 * parts["total"])
        report["prototypes"][str(clusters)] = entry
    report["tc_note"] = "mean-shift oracle only; ReCo's pose/style/residual-codebook variants are not covered"
    return report


def coding_step(encoder, name: str) -> float:
    """Reconstruction step of one attribute exactly as the integer codec stores it.

    The decoded model never loads `log_<name>_coding_scale` (the container carries an
    integer (mul, shift) pair), so the step is rebuilt from the encoder's parameter with
    the same arithmetic as `scaffold_codec_int.model.CompressedGaussianModel.compress`.
    """
    from scaffold_codec_int.int_nn_ops import ONE

    scale = getattr(encoder, f"log_{name}_coding_scale").detach().cpu().double().exp() + 1e-8
    ratio = ONE / scale.item()
    shift = min(62, math.floor(math.log2(((1 << 47) - 1) / ratio)))
    mul = round(ratio * (1 << shift))
    return mul / (ONE * (1 << shift))


def feature_residual(encoder, result) -> torch.Tensor:
    """Continuous residual (f - mean) in quantisation steps, with the encoder's arithmetic.

    `round()` of this is exactly the coded feature symbol (as in
    scaffold_codec_int.entropy.quantize_residual).
    """
    return attribute_residual(encoder, result, "feat")


def attribute_residual(encoder, result, name: str, active=None) -> torch.Tensor:
    """`feature_residual` for "feat", "gaussian_scaling" or "offset" (active slots, flat)."""
    from scaffold_codec_int.int_nn_ops import ONE

    value, mean = {
        "feat": lambda: (encoder.anchor_feat, result["integer"]["feat_mean"]),
        "gaussian_scaling": lambda: (encoder.log_gaussian_scaling, result["integer"]["scaling_mean"]),
        "offset": lambda: (encoder.offset[active[:, :, None].expand_as(encoder.offset)],
                           result["integer"]["offset_mean"]),
    }[name]()
    return (value.detach() - mean.float() / ONE) * (1.0 / coding_step(encoder, name))


# ---------------------------------------------------------------- SetCOSA

def set_report(cfg, decoded, result, streams, parts):
    mask = decoded.hard_offset_mask.bool()
    n, slots = mask.shape
    counts = mask.sum(1)
    patterns = result["offset_mask_symbols"].long()
    h_pattern = entropy_bits(patterns)
    h_count = entropy_bits(counts)
    offset = streams["offset"]
    bits = model_bits(offset["symbols"], offset["levels"])
    slot_of_symbol = torch.arange(slots, device="cuda")[None, :, None].expand(n, slots, 3)[
        mask[:, :, None].expand(n, slots, 3)]
    per_slot_bits = torch.zeros(slots, device="cuda", dtype=torch.float64).index_add_(
        0, slot_of_symbol, bits.double())
    log2_factorial = torch.lgamma(counts.double() + 1) / LOG2
    offsets = decoded.offset.detach()
    used = [k for k in range(slots) if int(mask[:, k].sum()) >= 2]  # never-active slots have no mean
    slot_mean = torch.full((slots, 3), float("nan"), device="cuda")
    slot_std = torch.full((slots, 3), float("nan"), device="cuda")
    for k in used:
        slot_mean[k] = offsets[mask[:, k], k].mean(0)
        slot_std[k] = offsets[mask[:, k], k].std(0)
    means = slot_mean[used]
    separation = torch.cdist(means, means).sum() / max(len(used) * (len(used) - 1), 1)
    return {
        "anchors": n,
        "active_offsets": int(counts.sum()),
        "count_histogram": torch.bincount(counts, minlength=slots + 1).tolist(),
        "slot_active_fraction": mask.double().mean(0).tolist(),
        "mask_stream_bytes": parts["offset_mask"],
        "mask_cdf_bytes": parts["offset_mask_cdf"],
        "mask_share_of_total": (parts["offset_mask"] + parts["offset_mask_cdf"]) / parts["total"],
        "entropy_pattern_bits_per_anchor": h_pattern,
        "entropy_count_bits_per_anchor": h_count,
        "label_information_bits_per_anchor": h_pattern - h_count,
        "label_information_pct_of_total": 100 * n * (h_pattern - h_count) / (8 * parts["total"]),
        "offset_stream_share_of_total": parts["offset"] / parts["total"],
        "offset_model_bits_per_active_slot": float(bits.sum() / counts.sum()),
        "per_slot_model_bits_per_active": (per_slot_bits / mask.sum(0).clamp_min(1)).tolist(),
        "log2_k_factorial_bits": float(log2_factorial.sum()),
        "log2_k_factorial_pct_of_offset_stream": 100 * float(log2_factorial.sum()) / (8 * parts["offset"]),
        "log2_k_factorial_pct_of_total": 100 * float(log2_factorial.sum()) / (8 * parts["total"]),
        "used_slots": used,
        "slot_mean_separation_over_std": float(separation / slot_std[used].mean()),
        "slot_mean_norm": slot_mean.norm(dim=1).tolist(),
    }


# ---------------------------------------------------------------- exploratory: spatial context

def nearest_level(sigma: torch.Tensor) -> torch.Tensor:
    """Closest COSA scale level (log-spaced, 0.1..256) for a continuous scale."""
    from scaffold_codec.entropy import GAUSSIAN_SCALE_LEVELS, GAUSSIAN_SCALE_MAX, GAUSSIAN_SCALE_MIN

    position = torch.log(sigma.clamp(GAUSSIAN_SCALE_MIN, GAUSSIAN_SCALE_MAX) / GAUSSIAN_SCALE_MIN)
    position = position / math.log(GAUSSIAN_SCALE_MAX / GAUSSIAN_SCALE_MIN) * (GAUSSIAN_SCALE_LEVELS - 1)
    return position.round()


def spatial_report(encoder, decoded, result, streams, parts, ks=(1, 4, 8)):
    """Exploratory, not a proposal gate: feature-residual redundancy w.r.t. decoded neighbours.

    Two-pass schedule that keeps decoding parallel: anchors with even Morton index are
    decoded first with COSA's model; each odd anchor is then conditioned on its k nearest
    even anchors. A per-channel linear predictor (fit on half of the odd anchors, scored on
    the other half, fp16 weights charged) shifts the mean and shrinks the scale, and the
    odd anchors' feature bits are recomputed with COSA's discretised Gaussian.
    """
    from scipy.spatial import cKDTree
    from scaffold_codec.entropy import indexed_gaussian_scale

    feat = streams["feat"]
    symbols, levels = feat["symbols"].cuda().float(), feat["levels"].cuda()
    sigma = indexed_gaussian_scale(levels.float())
    residual = feature_residual(encoder, result).float()  # encoder side, round() == symbols
    z = symbols / sigma                                     # decoder side for decoded anchors
    decoded_feat = decoded.anchor_feat.detach()
    coords = decoded.anchor_coords.cpu().numpy().astype(np.float64)
    n, channels = symbols.shape
    index = torch.arange(n, device="cuda")
    even, odd = index[index % 2 == 0], index[index % 2 == 1]
    tree = cKDTree(coords[even.cpu().numpy()])
    fit = odd[torch.randperm(len(odd), generator=torch.Generator(device="cuda").manual_seed(0),
                             device="cuda")]
    fit, score = fit[: len(fit) // 2], fit[len(fit) // 2:]
    base_bits = model_bits(symbols[score].long().cpu(), levels[score].cpu()).sum()
    report = {"scored_anchors": int(len(score)), "base_feat_bits_scored": float(base_bits)}
    for k in ks:
        _, neighbours = tree.query(coords[odd.cpu().numpy()], k=k)
        neighbours = even[torch.as_tensor(neighbours, device="cuda").reshape(len(odd), k)]
        position = torch.empty(n, dtype=torch.long, device="cuda")
        position[odd] = torch.arange(len(odd), device="cuda")
        inputs = torch.cat((z[neighbours].mean(1), decoded_feat[neighbours].mean(1),
                            torch.ones(len(odd), 1, device="cuda")), 1)
        x_fit, x_score = inputs[position[fit]], inputs[position[score]]
        ridge = 1e-3 * torch.eye(x_fit.shape[1], device="cuda")
        weights = torch.linalg.solve(x_fit.T @ x_fit + ridge, x_fit.T @ z[fit])  # [65, C]
        prediction = x_score @ weights
        unexplained = (z[score] - prediction).square().mean(0) / z[score].square().mean(0)
        new_sigma = sigma[score] * unexplained.clamp(1e-3, 1.0).sqrt()
        new_symbols = (residual[score] - prediction * sigma[score]).round()
        new_bits = model_bits(new_symbols.long().cpu(), nearest_level(new_sigma).long().cpu()).sum()
        predictor_bits = weights.numel() * 16
        # The odd half is half of all anchors; scale the scored subset to the whole odd half.
        saving_bits = (base_bits - new_bits) * (len(odd) / len(score)) - predictor_bits
        report[f"k{k}"] = {
            "r2_per_channel_mean": float((1 - unexplained).mean()),
            "r2_per_channel_max": float((1 - unexplained).max()),
            "odd_feat_bits_reduction_pct": float(100 * (1 - new_bits / base_bits)),
            "net_saving_pct_of_total": float(100 * saving_bits / (8 * parts["total"])),
        }
    return report


# ---------------------------------------------------------------- exploratory: cross-attribute context

def fit_predictor(x_fit, z_fit, kind: str, seed: int = 0):
    """Predict standardised residuals z from decoder-side inputs x; returns (predict, fp16 bits)."""
    if kind == "linear":
        x1 = torch.cat((x_fit, torch.ones(len(x_fit), 1, device=x_fit.device)), 1)
        ridge = 1e-3 * torch.eye(x1.shape[1], device=x_fit.device)
        weights = torch.linalg.solve(x1.T @ x1 + ridge, x1.T @ z_fit)

        def predict(x):
            return torch.cat((x, torch.ones(len(x), 1, device=x.device)), 1) @ weights
        return predict, weights.numel() * 16
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(x_fit.shape[1], 64), torch.nn.GELU(),
                              torch.nn.Linear(64, z_fit.shape[1])).to(x_fit.device)
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-3)
    mean, std = x_fit.mean(0), x_fit.std(0).clamp_min(1e-6)
    generator = torch.Generator(device=x_fit.device).manual_seed(seed)
    for _ in range(1500):
        batch = torch.randint(len(x_fit), (4096,), device=x_fit.device, generator=generator)
        loss = (net((x_fit[batch] - mean) / std) - z_fit[batch]).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    @torch.no_grad()
    def predict(x):
        return net((x - mean) / std)
    return predict, sum(p.numel() for p in net.parameters()) * 16 + 2 * x_fit.shape[1] * 16


def conditional_bits(z, residual, sigma, groups, inputs, fit, score, kind):
    """Bits of the scored symbols after a mean shift / scale shrink predicted from `inputs`.

    z: decoder-side standardised residual (symbols / sigma); residual: encoder-side
    continuous residual in steps (round == symbols); groups: anchor index of each row.
    The shrink factor per output channel is taken on the fit rows, never the scored ones.
    """
    fit_rows, score_rows = fit[groups], score[groups]
    predict, predictor_bits = fit_predictor(inputs[fit_rows], z[fit_rows], kind)
    with torch.no_grad():
        unexplained = ((z[fit_rows] - predict(inputs[fit_rows])).square().mean(0)
                       / z[fit_rows].square().mean(0).clamp_min(1e-12)).clamp(1e-3, 1.0)
        prediction = predict(inputs[score_rows])
        new_sigma = sigma[score_rows] * unexplained.sqrt()
        new_symbols = (residual[score_rows] - prediction * sigma[score_rows]).round()
    new_bits = model_bits(new_symbols.long().cpu(), nearest_level(new_sigma).long().cpu()).sum()
    return float(new_bits), predictor_bits, float((1 - unexplained).mean())


def cross_attribute_report(encoder, decoded, result, streams, parts):
    """Exploratory, not a proposal gate: what conditioning one attribute on another's decoded
    values would save. COSA codes offsets/scalings from (context, position scaling) and
    features from the context only, so neither conditions on the other's decoded values.

    Two decoding orders are scored, each fit on half of the anchors and scored on the other
    half (scaled to all anchors), fp16 predictor weights charged:
      geometry_first: features | decoded offsets (masked), mask, Gaussian & position scaling
      features_first: Gaussian scaling | decoded features, position scaling
                      + offsets (per active slot) | decoded features, position scaling, slot
    """
    from scaffold_codec.entropy import indexed_gaussian_scale

    n = int(decoded.anchor.shape[0])
    mask = decoded.hard_offset_mask.bool()
    generator = torch.Generator(device="cuda").manual_seed(0)
    order = torch.randperm(n, generator=generator, device="cuda")
    fit = torch.zeros(n, dtype=torch.bool, device="cuda")
    fit[order[: n // 2]] = True
    score = ~fit
    feat = decoded.anchor_feat.detach()
    position = decoded.log_position_scaling.detach().reshape(n, -1)
    scaling = decoded.log_gaussian_scaling.detach()
    offsets = (decoded.offset.detach() * mask[:, :, None]).reshape(n, -1)
    anchors = torch.arange(n, device="cuda")

    def stream(name, residual):
        symbols = streams[name]["symbols"].cuda().float().reshape(residual.shape)
        levels = streams[name]["levels"].cuda().reshape(residual.shape)
        assert torch.equal(residual.round(), symbols), name
        sigma = indexed_gaussian_scale(levels.float())
        return symbols / sigma, sigma, model_bits(symbols.long().cpu(), levels.cpu())

    targets = {}
    r = attribute_residual(encoder, result, "feat")
    targets["feat"] = (*stream("feat", r), r, anchors,
                       torch.cat((offsets, mask.float(), scaling, position), 1))
    r = attribute_residual(encoder, result, "gaussian_scaling")
    targets["gaussian_scaling"] = (*stream("gaussian_scaling", r), r, anchors, torch.cat((feat, position), 1))
    r = attribute_residual(encoder, result, "offset", mask).reshape(-1, 3)
    slot_anchor = anchors[:, None].expand_as(mask)[mask]
    slot_index = torch.arange(mask.shape[1], device="cuda")[None, :].expand_as(mask)[mask]
    slot_inputs = torch.cat((feat[slot_anchor], position[slot_anchor],
                             torch.nn.functional.one_hot(slot_index, mask.shape[1]).float()), 1)
    targets["offset"] = (*stream("offset", r), r, slot_anchor, slot_inputs)

    report = {}
    for kind in ("linear", "mlp"):
        entry = {}
        for name, (z, sigma, bits, residual, groups, inputs) in targets.items():
            base = float(bits.reshape(len(groups), -1)[score[groups]].sum())
            new, predictor_bits, r2 = conditional_bits(z, residual, sigma, groups, inputs, fit, score, kind)
            scale_up = len(groups) / int(score[groups].sum())
            saving = (base - new) * scale_up - predictor_bits
            entry[name] = {"r2_per_channel_mean": r2, "stream_bits_reduction_pct": 100 * (1 - new / base),
                           "net_saving_pct_of_total": 100 * saving / (8 * parts["total"])}
        entry["geometry_first_net_pct_of_total"] = entry["feat"]["net_saving_pct_of_total"]
        entry["features_first_net_pct_of_total"] = (entry["gaussian_scaling"]["net_saving_pct_of_total"]
                                                    + entry["offset"]["net_saving_pct_of_total"])
        report[kind] = entry
    return report


# ---------------------------------------------------------------- exploratory: per-channel feature steps

def step_allocation_report(encoder, decoded, result, streams, cameras, parts,
                           alphas=(0.0, 0.25, 0.5, 1.0), betas=(0.8, 0.9, 1.0, 1.12, 1.25),
                           winsorize=0.999):
    """Exploratory, measured counterpart of Orbit's high-rate step-allocation bound.

    Without retraining, the features are re-quantised with per-channel steps
    Δ_j = Δ·β·c_j, c_j = (s_j / GM(s))^(−α/2) (s_j: rendering sensitivity of channel j,
    Hutchinson), coded with the same entropy model (σ rescaled to the new step) and
    re-rendered. Each α gives a small R–D curve over β; BD-rate is against α = 0 (COSA's
    single step). The 32 fp16 multipliers are charged. Other streams are unchanged.

    The per-anchor estimates are heavy-tailed (a few anchors carry most of a channel's sum)
    and the rasteriser's backward is not deterministic for them, so s_j is computed after
    clipping each channel's per-anchor values at their `winsorize` quantile.
    """
    from scaffold_codec.entropy import indexed_gaussian_scale
    from scaffold_codec_int.int_nn_ops import ONE
    from ..analysis.rd import bd_rate

    feat = streams["feat"]
    symbols, levels = feat["symbols"].cuda().float(), feat["levels"].cuda()
    sigma = indexed_gaussian_scale(levels.float())
    residual = feature_residual(encoder, result).float()
    assert torch.equal(residual.round(), symbols)
    step = coding_step(encoder, "feat")
    mean = result["integer"]["feat_mean"].float() / ONE
    attrs = list(a.detach() for a in decoded.raw_attrs())
    assert torch.allclose(mean + symbols * step, attrs[0], atol=1e-4)
    diag, _ = feature_sensitivity(decoded, cameras)
    raw = diag.sum(0).double()
    cap = torch.quantile(diag, winsorize, dim=0)
    sensitivity = torch.minimum(diag, cap[None]).sum(0).double()
    shape = (sensitivity / sensitivity.log().mean().exp()).float()
    other_bits = 8 * parts["total"] - float(model_bits(symbols.long().cpu(), levels.cpu()).sum())
    curves = {}
    for alpha in alphas:
        points = []
        for beta in betas:
            c = beta * shape ** (-alpha / 2)
            new_symbols = (residual / c).round()
            bits = float(model_bits(new_symbols.long().cpu(), nearest_level(sigma / c).long().cpu()).sum())
            attrs[0] = mean + new_symbols * step * c
            side = 0 if alpha == 0 and beta == 1.0 else 32 * 16
            points.append({"beta": beta, "total_bits": other_bits + bits + side,
                           "feat_bits": bits, "psnr": render_psnr(decoded, cameras, tuple(attrs))})
        curves[alpha] = points
    reference = curves[0.0]
    top = diag.topk(20, dim=0).values.sum(0) / diag.sum(0)
    report = {"sensitivity_max_over_min": float(sensitivity.max() / sensitivity.min()),
              "raw_sensitivity_max_over_min": float(raw.max() / raw.min()),
              "top20_anchor_share_of_channel_sum_median": float(top.median()),
              "winsorize_quantile": winsorize, "curves": {}}
    for alpha, points in curves.items():
        rate = [p["total_bits"] for p in points]
        psnr = [p["psnr"] for p in points]
        report["curves"][str(alpha)] = {
            "points": points,
            "bd_rate_vs_single_step_pct": None if alpha == 0 else bd_rate(
                [p["total_bits"] for p in reference], [p["psnr"] for p in reference], rate, psnr),
        }
    return report


# ---------------------------------------------------------------- main

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="finished COSA-GS int run directory")
    parser.add_argument("--out", help="default: outputs/<exp>/<run path below outputs/<source exp>>")
    parser.add_argument("--exp", default="E002", help="experiment id for the output folder and the W&B group")
    parser.add_argument("--max-views", type=int, default=None)
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args(argv)

    run_dir = Path(args.run)
    run_dir = (run_dir if run_dir.is_absolute() else ROOT / run_dir).resolve()
    relative = run_dir.relative_to(OUTPUTS)
    out_dir = Path(args.out) if args.out else OUTPUTS / args.exp / Path(*relative.parts[1:])
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()

    cfg, bitstream, encoder, decoded, result, streams = load_run(run_dir)
    parts = ledger(bitstream, decoded)
    cameras = load_test_cameras(cfg)[:args.max_views]
    n = int(decoded.anchor.shape[0])
    report = {
        "run": str(relative),
        "anchors": n,
        "ledger": parts,
        "ledger_share": {k: v / parts["total"] for k, v in components(parts).items()},
        "streams": stream_report(parts, streams, n),
        "distortion_budget": distortion_budget(decoded, encoder, cameras),
        "orbit": orbit_report(cfg, encoder, decoded, result, streams, cameras, parts),
        "reco": reco_report(cfg, encoder, decoded, result, streams, parts),
        "set": set_report(cfg, decoded, result, streams, parts),
        "exploratory": {"spatial": spatial_report(encoder, decoded, result, streams, parts),
                        "cross_attribute": cross_attribute_report(encoder, decoded, result, streams, parts),
                        "step_allocation": step_allocation_report(encoder, decoded, result, streams,
                                                                  cameras, parts)},
        "views": len(cameras),
        "seconds": None,
    }
    report["seconds"] = time.time() - start
    path = out_dir / "pilot0.json"
    path.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("run", "anchors", "ledger_share", "distortion_budget")},
                     indent=2))
    print(f"[pilot0] wrote {path}")

    if not args.no_wandb:
        import wandb
        from ..launch import WANDB_PROJECT, flatten, git_revision, upsert_registry

        run = wandb.init(project=WANDB_PROJECT, group=args.exp, job_type="analysis",
                         name=f"{args.exp}/{'/'.join(relative.parts[1:])}",
                         tags=["pilot0", *relative.parts[1:3]], dir=str(ROOT),
                         config={"source_run": str(relative), "views": len(cameras)})
        scalars = flatten("", {k: v for k, v in report.items()
                                if k in ("distortion_budget", "orbit", "reco", "set", "ledger_share", "exploratory")})
        for key, value in scalars.items():
            run.summary[key] = value
        artifact = wandb.Artifact(f"pilot0-{run.id}", type="analysis")
        artifact.add_file(str(path), name="pilot0.json")
        run.log_artifact(artifact)
        upsert_registry({"exp": args.exp, "name": "/".join(relative.parts[1:]), "status": "finished",
                         "output": str(path.relative_to(ROOT)), "wandb": run.url, "wandb_id": run.id,
                         "source_run": str(relative),
                         "project_commit": git_revision(ROOT)["commit"],
                         "wall_seconds": round(report["seconds"], 1)})
        # Earlier analyses of the same source run are kept but marked, so W&B shows one current one.
        api = wandb.Api()
        for previous in api.runs(f"{run.entity}/{WANDB_PROJECT}",
                                 filters={"group": "E002", "display_name": run.name}):
            if previous.id != run.id and "superseded" not in previous.tags:
                previous.tags = [*previous.tags, "superseded"]
                previous.notes = f"superseded by {run.id}"
                previous.update()
        run.finish()


if __name__ == "__main__":
    main()
