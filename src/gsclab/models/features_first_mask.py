"""Features-first mask coding (E056, docs/experiments/E056_mask_head.md) on COSA's float container.

A mixin for an arm whose decoder is COSA's own (`scaffold_codec.model.CompressedGaussianModel.decompress`), e.g.
O3 (gsclab.models.cosa_orbit); put it first: class Model(FeaturesFirstMask, Arm).

compress(): the arm's official container is transcoded (`transcode`): decoded once with COSA's decoder on a fresh
instance, the mask coded again with `gsclab.maskcoder` (every form; the fewest bytes kept), every other stream kept
byte for byte. Container: COSA's, with its 2,046-byte mask CDF replaced by one form byte followed by the form's
side information (form 0: COSA's CDF, its stream unchanged; forms 1, 2: the head's fp16 parameters, the stream coded
by the head).

decompress(): form 0 is COSA's decoder; otherwise COSA's steps in a different order (coordinates, latents, position
scaling, features, then the mask from the head on the decoded values, offsets, Gaussian scaling).
"""
import io
import time

import numpy as np
import torch
from torch import nn

from .. import maskcoder as mc
from ..paths import ensure_cosa_importable

ensure_cosa_importable()
from scaffold_codec.model import CompressedGaussianModel as FloatModel  # noqa: E402

CDF_BYTES = lambda k: ((1 << k) - 1) * 2                              # noqa: E731


def header_bytes(cfg) -> int:
    size = 24
    if cfg.physical_voxel_size == 0:
        size += 16
    if cfg.add_opacity_dist or cfg.add_cov_dist or cfg.add_color_dist:
        size += 4
    return size


def input_width(k: int) -> int:
    return 1 + mc.SLOT_NUMBERS * k + 3


def side_bytes(form: int, k: int) -> int:
    """The bytes after the form byte: COSA's CDF, or the head's fp16 parameters."""
    return CDF_BYTES(k) if form == mc.TABLE else 2 * mc.parameter_count(form, k, input_width(k))


def split(model, bitstream: bytes, ours: bool) -> dict:
    """The container's parts: head (fixed header and model state), form, side, streams (each without its length)."""
    k = model.cfg.n_offsets
    position = header_bytes(model.cfg) + model.coded_model_bits() // 8
    head = bitstream[:position]
    if ours:
        form = bitstream[position]
        side = bitstream[position + 1:position + 1 + side_bytes(form, k)]
        position += 1 + len(side)
    else:
        form, side = mc.TABLE, bitstream[position:position + CDF_BYTES(k)]
        position += len(side)
    streams = []
    for _ in range(len(model.anchor_latent_entropy) + 6):
        length = int.from_bytes(bitstream[position:position + 4], "little")
        streams.append(bitstream[position + 4:position + 4 + length])
        position += 4 + length
    assert position == len(bitstream), f"container: {position} of {len(bitstream)} bytes"
    return {"head": head, "form": form, "side": side, "streams": streams,
            "mask_index": len(model.anchor_latent_entropy) + 1}


def join(parts: dict, ours: bool) -> bytes:
    out = io.BytesIO()
    out.write(parts["head"])
    if ours:
        out.write(bytes([parts["form"]]))
    out.write(parts["side"])
    for stream in parts["streams"]:
        out.write(len(stream).to_bytes(4, "little"))
        out.write(stream)
    return out.getvalue()


def decoded_state(model) -> dict:
    return {"anchor": model.anchor.detach().clone(), "anchor_feat": model.anchor_feat.detach().clone(),
            "offset": model.offset.detach().clone(), "mask": model.hard_offset_mask.detach().clone(),
            "log_position_scaling": model.log_position_scaling.detach().clone(),
            "log_gaussian_scaling": model.log_gaussian_scaling.detach().clone()}


@torch.no_grad()
def transcode(model_class, cfg, official: bytes, device, forms=mc.FORMS) -> tuple[bytes, dict]:
    """COSA's container -> ours (the form with the fewest bytes) and a report (every form's bytes)."""
    fresh = model_class(cfg).to(device)
    FloatModel.decompress(fresh, official)                           # what any decoder has, in its anchor order
    parts = split(fresh, official, ours=False)
    k = cfg.n_offsets
    m = fresh.hard_offset_mask.float()
    x = mc.inputs(fresh, fresh.anchor_feat, fresh.log_position_scaling)
    report = {"anchors": int(m.shape[0]), "official_bytes": len(official), "forms": {}}
    best = None
    for form in forms:
        if form == mc.TABLE:
            side, stream = parts["side"], parts["streams"][parts["mask_index"]]
            ideal = None
        else:
            t0 = time.perf_counter()
            params = mc.fit(form, x, m)
            side, stream = mc.pack(params), mc.encode(form, params, x, m)
            ideal = mc.ideal_bits(form, params, x, m) / 8
            report["forms"][mc.FORM_NAMES[form]] = {"fit_seconds": round(time.perf_counter() - t0, 2)}
        total = 1 + len(side) + len(stream)
        report["forms"].setdefault(mc.FORM_NAMES[form], {}).update(
            side_bytes=len(side), stream_bytes=len(stream), mask_bytes=total, ideal_stream_bytes=ideal)
        if best is None or total < best[0]:
            best = (total, form, side, stream)
    _, form, side, stream = best
    streams = list(parts["streams"])
    streams[parts["mask_index"]] = stream
    new = join({**parts, "form": form, "side": side, "streams": streams}, ours=True)
    report.update(form=mc.FORM_NAMES[form], bytes=len(new), official_mask_bytes=len(parts["side"]) + len(
        parts["streams"][parts["mask_index"]]))
    del fresh
    return new, report


class FeaturesFirstMask:
    """Mixin: put it first, before an arm that decodes with COSA's own decoder."""

    def compress(self) -> bytes:
        official = super().compress()
        new, self.mask_report = transcode(type(self), self.cfg, official, self.anchor.device)
        return new

    def mask_header_bytes(self, bitstream: bytes, position: int) -> int:
        """For gsclab.bitstream.ledger: the form byte and its side information at `position`."""
        return 1 + side_bytes(bitstream[position], self.cfg.n_offsets)

    @torch.no_grad()
    def decompress(self, bitstream: bytes):
        parts = split(self, bitstream, ours=True)
        if parts["form"] == mc.TABLE:
            return FloatModel.decompress(self, join(parts, ours=False))
        return self.decompress_features_first(bitstream, parts)

    @torch.no_grad()
    def decompress_features_first(self, bitstream: bytes, parts: dict):
        """COSA's decompress (scaffold_codec/model.py) with the features before the mask."""
        with self.entropy_model_timer("decode"):
            device = self.anchor.device
            if self.anchor.is_cuda:
                torch.cuda.synchronize(device)
            decompress_start = time.perf_counter()
            self.codec_times.update(decompress_seconds=0.0, entropy_decode_seconds=0.0,
                                    anchor_coord_decode_seconds=0.0)
            with io.BytesIO(parts["head"]) as reader:
                origin = torch.tensor(np.frombuffer(reader.read(12), dtype=np.int32), device=device, dtype=torch.int32)
                coord_shape = torch.tensor(np.frombuffer(reader.read(12), dtype=np.int32), device=device,
                                           dtype=torch.int32)
                if self.cfg.physical_voxel_size == 0:
                    self.physical_voxel_size, self.anchor_grid_size = np.frombuffer(
                        reader.read(16), dtype="<f8").tolist()
                if self.cfg.add_opacity_dist or self.cfg.add_cov_dist or self.cfg.add_color_dist:
                    self.distance_scale = np.frombuffer(reader.read(4), dtype=np.float32).item()
                self.load_coded_model_state(reader.read(self.coded_model_bits() // 8))
            streams = parts["streams"]
            latent_end = len(self.anchor_latent_entropy) + 1
            geom_stream, latent_streams = streams[0], tuple(streams[1:latent_end])
            mask_stream, position_scaling_stream, offset_stream, gaussian_scaling_stream, feat_stream = \
                streams[latent_end:]
            self.eval()

            coord_start = time.perf_counter()
            self.anchor_coords = self.decode_anchor_coord(geom_stream)
            self.codec_times["anchor_coord_decode_seconds"] = time.perf_counter() - coord_start
            anchor = (self.anchor_coords + origin).to(torch.float32)
            self.set_anchor(anchor * self.anchor_grid_size)
            self.origin = origin
            self.coord_shape = coord_shape
            self.anchor_coord_bitstream = geom_stream
            context = self.construct_anchor_geometry_context()
            gaussian_coder = self.gaussian_coder_class(self.cfg.rans_block_count)
            anchor_latents = self.decode_anchor_latent(context, latent_streams, gaussian_coder)
            self.anchor_latents = nn.Parameter(anchor_latents, requires_grad=False)
            context = self.fuse_anchor_latent(context, anchor_latents)
            del anchor_latents
            count = anchor.shape[0]

            log_position_scaling_mean, position_scaling_scale_index = (
                self.position_scaling_entropy(context).chunk(2, 1))
            entropy_start = time.perf_counter()
            log_position_scaling = gaussian_coder.decode(
                position_scaling_stream, log_position_scaling_mean, position_scaling_scale_index,
                self.log_position_scaling_coding_scale.exp() + 1e-8, log_position_scaling_mean.shape)
            self.codec_times["entropy_decode_seconds"] += time.perf_counter() - entropy_start
            del log_position_scaling_mean, position_scaling_scale_index
            (offset_mean, offset_scale_index, log_gaussian_scaling_mean,
             gaussian_scaling_scale_index) = self.predict_offset_and_log_gaussian_scaling(context, log_position_scaling)

            feat_mean, feat_scale_index = self.feat_context_entropy(context).chunk(2, 1)       # features first
            del context
            entropy_start = time.perf_counter()
            feat = gaussian_coder.decode(feat_stream, feat_mean, feat_scale_index,
                                         self.log_feat_coding_scale.exp() + 1e-8,
                                         torch.Size((count, self.cfg.anchor_feat_channels)))
            self.codec_times["entropy_decode_seconds"] += time.perf_counter() - entropy_start
            del feat_mean, feat_scale_index

            k = self.cfg.n_offsets
            entropy_start = time.perf_counter()
            x = mc.inputs(self, feat, log_position_scaling)
            params = mc.unpack(parts["side"], parts["form"], k, x.shape[1], device)
            offset_mask = mc.decode(parts["form"], params, x, mask_stream, k)
            self._decoded_offset_mask = offset_mask        # for coders that need the mask before the offsets (E062)
            self.codec_times["entropy_decode_seconds"] += time.perf_counter() - entropy_start
            del x, params
            active_offset_mask = offset_mask[:, :, None].expand(-1, -1, 3)

            offset = torch.zeros_like(offset_mean)
            active_offset_mean = offset_mean[active_offset_mask]
            entropy_start = time.perf_counter()
            offset[active_offset_mask] = gaussian_coder.decode(
                offset_stream, active_offset_mean, offset_scale_index[active_offset_mask],
                self.log_offset_coding_scale.exp() + 1e-8, active_offset_mean.shape)
            self.codec_times["entropy_decode_seconds"] += time.perf_counter() - entropy_start
            del active_offset_mask, active_offset_mean, offset_mean, offset_scale_index

            entropy_start = time.perf_counter()
            log_gaussian_scaling = gaussian_coder.decode(
                gaussian_scaling_stream, log_gaussian_scaling_mean, gaussian_scaling_scale_index,
                self.log_gaussian_scaling_coding_scale.exp() + 1e-8, torch.Size((count, 3)))
            self.codec_times["entropy_decode_seconds"] += time.perf_counter() - entropy_start
            del log_gaussian_scaling_mean, gaussian_scaling_scale_index

            self.offset = nn.Parameter(offset, requires_grad=False)
            self.offset_mask_logits.requires_grad_(False)
            self.hard_offset_mask = offset_mask.contiguous()
            self.log_position_scaling = nn.Parameter(log_position_scaling, requires_grad=False)
            self.log_gaussian_scaling = nn.Parameter(log_gaussian_scaling, requires_grad=False)
            self.anchor_feat = nn.Parameter(feat, requires_grad=False)

            self.initialize_anchor_buffers()
            attrs = self.raw_attrs()
            if self.anchor.is_cuda:
                torch.cuda.synchronize(device)
            self.codec_times["decompress_seconds"] = time.perf_counter() - decompress_start
            return attrs
