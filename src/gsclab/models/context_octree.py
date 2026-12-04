"""Context-coded anchor coordinates (E057, docs/experiments/E057_geom_context.md) on COSA's container: a mixin that
replaces the coordinate coder (`encode_anchor_coord` / `decode_anchor_coord`, used by COSA's compress and decompress
and by gsclab.models.features_first_mask) with gsclab.geomcoder. The geometry stream starts with one form byte:
0 = COSA's octree (kept as the fallback), 1 = the context-coded octree (the encoder keeps the smaller of 0 and 1),
2 = snapped coordinates (E059, gsclab.snapcoder: `snap` below has moved the alone anchors and compensated their
offsets; the decoder's coordinates are then floats in fine-voxel units, which COSA's decompress takes as they are).

    class Model(ContextOctree, Arm)            # put it first
"""
import numpy as np
import torch

from .. import geomcoder, snapcoder

OCTREE, CONTEXT, SNAPPED = 0, 1, 2


def transcode_geometry(coords, threshold: int, official_stream: bytes, device="cpu") -> tuple[bytes, dict]:
    """The geometry stream for coordinates whose COSA stream is `official_stream`: the smaller form, and a report."""
    ours, report = geomcoder.encode(coords, threshold, device)
    report.update(official_bytes=len(official_stream), context_bytes=len(ours))
    if len(ours) < len(official_stream):
        return bytes([CONTEXT]) + ours, {**report, "form": "context"}
    return bytes([OCTREE]) + official_stream, {**report, "form": "octree"}


@torch.no_grad()
def snap(model, levels: int) -> dict:
    """E059's encoder step on a trained model: the anchors alone in their cell of 2^levels fine voxels move to the
    cell's centre, exactly as the decoder will place them ((coords + origin) as float32, times the grid size), and
    their offsets are compensated (offset - delta / position scaling). Returns what it moved."""
    coords = model.anchor_coords.detach().cpu().numpy().astype(np.int64)
    moved = snapcoder.snapped(coords, levels)
    device = model.anchor.device
    anchor = (torch.from_numpy(moved).to(device) + model.origin).to(torch.float32) * model.anchor_grid_size
    delta = anchor - model.anchor
    scaling = model.log_position_scaling.exp()
    model.offset.copy_(model.offset - delta[:, None, :] / scaling[:, None, :])
    model.set_anchor(anchor)
    model.snap_levels, model.snap_source_coords = levels, torch.from_numpy(coords.astype(np.int32))
    model.anchor_coords = torch.from_numpy(moved).to(device)
    return {"levels": levels, "moved_fraction": float((delta.abs().sum(1) > 0).float().mean()),
            "largest_shift_voxels": float(delta.abs().max() / model.anchor_grid_size)}


class ContextOctree:
    def encode_anchor_coord(self) -> bytes:
        levels = getattr(self, "snap_levels", 0)
        if levels:
            data, self.geometry_report = snapcoder.encode(self.snap_source_coords, levels,
                                                          self.cfg.octree_base_node_threshold, self.anchor.device)
            return bytes([SNAPPED]) + data
        official = super().encode_anchor_coord()
        if self.cfg.anchor_coord_codec != "octree":
            return bytes([OCTREE]) + official                       # (G-PCC streams are kept as they are)
        stream, self.geometry_report = transcode_geometry(self.anchor_coords, self.cfg.octree_base_node_threshold,
                                                          official, self.anchor.device)
        return stream

    def decode_anchor_coord(self, stream: bytes):
        if stream[0] == OCTREE:
            return super().decode_anchor_coord(stream[1:])
        if stream[0] == SNAPPED:
            return snapcoder.decode(stream[1:], self.anchor.device)
        return geomcoder.decode(stream[1:], self.anchor.device)
