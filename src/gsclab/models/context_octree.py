"""Context-coded anchor coordinates (E057, docs/experiments/E057_geom_context.md) on COSA's container: a mixin that
replaces the coordinate coder (`encode_anchor_coord` / `decode_anchor_coord`, used by COSA's compress and decompress
and by gsclab.models.features_first_mask) with gsclab.geomcoder. The geometry stream starts with one form byte:
0 = COSA's octree (kept as the fallback), 1 = the context-coded octree. The encoder keeps the smaller.

    class Model(ContextOctree, Arm)            # put it first
"""
from .. import geomcoder

OCTREE, CONTEXT = 0, 1


def transcode_geometry(coords, threshold: int, official_stream: bytes, device="cpu") -> tuple[bytes, dict]:
    """The geometry stream for coordinates whose COSA stream is `official_stream`: the smaller form, and a report."""
    ours, report = geomcoder.encode(coords, threshold, device)
    report.update(official_bytes=len(official_stream), context_bytes=len(ours))
    if len(ours) < len(official_stream):
        return bytes([CONTEXT]) + ours, {**report, "form": "context"}
    return bytes([OCTREE]) + official_stream, {**report, "form": "octree"}


class ContextOctree:
    def encode_anchor_coord(self) -> bytes:
        official = super().encode_anchor_coord()
        if self.cfg.anchor_coord_codec != "octree":
            return bytes([OCTREE]) + official                       # (G-PCC streams are kept as they are)
        stream, self.geometry_report = transcode_geometry(self.anchor_coords, self.cfg.octree_base_node_threshold,
                                                          official, self.anchor.device)
        return stream

    def decode_anchor_coord(self, stream: bytes):
        if stream[0] == OCTREE:
            return super().decode_anchor_coord(stream[1:])
        return geomcoder.decode(stream[1:], self.anchor.device)
