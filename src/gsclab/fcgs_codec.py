"""One file per scene for the FCGS line, decoded from that file alone by another process; rate = len(scene.bin).

The final evaluation's requirements (docs/RESEARCH_PLAN.md, 2026-12-19 03:49): F0, FM and the final candidate in the
same file format; the measured bytes decoded in a separate process; the header, the lengths and the model's identity
counted. Until now the FCGS line measured streams (ideal bits, or the bytes FCGS's coder writes per stream, in
temporary files) and checked decoding inside the encoding process (fcgs_dict.decode_check and its relatives, which
also take the positions, the mask and the hyperprior symbols from the encoder).

  python -m gsclab.fcgs_codec encode <scene.ply> <scene.bin> --arm F0 --lam 0.0004
  python -m gsclab.fcgs_codec encode <scene.ply> <scene.bin> --arm FM --lam 0.0004 --checkpoint <E069 FM checkpoint>
  python -m gsclab.fcgs_codec encode <scene.ply> <scene.bin> --arm E084:M --checkpoint <E084 run>/checkpoint.pt
  python -m gsclab.fcgs_codec encode <scene.ply> <scene.bin> --arm E087:W --checkpoint <E087 run>/checkpoint.pt
  python -m gsclab.fcgs_codec encode <scene.ply> <scene.bin> --arm E091:E.net --checkpoint <E091 run>/checkpoint.pt
  python -m gsclab.fcgs_codec decode <scene.bin> <decoded.pt> [--checkpoint ...]
  python -m gsclab.fcgs_codec check <scene.bin> <decoded.pt>     (the encoder's digests vs the decoder's)
  python -m gsclab.fcgs_codec ledger <scene.bin>
GSCLAB_GPU_FRACTION caps the process's GPU memory (torch's allocator), as in gsclab.fcgs_memory_train.

What is coded, per part of <= 1M Gaussians (FCGS's encoder script), as FCGS's compress() codes it, except the framing:
  xyz        FCGS's G-PCC data (tmc3, the settings of gpcc_utils.gpcc_encode): min and max (6 float32), tmc3's bytes.
             The decoder's positions (tmc3's voxels, sorted, devoxelised with that min and max) must equal the
             encoder's xyz_sorted; the encoder decodes them once and stops if they do not.
  mask       one bit per Gaussian at a fixed probability (float32), FCGS's encoder()'s model.
  *_hyp      the hyperprior symbols (fea 64, feq 24, geo 16 channels) under FCGS's factorised priors, in records of
             rows (the CDF table is rows x channels x levels), FCGS's encoder_factorized's model.
  fea/feq/geo  the main symbols with the arm's mixture, in the decoder's order: spatial group g, piece of `piece`
             rows, channel group j (fcgs_dict.channel_groups); each block carries its symbol range.
Every arithmetic-coded block is FCGS's coder (the `arithmetic` CUDA extension) on sub-streams of `chunk` symbols
(FCGS: 10,000), each written as its byte count (a varint, where FCGS writes an int32) followed, after all counts, by
the bytes. The decoder knows each block's symbol count, so the number of sub-streams follows.

The encoder computes every probability from the decoder's state, not from its own: it builds that state as the
decoder does (the decoded positions, the mask, the hyperprior symbols as the decoder computes them, the main symbols
filled block by block with the decoder's values) and both run the same function (code_stream), the encoder writing
each block where the decoder reads it. So the tables are the same by construction, not by the equality of two
computations (a matmul's last bit can depend on its shapes: fcgs_dict._decode_fea_colours).

File (little-endian): b"GSCF", u8 version, u8 length + the arm's name, 8 bytes of model id (SHA-256 of the decoder's
networks' weights, truncated; the memory arms add their head's settings), float32 lambda, varint chunk, varint
chunk_fea (fea's main symbols' sub-streams: fea costs about 0.06 bits a symbol, so FCGS's 10,000-symbol chunks are
about 80 bytes, each with a count and the coder's end), varint piece, varint number of parts; per part, the 8 streams in the order of STREAMS_OF_PART, each as a varint length and
its bytes.

The arms' networks:
  F0                    FCGS as released (fcgs_bridge.codec).
  FR, FM, FD, FDr       E069's checkpoints (fcgs_train.trained): FCGS's components and the arm's fourth.
  E084:M, :MC, :R, :L   E084's memory heads (fcgs_memory_train.trained_heads) on E069's FM at lambda 4e-4: FM's four
                        components and the head's (the 16 candidates of largest weight among the 64 nearest earlier-
                        stage rows, for M); pieces of the run's eval_chunk rows. R's draws use the part's index as
                        its key ("part<k>"), so they are not the evaluation's draws (which use the scene's id).
  E085:S, E087:W, :Q    the scene's memory (fcgs_scene_memory, fcgs_window_memory): the candidates also come from the
                        scene's earlier parts (the bank: the decoder's own decoded rows, positions as G-PCC decodes
                        them, put in the part's frame; not for Q) and, for W and Q, from the part's rows before the
                        row's sub-stage (sub-stages cut at piece boundaries: the piece is the run's eval_chunk).
  E086:P                E084's M (its checkpoint) with E086's posterior (configs/fcgs/e086.yaml's post_*: feq and geo
                        re-weigh the memory's components block by block from the row's symbols decoded before;
                        fcgs_posterior.group_posterior, one coder call per block of channels).
  E087:WP               E087's W with the posterior its run's config names (post_*).
                        A block of the posterior carries its own symbol range (fcgs_posterior.GroupWriter writes the
                        group's once): the same tables over the block's symbols.
  E091:<E|V>.<form>     E084's M of the run's seed read by a trained reader (fcgs_error_memory.Reader) on the channels
                        that move: beside every decoded symbol of stages 0-2 the arm keeps what FM predicted there
                        (written once the row's last channel group is decoded). M's mixture on the other channels and
                        at stage 0.
  E092:<M|S|W>.<E|V>[P].<form>   readers of M, S or W (fcgs_combined_codec): FM's predictions kept for the scene's earlier parts
                        too and, with P, feq's and geo's groups coded block by block with weights updated by the row's symbols.
Each part's record (scene.bin.json) keeps two sets of digests: "decoder" (the encoder's copy of the decoder's state:
the decoder must reproduce it exactly) and "fcgs" (FCGS's own symbols from prepare: the codec decodes what FCGS
quantised). Floats are hashed with -0.0 read as 0.0.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from . import fcgs_bridge as fb

MAGIC = b"GSCF"
VERSION = 2                          # 2: chunk_fea in the header
CHUNK = 10_000                       # FCGS's chunk_size_cuda (symbols per independently coded sub-stream)
PIECE = 8192                         # rows per block of main symbols (fcgs_dict.ROW_CHUNK)
TABLE = 1 << 25                      # entries of a factorised record's CDF table (rows x channels x levels) at most
STREAMS = ("fea", "feq", "geo")
STREAMS_OF_PART = ("xyz", "mask", "fea_hyp", "fea", "feq_hyp", "feq", "geo_hyp", "geo")
HYPER = {"fea": ("lat_hyp_q", 64, "EF_fea"), "feq": ("fe_hyp_q", 24, "EF_feq"), "geo": ("geo_hyp_q", 16, "EF_geo")}
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "fcgs" / "e069.yaml"
MEMORY = "E084:"                     # the memory arms' prefix
MEMORY_LAM = 0.0004                  # their base (E069's FM) is lambda 4e-4's
MEMORY_KEYS = ("arm", "seed", "candidates", "components", "width", "key_dim", "heads", "sub_stages")
SCENE_ARMS = {"E085:S": "scene", "E087:W": "window", "E087:Q": "window_nobank", "E087:WP": "window"}   # -> kind
POSTERIOR_ARMS = {"E086:P": "M", "E087:WP": "W"}      # arm -> the run's arm whose checkpoint it reads
ERROR = "E091:"                      # the error memory's arms' prefix (fcgs_error_memory)
COMBINED = "E092:"                   # the combined readers' (fcgs_combined_codec)
E086_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "fcgs" / "e086.yaml"


# ---------------------------------------------------------------- framing (no GPU)

def put_varint(out: bytearray, n: int) -> None:
    """Unsigned LEB128."""
    assert n >= 0, n
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return


def get_varint(data: bytes, pos: int) -> tuple[int, int]:
    n = shift = 0
    while True:
        b = data[pos]
        pos += 1
        n |= (b & 0x7F) << shift
        if not b & 0x80:
            return n, pos
        shift += 7


def zigzag(n: int) -> int:
    return 2 * n if n >= 0 else -2 * n - 1


def unzigzag(n: int) -> int:
    return n // 2 if n % 2 == 0 else -(n + 1) // 2


def pack_substreams(counts: list[int], payload: bytes) -> bytes:
    """A coded block's sub-streams: each byte count as a varint, then all the bytes."""
    assert sum(counts) == len(payload), (sum(counts), len(payload))
    out = bytearray()
    for c in counts:
        put_varint(out, int(c))
    return bytes(out) + payload


def unpack_substreams(data: bytes, pos: int, symbols: int, chunk: int) -> tuple[list[int], bytes, int]:
    """(counts, bytes, next position) of a block of `symbols` symbols coded in sub-streams of `chunk`."""
    counts = []
    for _ in range((symbols + chunk - 1) // chunk):
        c, pos = get_varint(data, pos)
        counts.append(c)
    total = sum(counts)
    return counts, data[pos: pos + total], pos + total


def write_container(arm: str, model_id: bytes, lam: float, chunk: int, piece: int, parts: list[dict],
                    chunk_fea: int | None = None) -> bytes:
    """The file: header, then each part's streams (dict name -> bytes) in STREAMS_OF_PART's order."""
    assert len(model_id) == 8 and len(arm.encode()) < 256
    out = bytearray(MAGIC)
    out.append(VERSION)
    out.append(len(arm.encode()))
    out += arm.encode()
    out += model_id
    out += struct.pack("<f", lam)
    for n in (chunk, chunk_fea or chunk, piece, len(parts)):
        put_varint(out, n)
    for part in parts:
        assert set(part) == set(STREAMS_OF_PART), sorted(part)
        for name in STREAMS_OF_PART:
            put_varint(out, len(part[name]))
            out += part[name]
    return bytes(out)


def read_container(data: bytes) -> dict:
    """Header fields, each part's streams, and the byte spans of everything (for the ledger)."""
    assert data[:4] == MAGIC, data[:4]
    version = data[4]
    assert version == VERSION, version
    n = data[5]
    arm = data[6: 6 + n].decode()
    pos = 6 + n
    model_id = data[pos: pos + 8]
    # the float32's shortest decimal (0.0004, not 0.00039999998989515007): the released checkpoints are named by it
    lam = float(str(np.float32(struct.unpack("<f", data[pos + 8: pos + 12])[0])))
    pos += 12
    chunk, pos = get_varint(data, pos)
    chunk_fea, pos = get_varint(data, pos)
    piece, pos = get_varint(data, pos)
    count, pos = get_varint(data, pos)
    spans = {"header": pos, "lengths": 0}
    parts = []
    for _ in range(count):
        part = {}
        for name in STREAMS_OF_PART:
            start = pos
            size, pos = get_varint(data, pos)
            spans["lengths"] += pos - start
            part[name] = data[pos: pos + size]
            spans[name] = spans.get(name, 0) + size
            pos += size
        parts.append(part)
    assert pos == len(data), (pos, len(data))
    return {"arm": arm, "model_id": model_id, "lam": lam, "chunk": chunk, "chunk_fea": chunk_fea, "piece": piece,
            "parts": parts, "spans": spans}


def ledger(data: bytes) -> dict:
    """Bytes per component; they add up to len(data) (asserted)."""
    spans = read_container(data)["spans"]
    assert sum(spans.values()) == len(data), (spans, len(data))
    return {"total": len(data), **spans}


# ---------------------------------------------------------------- the arms

def model_id(model, extras: dict) -> bytes:
    """SHA-256 of every weight the decoder uses (FCGS's network and the arm's modules), first 8 bytes."""
    h = hashlib.sha256()
    for name, module in [("fcgs", model)] + sorted(extras.items()):
        for key, value in sorted(module.state_dict().items()):
            h.update(f"{name}.{key}".encode())
            h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.digest()[:8]


class Arm:
    """What code_stream asks of an arm: hooks around the scene, its parts, a stream and a piece of rows (no-ops
    here), and `mixture`, the (means, scales, probabilities) of a channel group's symbols of a piece. Everything an
    arm keeps between calls is built from what the decoder has decoded, the same on both sides."""
    piece = PIECE

    def begin_scene(self) -> None:
        pass

    def begin_part(self, xyz: torch.Tensor) -> None:
        pass

    def end_part(self, dec: dict) -> None:
        pass

    def begin_stream(self, stream: str, grids, x: torch.Tensor, q: torch.Tensor, part_key: str, piece: int):
        return None

    def begin_piece(self, state, g: int, i: int, rows: torch.Tensor):
        return None

    def group(self, stream: str, r: dict, j: int, cols: torch.Tensor, state, feats, g: int, rows: torch.Tensor,
              block) -> None:
        """Channel group j of the piece: block(columns, means, scales, probabilities) codes (or decodes) the
        columns' symbols of the piece's rows and fills them in; here the whole group in one block."""
        block(cols, *self.mixture(stream, r, j, cols, state, feats, g, rows))


class FcgsArm(Arm):
    """FCGS's mixture (F0: its components as released; E069's arms: the retrained components and the fourth)."""

    def __init__(self, name: str, model, extras: dict):
        self.name, self.model, self.extras = name, model, extras

    def identity(self) -> bytes:
        return model_id(self.model, self.extras)

    def mixture(self, stream: str, r: dict, j: int, cols: torch.Tensor, state, feats, g: int,
                rows: torch.Tensor) -> tuple:
        """(means, scales, probabilities) of channel group j's symbols of rows r, each flattened."""
        means, scales, probs = _components(self.model, self.extras, stream, r)
        return tuple([t[:, cols].contiguous().view(-1) for t in ts] for ts in (means, scales, probs))


class MemoryArm(Arm):
    """E084's arms: E069's FM (lambda 4e-4, the run's seed, frozen) plus the run's memory head per stream."""

    def __init__(self, name: str, model, extras: dict, heads: dict, cfg: dict, plan: dict | None = None):
        self.name, self.model, self.extras, self.heads, self.cfg = name, model, extras, heads, cfg
        self.arm = cfg["arm"]
        self.piece = int(cfg["eval_chunk"])
        self.plan = plan or {s: None for s in STREAMS}          # stream -> fcgs_posterior.Posterior or None
        for s, post in self.plan.items():
            assert post is None or not post.beta, f"{name}: the colour lift (beta) is not in the codec ({s})"

    def identity(self) -> bytes:
        h = hashlib.sha256(model_id(self.model, {**self.extras, **{f"head_{s}": m for s, m in self.heads.items()}}))
        h.update(json.dumps({k: self.cfg.get(k) for k in MEMORY_KEYS}, sort_keys=True).encode())
        h.update(json.dumps({s: (None if v is None else dict(v.__dict__)) for s, v in self.plan.items()},
                            sort_keys=True).encode())
        return h.digest()[:8]

    def group(self, stream: str, r: dict, j: int, cols: torch.Tensor, state, feats, g: int, rows: torch.Tensor,
              block) -> None:
        """With a posterior for the stream (E086's), fcgs_posterior.decode_check's group: the memory's weights
        re-made before each block of channels from the row's summed log-likelihoods so far (state["post"], the
        piece's, from its earlier groups and blocks), one coder call per block."""
        post = self.plan[stream]
        if post is None or feats is None:
            return super().group(stream, r, j, cols, state, feats, g, rows, block)
        from .fcgs_memory_train import base_components
        from .fcgs_posterior import group_posterior, piece_tops

        comps, ys = base_components(self.model, self.extras[stream], stream, r)
        head = self.heads[stream]
        mem_j = head(ys, feats, r["q"][0])[j]
        sub = [(m[:, cols], sc[:, cols], lg[:, cols]) for m, sc, lg in comps]
        top = piece_tops(head, ys, feats, (j,))[j]

        def coder(rel, xb, qb, lists):          # rel: a slice of the group's columns
            return block(cols[rel], *lists)

        _, state["post"], _ = group_posterior(post, r["x"][:, cols], r["q"][:, cols], sub, mem_j,
                                              feats["values"][:, :, cols], top, state["post"], None, coder)

    def begin_stream(self, stream: str, grids, x: torch.Tensor, q: torch.Tensor, part_key: str, piece: int) -> dict:
        """The stream's candidates (positions, known before any attribute) and, for MC, the store of their content
        (on the CPU, fp16, as fcgs_memory_train keeps it)."""
        from .fcgs_dict import channel_groups
        from .fcgs_memory import Positions
        from .fcgs_memory_train import CONTENT_DIM, candidate_rows, content_of

        store = (torch.zeros(candidate_rows(grids.cum), len(channel_groups(stream)), CONTENT_DIM, dtype=torch.float16)
                 if content_of(self.arm) else None)
        return {"stream": stream, "pos": Positions(grids.xyz, grids.cum), "x": x, "q": q, "store": store,
                "key": part_key}

    def begin_piece(self, state: dict, g: int, i: int, rows: torch.Tensor) -> dict | None:
        """The piece's candidate features: every candidate is a row of an earlier stage, decoded by now."""
        from .fcgs_memory import candidate_features
        from .fcgs_memory_train import candidates_rng, find

        rows_np = rows.cpu().numpy()
        found = find(state["pos"], rows_np, self.arm, int(self.cfg["candidates"]),
                     candidates_rng(int(self.cfg["seed"]), f"{state['key']}/{g}/{i}", state["stream"]))
        if found is None:
            return None
        x = state["x"]
        feats = candidate_features(x, state["q"][0], found, state["pos"].offsets(rows_np, found), x.device,
                                   state["store"])
        self._posterior_state(state, feats)
        return feats

    def _posterior_state(self, state: dict, feats: dict) -> None:
        """The piece's summed log-likelihoods of nothing decoded yet (fcgs_posterior.zero_state), if the stream has
        a posterior."""
        if self.plan[state["stream"]] is not None:
            from .fcgs_posterior import zero_state

            state["post"] = zero_state(feats["values"].shape[0], feats["values"].shape[1], feats["values"].device)

    def mixture(self, stream: str, r: dict, j: int, cols: torch.Tensor, state: dict, feats, g: int,
                rows: torch.Tensor) -> tuple:
        """fcgs_memory_train.decode_check's lists for group j: FM's components and the head's (MC stores the
        group's content of these rows first: rows of stages 0-2 are later rows' candidates)."""
        from .fcgs_memory import content_projection, content_value
        from .fcgs_memory_train import base_components, mixture_lists

        comps, ys = base_components(self.model, self.extras[stream], stream, r)
        if state["store"] is not None and g < 3:
            proj = ys[j] @ content_projection(stream, j).to(ys[j].device)
            state["store"][rows.cpu(), j] = content_value(proj).cpu()
        mem = self.heads[stream](ys, feats, r["q"][0])[j]
        sub = [(m[:, cols], s[:, cols], lg[:, cols]) for m, s, lg in comps]
        return mixture_lists(sub, mem)


class ErrorArm(MemoryArm):
    """E091's arms: E084's M read by the run's readers (fcgs_error_memory.Reader), as fcgs_error_train.stream_bits measures
    them. The memory's record of FM's predictions (Kept) is made of what the decoder computed: a piece's rows are written
    when its last channel group has been decoded."""

    def __init__(self, name: str, model, extras: dict, heads: dict, cfg: dict, readers: dict):
        super().__init__(name, model, extras, heads, cfg)
        self.readers = readers

    def identity(self) -> bytes:
        h = hashlib.sha256(super().identity())
        for s, reader in sorted(self.readers.items()):
            h.update(f"{s} {reader.form} {reader.own}".encode())
            for key, value in sorted(reader.state_dict().items()):
                h.update(key.encode() + value.detach().cpu().contiguous().numpy().tobytes())
        return h.digest()[:8]

    def begin_stream(self, stream: str, grids, x: torch.Tensor, q: torch.Tensor, part_key: str, piece: int) -> dict:
        from .fcgs_error_memory import Columns, Kept
        from .fcgs_memory_train import candidate_rows

        state = super().begin_stream(stream, grids, x, q, part_key, piece)
        col = Columns(stream, x.device)
        return {**state, "col": col, "kept": Kept(candidate_rows(grids.cum), len(col.live), x.device)}

    def begin_piece(self, state: dict, g: int, i: int, rows: torch.Tensor) -> dict:
        from .fcgs_memory import NEAR, candidate_features

        rows_np = rows.cpu().numpy()
        found = state["pos"].near(rows_np, NEAR)
        has = bool(found["valid"].all())
        assert has or not found["valid"].any(), (state["stream"], g, i)
        offsets = state["pos"].offsets(rows_np, found)
        feats = None if has else candidate_features(state["x"], state["q"][0], found, offsets, state["x"].device)
        return {"found": found, "offsets": offsets, "none": feats}

    def group(self, stream: str, r: dict, j: int, cols: torch.Tensor, state: dict, feats: dict, g: int,
              rows: torch.Tensor, block) -> None:
        from .fcgs_error_memory import features, in_steps, moments
        from .fcgs_error_train import group_lists, rounded
        from .fcgs_memory_train import base_components, mixture_lists

        comps, ys = base_components(self.model, self.extras[stream], stream, r)
        q, col, head = r["q"][0], state["col"], self.heads[stream]
        sub = [(m[:, cols], s[:, cols], lg[:, cols]) for m, s, lg in comps]
        if feats["none"] is not None:                # stage 0: M's outputs, the memory's weight at zero
            lists = mixture_lists(sub, head(ys, feats["none"], q)[j])
        else:
            f, mem = features(stream, col, head, comps, ys, state["x"], q, feats["found"], feats["offsets"], state["kept"])
            lists = group_lists(col, j, r["q"][:, cols], sub, mem[j], self.readers[stream](rounded(f), j))
        block(cols, *lists)
        if g < 3 and j == len(col.here) - 1:         # the row is decoded: later rows may read what FM predicted there
            steps = torch.round(state["x"][rows][:, col.live] / q[col.live])
            state["kept"].write(rows, slice(None), steps, *moments(*in_steps(comps, q, col.live)))


def scene_frame(model, xyz: torch.Tensor) -> tuple:
    """fcgs_scene_memory.part_frame from the decoder's positions (prepare's row order): (world [n, 3] float64,
    lower [3], upper [3]: FCGS's normalize_xyz bounds, mean -/+ radius x std, fp32 on the positions' device)."""
    mean, std = torch.mean(xyz, dim=0, keepdim=True), torch.std(xyz, dim=0, keepdim=True)
    lower, upper = mean - model.norm_radius * std, mean + model.norm_radius * std
    return xyz.double().cpu().numpy(), lower[0].double().cpu().numpy(), upper[0].double().cpu().numpy()


class SceneArm(MemoryArm):
    """E085's S, E087's W and Q (SCENE_ARMS): E084's mixture with candidates from the scene's earlier parts (the
    banks, one per stream, of the decoder's own decoded rows; not Q's) and, for W and Q, from the part's rows before
    the row's sub-stage (fcgs_window_memory.WindowPositions), as fcgs_window_memory.kind_features reads them."""

    def __init__(self, name: str, model, extras: dict, heads: dict, cfg: dict, kind: str, plan: dict | None = None):
        super().__init__(name, model, extras, heads, cfg, plan)
        self.kind = kind
        self.banks, self.views, self.world = None, {}, None

    def begin_scene(self) -> None:
        from .fcgs_scene_memory import Bank

        self.banks = {s: Bank() for s in STREAMS}

    def begin_part(self, xyz: torch.Tensor) -> None:
        self.world, lower, upper = scene_frame(self.model, xyz)
        k = int(self.cfg["candidates"])
        self.views = {s: (self.banks[s].view(lower, upper) if self.kind != "window_nobank" and len(self.banks[s]) >= k
                          else None) for s in STREAMS}

    def end_part(self, dec: dict) -> None:
        """The part's decoded rows of every stream into the banks (positions as G-PCC decodes them, symbols)."""
        for s in STREAMS:
            sel = {"fea": dec["mask_fea"], "feq": dec["mask_feq"], "geo": None}[s]
            w = self.world if sel is None else self.world[sel.cpu().numpy()]
            _, x, q = _symbols(dec, s)
            self.banks[s].add(w, x, q[0])
        self.views, self.world = {}, None

    def begin_stream(self, stream: str, grids, x: torch.Tensor, q: torch.Tensor, part_key: str, piece: int) -> dict:
        from .fcgs_memory import Positions
        from .fcgs_window_memory import WindowPositions

        pos = (Positions(grids.xyz, grids.cum) if self.kind == "scene"
               else WindowPositions(grids.xyz, grids.cum, int(self.cfg["sub_stages"]), piece))
        return {"stream": stream, "pos": pos, "x": x, "q": q, "store": None, "key": part_key,
                "view": self.views[stream]}

    def begin_piece(self, state: dict, g: int, i: int, rows: torch.Tensor) -> dict:
        """The piece's candidates: every one a row of the bank or a row decoded before the piece's sub-stage."""
        from . import fcgs_scene_memory as SM
        from .fcgs_window_memory import window_features

        rows_np = rows.cpu().numpy()
        view, x = state["view"], state["x"]
        found = SM.scene_near(state["pos"], rows_np, int(self.cfg["candidates"]), view)
        offsets = SM.scene_offsets(state["pos"], rows_np, found, view)
        if self.kind == "scene":
            feats = SM.scene_features(x, state["q"][0], found, offsets, x.device, view)
        else:
            feats = window_features(x, state["q"][0], found, offsets, x.device, view)
        self._posterior_state(state, feats)
        return feats


def _plan(arm: str, cfg: dict) -> dict | None:
    """The posterior plan of a posterior arm (fcgs_posterior.plan_of): E086's config for P, the run's own config
    for WP; None for the others."""
    if arm not in POSTERIOR_ARMS:
        return None
    import yaml

    from .fcgs_posterior import plan_of

    return plan_of(yaml.safe_load(E086_CONFIG.read_text()) if arm == "E086:P" else cfg)


def load_arm(arm: str, lam: float | None = None, checkpoint: str | None = None, config: str | None = None,
             overrides: tuple = ()):
    """The arm's networks, frozen: FcgsArm (F0; E069's FR, FM, FD, FDr) or MemoryArm (E084:<arm>, whose
    checkpoint keeps its run's config)."""
    from . import fcgs_train as FT

    if arm == "F0":
        assert lam is not None, "F0 needs its lambda"
        model = fb.codec(lam)
        for prm in model.parameters():
            prm.requires_grad_(False)
        return FcgsArm(arm, model, {})
    assert checkpoint, f"arm {arm} needs its checkpoint"
    if arm.startswith(COMBINED):
        from .fcgs_combined_codec import load

        assert lam is None or abs(lam - MEMORY_LAM) < 1e-9, (arm, lam)
        return load(arm, str(checkpoint))
    assert lam is not None or arm.startswith((MEMORY, ERROR)) or arm in SCENE_ARMS or arm in POSTERIOR_ARMS, \
        f"arm {arm} needs its lambda"
    if arm.startswith(ERROR):
        from .fcgs_error_train import E084, frozen, load_readers

        assert lam is None or abs(lam - MEMORY_LAM) < 1e-9, (arm, lam)
        name = arm[len(ERROR):]
        seed = int(torch.load(checkpoint, map_location="cpu", weights_only=False)["cfg"]["seed"])
        cfg = dict(torch.load(E084 / f"M_seed{seed}_40k" / "checkpoint.pt", map_location="cpu", weights_only=False)["cfg"])
        return ErrorArm(arm, *frozen(seed), cfg, load_readers(str(checkpoint), [name])[name])
    if arm in SCENE_ARMS:
        from . import fcgs_memory_train as T
        from . import fcgs_scene_memory as SM
        from . import fcgs_window_memory as WM

        assert lam is None or abs(lam - MEMORY_LAM) < 1e-9, (arm, lam)
        state = torch.load(checkpoint, map_location="cuda", weights_only=False)
        cfg = dict(state["cfg"])
        assert cfg["arm"] == POSTERIOR_ARMS.get(arm, arm.split(":")[1]), (arm, cfg["arm"])
        cfg["checkpoint"] = str(checkpoint)
        kind = SCENE_ARMS[arm]
        seed = int(cfg["seed"])
        model, extras = T.base(seed)
        heads = WM.frozen(SM.scene_heads(seed, cfg) if kind == "scene" else WM.window_heads(seed, cfg), state)
        return SceneArm(arm, model, extras, heads, cfg, kind, _plan(arm, cfg))
    if arm == "E086:P":
        from .fcgs_memory_train import trained_heads

        assert lam is None or abs(lam - MEMORY_LAM) < 1e-9, (arm, lam)
        cfg = dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["cfg"])
        assert cfg["arm"] == POSTERIOR_ARMS[arm], (arm, cfg["arm"])
        cfg["checkpoint"] = str(checkpoint)
        model, extras, heads = trained_heads(cfg)
        return MemoryArm(arm, model, extras, heads, cfg, _plan(arm, cfg))
    if arm.startswith(MEMORY):
        from .fcgs_memory_train import trained_heads

        assert lam is None or abs(lam - MEMORY_LAM) < 1e-9, (arm, lam)
        cfg = dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["cfg"])
        assert arm == MEMORY + cfg["arm"], (arm, cfg["arm"])
        cfg["checkpoint"] = str(checkpoint)
        model, extras, heads = trained_heads(cfg)
        return MemoryArm(arm, model, extras, heads, cfg)
    assert arm in FT.ARMS, arm
    cfg = FT.load_config(str(config or DEFAULT_CONFIG), list(overrides))
    cfg.update(arm=arm, lam=lam, checkpoint=checkpoint)
    cfg.setdefault("seed", 0)
    model, extras = FT.trained(cfg)
    return FcgsArm(arm, model, extras)


def arm_lam(arm, lam: float | None) -> float:
    """(An arm with a memory's heads; not by its class: E092's comes from another module, whose MemoryArm is not this one's when
    this file runs as a program.)"""
    return MEMORY_LAM if hasattr(arm, "heads") else float(lam)


def digest(t: torch.Tensor) -> str:
    t = t.detach().cpu().contiguous()
    if t.dtype == torch.bool:
        t = t.to(torch.uint8)
    elif t.is_floating_point():
        t = t + 0.0                                # -0.0 -> 0.0: the decoder's products are never -0.0
    return hashlib.sha256(str(tuple(t.shape)).encode() + str(t.dtype).encode() + t.numpy().tobytes()).hexdigest()


# ---------------------------------------------------------------- arithmetic-coded blocks (GPU)

def _arith():
    fb.fcgs()                                    # FCGS's folder on sys.path
    import arithmetic
    return arithmetic


def code_block(idx: torch.Tensor, lower: torch.Tensor, chunk: int) -> bytes:
    """Symbols idx (int16, 0-based) under the CDF table `lower` [n, levels + 1] -> counts and bytes."""
    stream, cnt = _arith().arithmetic_encode(idx.contiguous().view(-1), lower, chunk, int(lower.shape[0]),
                                            int(lower.shape[1]))
    return pack_substreams([int(c) for c in cnt.cpu().numpy()], stream.cpu().numpy().tobytes())


def decode_block(data: bytes, pos: int, lower: torch.Tensor, chunk: int) -> tuple[torch.Tensor, int]:
    n = int(lower.shape[0])
    counts, payload, pos = unpack_substreams(data, pos, n, chunk)
    dev = lower.device
    sym = _arith().arithmetic_decode(lower, torch.tensor(np.frombuffer(payload, dtype=np.uint8).copy(), device=dev),
                                     torch.tensor(counts, dtype=torch.int32, device=dev), chunk, n,
                                     int(lower.shape[1]))
    return sym.to(dev).to(torch.float32), pos


def mixture_lower(means: list, scales: list, probs: list, q: torch.Tensor, lo: torch.Tensor,
                  hi: torch.Tensor) -> torch.Tensor:
    """FCGS's encoder_gaussian_mixed's table: sum over components of calculate_cdf x weight, clamped to [0, 1]."""
    arithmetic = _arith()
    total = None
    for m, s, w in zip(means, scales, probs):
        part = arithmetic.calculate_cdf(m, s, q, lo, hi) * w.unsqueeze(-1)
        total = part if total is None else total + part
    return torch.clamp(total, min=0.0, max=1.0)


def factorized_table(lower_func, q, lo: int, hi: int, channels: int, rows: int, device) -> torch.Tensor:
    """FCGS's encoder_factorized's table for `rows` rows of `channels` channels over the symbols lo..hi."""
    samples = torch.arange(lo, hi + 1, dtype=torch.float32, device=device)[None, None].repeat(channels, 1, 1)
    lower = lower_func((samples - 0.5) * q, stop_gradient=False)
    upper = lower_func((samples + 0.5) * q, stop_gradient=False)
    sign = -torch.sign(lower + upper).detach()
    pmf = torch.abs(torch.sigmoid(sign * upper) - torch.sigmoid(sign * lower))
    cdf = torch.cumsum(pmf, dim=-1)
    table = torch.cat([torch.zeros_like(cdf[..., 0:1]), cdf], dim=-1)          # [C, 1, L + 1]
    table = table.permute(1, 0, 2).contiguous().repeat(rows, 1, 1)               # [rows, C, L + 1]
    return torch.clamp(table.view(rows * channels, -1), min=0.0, max=1.0)


def encode_factorized(x: torch.Tensor, lower_func, q, chunk: int) -> tuple[bytes, torch.Tensor]:
    """Hyperprior symbols [N, C] (multiples of q): range, rows per record, then the records; and the values the
    decoder will compute from them (decode_factorized's)."""
    ints = torch.round(x / q)
    lo, hi = (int(ints.min().item()), int(ints.max().item())) if x.numel() else (0, 0)
    assert hi - lo < 32767, (lo, hi)
    n, c = x.shape
    rows = max(1, TABLE // (c * (hi - lo + 2)))
    idx = (ints - lo).to(torch.int16)
    out = bytearray()
    put_varint(out, zigzag(lo))
    put_varint(out, hi - lo)
    put_varint(out, rows)
    for i in range(0, n, rows):
        block = idx[i: i + rows]
        table = factorized_table(lower_func, q, lo, hi, c, block.shape[0], x.device)
        out += code_block(block, table, chunk)
    return bytes(out), (idx.to(torch.float32) + lo) * q


def decode_factorized(data: bytes, lower_func, q, n: int, c: int, chunk: int, device) -> torch.Tensor:
    pos = 0
    lo, pos = get_varint(data, pos)
    lo = unzigzag(lo)
    span, pos = get_varint(data, pos)
    rows, pos = get_varint(data, pos)
    hi = lo + span
    out = []
    for i in range(0, n, rows):
        r = min(rows, n - i)
        table = factorized_table(lower_func, q, lo, hi, c, r, device)
        sym, pos = decode_block(data, pos, table, chunk)
        out.append(((sym + lo) * q).view(r, c))
    assert pos == len(data), (pos, len(data))
    return torch.cat(out) if out else torch.zeros(0, c, device=device)


def encode_mask(mask: torch.Tensor, chunk: int) -> bytes:
    """FCGS's encoder(): one probability (float32) for every bit."""
    x = mask.float().view(-1)
    p1 = (x.sum() / x.numel()).to(torch.float32).reshape(1)
    table = _mask_table(p1, x.numel())
    return p1.cpu().numpy().tobytes() + code_block(x.to(torch.int16), table, chunk)


def _mask_table(p1: torch.Tensor, n: int) -> torch.Tensor:
    p = torch.zeros(n, dtype=torch.float32, device=p1.device)
    p[...] = p1
    pu = 1 - p.unsqueeze(-1)
    return torch.cat([torch.zeros_like(pu), pu, torch.ones_like(pu)], dim=-1)


def decode_mask(data: bytes, n: int, chunk: int, device) -> torch.Tensor:
    p1 = torch.tensor(np.frombuffer(data[:4], dtype=np.float32).copy(), device=device)
    sym, pos = decode_block(data, 4, _mask_table(p1, n), chunk)
    assert pos == len(data), (pos, len(data))
    return sym.to(torch.bool)


# ---------------------------------------------------------------- positions (G-PCC, CPU)

def encode_positions(xyz_sorted: torch.Tensor) -> bytes:
    """FCGS's compress_gaussian_params on the encoder's devoxelised, Morton-sorted positions: min and max, tmc3."""
    fb.fcgs()
    from model.gpcc_utils import compress_gaussian_params

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "xyz_gpcc.bin"
        compress_gaussian_params(gaussian_params=xyz_sorted, bin_path=str(path), gpcc_codec_path=str(fb.TMC3))
        data = path.read_bytes()
    length = struct.unpack("<I", data[24:28])[0]
    assert len(data) == 28 + length, (len(data), length)
    return data[:24] + data[28:]                 # the container's varint length replaces FCGS's uint32


def decode_positions(data: bytes, device="cuda") -> torch.Tensor:
    """FCGS's decompress_gaussian_params: tmc3's voxels, sorted, devoxelised with the stored min and max."""
    fb.fcgs()
    from model.gpcc_utils import devoxelize, gpcc_decode, read_ply_geo_bin, sorted_voxels

    head = np.frombuffer(data[:24], dtype=np.float32)
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        (folder / "compressed.bin").write_bytes(data[24:])
        gpcc_decode(decoder_path=str(fb.TMC3), bin_path=str(folder / "compressed.bin"),
                    recon_path=str(folder / "voxelized_means.ply"))
        vox = sorted_voxels(read_ply_geo_bin(ply_path=str(folder / "voxelized_means.ply")).astype(np.float32))
    return torch.from_numpy(devoxelize(vox, head[:3], head[3:])).to(device)


# ---------------------------------------------------------------- main symbols

def _components(model, extras: dict, stream: str, r: dict) -> tuple:
    """(means, scales, probs) of the mixture for rows r: FCGS's components, plus the arm's (if any)."""
    from .fcgs_dict import fcgs_components

    comps = fcgs_components(model, stream, r)
    if stream in extras:
        comps.append(extras[stream](r))
    probs = torch.softmax(torch.stack([c[2] for c in comps], -1), -1)
    return [c[0] for c in comps], [c[1] for c in comps], [probs[..., k] for k in range(len(comps))]


def _symbols(p: dict, stream: str) -> tuple:
    """(hyperprior symbols, symbols, steps) of a stream (fcgs_dict._stream_tensors; fea's steps of 1 as a view, not
    a part's 1M x 256 floats)."""
    from .fcgs_dict import _stream_tensors

    hyper, x, q = _stream_tensors(p, stream)
    return hyper, x, (x.new_ones(1, x.shape[1]).expand(x.shape[0], -1) if q is None else q)


def _contexts(grids, built, rows: torch.Tensor) -> torch.Tensor:
    part = grids.read(built, grids.xyz[rows]) if built is not None else \
        grids.xyz.new_zeros(len(rows), 12 * grids.width)
    return torch.cat([part, grids.freq[rows]], -1)


def _scalar(v: int, device) -> torch.Tensor:
    return torch.tensor([float(v)], dtype=torch.float32, device=device)


class _Writer:
    """The encoder's side of code_stream: codes the true symbols of each block (zigzag lo, hi - lo, sub-streams)
    and gives back the values the decoder will compute for them."""

    def __init__(self, truth: dict, chunks: dict):
        self.truth, self.chunks, self.out = truth, chunks, bytearray()

    def block(self, stream: str, rows: torch.Tensor, cols: torch.Tensor, means: list, scales: list, probs: list,
              qb: torch.Tensor) -> torch.Tensor:
        ints = torch.round(self.truth[stream][rows][:, cols].contiguous().view(-1) / qb)
        lo, hi = int(ints.min().item()), int(ints.max().item())
        assert hi - lo < 32767, (stream, lo, hi)
        idx = (ints - lo).to(torch.int16)
        lower = mixture_lower(means, scales, probs, qb, _scalar(lo, qb.device), _scalar(hi, qb.device))
        put_varint(self.out, zigzag(lo))
        put_varint(self.out, hi - lo)
        self.out += code_block(idx, lower, self.chunks[stream])
        return (idx.to(torch.float32) + lo) * qb

    def take(self) -> bytes:
        out, self.out = bytes(self.out), bytearray()
        return out


class _Reader:
    """The decoder's side of code_stream."""

    def __init__(self, data: bytes, chunk: int):
        self.data, self.chunk, self.pos = data, chunk, 0

    def block(self, stream: str, rows: torch.Tensor, cols: torch.Tensor, means: list, scales: list, probs: list,
              qb: torch.Tensor) -> torch.Tensor:
        lo, self.pos = get_varint(self.data, self.pos)
        lo = unzigzag(lo)
        span, self.pos = get_varint(self.data, self.pos)
        lower = mixture_lower(means, scales, probs, qb, _scalar(lo, qb.device), _scalar(lo + span, qb.device))
        sym, self.pos = decode_block(self.data, self.pos, lower, self.chunk)
        return (sym + lo) * qb

    def done(self) -> None:
        assert self.pos == len(self.data), (self.pos, len(self.data))


@torch.no_grad()
def code_stream(arm, dec: dict, stream: str, coder, piece: int, part_key: str) -> None:
    """A stream's main symbols in the decoder's order (spatial group, piece of rows, channel group), every
    probability computed from `dec` (the decoder's state; the encoder's copy of it), each block written or read by
    `coder` (_Writer, _Reader); dec's symbols of the stream are filled in place with the decoder's values (and, for
    feq, its rows of fe_final as they come; after fea, the colours FCGS decodes from the latents)."""
    from .fcgs_dict import _decode_fea_colours, channel_groups
    from .fcgs_entropy import Grids

    hyper, x, q = _symbols(dec, stream)          # x: dec's own tensor (zeros until decoded), filled in place
    grids = Grids(arm.model, dec, stream)
    groups = [torch.tensor(c, device=x.device) for c in channel_groups(stream)]
    feq_rows = dec["mask_feq"].nonzero()[:, 0]
    arm.dec = dec                                # (an arm may read what other streams have decoded)
    state = arm.begin_stream(stream, grids, x, q, part_key, piece)
    for g in range(4):
        lo_g, hi_g = grids.cum[g], grids.cum[g + 1]
        if hi_g <= lo_g:
            continue
        built = grids.build(g) if g > 0 else None
        for i in range(lo_g, hi_g, piece):
            rows = torch.arange(i, min(i + piece, hi_g), device=x.device)
            ctx = _contexts(grids, built, rows)
            feats = arm.begin_piece(state, g, i, rows)
            def block(sub: torch.Tensor, means: list, scales: list, probs: list) -> torch.Tensor:
                qb = q[rows][:, sub].contiguous().view(-1)
                values = coder.block(stream, rows, sub, means, scales, probs, qb).view(len(rows), len(sub))
                x[rows[:, None], sub[None, :]] = values
                return values

            for j, cols in enumerate(groups):
                r = {"ctx": ctx, "hyper": hyper[rows], "x": x[rows], "q": q[rows]}
                arm.group(stream, r, j, cols, state, feats, g, rows, block)
            if stream == "feq":                  # later groups' grids read the decoded colours
                dec["fe_final"][feq_rows[rows]] = x[rows]
            del ctx, feats
        del built
    if stream == "fea":
        dec["fe_final"][dec["mask_fea"]] = _decode_fea_colours(arm.model, x)


# ---------------------------------------------------------------- parts

def _steps(model, n: int, n_feq: int) -> tuple:
    """compress()'s quantisation steps (fcgs_entropy.prepare)."""
    def step(base, ad):
        return (base * ad[:, 0:1] + ad[:, 1:2]) * (1 + torch.tanh(ad[:, 2:3]))

    q_fe = step(model.Q_fe, model.ad_fe).repeat(n_feq, 48)
    q_geo = torch.cat([step(model.Q_op, model.ad_op).repeat(n, 1), step(model.Q_sc, model.ad_sc).repeat(n, 3),
                       step(model.Q_ro, model.ad_ro).repeat(n, 4)], -1)
    return q_fe, q_geo


def _order(n: int) -> torch.Tensor:
    """prepare's row order: torch.manual_seed(1), randperm."""
    torch.manual_seed(1)
    return torch.randperm(n)


def decoder_state(model, xyz: torch.Tensor, mask_fea: torch.Tensor, hyper: dict) -> dict:
    """What the decoder knows before the main symbols, as `prepare` lays it out: positions (prepare's row order),
    the mask, the groups, the steps, the hyperprior symbols; the main symbols and colours as zeros."""
    from .fcgs_entropy import _groups, _rows_apply

    fm = fb.fcgs()
    device = xyz.device
    n = xyz.shape[0]
    _, norm_xyz, _ = fm.normalize_xyz(xyz, K=model.norm_radius)
    mask_feq = ~mask_fea
    n_fea, n_feq = int(mask_fea.sum()), int(mask_feq.sum())
    sn = _groups(n)
    q_fe, q_geo = _steps(model, n, n_feq)
    return {"n": n, "norm_xyz": norm_xyz, "freq": _rows_apply(model.freq_enc, norm_xyz), "mask_fea": mask_fea,
            "mask_feq": mask_feq, "sn": sn, "kn": [int(mask_fea[:s].sum()) for s in sn],
            "tn": [int(mask_feq[:s].sum()) for s in sn], "q_fe": q_fe, "q_geo": q_geo, "determ": True,
            "lat_q": torch.zeros(n_fea, 256, device=device), "fe_q": torch.zeros(n_feq, 48, device=device),
            "geo_q": torch.zeros(n, 8, device=device), "fe_final": torch.zeros(n, 48, device=device), **hyper}


def part_digests(xyz_perm, mask_fea, syms: dict, fe_final, geo_q) -> dict:
    return {"xyz": digest(xyz_perm), "mask": digest(mask_fea), **{k: digest(v) for k, v in syms.items()},
            "fe_final": digest(fe_final), "geo_q": digest(geo_q)}


SYMBOLS = ("lat_hyp_q", "fe_hyp_q", "geo_hyp_q", "lat_q", "fe_q", "geo_q")


@torch.no_grad()
def encode_part(arm, xyz: torch.Tensor, fea: torch.Tensor, chunk: int, piece: int, part_key: str,
                chunk_fea: int | None = None) -> tuple:
    """(streams, digests {"decoder", "fcgs"}, seconds) of one part."""
    from .fcgs_entropy import prepare

    model = arm.model
    t = {"start": time.time()}
    p = prepare(model, xyz, fea)
    t["prepare"] = time.time()
    streams = {"xyz": encode_positions(p["xyz_sorted"])}
    positions = decode_positions(streams["xyz"], device=p["xyz_sorted"].device)
    assert torch.equal(positions, p["xyz_sorted"]), "the decoder's positions differ from the encoder's"
    t["xyz"] = time.time()
    streams["mask"] = encode_mask(p["mask_fea"], chunk)
    hyper = {}
    for s in STREAMS:
        key, _, prior = HYPER[s]
        streams[f"{s}_hyp"], hyper[key] = encode_factorized(p[key], getattr(model, prior)._logits_cumulative,
                                                            model.Q, chunk)
    t["side"] = time.time()
    order = _order(positions.shape[0])
    fcgs = part_digests(p["xyz_sorted"][order], p["mask_fea"], {k: p[k] for k in SYMBOLS}, p["fe_final"],
                        p["geo_q"])
    truth = {s: _symbols(p, s)[1] for s in STREAMS}           # p's own tensors (no copy)
    mask_fea = p["mask_fea"]
    del p                                        # the true symbols stay (truth); prepare's other tensors go
    torch.cuda.empty_cache()
    xyz_perm = positions[order]
    dec = decoder_state(model, xyz_perm, mask_fea, hyper)
    arm.begin_part(xyz_perm)
    writer = _Writer(truth, {"fea": chunk_fea or chunk, "feq": chunk, "geo": chunk})
    for s in STREAMS:
        code_stream(arm, dec, s, writer, piece, part_key)
        streams[s] = writer.take()
        if s == "feq":
            dec["fe_final"][dec["mask_feq"]] = dec["fe_q"]
        t[s] = time.time()
    arm.end_part(dec)
    mirror = part_digests(xyz_perm, dec["mask_fea"], {k: dec[k] for k in SYMBOLS}, dec["fe_final"], dec["geo_q"])
    return streams, {"decoder": mirror, "fcgs": fcgs}, _seconds(t)


def _seconds(t: dict) -> dict:
    keys = list(t)
    return {k: round(t[k] - t[keys[i]], 3) for i, k in enumerate(keys[1:])}


@torch.no_grad()
def decode_part(arm, streams: dict, chunk: int, piece: int, part_key: str, device="cuda",
                chunk_fea: int | None = None) -> tuple:
    """(xyz [N, 3], attributes [N, 56] as FCGS's decomprss returns them, digests, seconds) of one part."""
    model = arm.model
    t = {"start": time.time()}
    positions = decode_positions(streams["xyz"], device=device)
    n = positions.shape[0]
    xyz = positions[_order(n)]
    t["xyz"] = time.time()
    mask_fea = decode_mask(streams["mask"], n, chunk, device)
    n_fea = int(mask_fea.sum())
    hyper = {}
    for s, rows in (("fea", n_fea), ("feq", n - n_fea), ("geo", n)):
        key, channels, prior = HYPER[s]
        hyper[key] = decode_factorized(streams[f"{s}_hyp"], getattr(model, prior)._logits_cumulative, model.Q, rows,
                                       channels, chunk, device)
    dec = decoder_state(model, xyz, mask_fea, hyper)
    arm.begin_part(xyz)
    t["side"] = time.time()
    for s in STREAMS:
        reader = _Reader(streams[s], (chunk_fea or chunk) if s == "fea" else chunk)
        code_stream(arm, dec, s, reader, piece, part_key)
        reader.done()
        if s == "feq":
            dec["fe_final"][dec["mask_feq"]] = dec["fe_q"]
        t[s] = time.time()
    arm.end_part(dec)
    dig = part_digests(xyz, mask_fea, {k: dec[k] for k in SYMBOLS}, dec["fe_final"], dec["geo_q"])
    return xyz, torch.cat([dec["fe_final"], dec["geo_q"]], -1), dig, _seconds(t)


# ---------------------------------------------------------------- scenes

def scene_parts(ply: Path, rows: int | None = None) -> list[tuple]:
    """(xyz, fea) of each part, on the CPU (fcgs_train.parts_of's split); `rows` keeps only the first rows of each
    part (for tests)."""
    xyz, fea = fb.read_gaussians_cpu(ply)
    out = []
    for k in range(int(math.ceil(xyz.shape[0] / fb.STEP))):
        sl = slice(k * fb.STEP, (k + 1) * fb.STEP)
        a, b = xyz[sl], fea[sl]
        if rows is not None:
            a, b = a[:rows], b[:rows]
        out.append((a, b))
    return out


def part_key(k: int) -> str:
    """The key of part k's candidate draws (R): known to the decoder without a byte."""
    return f"part{k}"


def encode(ply: Path, out: Path, arm: str, lam: float | None = None, checkpoint: str | None = None,
           config: str | None = None, chunk: int = CHUNK, piece: int | None = None, max_parts: int | None = None,
           rows: int | None = None, chunk_fea: int | None = None) -> dict:
    """scene.ply -> scene.bin; beside it scene.bin.json (the encoder's digests and times; not part of the rate)."""
    a = load_arm(arm, lam, checkpoint, config)
    lam = arm_lam(a, lam)
    piece = piece or a.piece
    chunk_fea = chunk_fea or chunk
    a.begin_scene()
    parts, digests, seconds = [], [], []
    for k, (xyz, fea) in enumerate(scene_parts(ply, rows)):
        if max_parts is not None and k >= max_parts:
            break
        streams, dig, sec = encode_part(a, xyz.cuda(), fea.cuda(), chunk, piece, part_key(k), chunk_fea)
        parts.append(streams)
        digests.append(dig)
        seconds.append(sec)
        torch.cuda.empty_cache()
    data = write_container(arm, a.identity(), lam, chunk, piece, parts, chunk_fea)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    info = {"ply": str(ply), "arm": arm, "lam": lam, "checkpoint": checkpoint, "chunk": chunk,
            "chunk_fea": chunk_fea, "piece": piece,
            "rows": rows, "bytes": len(data), "ledger": ledger(data), "digests": digests, "seconds": seconds,
            "peak_gib": torch.cuda.max_memory_allocated() / 2 ** 30}
    Path(str(out) + ".json").write_text(json.dumps(info, indent=1))
    return info


def decode(path: Path, out: Path, checkpoint: str | None = None, config: str | None = None) -> dict:
    """scene.bin -> decoded.pt ({"xyz", "fea"} of the whole scene, parts in order) and decoded.pt.json."""
    data = path.read_bytes()
    c = read_container(data)
    a = load_arm(c["arm"], c["lam"], checkpoint, config)
    assert a.identity() == c["model_id"], "not the network this file was coded with"
    a.begin_scene()
    xyzs, feas, digests, seconds = [], [], [], []
    for k, streams in enumerate(c["parts"]):
        xyz, fea, dig, sec = decode_part(a, streams, c["chunk"], c["piece"], part_key(k), chunk_fea=c["chunk_fea"])
        xyzs.append(xyz.cpu())
        feas.append(fea.cpu())
        digests.append(dig)
        seconds.append(sec)
        torch.cuda.empty_cache()
    torch.save({"xyz": torch.cat(xyzs), "fea": torch.cat(feas)}, out)
    info = {"bin": str(path), "bytes": len(data), "digests": digests, "seconds": seconds,
            "peak_gib": torch.cuda.max_memory_allocated() / 2 ** 30}
    Path(str(out) + ".json").write_text(json.dumps(info, indent=1))
    return info


def check(path: Path, decoded: Path) -> dict:
    """Whether every part's decoded positions, mask, symbols, colours and geometry equal the encoder's copy of the
    decoder's state ("all_equal": the codec decodes what it coded) and FCGS's own ("fcgs_equal"), by their
    digests."""
    enc = json.loads(Path(str(path) + ".json").read_text())
    dec = json.loads(Path(str(decoded) + ".json").read_text())
    assert enc["bytes"] == dec["bytes"] == path.stat().st_size
    out = {"parts": len(enc["digests"])}
    for name, side in (("all_equal", "decoder"), ("fcgs_equal", "fcgs")):
        rows = [{k: e[side][k] == d[k] for k in e[side]} for e, d in zip(enc["digests"], dec["digests"])]
        out[name] = len(rows) == len(dec["digests"]) == out["parts"] and all(all(r.values()) for r in rows)
        out[f"per_part_{side}"] = rows
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="gsclab.fcgs_codec")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("encode")
    e.add_argument("ply", type=Path)
    e.add_argument("out", type=Path)
    e.add_argument("--arm", required=True)
    e.add_argument("--lam", type=float)
    e.add_argument("--checkpoint")
    e.add_argument("--config")
    e.add_argument("--chunk", type=int, default=CHUNK)
    e.add_argument("--chunk-fea", type=int, help="fea's main symbols' sub-stream size (default: --chunk)")
    e.add_argument("--piece", type=int)
    e.add_argument("--parts", type=int)
    e.add_argument("--rows", type=int)
    d = sub.add_parser("decode")
    d.add_argument("bin", type=Path)
    d.add_argument("out", type=Path)
    d.add_argument("--checkpoint")
    d.add_argument("--config")
    c = sub.add_parser("check")
    c.add_argument("bin", type=Path)
    c.add_argument("decoded", type=Path)
    led = sub.add_parser("ledger")
    led.add_argument("bin", type=Path)
    a = ap.parse_args(argv)
    fraction = os.environ.get("GSCLAB_GPU_FRACTION")
    if fraction and a.cmd in ("encode", "decode"):
        torch.cuda.set_per_process_memory_fraction(float(fraction))
    if a.cmd == "encode":
        info = encode(a.ply, a.out, a.arm, a.lam, a.checkpoint, a.config, a.chunk, a.piece, a.parts, a.rows,
                      a.chunk_fea)
        print(json.dumps({k: info[k] for k in ("bytes", "ledger", "seconds", "peak_gib")}))
    elif a.cmd == "decode":
        info = decode(a.bin, a.out, a.checkpoint, a.config)
        print(json.dumps({k: info[k] for k in ("bytes", "seconds", "peak_gib")}))
    elif a.cmd == "check":
        r = check(a.bin, a.decoded)
        print(json.dumps({k: r[k] for k in ("parts", "all_equal", "fcgs_equal")}))
        return 0 if r["all_equal"] else 1
    else:
        print(json.dumps(ledger(a.bin.read_bytes())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
