"""The single-file codec's arm (gsclab.fcgs_codec) of the readers of gsclab.fcgs_combined_reader over E084's memory M, E085's S or
E087's W: `E092:<M|S|W>.<E|V|C|F>[P][A].<form>`, with a checkpoint of gsclab.fcgs_combined_train. Everything a mixture reads is made of the
decoder's own rows: the part's and, for S and W, those of the scene's earlier parts, beside what FM predicted at each of them. With
the update by the row's symbols feq's and geo's channel groups are coded block by block (fcgs_combined_reader.Order), a coder call
per block.
"""
from __future__ import annotations

import hashlib

import torch

from . import fcgs_codec as C
from . import fcgs_combined_train as CT
from . import fcgs_scene_errors as SE
from .fcgs_error_memory import Columns, Kept, in_steps, moments
from .fcgs_error_train import PIECE, group_lists, rounded
from .fcgs_memory import NEAR
from .fcgs_memory_train import base_components, mixture_lists


class CombinedArm(C.SceneArm):
    def __init__(self, name: str, model, extras: dict, heads: dict, cfg: dict, memory: str, readers: dict):
        super().__init__(name, model, extras, heads, cfg, "scene")
        self.memory, self.readers, self.scene = memory, readers, memory != "M"
        assert self.piece == PIECE, self.piece

    def identity(self) -> bytes:
        h = hashlib.sha256(super().identity() + self.memory.encode())
        for s, reader in sorted(self.readers.items()):
            h.update(f"{s} {reader.form} {reader.own} {reader.post} {reader.past} {reader.blind} {reader.copies} {reader.bare} {reader.gaps}".encode())
            for key, value in sorted(reader.state_dict().items()):
                h.update(key.encode() + value.detach().cpu().contiguous().numpy().tobytes())
        return h.digest()[:8]

    def begin_scene(self) -> None:
        super().begin_scene()
        self.records, self.kept = {s: SE.KeptScene() for s in C.STREAMS}, {}

    def begin_part(self, xyz: torch.Tensor) -> None:
        if self.scene:
            super().begin_part(xyz)
        else:
            self.views = {s: None for s in C.STREAMS}

    def end_part(self, dec: dict) -> None:
        """S and W: the part's rows, symbols and predictions join the memory of the later parts."""
        if self.scene:
            super().end_part(dec)
            for s in C.STREAMS:
                self.records[s].add(self.kept[s].e, self.kept[s].lk)
        self.kept = {}

    def begin_stream(self, stream: str, grids, x: torch.Tensor, q: torch.Tensor, part_key: str, piece: int) -> dict:
        cum, col, view = [int(c) for c in grids.cum], Columns(stream, x.device), self.views[stream]
        self.kept[stream] = Kept(SE.read_rows(self.heads[stream], cum, self.scene), len(col.live), x.device)
        return {"stream": stream, "x": x, "q": q, "view": view, "col": col, "kept": self.kept[stream], "earlier": self.records[stream],
                "pos": SE.positions(self.heads[stream], grids, cum, view)}

    def begin_piece(self, state: dict, g: int, i: int, rows: torch.Tensor) -> dict:
        rows_np, x, s = rows.cpu().numpy(), state["x"], state["stream"]
        found = state["pos"].near(rows_np, NEAR)
        offsets, has = state["pos"].offsets(rows_np, found), bool(found["valid"].all())
        assert has or not found["valid"].any(), (s, g, i)
        none = None if has else SE.read(self.heads[s], x, state["q"][0], found, offsets, x.device, state["view"])
        return {"found": found, "offsets": offsets, "none": none, "evidence": self.readers[s].begin(len(rows), x.device)}

    def group(self, stream: str, r: dict, j: int, cols: torch.Tensor, state: dict, feats: dict, g: int, rows: torch.Tensor, block) -> None:
        comps, ys = base_components(self.model, self.extras[stream], stream, r)
        q, col, head, reader = r["q"][0], state["col"], self.heads[stream], self.readers[stream]
        sub, unit = [(m[:, cols], s[:, cols], lg[:, cols]) for m, s, lg in comps], r["q"][:, cols]
        if feats["none"] is not None and not reader.bare:                  # no memory yet: the memory's outputs, its weight at zero
            block(cols, *mixture_lists(sub, head(ys, feats["none"], q)[j]))
        else:
            if feats["none"] is not None:
                f, mem = SE.bare_features(col, head, comps, ys, q), head(ys, feats["none"], q)
            else:
                f, mem = SE.features(stream, col, head, comps, ys, state["x"], q, feats["found"], feats["offsets"], state["kept"],
                                     state["view"], state["earlier"])
            now = reader.group(rounded(f), j)
            mine = [b for b, k in enumerate(reader.by_block.group.tolist()) if k == j]
            if reader.updates and len(mine) > 1:        # a coder call per block of channels (all of the group's channels move)
                for b in mine:
                    inside = reader._inside(j, b)
                    means, scales, probs = reader.block(now, feats["evidence"], b)
                    step = unit[:, inside]
                    values = block(cols[inside], *([t[..., k].contiguous().view(-1) for k in range(t.shape[-1])]
                                                   for t in (means * step[..., None], scales * step[..., None], probs)))
                    reader.decoded(now, feats["evidence"], b, torch.round(values / step))
            else:
                got = reader.block(now, feats["evidence"], mine[0]) if reader.updates else tuple(now["one"][k] for k in ("means", "scales", "probs"))
                values = block(cols, *group_lists(col, j, unit, sub, mem[j], got))
                if reader.updates:
                    own = col.own[j]
                    reader.decoded(now, feats["evidence"], mine[0], torch.round(values[:, own] / unit[:, own]))
        if (g < 3 or self.scene) and j == len(col.here) - 1:               # the rows are decoded: later ones may read what FM predicted there
            steps = torch.round(state["x"][rows][:, col.live] / q[col.live])
            state["kept"].write(rows, slice(None), steps, *moments(*in_steps(comps, q, col.live)))


def load(arm: str, checkpoint: str) -> CombinedArm:
    """The arm `E092:<memory>.<reader>` of a checkpoint of gsclab.fcgs_combined_train."""
    memory, name = arm.split(":", 1)[1].split(".", 1)
    readers, cfg = CT.load_readers(str(checkpoint), [name])
    assert cfg["memory"] == memory, (arm, cfg["memory"])
    seed = int(cfg["seed"])
    base = dict(torch.load(CT.checkpoint_of(memory, seed), map_location="cpu", weights_only=False)["cfg"])
    return CombinedArm(arm, *CT.frozen(memory, seed), base, memory, readers[name])
