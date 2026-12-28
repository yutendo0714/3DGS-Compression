"""The single-file codec's arm (gsclab.fcgs_codec) of the readers of gsclab.fcgs_combined_reader over E084's memory M, E085's S,
E087's W or the memories without a head R, Rn, Rp (fcgs_scene_errors.Reach): `E092:<memory>.<E|V|C|F>[P][A][D][K][G][L].<form>`, with a checkpoint of gsclab.fcgs_combined_train. Everything a mixture reads is made of the
decoder's own rows: the part's and, for S and W, those of the scene's earlier parts, beside what FM predicted at each of them. With
the update by the row's symbols feq's and geo's channel groups are coded block by block (fcgs_combined_reader.Order), a coder call
per block. `...<form>@head=1e-3+ramp=64+replay=3`: the readers go on learning on the files once they are decoded (gsclab.fcgs_head_learning,
gsclab.fcgs_replay; the words after the @ are its `learn`), the encoder and the decoder alike. `...<form>+AJ`: a refined head (gsclab.fcgs_refined_reader; one
with a third stage, T, has no Gaussian mixture to give FCGS's coder: gsclab.fcgs_quick_codec codes it).
"""
from __future__ import annotations

import hashlib

import torch

from . import fcgs_codec as C
from . import fcgs_combined_train as CT
from . import fcgs_scene_errors as SE
from .fcgs_error_memory import LIVE, Columns, Kept, in_steps, moments
from .fcgs_error_train import PIECE, group_lists, rounded
from .fcgs_final import coordinates_of, install, learning
from .fcgs_head_learning import LearningReader, split
from .fcgs_memory import NEAR
from .fcgs_memory_train import base_components, mixture_lists
from .fcgs_replay import in_white
from .fcgs_sites import sites, told
from .fcgs_third_stage import has_third


def reads_errors(reader) -> bool:
    """Whether the head is asked with what FM predicted at the candidates (`own`; the judge J of a refined head reads it too). A head without it reads the candidates' symbols only."""
    return bool(reader.own) or "J" in getattr(reader, "letters", "")


class NothingKept:
    """In the place of a part's fcgs_error_memory.Kept and of the earlier parts' fcgs_scene_errors.KeptScene, for a head that `reads_errors` not: nothing is written down of FM's predictions at the
    decoded rows (4 bytes a live channel of every row), and where the features ask for them there are zeros, which such a head never looks at (fcgs_error_memory's `candidates`)."""

    def __init__(self, channels: int, device):
        self.none = torch.zeros(1, channels, dtype=torch.float16, device=device)
        self.e = self.lk = self

    def __getitem__(self, at: torch.Tensor) -> torch.Tensor:
        return self.none.new_zeros(*at.shape, self.none.shape[1])

    def at(self, rows) -> tuple:
        return self.none, self.none

    def write(self, *what) -> None:
        pass

    add = write


class CombinedArm(C.SceneArm):
    """The arm's networks see pieces of PIECE rows, as in the measurement; a coder call holds the rows of `file_rows / PIECE` of
    them (`piece`: a piece of the file), so that a block of one channel does not pay for its call every 2,048 symbols."""

    def __init__(self, name: str, model, extras: dict, heads: dict, cfg: dict, memory: str, readers: dict, file_rows: int = PIECE):
        super().__init__(name, model, extras, heads, cfg, "scene")
        self.memory, self.readers, self.scene = memory, readers, SE.of_scene(heads["geo"])
        assert self.piece == PIECE and file_rows % PIECE == 0, (self.piece, file_rows)
        self.piece = file_rows

    def identity(self) -> bytes:
        h = hashlib.sha256(super().identity() + self.memory.encode())
        h.update("".join(f"{s} {r.bank} {r.grow} {r.chunk} {r.real}" for s, r in sorted(self.heads.items()) if isinstance(r, SE.Reach)).encode())
        for s, reader in sorted(self.readers.items()):
            h.update(f"{s} {reader.form} {reader.own} {reader.post} {reader.past} {reader.blind} {reader.copies} {reader.bare} {reader.gaps} "
                     f"{reader.size} {reader.alone} {reader.colour} {reader.pick} {reader.around} {reader.local}".encode())
            if isinstance(reader, LearningReader):
                h.update(f"{sorted(reader.learn.items())} {reader.rates} {reader.clip} {reader.step} {reader.rows}".encode())
                h.update(getattr(reader, "way", "").encode())
            h.update(getattr(reader, "letters", "").encode())
            for key, value in sorted((getattr(reader, "start", None) or reader.state_dict()).items()):                # (a learning reader's: as trained)
                h.update(key.encode() + value.detach().cpu().contiguous().numpy().tobytes())
        return h.digest()[:8]

    def begin_scene(self) -> None:
        super().begin_scene()
        device = next(self.model.parameters()).device
        self.records, self.kept, self.part = {s: SE.KeptScene() if reads_errors(r) else NothingKept(len(LIVE[s]), device) for s, r in self.readers.items()}, {}, -1
        self.seen, self.around = [], []                                 # (of the earlier parts: what the cues read of them; the lie of the positions, the part's last)

    def begin_part(self, xyz: torch.Tensor) -> None:
        self.part += 1
        self.views, self.frame, lies = {s: None for s in C.STREAMS}, None, any(r.around for r in self.readers.values())
        if self.scene or SE.in_real(self.heads["geo"]) or lies:
            self.frame = C.scene_frame(self.model, xyz)
            self.world = self.frame[0]
        if lies:
            self.around.append(self.lie(self.world))
        if self.scene:
            self.views = {s: SE.bank_view(self.heads[s], self.banks[s], self.frame) for s in C.STREAMS}

    def lie(self, world: np.ndarray) -> dict:
        """The surroundings of the part's positions (gsclab.fcgs_sites)."""
        return sites(world)

    def end_part(self, dec: dict) -> None:
        """S and W: the part's rows, symbols and predictions join the memory of the later parts."""
        if self.scene:
            super().end_part(dec)
            for s in C.STREAMS:
                self.records[s].add(self.kept[s].e, self.kept[s].lk)
            self.seen.append({k: dec[k].cpu() for k in ("fe_final", "mask_fea", "mask_feq")})
        self.kept = {}

    def begin_stream(self, stream: str, grids, x: torch.Tensor, q: torch.Tensor, part_key: str, piece: int) -> dict:
        cum, col, view = [int(c) for c in grids.cum], Columns(stream, x.device), self.views[stream]
        self.kept[stream] = Kept(SE.read_rows(self.heads[stream], cum, self.scene), len(col.live), x.device) if reads_errors(self.readers[stream]) else NothingKept(len(col.live), x.device)
        before, reader = self.seen if view is not None else [], self.readers[stream]              # (every colour of the part is decoded before geo's first symbol)
        if hasattr(reader, "begin_stream"):
            reader.begin_stream(self.part, q[0][col.live])
        makers = SE.cue_makers(stream, [*before, self.dec], self.around[-1 - len(before):] if reader.around else None, reader.colour, x.device)
        return {"stream": stream, "x": x, "q": q, "view": view, "col": col, "kept": self.kept[stream], "earlier": self.records[stream],
                "pos": SE.positions(self.heads[stream], grids, cum, view, self.frame), "makers": makers, "cum": cum}

    def begin_piece(self, state: dict, g: int, i: int, rows: torch.Tensor) -> list:
        """Per PIECE rows: their slice of the piece, their candidates and what their symbols said so far."""
        out, x, s = [], state["x"], state["stream"]
        for a in range(0, len(rows), PIECE):
            here = slice(a, min(a + PIECE, len(rows)))
            rows_np = rows[here].cpu().numpy()
            found = state["pos"].near(rows_np, NEAR)
            offsets, has = state["pos"].offsets(rows_np, found), bool(found["valid"].all())
            assert has or not found["valid"].any(), (s, g, i)
            none = None if has else SE.read(self.heads[s], x, state["q"][0], found, offsets, x.device, state["view"])
            cues = told(state["makers"], rows[here], found if has else None)
            out.append({"rows": here, "found": found, "offsets": offsets, "none": none, "evidence": self.readers[s].begin(len(rows_np), x.device), "cues": cues})
        assert len({p["none"] is None for p in out}) == 1, (s, g, i)     # all of the piece's rows have a memory, or none
        return out

    def group(self, stream: str, r: dict, j: int, cols: torch.Tensor, state: dict, feats: list, g: int, rows: torch.Tensor, block) -> None:
        q, col, head, reader = r["q"][0], state["col"], self.heads[stream], self.readers[stream]
        assert not has_third(reader), "FCGS's coder takes Gaussian mixtures: gsclab.fcgs_quick_codec codes a head with a third stage"
        own, none = col.own[j], feats[0]["none"] is not None and not reader.bare
        for p in feats:
            piece = {k: v[p["rows"]] for k, v in r.items()}
            p["comps"], ys = base_components(self.model, self.extras[stream], stream, piece)
            p["unit"], p["sub"] = piece["q"][:, cols], [(m[:, cols], s[:, cols], lg[:, cols]) for m, s, lg in p["comps"]]
            if p["none"] is not None:                                      # no memory yet: the memory's outputs, its weight at zero
                p["mem"] = None if isinstance(head, SE.Reach) else head(ys, p["none"], q)[j]
                f = SE.bare_features(col, head, p["comps"], ys, q) if reader.bare else None
            else:
                f, mem = SE.features(stream, col, head, p["comps"], ys, state["x"], q, p["found"], p["offsets"], state["kept"], state["view"],
                                     state["earlier"])
                p["mem"] = mem[j]
            p["f"] = None if none else rounded({**f, **p["cues"]})
            p["now"] = None if none else reader.group(p["f"], j)

        def call(columns: torch.Tensor, lists: list) -> list:
            """One coder call for the whole piece of the file; its values [n, columns] per PIECE rows."""
            values = block(columns, *([torch.cat(k) for k in zip(*(one[i] for one in lists))] for i in range(3)))
            return [values[p["rows"]] for p in feats]

        def lists_of(means: torch.Tensor, scales: torch.Tensor, probs: torch.Tensor) -> tuple:
            return tuple([t[..., k].contiguous().view(-1) for k in range(t.shape[-1])] for t in (means, scales, probs))

        mine = [b for b, k in enumerate(reader.by_block.group.tolist()) if k == j]
        if none:
            call(cols, [mixture_lists(p["sub"], p["mem"]) for p in feats])
        elif reader.blocked:                                               # a coder call per block, before them the channels that never move
            still = torch.ones(len(cols), dtype=torch.bool, device=cols.device)
            still[own] = False
            still = still.nonzero()[:, 0]
            if len(still):
                under = [[torch.stack(t, -1).view(len(p["unit"]), len(cols), -1)[:, still] for t in mixture_lists(p["sub"], p["mem"])] for p in feats]
                call(cols[still], [lists_of(*u) for u in under])
            for b in mine:
                inside, lists = own[reader._inside(j, b)], []
                for p in feats:
                    p["step"] = p["unit"][:, inside]
                    means, scales, probs = reader.block(p["now"], p["evidence"], b)
                    lists.append(lists_of(means * p["step"][..., None], scales * p["step"][..., None], probs))
                for p, values in zip(feats, call(cols[inside], lists)):
                    reader.decoded(p["now"], p["evidence"], b, torch.round(values / p["step"]))
        else:
            assert len(mine) == 1 or not reader.updates, (stream, j, mine)
            lists = []
            for p in feats:
                now = p["now"]
                got = reader.block(now, p["evidence"], mine[0]) if reader.updates else tuple(now["one"][k] for k in ("means", "scales", "probs"))
                lists.append(group_lists(col, j, p["unit"], p["sub"], p["mem"], got))
            for p, values in zip(feats, call(cols, lists)):
                if reader.updates:
                    reader.decoded(p["now"], p["evidence"], mine[0], torch.round(values[:, own] / p["unit"][:, own]))
        if (g < 3 or self.scene or SE.of_window(head)) and j == len(col.here) - 1 and reads_errors(reader):              # the rows are decoded: later ones may read what FM predicted there
            for p in feats:
                here = rows[p["rows"]]
                steps = torch.round(state["x"][here][:, col.live] / q[col.live])
                state["kept"].write(here, slice(None), steps, *moments(*in_steps(p["comps"], q, col.live)))
        if hasattr(reader, "follow") and j == len(col.here) - 1:           # (the last group's features are the whole row's)
            for p in feats:
                here = rows[p["rows"]]
                reader.follow(p["f"], torch.round(state["x"][here][:, col.live] / q[col.live]), int(here[0]) - state["cum"][g], state["cum"][g + 1] - state["cum"][g])


def load(arm: str, checkpoint: str) -> CombinedArm:
    """The arm `E092:<memory>.<reader>[@<learn>]` of a checkpoint of gsclab.fcgs_combined_train."""
    install()
    memory, name = arm.split(":", 1)[1].split(".", 1)
    name, learn = split(name)
    readers, cfg = CT.load_readers(str(checkpoint), [name])
    assert cfg["memory"] == memory, (arm, cfg["memory"])
    seed = int(cfg["seed"])
    base = {"arm": memory, "seed": seed, "eval_chunk": PIECE, "candidates": NEAR} if memory in CT.REACH else \
        dict(torch.load(CT.checkpoint_of(memory, seed), map_location="cpu", weights_only=False)["cfg"])
    model, extras, heads = CT.frozen(memory, seed, cfg)
    per = learning(readers[name], learn, extras, cfg, name, white=coordinates_of(checkpoint, name) if in_white(learn) else None) if learn else readers[name]
    out = CombinedArm(arm, model, extras, heads, base, memory, per, CT.file_rows_of(cfg))
    out.lam = CT.lam_of(cfg)                                               # (the rate of its FM, for a header that names it: gsclab.fcgs_quick_codec)
    return out
