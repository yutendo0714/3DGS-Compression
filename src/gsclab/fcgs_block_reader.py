"""The combined head asked block by block (the quick codec's Steps), with its local regression (gsclab.fcgs_local, the letter L) worked out for that.

The regression of a row is one factor P = L L^T of its 64 neighbours' errors, whatever block is asked. Training asks all blocks at once, so there L^-1 stands ready beside L and every
channel's place is a product. A codec comes to the channels one after the other: what the channel c needs of the ones before is

    q_b = (y_b - at_b) / L_bb,   at_c = mean_c + sum_{b before c} L_cb q_b,   the width's sum_{b before c} q_b^2,

each q_b known as soon as its symbol is: forward substitution, one row of L per block instead of two whole matrices, and no inverse. A head that reads FM's errors at the candidates
(`own`) has all of them before the first channel group: its factors are made once per file. A head that reads symbols only (V) measures the candidates from the row's own prediction, which
the decoder has up to the channel group it comes to: its factors are made again before every group, with zeros for the channels still to come (the first columns of a factor do not depend on
the later ones). `ROWS` rows at a time: their sums need several times the memory of the factor that stays. In exact arithmetic the same places and widths as Relations.predict's; an encoder
and a decoder both come this way, so their bits agree."""
from __future__ import annotations

import copy

import torch

from .fcgs_combined_reader import CombinedReader
from .fcgs_local import CUT, RIDGE, TINY, Relations
from .fcgs_refined_reader import RefinedReader

ROWS = 1024                                          # rows whose factors are made at once


def spread(rel: Relations, f: dict, e: torch.Tensor, lk: torch.Tensor, turns: dict) -> tuple:
    """(P [n H, D, D], the mean [n, H, D], the weight behind it [n, H]) of Relations.learnt, before the factor."""
    n, D = e.shape[0], rel.D
    t = torch.cat([rel.columns(f), (e * torch.exp(-lk)).clamp(-CUT, CUT) @ turns["to"]], -1)
    logw = rel.weights(f)
    if "bare" in f:
        logw = logw - 40.0 * (f["bare"] > 0.5).to(logw.dtype)[:, None, None]
    w, kappa, nu = logw.exp(), rel.log_kappa.exp(), rel.log_nu.exp()
    total = w.sum(-1)
    mean = (w @ t + kappa[:, None] * rel.at0) / (total + kappa)[..., None]
    apart = (t[:, None] - mean[:, :, None]) * torch.exp(0.5 * logw)[..., None]
    off = (rel.at0 - mean) * torch.exp(0.5 * rel.log_kappa)[:, None]
    tri = torch.tril(rel.tri)
    own = (RIDGE * (nu + total))[..., None].expand(-1, -1, D)
    P = nu[:, None, None] * (tri @ tri.transpose(-1, -2)) + apart.transpose(-1, -2) @ apart + off[..., None] * off[..., None, :] + torch.diag_embed(own)
    return P.reshape(n * rel.H, D, D), mean, total


def factor(P: torch.Tensor) -> torch.Tensor:
    """L of P = L L^T (fcgs_local.steps_of without the inverse); P is used up."""
    L, D = torch.zeros_like(P), P.shape[-1]
    for j in range(D):
        column = P[:, j:, j] * torch.rsqrt(P[:, j, j].clamp_min(TINY))[:, None]
        L[:, j:, j] = column
        if j + 1 < D:
            P[:, j + 1:, j + 1:].addcmul_(column[:, 1:, None], column[:, None, 1:], value=-1)
    return L


class BlockReader(CombinedReader):
    """A trained head (`of`: with the same parameters) for blocks of one channel. `hold` makes room for a file's factors, `gather` fills it."""

    @classmethod
    def of(cls, reader: CombinedReader) -> CombinedReader:
        if not reader.local:
            return reader
        assert type(reader) in KINDS and [u.start for u in reader.by_block.here] == torch.sort(reader.by_block.of, stable=True).indices.tolist()
        out = copy.copy(reader)
        out.__class__ = KINDS[type(reader)]
        out.known = None
        return out

    def hold(self, n: int, device, zeros=None) -> None:
        """`zeros`: where the tensors come from (a function of their shape), if not from torch."""
        H, D = self.relations.H, self.relations.D
        zeros = zeros or (lambda shape: torch.zeros(shape, device=device))
        self.known = {"mean": zeros((n, H, D)), "L": zeros((n, H, D, D)), "total": zeros((n, H))}

    def begin(self, n: int, device) -> dict:
        H, D = self.relations.H, self.relations.D
        return {**super().begin(n, device), "q": torch.zeros(n, H, D, device=device), "size": torch.zeros(n, H, device=device), "at": torch.zeros(n, H, device=device)}

    @torch.no_grad()
    def gather(self, f: dict, ev: dict, j: int = 0) -> None:
        """The factors of the rows with the features f, before channel group j (`own`: before the first one only); before the first, the columns in front, whose values for the row are 0,
        join the evidence."""
        f, rel, known = self.shown(f), self.relations, self.known
        for a in range(0, len(f["v"]), ROWS):
            at = slice(a, a + ROWS)
            part = {k: f[k][at] for k in ("offsets", "logd", "gap", "apart", "like", "bare") if k in f}
            if self.own:
                e, lk = f["e"][at], f["lk"][at]
            else:
                s, by_now = self.candidates({k: f[k][at] for k in ("m", "ls", "lw", "v")}), self.col.group <= j
                e, lk = (torch.where(by_now, s[k], 0.0) for k in ("e", "lk"))
            P, mean, total = spread(rel, part, e, lk, self.turns)
            known["L"][at].copy_(factor(P).view(len(mean), rel.H, rel.D, rel.D))
            known["mean"][at].copy_(mean)
            known["total"][at].copy_(total)
        if j == 0:
            for i in range(rel.front):
                self._join(ev, i, 0.0, self._at(ev, i))

    def _at(self, ev: dict, i: int) -> torch.Tensor:
        """The place [n, H] of the column i, from the ones before."""
        return self.known["mean"][:, :, i] + (self.known["L"][:, :, i, :i] * ev["q"][:, :, :i]).sum(-1)

    def _join(self, ev: dict, i: int, y, at: torch.Tensor) -> None:
        q = (y - at) / self.known["L"][:, :, i, i]
        ev["q"][:, :, i] = q
        ev["size"].add_(q ** 2)

    def group(self, f: dict, j: int) -> dict:
        f = self.shown(f)
        s = self.candidates(f)
        return {"f": f, "s": s, "j": j, "one": self.mixture(f, s, self.by_group, j, wide=self.post) if self.post or not self.past else None}

    def so_far(self, ev: dict, unit: int | None = None, f: dict | None = None) -> dict:
        if unit is None:
            return super().so_far(ev, unit, f)
        rel, i = self.relations, self.relations.front + unit
        self.local = False                                                                         # (the rest of it as ever)
        try:
            out = super().so_far(ev, unit, f)
        finally:
            self.local = True
        at, total = self._at(ev, i), self.known["total"]
        ev["at"].copy_(at)
        ls = torch.log(self.known["L"][:, :, i, i]) + 0.5 * (torch.log1p(ev["size"]) - torch.log(total + rel.log_nu.exp() + i) + torch.log1p(1 / (total + rel.log_kappa.exp())))
        return {**out, "local": (at[:, None], (ls + rel.log_width[:, unit])[:, None])}

    def decoded(self, g: dict, ev: dict, b: int, x: torch.Tensor) -> None:
        super().decoded(g, ev, b, x)
        self._join(ev, self.relations.front + b, ev["t"][:, self.by_block.here[b]], ev["at"])


class BlockRefinedReader(BlockReader, RefinedReader):
    """The same for the heads of gsclab.fcgs_refined_reader."""


KINDS = {CombinedReader: BlockReader, RefinedReader: BlockRefinedReader}


def blockwise(reader):
    """The reader for Steps: a head that has the regression as a BlockReader, also inside one that goes on learning (gsclab.fcgs_head_learning)."""
    from .fcgs_head_learning import LearningReader
    from .fcgs_late_head import LateHead

    if isinstance(reader, LearningReader):
        head = reader.reader = blockwise(reader.reader)
        if hasattr(head, "gather") and not head.own:                    # (the row's own prediction is FM's as the learner has corrected it so far)
            reader.__dict__["gather"] = lambda f, ev, j=0: head.gather(reader.corrected(f), ev, j)
        return reader
    if isinstance(reader, LateHead):                                    # (the regression is the still part's)
        reader.early = BlockReader.of(reader.early)
        return reader
    return BlockReader.of(reader)
