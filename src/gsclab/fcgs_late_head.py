"""A trained head of which only the last stage goes on learning while a scene is decoded (gsclab.fcgs_replay's word `last`).

A combined head (gsclab.fcgs_combined_reader) passes a row twice. The first pass, the likelihood of the decoded symbols under each of the 64 candidates and the candidates' weights made of
it for every block take most of the time and nearly all of the memory of a step; the last stage gathers the candidates with these weights and makes the coded mixture with the numbers per
channel and the network. Here the first part stays as the training scenes left it (`early`, no gradients), and the last stage's numbers learn (`late`), with FM's output networks if they are
asked for: FM's component as they correct it enters the coded mixture only (`corrected` in the features).

So a step costs a fraction of the whole head's, and a decoder that has made a row's weights once need not make them again for the steps on that row. Asked as any head, as whole rows
(`forward`, `bits`) and block by block (`begin`, `group`, `block`, `decoded`; the regression channel by channel, gsclab.fcgs_block_reader)."""
from __future__ import annotations

import copy

import torch
from torch import nn

from .fcgs_error_memory import mixture_bits

# what the coded mixture alone reads, by the names' first parts (fcgs_combined_reader.CombinedReader.mixture, fcgs_refined_reader.RefinedReader.moved)
LATE = frozenset(("bias", "lin", "emb", "net", "lin_own", "lin_past", "read_past", "read_hue", "read_lay", "lin_local", "lin_at", "bias_local", "net_local",
                  "lin_third", "emb_third", "read_third", "third"))
CORRECTED = ("m", "ls", "lw")


class LateHead(nn.Module):
    """`reader`: the trained head. Its numbers are here twice; those of `late` that the last stage reads are the ones that learn."""

    def __init__(self, reader):
        super().__init__()
        assert reader.updates and reader.post, "a head of one pass has no part before the last stage"
        self.early, self.late = copy.deepcopy(reader).requires_grad_(False), reader

    def __getattr__(self, name: str):                                   # all else is the head's own (`hold` and `gather`: of the early part's regression)
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name in ("early", "late"):
                raise
            late = super().__getattr__("late")
            return getattr(late if hasattr(late, name) else super().__getattr__("early"), name)

    def _taught(self) -> set:
        return {id(p) for n, p in self.late.named_parameters() if n.split(".")[0] in LATE}

    def constants(self) -> list:
        taught = self._taught()
        return [p for p in self.late.constants() if id(p) in taught]

    def network(self) -> list:
        taught = self._taught()
        return [p for p in self.late.network() if id(p) in taught]

    # ------------------------------------------------------------ whole rows

    def forward(self, f: dict, x: torch.Tensor | None = None) -> tuple:
        early = self.early
        with torch.no_grad():
            g, s = early.read(f)
            one = early.mixture(g, s, early.by_group, wide=True)
            update = early.so_far(early.evidence(g, s, one, x, slice(None)), f=g)
        got = self.late.mixture({**g, **f.get("corrected", {})}, s, self.late.by_block, update=update)
        return got["means"], got["scales"], got["probs"]

    def bits(self, f: dict, x: torch.Tensor) -> torch.Tensor:
        if "T" in getattr(self.late, "letters", ""):                    # (the third stage on the mixture of `forward`)
            return type(self.late).bits(self, f, x)
        return mixture_bits(x, *self(f, x))

    # ------------------------------------------------------------ block by block

    def begin(self, n: int, device) -> dict:
        return self.early.begin(n, device)

    def group(self, f: dict, j: int) -> dict:
        return {**self.early.group(f, j), "corrected": f.get("corrected", {})}

    def block(self, g: dict, ev: dict, b: int) -> tuple:
        got = self.late.mixture({**g["f"], **g["corrected"]}, g["s"], self.late.by_block, b, update=self.early.so_far(ev, b, g["f"]))
        return got["means"], got["scales"], got["probs"]

    def decoded(self, g: dict, ev: dict, b: int, x: torch.Tensor) -> None:
        self.early.decoded(g, ev, b, x)
