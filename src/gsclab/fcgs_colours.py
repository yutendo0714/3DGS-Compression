"""What the decoded colours say to the head of the geometry stream (E091's hand probe 8). FCGS codes fea, then feq, then geo: the colour of
every row of a part (48 harmonics coefficients, `fe_final`) is decoded before the first geometry symbol, and neither FM's contexts of geo
nor the memory reads any of it. Two cues per row:

    like  [n, 64, 4]  how far the candidates' colours are from the row's: per degree of the harmonics the mean of
                      min(((c - c_k) / SCALE)^2, 36). A candidate of the same colour is the likelier source of a copy.
    hue   [n, 48]     the row's own colour, c / SCALE cut at 3.

Colours count in steps of feq's quantiser at lambda 4e-4 (one number, at every rate; FCGS's columns: 16 coefficients x 3 colours) and
are kept in fp16.
"""
from __future__ import annotations

import numpy as np
import torch

# the median distance of a row and its 16 nearest candidates, as a standard deviation (16 training parts of seed 0, lambda 4e-4)
SCALE = (23.061, 21.926, 23.594, 1.407, 1.383, 1.158, 1.113, 1.167, 1.105, 1.019, 1.052, 0.978, 1.644, 1.725, 1.665, 1.483,
         2.140, 1.512, 1.413, 1.723, 1.482, 1.370, 1.483, 1.483, 1.322, 1.483, 1.275, 1.483, 1.591, 1.483, 1.483, 1.683,
         1.483, 1.345, 1.808, 1.286, 1.483, 1.570, 1.424, 1.488, 1.527, 1.483, 1.648, 1.795, 1.546, 1.483, 1.483, 1.483)
STEP = 0.026006057858467102                                             # that quantiser's (0.0157 at 1e-4, 0.0385 at 16e-4)
DEGREES = (slice(0, 3), slice(3, 12), slice(12, 27), slice(27, 48))
FARTHEST = 36.0
CHUNK = 2048


def in_steps(fe_final: torch.Tensor, device) -> torch.Tensor:
    """A part's decoded colours [rows, 48] (fcgs_entropy.prepare's `fe_final`) in STEPs, fp16 on the device."""
    return (fe_final.to(device) / STEP).clamp(-30000, 30000).half()


class Tints:
    """The colours a part's geometry can read: its own rows' (`own`, in_steps on the card) and, for S's and W's memory, those of the
    scene's earlier parts one after the other (`earlier`, on the CPU: fcgs_scene_memory's bank order)."""

    def __init__(self, own: torch.Tensor, earlier: list | None = None):
        self.own, self.earlier = own, torch.cat(earlier) if earlier else None
        self.scale = torch.tensor(SCALE, device=own.device)

    def _at(self, i: np.ndarray, bank) -> torch.Tensor:
        """The candidates' colours [n, 64, 48]."""
        if bank is None or not bank.any():
            return self.own[torch.as_tensor(i, device=self.own.device)].float()
        out = self.own[torch.as_tensor(np.where(bank, 0, i), device=self.own.device)].float()
        out[torch.as_tensor(bank, device=self.own.device)] = self.earlier[torch.from_numpy(i[bank])].to(self.own.device).float()
        return out

    def cues(self, rows: torch.Tensor, found: dict | None) -> dict:
        """{"like", "hue"} of the rows [n] and their candidates (fcgs_memory.Positions.near; None: rows without any)."""
        hue, like = self.own[rows].float(), []
        for a in range(0, len(rows), CHUNK) if found is not None else ():
            sl = slice(a, a + CHUNK)
            other = self._at(found["i"][sl], None if found.get("bank") is None else found["bank"][sl])
            d = (((hue[sl][:, None] - other) / self.scale) ** 2).clamp(max=FARTHEST)
            like.append(torch.stack([d[..., k].mean(-1) for k in DEGREES], -1))
        return {"like": torch.cat(like).half() if like else torch.zeros(len(rows), 64, 4, dtype=torch.float16, device=self.own.device),
                "hue": (hue / self.scale).clamp(-3, 3).half()}
