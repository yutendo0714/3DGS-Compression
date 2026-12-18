"""E088 (docs/experiments/E088_fcgs_copy_vs_context.md): the decoded neighbours' symbols as the input of a parametric
head (arm N), against E084's head that copies them (M).

E084's M reads the 64 nearest earlier-stage rows of a row (in 3D) and adds a mixture whose 16 components are centred
on the symbols of the candidates its attention weights most (it copies them). Its controls are L (the same number of
parameters, FM's representation only: no neighbours) and R (the same attention on 64 rows drawn at random). Neither
separates the two things M adds: the neighbours' information, and the copying form. N gives a parametric head the same
information: the same candidates and features (their symbols in steps, scale-free offsets, log distances, stage
gaps), embedded and pooled by an attention of M's kind; the pooled vector joins FM's representation as the input of
16 components whose means, mixture weights and widths an MLP computes (L's form), and the logit (the memory's share
against FM's components) reads the attention's statistics as M's does. N has M's number of parameters (the means
MLP's hidden size is solved for it; within 0.3 %). Rows without candidates (stage 0) read a zero pooled vector and a
zero flag: N is then L's form, as L serves every row.

Nothing in gsclab.fcgs_memory or gsclab.fcgs_memory_train changes (they serve E084-E087's runs): this module adds the
arm N to fcgs_memory_train's ARMS and wraps its heads_of in this process only, then runs fcgs_memory_train's main
(training, the dev evaluation, the test and the decode check are E084's code).

    python -m gsclab.fcgs_neighbor_context configs/fcgs/e088.yaml arm=N seed=0 steps=40000 ...
"""
from __future__ import annotations

import math
import sys

import torch
from torch import nn

from . import fcgs_memory_train as T
from .fcgs_dict import LOGIT_START, SIZES, channel_groups
from .fcgs_memory import COMPONENTS, NEAR, STATS, MemoryHead, as_slice

EMBED = 128            # the candidates' embedding (shared by the keys and the values)
KEY_DIM = 16           # per attention head (4 heads)
VALUE_DIM = 64         # the pooled neighbour vector
TOLERANCE = 0.003      # N's parameters within 0.3 % of M's (E084's L: within 0.3 %)


def memory_parameters(stream: str, cfg: dict) -> int:
    """M's parameters for `stream` under `cfg` (E084's head, form "memory", no content)."""
    head = MemoryHead(stream, "memory", k=cfg["candidates"], components=cfg["components"], width=cfg["width"],
                      key_dim=cfg["key_dim"], heads=cfg["heads"], seed=0)
    return sum(p.numel() for p in head.parameters())


class ContextHead(MemoryHead):
    """One stream's N head: the candidates pooled into a vector by an attention of M's kind, read by a parametric
    mixture (L's form). The same outputs as MemoryHead: per channel group j, (means [n, m, c_j], width [n, c_j],
    logit [n, c_j], log w [n, m]), so gsclab.fcgs_memory.group_bits, the trainer and FCGS's coder use it unchanged."""

    def __init__(self, stream: str, target: int, k: int = NEAR, components: int = COMPONENTS, width: int = 256,
                 heads: int = 4, rep: int = 512, seed: int = 0):
        nn.Module.__init__(self)
        torch.manual_seed(seed)
        self.stream, self.form, self.k, self.heads, self.key_dim = stream, "context", k, heads, KEY_DIM
        self.components = min(components, k)
        self.content = False
        channels = SIZES[stream][2]
        self.groups = channel_groups(stream)
        self.slices = [as_slice(cols) for cols in self.groups]
        gw = max(len(g) for g in self.groups)
        self.group_width = gw
        m = self.components
        feat = channels + 3 + 1 + 3                    # the candidates' features, as M's keys read them
        z = rep + VALUE_DIM + 1                        # FM's representation, the pooled vector, the flag
        self.embed = nn.Sequential(nn.Linear(feat, EMBED), nn.GELU())
        self.key = nn.Linear(EMBED, heads * KEY_DIM)
        self.value = nn.Linear(EMBED, VALUE_DIM)
        self.query = nn.Linear(rep, heads * KEY_DIM)
        self.beta = nn.Parameter(torch.zeros(heads))
        self.weights = nn.Linear(z, m)
        self.width_head = nn.Sequential(nn.Linear(z, width), nn.GELU(), nn.Linear(width, gw))
        nn.init.zeros_(self.width_head[-1].weight)
        nn.init.constant_(self.width_head[-1].bias, math.log(math.expm1(0.5)))      # h = 0.5 steps at the start
        self.logit_head = nn.Sequential(nn.Linear(z + STATS, width), nn.GELU(), nn.Linear(width, gw))
        nn.init.zeros_(self.logit_head[-1].weight)
        nn.init.constant_(self.logit_head[-1].bias, LOGIT_START)
        fixed = sum(p.numel() for p in self.parameters())
        # the means MLP z -> hidden -> m x gw takes the rest of M's count: hidden (z + 1) + hidden m gw + m gw
        hidden = max(1, round((target - fixed - m * gw) / (z + 1 + m * gw)))
        self.means = nn.Sequential(nn.Linear(z, hidden), nn.GELU(), nn.Linear(hidden, m * gw))
        self.hidden = hidden

    def numbers(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def keys(self, feats: dict, j: int | None = None) -> torch.Tensor:
        """[n, k, heads, key_dim] the candidates' keys (shared by the channel groups)."""
        n = feats["steps"].shape[0]
        return self.key(self._codes(feats)).view(n, self.k, self.heads, self.key_dim)

    def _codes(self, feats: dict) -> torch.Tensor:
        gap = nn.functional.one_hot(feats["gap"].long(), 3).float()
        return self.embed(torch.cat([feats["steps"], feats["offsets"], feats["logd"][..., None], gap], -1))

    def _forward(self, ys: list, feats: dict | None, q: torch.Tensor) -> list:
        if feats is None:
            raise ValueError("the N head reads candidates (find() gives them for arm N)")
        n = ys[0].shape[0]
        codes = self._codes(feats)                                                  # [n, k, EMBED]
        keys = self.key(codes).view(n, self.k, self.heads, self.key_dim)
        values = self.value(codes)                                                  # [n, k, VALUE_DIM]
        valid = feats["valid"]
        flag = valid.float()[:, None]                                               # [n, 1]
        stage = nn.functional.one_hot((feats["stage"].long() - 1).clamp(0, 2), 3).float()
        out = []
        for j, cols in enumerate(self.groups):
            y = ys[j]
            c = len(cols)
            qj = q[self.slices[j]]
            w_all = self.attention(y, keys, feats["logd"])                          # [n, k]
            pooled = torch.einsum("nk,nkd->nd", w_all, values) * flag               # 0 for rows without candidates
            zj = torch.cat([y, pooled, flag], -1)
            means = self.means(zj).view(n, self.components, self.group_width)[:, :, :c] * qj
            w = torch.softmax(self.weights(zj), -1)
            ent = -(w_all * torch.log(w_all.clamp_min(1e-30))).sum(-1, keepdim=True)
            stats = torch.cat([ent * flag, w_all.max(-1, keepdim=True).values * flag,
                               feats["log_d2_1"][:, None] / 10.0 * flag, stage], -1)
            width = (nn.functional.softplus(self.width_head(zj)[:, :c]) + 1e-3) * qj
            logit = self.logit_head(torch.cat([zj, stats], -1))[:, :c]
            out.append((means, width, logit, torch.log(w.clamp_min(1e-30))))
        return out


# ---------------------------------------------------------------- the arm, in this process only

T.ARMS.setdefault("N", ("context", "near", False))
_heads_of = T.heads_of


def heads_of(arm: str, seed: int, cfg: dict) -> dict:
    """fcgs_memory_train.heads_of with arm N: ContextHead with M's number of parameters (the same seeds per stream
    as E084's heads)."""
    if arm != "N":
        return _heads_of(arm, seed, cfg)
    out = {}
    for i, s in enumerate(T.STREAMS):
        target = memory_parameters(s, cfg)
        head = ContextHead(s, target, k=cfg["candidates"], components=cfg["components"], width=cfg["width"],
                           heads=cfg["heads"], seed=seed * 1000 + 17 * i)
        assert abs(head.numbers() - target) <= TOLERANCE * target, (s, head.numbers(), target)
        out[s] = head.cuda()
    return out


T.heads_of = heads_of


def heldout(cfg: dict) -> dict:
    """mode=heldout: a trained arm (E084's M from its checkpoint, or N) on every part of a named held-out set
    (scene_set, e.g. heldout100f, or dev; `scene` keeps the scenes whose id starts with it and `limit` the
    first ones, for the trial): per scene and stream the ideal bits
    with the head ("ideal") and FM's own ("fm"), "rows", and the bits FCGS's arithmetic coder writes for the arm's
    mixture ("coded"): fcgs_memory_train.evaluate, E084's code."""
    from .dl3dv_gs_heldout_late import plys          # registers the later sets (heldout100f) in this process

    name = str(cfg["scene_set"])
    scenes = T.splits()["dev"] if name == "dev" else plys(name)
    if cfg.get("scene"):                            # the trial: one scene, by its id's prefix
        scenes = [p for p in scenes if T.scene_id(p).startswith(str(cfg["scene"]))]
    scenes = scenes[: int(cfg["limit"])] if cfg.get("limit") else scenes
    missing = [str(p) for p in scenes if not p.exists()]
    assert not missing, f"{name}: scenes missing: {missing[:3]}"
    model, extras, heads = T.trained_heads(cfg)
    return {"arm": cfg["arm"], "lam": 0.0004, "seed": int(cfg["seed"]), "checkpoint": str(cfg["checkpoint"]),
            "set": name, "scenes": T.evaluate(model, extras, heads, scenes, cfg["arm"], cfg, coded=True, peaks=True)}


def main(argv=None) -> int:
    """mode=heldout here; every other mode (train, test, decode_check) is fcgs_memory_train's main, with arm N."""
    import json
    import os
    from pathlib import Path

    argv = sys.argv[1:] if argv is None else argv
    cfg = T.load_config(argv[0], argv[1:])
    if cfg.get("mode") != "heldout":
        return T.main(argv)
    fraction = os.environ.get("GSCLAB_GPU_FRACTION")
    if fraction:
        torch.cuda.set_per_process_memory_fraction(float(fraction))
    out = Path(cfg["data.model_path"])
    out.mkdir(parents=True, exist_ok=True)
    info = heldout(cfg)
    (out / "results.json").write_text(json.dumps({"fcgs": info}, indent=1))
    (out / "per_view.json").write_text(json.dumps({"fcgs": {}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
