"""E088 (docs/experiments/E088_fcgs_copy_vs_context.md): the decoded neighbours' symbols read by a parametric output
(arm N), against E084's head that copies them (M).

E084's M reads the 64 nearest earlier-stage rows of a row (in 3D) and adds a mixture whose 16 components are centred
on the symbols of the candidates its attention weights most (it copies them). Its controls are L (the same number of
parameters, FM's representation only: no neighbours) and R (the same attention on 64 rows drawn at random). Neither
separates the two things M adds: the neighbours' information, and the copying form.

N is M with the copying replaced and nothing else changed: M's modules as they are (the candidates' key MLP, the query,
the distance term, the width head on FM's representation, the logit head on FM's representation and the attention's
statistics, the same initial weights for the same seed), and in place of the gathered candidates' symbols, 16
components whose means and mixture weights an MLP computes from FM's representation and the attention-pooled values of
the candidates (a projection of the key MLP's hidden layer, 64 numbers). Rows without candidates (stage 0) keep FM's
bits, as M's do. N therefore has M's information and more than M's parameters and operations (the value projection,
the means MLP and the weights: x1.44 / x1.49 / x1.78 the parameters for geo / feq / fea, x1.26 / x1.27 / x1.27 the
operations per row, counted by FlopCounterMode with the attention's products): a
control at least as strong as M in resources, so that M beating it cannot be put down to M's size.

Nothing in gsclab.fcgs_memory or gsclab.fcgs_memory_train changes (they serve E084-E087's runs): this module adds the
arm N to fcgs_memory_train's ARMS and wraps its heads_of in this process only, then runs fcgs_memory_train's main
(training, the dev evaluation, the test and the decode check are E084's code); mode=heldout evaluates a run on a named
held-out set with the coder (fcgs_memory_train.evaluate).

    python -m gsclab.fcgs_neighbor_context configs/fcgs/e088.yaml arm=N seed=0 steps=40000 ...
"""
from __future__ import annotations

import sys

import torch
from torch import nn

from . import fcgs_memory_train as T
from .fcgs_memory import COMPONENTS, NEAR, MemoryHead

VALUE_DIM = 64         # the candidates' pooled values


class ContextHead(MemoryHead):
    """One stream's N head: E084's memory head (form "memory", no content) whose 16 components are an MLP's outputs
    from FM's representation and the attention-pooled values of the candidates, instead of the candidates' symbols.
    The same outputs as MemoryHead: per channel group j, (means [n, m, c_j], width [n, c_j], logit [n, c_j],
    log w [n, m]), so gsclab.fcgs_memory.group_bits, the trainer and FCGS's coder use it unchanged."""

    def __init__(self, stream: str, k: int = NEAR, components: int = COMPONENTS, width: int = 256, key_dim: int = 64,
                 heads: int = 4, rep: int = 512, seed: int = 0):
        super().__init__(stream, "memory", k=k, components=components, width=width, key_dim=key_dim, heads=heads,
                         rep=rep, seed=seed)          # M's modules, M's initial weights for the seed
        self.form = "context"
        m, gw = self.components, self.group_width
        z = rep + VALUE_DIM + 1                       # FM's representation, the pooled values, the flag
        self.value = nn.Linear(width, VALUE_DIM)      # from the key MLP's hidden layer
        self.means = nn.Sequential(nn.Linear(z, width), nn.GELU(), nn.Linear(width, m * gw))
        self.weights = nn.Linear(z, m)

    def numbers(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _forward(self, ys: list, feats: dict | None, q: torch.Tensor) -> list:
        if feats is None:
            raise ValueError("the N head reads candidates (find() gives them for arm N)")
        n = ys[0].shape[0]
        gap = nn.functional.one_hot(feats["gap"].long(), 3).float()
        f = torch.cat([feats["steps"], feats["offsets"], feats["logd"][..., None], gap], -1)
        hidden = self.key[1](self.key[0](f))                                        # [n, k, width]
        keys = self.key[2](hidden).view(n, self.k, self.heads, self.key_dim)        # = M's self.key(f)
        values = self.value(hidden)                                                 # [n, k, VALUE_DIM]
        valid = feats["valid"]
        flag = valid.float()[:, None]
        stage = nn.functional.one_hot((feats["stage"].long() - 1).clamp(0, 2), 3).float()
        out = []
        for j, cols in enumerate(self.groups):
            y = ys[j]
            c = len(cols)
            qj = q[self.slices[j]]
            w_all = self.attention(y, keys, feats["logd"])                          # [n, k], as M's
            pooled = torch.einsum("nk,nkd->nd", w_all, values) * flag               # 0 for rows without candidates
            zj = torch.cat([y, pooled, flag], -1)
            means = self.means(zj).view(n, self.components, self.group_width)[:, :, :c] * qj
            w = torch.softmax(self.weights(zj), -1)
            ent = -(w_all * torch.log(w_all.clamp_min(1e-30))).sum(-1, keepdim=True)
            stats = torch.cat([ent, w_all.max(-1, keepdim=True).values, feats["log_d2_1"][:, None] / 10.0, stage], -1)
            width = (nn.functional.softplus(self.width_head(y)[:, :c]) + 1e-3) * qj          # as M's
            logit = self.logit_head(torch.cat([y, stats], -1))[:, :c]                        # as M's
            logit = torch.where(valid[:, None], logit, torch.full_like(logit, -1e9))         # stage 0: FM's bits
            out.append((means, width, logit, torch.log(w.clamp_min(1e-30))))
        return out


# ---------------------------------------------------------------- the arm, in this process only

T.ARMS.setdefault("N", ("context", "near", False))
_heads_of = T.heads_of


def heads_of(arm: str, seed: int, cfg: dict) -> dict:
    """fcgs_memory_train.heads_of with arm N: ContextHead (E084's head sizes and per-stream seeds)."""
    if arm != "N":
        return _heads_of(arm, seed, cfg)
    return {s: ContextHead(s, k=cfg["candidates"], components=cfg["components"], width=cfg["width"],
                           key_dim=cfg["key_dim"], heads=cfg["heads"], seed=seed * 1000 + 17 * i).cuda()
            for i, s in enumerate(T.STREAMS)}


T.heads_of = heads_of


def heldout(cfg: dict) -> dict:
    """mode=heldout: a trained arm (E084's M from its checkpoint, or N) on every part of a named held-out set
    (scene_set, e.g. heldout100f, or dev; `scene` keeps the scenes whose id starts with it and `limit` the
    first ones, for the trial): per scene and stream the ideal bits
    with the head ("ideal") and FM's own ("fm"), "rows", and the bits FCGS's arithmetic coder writes for the arm's
    mixture ("coded"): fcgs_memory_train.evaluate, E084's code."""
    from .dl3dv_gs_heldout_late import plys          # registers the later sets (heldout100f) in this process
    from .scene_store import SceneStore

    name = str(cfg["scene_set"])
    scenes = T.splits()["dev"] if name == "dev" else plys(name)
    if cfg.get("scene"):                            # the trial: one scene, by its id's prefix
        scenes = [p for p in scenes if T.scene_id(p).startswith(str(cfg["scene"]))]
    scenes = scenes[: int(cfg["limit"])] if cfg.get("limit") else scenes
    missing = [str(p) for p in scenes if not p.exists()]
    assert not missing, f"{name}: scenes missing: {missing[:3]}"
    model, extras, heads = T.trained_heads(cfg)
    store = SceneStore(cfg["data.model_path"], cfg, scenes, [cfg["checkpoint"]])
    return {"arm": cfg["arm"], "lam": 0.0004, "seed": int(cfg["seed"]), "checkpoint": str(cfg["checkpoint"]),
            "set": name, "scenes": T.evaluate(model, extras, heads, scenes, cfg["arm"], cfg, coded=True, peaks=True,
                                              store=store),
            "scenes_kept_from_earlier_attempts": store.reused}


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
