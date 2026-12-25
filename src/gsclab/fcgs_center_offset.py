"""E089 (docs/experiments/E089_fcgs_center_offset.md): E084's M with each copied centre corrected by a learnt shared
network (arm MO), against M itself: does fixing a component's centre at its candidate's symbol cost bits?

E084's M keeps the 16 candidates its attention weights most as 16 mixture components centred on their decoded symbols
(it copies them). E088's N replaces the copying by an MLP over FM's representation and the attention-pooled values
of the candidates, so N also merges the candidates into one vector: if M beats N, the gain may come from keeping the
candidates apart, or from the centres being the candidates' values. MO keeps everything of M (its trained attention,
choice of the 16, their weights, the width and the memory's share, all frozen from E084's M at 40,000 steps for the
same seed) and adds one network shared by the candidates and channel groups of a stream that moves each component's
centre:

    mean_k = value_k + q * centre([candidate k's key features, P(y_j), log w_k])[:c_j]

(candidate k's key features: its symbols in steps, offset, log distance and stage gap, as M's key MLP reads them;
P(y_j) a 32-number projection of FM's representation of the row's group j; w_k the component's weight). The centre
network's last layer starts at zero, so MO starts as M exactly and can represent the identity; only the centre
network learns. If MO saves no bits on M, copying the symbol is as good as a learnt centre and the copy needs no
centre network.

Nothing in gsclab.fcgs_memory or gsclab.fcgs_memory_train changes (they serve E084-E088's runs): this module adds the
arm MO to fcgs_memory_train's ARMS and wraps its heads_of in this process only (MO's head loads M's checkpoint given
as init_checkpoint and freezes M's parameters), then runs fcgs_memory_train's main (training, the dev evaluation and
the decode check are E084's code; the training loop is E084's and is not resumable); mode=heldout evaluates a run on
a named held-out set with the coder (fcgs_memory_train.evaluate, as E088's), FM's mixture coded beside it
(gsclab.fcgs_memory_heldout.fm_coded_beside; descriptive).

    python -m gsclab.fcgs_center_offset configs/fcgs/e089.yaml arm=MO seed=0 \\
        init_checkpoint=<E084's M_seed0_40k>/checkpoint.pt ...
"""
from __future__ import annotations

import sys

import torch
from torch import nn

from . import fcgs_memory_train as T
from .fcgs_dict import SIZES
from .fcgs_memory import COMPONENTS, NEAR, MemoryHead

CENTRE_REP = 32        # numbers of FM's representation the centre network reads
CENTRE_HIDDEN = 128    # its hidden layer


class OffsetHead(MemoryHead):
    """One stream's MO head: E084's memory head (form "memory", no content) whose components' centres are the
    candidates' symbols plus a learnt correction (in steps). The same outputs as MemoryHead (per channel group j:
    means [n, m, c_j], width [n, c_j], logit [n, c_j], log w [n, m])."""

    def __init__(self, stream: str, k: int = NEAR, components: int = COMPONENTS, width: int = 256, key_dim: int = 64,
                 heads: int = 4, rep: int = 512, seed: int = 0):
        super().__init__(stream, "memory", k=k, components=components, width=width, key_dim=key_dim, heads=heads,
                         rep=rep, seed=seed)          # M's modules, M's initial weights for the seed
        self.form = "offset"
        feat = SIZES[stream][2] + 3 + 1 + 3           # the key MLP's input per candidate
        self.centre_rep = nn.Linear(rep, CENTRE_REP)
        self.centre = nn.Sequential(nn.Linear(feat + CENTRE_REP + 1, CENTRE_HIDDEN), nn.GELU(),
                                    nn.Linear(CENTRE_HIDDEN, self.group_width))
        nn.init.zeros_(self.centre[-1].weight)        # MO starts as M
        nn.init.zeros_(self.centre[-1].bias)

    def centre_parameters(self) -> list:
        return list(self.centre_rep.parameters()) + list(self.centre.parameters())

    def numbers(self) -> dict:
        centre = sum(p.numel() for p in self.centre_parameters())
        return {"centre": centre, "all": sum(p.numel() for p in self.parameters())}

    def freeze_m(self) -> None:
        """Only the centre network learns: M's parameters (loaded from its checkpoint) stay as they are."""
        keep = {id(p) for p in self.centre_parameters()}
        for p in self.parameters():
            p.requires_grad_(id(p) in keep)

    def _forward(self, ys: list, feats: dict | None, q: torch.Tensor) -> list:
        if feats is None:
            raise ValueError("the MO head reads candidates (find() gives them for arm MO)")
        n = ys[0].shape[0]
        gap = nn.functional.one_hot(feats["gap"].long(), 3).float()
        f = torch.cat([feats["steps"], feats["offsets"], feats["logd"][..., None], gap], -1)    # [n, k, feat]
        keys = self.key(f).view(n, self.k, self.heads, self.key_dim)                          # = M's keys
        valid = feats["valid"]
        stage = nn.functional.one_hot((feats["stage"].long() - 1).clamp(0, 2), 3).float()
        out = []
        for j, cols in enumerate(self.groups):
            y = ys[j]
            c = len(cols)
            sl = self.slices[j]
            qj = q[sl]
            m = self.components
            w_all = self.attention(y, keys, feats["logd"])                                    # as M's
            w, top = torch.topk(w_all, m, dim=1)
            w = w / w.sum(-1, keepdim=True)
            values = torch.gather(feats["values"][:, :, sl], 1, top[..., None].expand(n, m, c))   # M's means
            f_top = torch.gather(f, 1, top[..., None].expand(n, m, f.shape[-1]))
            z = torch.cat([f_top, self.centre_rep(y)[:, None, :].expand(n, m, CENTRE_REP),
                           torch.log(w.clamp_min(1e-30))[..., None]], -1)
            means = values + self.centre(z)[:, :, :c] * qj
            ent = -(w_all * torch.log(w_all.clamp_min(1e-30))).sum(-1, keepdim=True)
            stats = torch.cat([ent, w_all.max(-1, keepdim=True).values, feats["log_d2_1"][:, None] / 10.0, stage], -1)
            width = (nn.functional.softplus(self.width_head(y)[:, :c]) + 1e-3) * qj          # as M's
            logit = self.logit_head(torch.cat([y, stats], -1))[:, :c]                        # as M's
            logit = torch.where(valid[:, None], logit, torch.full_like(logit, -1e9))         # stage 0: FM's bits
            out.append((means, width, logit, torch.log(w.clamp_min(1e-30))))
        return out


# ---------------------------------------------------------------- the arm, in this process only

T.ARMS.setdefault("MO", ("offset", "near", False))
_heads_of = T.heads_of


def load_m(heads: dict, path: str) -> None:
    """M's trained parameters (E084's checkpoint for the same seed) into the MO heads: every key but the centre
    network's must be there, and nothing else."""
    state = torch.load(path, map_location="cpu", weights_only=False)["heads"]
    for s, h in heads.items():
        missing, unexpected = h.load_state_dict(state[s], strict=False)
        assert not unexpected, f"{s}: unexpected keys {unexpected}"
        assert missing and all(k.startswith("centre") for k in missing), f"{s}: missing {missing}"


def heads_of(arm: str, seed: int, cfg: dict) -> dict:
    """fcgs_memory_train.heads_of with arm MO: OffsetHead (E084's head sizes and per-stream seeds) with M's trained
    parameters from cfg's init_checkpoint (when given) and only the centre network learning."""
    if arm != "MO":
        return _heads_of(arm, seed, cfg)
    heads = {s: OffsetHead(s, k=cfg["candidates"], components=cfg["components"], width=cfg["width"],
                           key_dim=cfg["key_dim"], heads=cfg["heads"], seed=seed * 1000 + 17 * i).cuda()
             for i, s in enumerate(T.STREAMS)}
    if cfg.get("init_checkpoint"):
        load_m(heads, str(cfg["init_checkpoint"]))
    for h in heads.values():
        h.freeze_m()
    return heads


T.heads_of = heads_of


def heldout(cfg: dict) -> dict:
    """mode=heldout: a trained arm (MO, or E084's M) on every part of a named held-out set (scene_set, e.g.
    heldout100f, or dev; `scene` keeps the scenes whose id starts with it and `limit` the first ones, for the trial):
    per scene and stream the ideal bits with the head ("ideal") and FM's own ("fm"), "rows", the bits FCGS's
    arithmetic coder writes for the arm's mixture ("coded", fcgs_memory_train.evaluate as E088's) and for FM's
    ("coded_fm", descriptive)."""
    from .dl3dv_gs_heldout_late import plys          # registers the later sets (heldout100f) in this process
    from .fcgs_memory_heldout import fm_coded_beside
    from .scene_store import SceneStore

    name = str(cfg["scene_set"])
    scenes = T.splits()["dev"] if name == "dev" else plys(name)
    if cfg.get("scene"):
        scenes = [p for p in scenes if T.scene_id(p).startswith(str(cfg["scene"]))]
    scenes = scenes[: int(cfg["limit"])] if cfg.get("limit") else scenes
    missing = [str(p) for p in scenes if not p.exists()]
    assert scenes and not missing, f"{name}: no scenes or missing plys {missing[:3]}"
    model, extras, heads = T.trained_heads(cfg)
    store = SceneStore(cfg["data.model_path"], cfg, scenes, [cfg["checkpoint"]])
    with fm_coded_beside():
        out = T.evaluate(model, extras, heads, scenes, cfg["arm"], cfg, coded=True, peaks=True, store=store)
    return {"arm": cfg["arm"], "lam": 0.0004, "seed": int(cfg["seed"]), "checkpoint": str(cfg["checkpoint"]),
            "set": name, "scenes": out, "scenes_kept_from_earlier_attempts": store.reused}


def main(argv=None) -> int:
    """mode=heldout here; every other mode (train, decode_check) is fcgs_memory_train's main, with arm MO."""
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
