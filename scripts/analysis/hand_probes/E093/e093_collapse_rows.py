"""What each kind of component is worth in the final head's coded mixture (a look on dev's drawn rows, with the weights as they were trained; asked for by the outside review of 2026-12-28). The mixture
of a channel is FM's 4 components, the 16 single copies, the averaged kernels (M's and the attentions') and the regressions'. Everything up to the mixture stays as it is (the evidence, the weights of
the candidates, the shares, the third stage's shift and stretch); only the distribution that codes the symbol changes:

    whole            the head itself (the check: the bits of `reader.bits`);
    one_copy         the 16 copies become one component with their total share, their mean and their variance;
    top1 .. top8     only the k copies of the largest weight stay, with the 16's total share;
    no_copies, no_averages, no_regressions     the kind goes, the memory's other components take its share in proportion;
    one_memory       copies, averages and regressions become one component with their total share, mean and variance;
    no_fm            FM's components go (the memory keeps its proportions);
    own_*            the same mixtures, but the third stage reads the scores that they themselves give (one_copy, one_memory).

    e093_collapse_rows.py <checkpoint> <arm> <folder of dev's row files> <out folder> [files]      (one .json per row file: sums of bits by stream, variant and channel; resumable)
"""
import json
import os
import sys
import time
from pathlib import Path

import torch

from gsclab import fcgs_combined_train as CT
from gsclab import fcgs_refined_train as RT
from gsclab import main_memory
from gsclab.fcgs_error_memory import FLOOR, STREAMS, bin_mass, mixture_bits, unpack
from gsclab.fcgs_error_train import PIECE, in_parts, loaded
from gsclab.fcgs_refined_reader import KEEP, between, score

FM, COPIES = 4, 16
TOPS = (1, 2, 4, 8)


def kinds(head, K: int) -> dict:
    """{kind: the places of its components among the K of a channel}."""
    reg = head.relations.H if head.local else 0
    a, b = FM + COPIES, K - reg
    assert b > a, (K, reg)
    return {"fm": slice(0, FM), "copies": slice(FM, a), "averages": slice(a, b), "regressions": slice(b, K)}


def one_of(m: torch.Tensor, s: torch.Tensor, p: torch.Tensor) -> tuple:
    """The components (last axis) as one of their total share, mean and variance."""
    total = p.sum(-1, keepdim=True)
    w = p / total.clamp_min(1e-30)
    origin = m[..., :1]                                                 # (near them the squares stay small)
    mean = (w * (m - origin)).sum(-1, keepdim=True)
    var = (w * (s ** 2 + (m - origin - mean) ** 2)).sum(-1, keepdim=True)
    return origin + mean, var.clamp_min(1e-8).sqrt(), total


def variants(m: torch.Tensor, s: torch.Tensor, p: torch.Tensor, at: dict) -> dict:
    """{name: (means, scales, probs)} of the changed mixtures."""
    part = {k: (m[..., v], s[..., v], p[..., v]) for k, v in at.items()}
    join = lambda *ks: tuple(torch.cat(t, -1) for t in zip(*ks))        # noqa: E731
    fm, copies, rest = part["fm"], part["copies"], (part["averages"], part["regressions"])
    out = {"one_copy": join(fm, one_of(*copies), *rest)}
    order = copies[2].argsort(-1, descending=True)
    for k in TOPS:
        few = tuple(torch.gather(t, -1, order[..., :k]) for t in copies)
        few = (*few[:2], few[2] * copies[2].sum(-1, keepdim=True) / few[2].sum(-1, keepdim=True).clamp_min(1e-30))
        out[f"top{k}"] = join(fm, few, *rest)
    memory = p[..., FM:].sum(-1, keepdim=True)
    for gone in ("copies", "averages", "regressions"):
        left = [part[k] for k in ("copies", "averages", "regressions") if k != gone and part[k][0].shape[-1]]
        lm, ls, lp = join(*left)
        out[f"no_{gone}"] = join(fm, (lm, ls, lp * memory / lp.sum(-1, keepdim=True).clamp_min(1e-30)))
    out["one_memory"] = join(fm, one_of(m[..., FM:], s[..., FM:], p[..., FM:]))
    known = memory > 1e-3                                               # (rows without a memory keep FM)
    out["no_fm"] = (m, s, torch.where(known, torch.cat([torch.zeros_like(p[..., :FM]), p[..., FM:] / memory.clamp_min(1e-30)], -1), p))
    return out


@torch.no_grad()
def looked(r, f: dict, x: torch.Tensor) -> dict:
    m, s, p = r(f, x)
    at = kinds(r, m.shape[-1])
    third = "T" in getattr(r, "letters", "")
    edges = lambda a, b, c: tuple(score(x + d, a, b, c) for d in (-0.5, 0.5))                       # noqa: E731
    moved_by = lambda lo, hi: r.moved((0.5 * (lo + hi)).clamp(-4, 4))                               # noqa: E731
    low, high = edges(m, s, p)
    shift, stretch = moved_by(low, high) if third else (torch.zeros_like(low), torch.ones_like(low))

    def bits(a, b, c, own: bool = False) -> torch.Tensor:
        mass = (c * bin_mass(x[..., None], a, b)).sum(-1)
        if not third:
            return -torch.log2(mass.clamp_min(FLOOR))
        lo, hi = edges(a, b, c)
        sh, st = moved_by(lo, hi) if own else (shift, stretch)
        now = between((lo - sh) / st, (hi - sh) / st)
        return -torch.log2(((1 - KEEP) * now + KEEP * mass).clamp_min(FLOOR))

    out = {"whole": bits(m, s, p), "fm": mixture_bits(x, f["m"], f["ls"].exp(), f["lw"].exp())}
    changed = variants(m, s, p, at)
    out.update({k: bits(*v) for k, v in changed.items()})
    out.update({f"own_{k}": bits(*changed[k], own=True) for k in ("one_copy", "one_memory") if third})
    mass = p * bin_mass(x[..., None], m, s)
    mass = mass / mass.sum(-1, keepdim=True).clamp_min(1e-30)
    for k, v in at.items():
        out[f"share_{k}"], out[f"mass_{k}"] = p[..., v].sum(-1), mass[..., v].sum(-1)              # before the symbol is known, and after
    w = p[..., at["copies"]]
    w = w / w.sum(-1, keepdim=True).clamp_min(1e-30)
    out["copies_that_count"] = torch.exp(-(w * torch.log(w.clamp_min(1e-30))).sum(-1))
    return out


@torch.no_grad()
def main() -> int:
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    ckpt, arm, folder, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
    CT.reader_of = RT.reader_of
    readers = CT.load_readers(ckpt, [arm])[0][arm]
    files = sorted(folder.glob("*.pt"))[: int(sys.argv[5]) if len(sys.argv) > 5 else None]
    out.mkdir(parents=True, exist_ok=True)
    for path in files:
        target = out / f"{path.stem}.json"
        if target.exists():
            continue
        main_memory.wait_for(1.5, f"the rows of {path.name[:12]}")
        item, got, t0 = loaded(path), {}, time.time()
        for s in STREAMS:
            v, r, sums, worst = item[s], readers[s], {}, 0.0
            for i in range(0, v["x"].shape[0], PIECE):
                f = unpack({k: t[i: i + PIECE] for k, t in v["f"].items()}, "cuda")
                x = v["x"][i: i + PIECE].cuda().float()
                rows = in_parts(r, f, x, lambda a, b: looked(r, a, b))
                if i == 0:                                              # the check: the head's own bits
                    own = torch.cat(in_parts(r, f, x, r.bits))
                    mine = torch.cat([p["whole"] for p in rows])
                    worst = float((own - mine).abs().max())
                    assert worst < 1e-3, (s, worst)
                for p in rows:
                    for k, t in p.items():
                        sums[k] = sums.get(k, 0) + t.double().sum(0)
            got[s] = {**{k: [round(a, 4) for a in t.tolist()] for k, t in sums.items()}, "part_rows": v["part_rows"], "drawn": v["drawn"], "rows": v["x"].shape[0], "fm0": float(v["fm0"]), "check": worst}
        target.with_suffix(".tmp").write_text(json.dumps(got) + "\n")
        target.with_suffix(".tmp").replace(target)
        total = lambda s, k: sum(got[s][k]) / got[s]["rows"]            # noqa: E731
        print(path.name[:12], path.stem[-1], {s: [round(total(s, k), 2) for k in ("fm", "whole", "one_copy", "one_memory")] for s in STREAMS},
              f"{torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB {time.time() - t0:.0f} s", flush=True)
    (out / "about.txt").write_text(f"{ckpt} {arm} {folder} {len(files)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
