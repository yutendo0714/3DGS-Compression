"""Where the final head's gain comes from, row by row (a description on dev's drawn rows; nothing is chosen by it): for every row of dev's row files and every stream the bits per live channel
under FM and under the head, and what its memory looked like: how many candidates the source's weights still spread over once all but the last channel are decoded, which candidate leads, how
many of its symbols are the row's own, and how close the best candidate comes to the row, beside the same for another row's candidates (what chance gives).

    e093_where_rows.py <checkpoint> <arm> <folder of dev's row files> <out folder> [files]          (one file of numbers per row file; GSCLAB_GPU_FRACTION caps it; resumable)
"""
import json
import os
import sys
from pathlib import Path

import torch

from gsclab import fcgs_combined_train as CT
from gsclab import fcgs_refined_train as RT
from gsclab import main_memory
from gsclab.fcgs_error_memory import STREAMS, mixture_bits, unpack
from gsclab.fcgs_error_train import PIECE, in_parts, loaded

LAST = 2                                                                # the range of the 64 nearest candidates, all with the same weight before any symbol is known


@torch.no_grad()
def looked(r, f: dict, x: torch.Tensor) -> dict:
    """The source's weights over the 64 candidates before the last channel, and how the candidates compare with the row."""
    f, s = r.read(f)
    one = r.mixture(f, s, r.by_group, wide=True)
    ev = r.evidence(f, s, one, x, slice(None))
    w = torch.softmax(r.so_far(ev, len(r.by_block.here) - 1, f)["S"][:, 0, LAST], -1)                 # [n, 64]
    top, k = w.max(-1)
    step = (x[:, None] - f["v"]).abs()                                                                # [n, 64, C] in steps
    wide = (step * torch.exp(-s["lp"][:, None])).clamp(max=6).mean(-1)                                # in FM's widths of the row
    other = f["v"].roll(len(x) // 2, 0)                                                               # another row's candidates
    chance = ((x[:, None] - other).abs() * torch.exp(-s["lp"][:, None])).clamp(max=6).mean(-1)
    lead = step[torch.arange(len(x), device=x.device), k]                                             # [n, C]
    return {"spread": torch.exp(-(w * torch.log(w.clamp_min(1e-30))).sum(-1)), "top": top, "lead": k.to(torch.uint8), "lead_step": lead.clamp(max=1000).half(),
            "same": (step < 0.5).float().mean(-1).amax(-1), "near": wide.amin(-1), "chance": chance.amin(-1), "sig": s["lp"].half(),
            "logd_lead": f["logd"][torch.arange(len(x), device=x.device), k], "log_d2_1": 10 * f["stats"][:, 0, 2], "bare": f["bare"] if "bare" in f else torch.zeros_like(top)}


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
        target = out / path.name
        if target.exists():
            continue
        main_memory.wait_for(1.5, f"the rows of {path.name[:12]}")
        item, got = loaded(path), {}
        for s in STREAMS:
            v, r, parts = item[s], readers[s], []
            for i in range(0, v["x"].shape[0], PIECE):
                f = unpack({k: t[i: i + PIECE] for k, t in v["f"].items()}, "cuda")
                x = v["x"][i: i + PIECE].cuda().float()
                rec = {"fm": mixture_bits(x, f["m"], f["ls"].exp(), f["lw"].exp()).half(), "head": torch.cat(in_parts(r, f, x, r.bits)).half(), "x": x.to(torch.int16)}
                rows = in_parts(r, f, x, lambda a, b: looked(r, a, b))
                rec.update({k: torch.cat([p[k] for p in rows]) for k in rows[0]})
                if "lay" in f:
                    rec["lay"] = f["lay"][:, :4].half()
                parts.append({k: t.cpu() for k, t in rec.items()})
            got[s] = {**{k: torch.cat([p[k] for p in parts]) for k in parts[0]}, "part_rows": v["part_rows"], "drawn": v["drawn"], "fm0": v["fm0"]}
        torch.save(got, target.with_suffix(".tmp"))
        target.with_suffix(".tmp").replace(target)
        print(path.name[:12], path.stem[-1], {s: [round(float(got[s][k].float().sum(-1).mean()), 2) for k in ("fm", "head")] for s in STREAMS}, f"{torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB",
              flush=True)
    (out / "about.json").write_text(json.dumps({"checkpoint": ckpt, "arm": arm, "rows": str(folder), "files": len(files)}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
