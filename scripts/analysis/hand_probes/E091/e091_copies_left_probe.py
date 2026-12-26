"""E091 hand probe 10 (descriptive; E091's criteria are unchanged): what the copies of the head leave on the table, on dev's drawn rows
(the first parts), with trained heads of the earlier probes and no further training.

  1. the exact copy: v* is the symbol of the candidate the head trusts most for a channel (the largest updated weight among its 16
     copies), p* the probability the coded mixture gives v*, o whether the row's symbol is v*. Rows are binned by p* (20 bins); if
     the head knew each bin's true frequency it would save sum_b n_b KL(o_b || p_b) bits: at most what one more component "exactly
     v*" with a learnt share could bring.
  2. the 16 copies: chosen by the memory's own weights before anything of the row is known. "picked": the 16 largest of the 64
     candidates' weights after the update, block by block, with the same parameters.

Usage (PYTHONPATH src): python e091_copies_left_probe.py cap_gb rows_dir weights.pt arm form alone(0|1) out.json [files]
"""
import json
import sys
import time
from pathlib import Path

import torch

from gsclab.fcgs_combined_reader import CombinedReader
from gsclab.fcgs_error_memory import STREAMS, TOP, Columns, bin_mass, mixture_bits, model_mixture, unpack

BINS, PIECE = 20, 512


def main() -> None:
    cap, rows_dir, weights, arm, form, alone, out = float(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6] == "1", sys.argv[7]
    torch.cuda.set_per_process_memory_fraction(cap / 23.99)
    state = torch.load(weights, map_location="cpu", weights_only=True)[arm]
    files = [mark.parent / json.loads(mark.read_text())["files"][0] for mark in sorted((rows_dir / "seed0" / "dev").glob("*.done"))]
    files = files[: int(sys.argv[8]) if len(sys.argv) > 8 else None]
    res, t0 = {"arm": arm, "weights": weights, "files": [f.name for f in files], "streams": {}}, time.time()
    for s in STREAMS:
        both = {}
        for name, pick in (("chosen before", False), ("picked", True)):
            r = CombinedReader(s, form, True, True, past=True, block=1, alone=alone, pick=pick)
            r.load_state_dict(state[s])
            both[name] = r.cuda().eval().requires_grad_(False)
        r, col = both["chosen before"], Columns(s, "cuda")
        C, nf = r.C, None
        table = torch.zeros(C, BINS, 3, dtype=torch.float64, device="cuda")                        # count, sum p*, sum o
        scenes = []
        for file in files:
            v = torch.load(file, weights_only=True, map_location="cpu")[s]
            bits = dict.fromkeys(("FM", "M", *both), 0.0)
            outside = torch.zeros(C, dtype=torch.float64, device="cuda")
            for i in range(0, len(v["x"]), PIECE):
                with torch.no_grad():
                    f, x = unpack({k: t[i: i + PIECE] for k, t in v["f"].items()}, "cuda"), v["x"][i: i + PIECE].cuda().float()
                    for name, memory in (("FM", False), ("M", True)):
                        bits[name] += sum(mixture_bits(x[:, h], *model_mixture(f, j, col, memory)).double().sum().item() for j, h in enumerate(col.here))
                    shown = r.shown(f)
                    c = r.candidates(shown)
                    update = r.so_far(r.evidence(shown, c, r.mixture(shown, c, r.by_group, wide=True), x, slice(None)))
                    means, scales, probs = (r.mixture(shown, c, r.by_block, update=update)[k] for k in ("means", "scales", "probs"))
                    bits["chosen before"] += mixture_bits(x, means, scales, probs).double().sum().item()
                    bits["picked"] += both["picked"].bits(f, x).double().sum().item()
                    nf = means.shape[-1] - TOP - r.U
                    best = probs[..., nf: nf + TOP].argmax(-1, keepdim=True)                       # [n, C, 1]
                    k = torch.gather(shown["top"][:, r.col.group], -1, best)[..., 0]               # its candidate
                    star = torch.gather(shown["v"], 1, k[:, None])[:, 0]                           # [n, C] v*
                    p = (probs * bin_mass(star[..., None], means, scales)).sum(-1).clamp(1e-9, 1 - 1e-6)
                    o = (star == x)
                    b = (p * BINS).long().clamp(max=BINS - 1)
                    for t, w in enumerate((torch.ones_like(p), p, o.float())):
                        table[:, :, t].scatter_add_(1, b.T, w.T.double())
                    order = r.by_block                                                             # is the likeliest of the 64 outside the 16?
                    all64 = shown["lw_all"][:, order.group] + update["S"][:, :, 0]
                    likely = all64.argmax(-1)                                                      # [n, U]
                    out_u = ~(shown["top"][:, order.group] == likely[..., None]).any(-1)
                    outside += (out_u.float() @ order.member.T).double().sum(0)
            scenes.append({"bits": bits, "rows": len(v["x"]), "part_rows": v["part_rows"], "drawn": v["drawn"], "fm0": v["fm0"],
                           "outside": (outside / len(v["x"])).tolist()})
            print(f"{s} {file.name[:10]}: " + ", ".join(f"{k} {100 * (1 - b / bits['FM']):+.3f}" for k, b in bits.items() if k != "FM")
                  + f" % less than FM; the likeliest candidate outside the 16: {100 * (outside / len(v['x'])).mean():.2f} %, {time.time() - t0:.0f} s", flush=True)
        n, sp, so = table.unbind(-1)
        p, o = (sp / n.clamp_min(1)).clamp(1e-9, 1 - 1e-9), (so / n.clamp_min(1)).clamp(1e-12, 1 - 1e-12)
        gain = n * (o * torch.log2(o / p) + (1 - o) * torch.log2((1 - o) / (1 - p)))
        res["streams"][s] = {"scenes": scenes, "table": table.tolist(), "gain_bits": gain.sum(1).tolist(), "fm_bits": sum(v["bits"]["FM"] for v in scenes)}
        print(f"{s}: a perfect calibration of the exact copy would save {100 * gain.sum().item() / res['streams'][s]['fm_bits']:.3f} % of FM's bits; p* on average "
              f"{(sp.sum() / n.sum()).item():.4f}, o {(so.sum() / n.sum()).item():.4f}", flush=True)
        json.dump(res, open(out, "w"))
    print(f"done, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
