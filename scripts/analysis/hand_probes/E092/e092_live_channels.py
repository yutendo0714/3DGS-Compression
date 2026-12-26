"""Which of fea's 256 channels carry bits at the other rates? The heads read, copy and correct 16 of them (fcgs_error_memory.LIVE, chosen at
lambda 4e-4, where the others take 0.026 % of fea's bits under FM); the curves over the rate will use FM's checkpoints of lambda 1e-4 and 16e-4.
For drawn rows of the first part of dev scenes: FM's bits per channel, and how often a symbol is not the channel's most frequent one.

Usage (PYTHONPATH src): python e092_live_channels.py cap_gb out.json [scenes, default 3] [rows per stream and scene, default 60000]"""
import json
import sys

import torch

from gsclab import fcgs_bridge as fb
from gsclab import fcgs_combined_train as CT
from gsclab import fcgs_lean as lean
from gsclab import fcgs_memory_train as T
from gsclab import fcgs_scene_errors as SE
from gsclab.fcgs_error_memory import LIVE, STREAMS
from gsclab.fcgs_memory import group_bits
from gsclab.fcgs_train import parts_of, scene_id, splits

cap, out = float(sys.argv[1]), sys.argv[2]
scenes, rows = (int(v) for v in (sys.argv[3:] + ["3", "60000"][len(sys.argv) - 3:]))
torch.cuda.set_per_process_memory_fraction(cap / 23.99)
cfg = T.load_config("/workspace/3DGS-Compression/configs/fcgs/e092.yaml", [])
record = {}
with torch.no_grad():
    for lam in (0.0001, 0.0004, 0.0016):
        model, extras, _ = CT.frozen("R", 0, {**cfg, "lam": lam})
        record[str(lam)] = {}
        for ply in splits()["dev"][:scenes]:
            xyz, fea, _ = parts_of(ply, "cpu")
            whole = lean.parked(lean.prepared(model, xyz[: fb.STEP], fea[: fb.STEP]))
            torch.cuda.empty_cache()
            one = {}
            for s in STREAMS:
                st = SE.Stream(model, lean.stream_view(whole, s), s)
                drawn = torch.randperm(st.grids.n, generator=torch.Generator().manual_seed(0))[:rows].sort().values
                bits, symbols = 0.0, []
                for g in range(4):
                    mine = drawn[(drawn >= st.cum[g]) & (drawn < st.cum[g + 1])]
                    for i in range(0, len(mine), 4096):
                        r = st.rows(g, mine[i: i + 4096].to(st.dev))
                        comps, _ = T.base_components(model, extras[s], s, r)
                        bits = bits + group_bits(r["x"], r["q"], comps, None).double().sum(0)
                        symbols.append(torch.round(r["x"] / r["q"]).to(torch.int16).cpu())
                v = torch.cat(symbols)
                usual = v.mode(0).values
                one[s] = {"rows": len(drawn), "bits": (bits / len(drawn)).tolist(), "moved": (v != usual).double().mean(0).tolist()}
                del st, r, comps
                torch.cuda.empty_cache()
            record[str(lam)][scene_id(ply)] = one
            total = {s: sum(v["bits"]) for s, v in one.items()}
            fea_bits = one["fea"]["bits"]
            live = sum(fea_bits[c] for c in LIVE["fea"])
            more = sorted(((b, c) for c, b in enumerate(fea_bits) if c not in LIVE["fea"]), reverse=True)[:6]
            print(f"lambda {lam} {scene_id(ply)[:8]}: bits a row " + ", ".join(f"{s} {b:.2f}" for s, b in total.items())
                  + f"; fea outside the 16: {100 * (1 - live / total['fea']):.3f} %, the largest " + ", ".join(f"{c}: {100 * b / total['fea']:.3f} %" for b, c in more)
                  + f"; peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
        del model, extras
        torch.cuda.empty_cache()
with open(out, "w") as f:
    json.dump(record, f)
