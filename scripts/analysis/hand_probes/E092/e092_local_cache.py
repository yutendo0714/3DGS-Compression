"""e092_local_cache.py <checkpoint> <arm> <rows dir> <first:last of the sorted files> <out dir> [rows]: of every row file the first `rows` of a random draw with candidates, per stream: what a predictor
over the 64 decoded neighbours reads (errors e, their log widths lk, offsets), the row's symbols x with FM's mean A and width h, and the frozen head's final mixture: its mean and width, the
normal scores of the symbol's two edges and its bits; and beside it, in <out dir>_apart, what the row files say of the lie of the positions at the same rows. On the CPU."""
import sys, time, json
from pathlib import Path
import torch
sys.path.insert(1, "/workspace/3DGS-Compression/src")
torch.set_num_threads(4)
from gsclab import fcgs_combined_train as CT
from gsclab import fcgs_error_train as ET
from gsclab.fcgs_error_memory import mixture_bits, unpack
from gsclab.fcgs_refined_reader import score
ck, arm, folder, span, out = sys.argv[1:6]
N = int(sys.argv[6]) if len(sys.argv) > 6 else 1000
out = Path(out); out.mkdir(parents=True, exist_ok=True)
used = {p.name for p in Path("/workspace/3DGS-Compression/outputs/E092/_rows_probe14").glob("*/seed0/train/*.pt")}
readers, cfg = CT.load_readers(ck, [arm], device="cpu")
files = sorted(Path(folder).glob("*.pt"))
files = [f for f in files if f.name not in used and f.with_name(f.name.rsplit("_", 1)[0] + ".done").exists()]
a, b = (int(v) for v in span.split(":"))
print(len(files), "files whose scenes the head has not learnt from;", arm, "memory", cfg["memory"], flush=True)
for p in files[a:b]:
    if (out / p.name).exists():
        continue
    t = time.time()
    got, res = ET.loaded(p), {}
    for s in ("fea", "feq", "geo"):
        rows = got[s]
        bare = rows["f"].get("bare")
        g = torch.Generator().manual_seed(7)
        order = torch.randperm(len(rows["x"]), generator=g)
        if bare is not None:
            order = order[bare[order] == 0]
        pick = order[:N].sort().values
        f, x = unpack({k: v[pick] for k, v in rows["f"].items()}, "cpu"), rows["x"][pick].float()
        with torch.no_grad():
            got_ = [readers[arm][s](({k: v[i:i + 250] for k, v in f.items()}), x[i:i + 250]) for i in range(0, len(x), 250)]
            means, scales, probs = (torch.cat([g_[j] for g_ in got_]) for j in range(3))
            bits = mixture_bits(x, means, scales, probs)
            mean = (probs * means).sum(-1)
            width = ((probs * (scales ** 2 + (means - mean[..., None]) ** 2)).sum(-1)).sqrt()
            low, high = (score(x + d, means, scales, probs) for d in (-0.5, 0.5))
            w = f["lw"].exp()
            A = (w * f["m"]).sum(-1)
            h = ((w * ((2 * f["ls"]).exp() + (f["m"] - A[..., None]) ** 2)).sum(-1)).sqrt()
            fm = mixture_bits(x, f["m"], f["ls"].exp(), w)
        res[s] = {"x": x.to(torch.int16), "A": A, "h": h, "mean": mean, "width": width, "low": low, "high": high, "bits": bits, "fm_bits": fm,
                  "e": f["e"].half(), "lk": f["lk"].half(), "offsets": f["offsets"].half(), "gap": f["gap"].to(torch.uint8), "part_rows": rows["part_rows"], "fm0": float(rows["fm0"])}
    torch.save(res, out / p.name)
    lie = out.with_name(out.name + "_apart")
    lie.mkdir(exist_ok=True)
    more = {}
    for s in ("fea", "feq", "geo"):
        f, n = got[s]["f"], len(got[s]["x"])
        order = torch.randperm(n, generator=torch.Generator().manual_seed(7))
        if f.get("bare") is not None:
            order = order[f["bare"][order] == 0]
        pick = order[:N].sort().values
        more[s] = {k: f[k][pick].clone() for k in ("apart", "like", "hue", "logd") if k in f}
        more[s]["x"] = got[s]["x"][pick].clone()
    torch.save(more, lie / p.name)
    print(p.name[:12], f"{time.time() - t:.0f} s", {s: f"FM {r['fm_bits'].sum(1).mean():.2f} head {r['bits'].sum(1).mean():.2f} bits a row" for s, r in res.items()}, flush=True)
