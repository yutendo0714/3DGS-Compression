"""Is the way of reading the decoded rows a rate's own? E094 trains one head for each of FCGS's rates; here each of them reads the rows of every rate (dev's scenes, the first part, drawn rows, ideal bits, on the
processor; finished files are kept). Exploratory, dev only, no part of a verdict.
e094_heads_across_rates.py <out.json> <rates of the rows, comma> <head's rate=checkpoint> ... [rows=2048] [seed=0]"""
import json, math, os, statistics as st, sys, time
from pathlib import Path
import torch
from gsclab import fcgs_combined_train as CT, fcgs_error_train as ET, fcgs_final as FN
from gsclab.fcgs_error_memory import STREAMS, Columns, mixture_bits, model_mixture, unpack

ARM = "VPADKGL.att+AT"
out, rates = Path(sys.argv[1]), sys.argv[2].split(",")
words = dict(a.split("=", 1) for a in sys.argv[3:])
n, seed = int(words.pop("rows", 2048)), int(words.pop("seed", 0))
torch.set_num_threads(4)
FN.install()


def folder(lam: str) -> Path:
    return Path("outputs/E092/rows/R" if lam == "0.0004" else f"outputs/E094/rows/lmb{lam}/R") / f"seed{seed}" / "dev"


@torch.no_grad()
def main():
    heads = {lam: CT.load_readers(path, [ARM], device="cpu")[0][ARM] for lam, path in words.items()}
    got = json.loads(out.read_text()) if out.exists() else {}
    for k in range(20):                                                 # (one scene at every rate, then the next: a stop leaves whole scenes)
        for lam in rates:
            p = sorted(q for q in folder(lam).iterdir() if q.name.endswith("_0.pt"))[k]
            rec = got.setdefault(lam, {}).setdefault(p.stem[:12], {})
            todo = [h for h in heads if h not in rec]
            if not todo:
                continue
            t, item = time.time(), ET.loaded(p)
            for s in STREAMS:
                v, col = item[s], Columns(s, "cpu")
                pick = slice(0, None, max(1, len(v["x"]) // n))
                f, x = unpack({name: part[pick] for name, part in v["f"].items()}, "cpu"), v["x"][pick].float()
                weight = v["part_rows"] / len(x)
                rec.setdefault("FM", {})[s] = weight * sum(float(mixture_bits(x[:, here], *model_mixture(f, j, col, False)).double().sum()) for j, here in enumerate(col.here))
                for h in todo:
                    r = heads[h][s]
                    rec.setdefault(h, {})[s] = weight * sum(float(r.bits({name: part[i: i + 256] for name, part in f.items()}, x[i: i + 256]).double().sum()) for i in range(0, len(x), 256))
            beside = out.with_suffix(f".{os.getpid()}")
            beside.write_text(json.dumps(got))
            os.replace(beside, out)
            print(f"rows of {lam}, {p.stem[:12]}: " + ", ".join(f"head of {h} {100 * (1 - sum(rec[h].values()) / sum(rec['FM'].values())):+.2f} %" for h in heads if h in rec) + f", {time.time() - t:.0f} s", flush=True)
    table(got)


def table(got: dict):
    def cell(v):
        return f"{st.mean(v):+7.3f} +- {2 * st.stdev(v) / math.sqrt(len(v)):.3f}"
    for lam, scenes in got.items():
        names = [h for h in next(iter(scenes.values())) if h != "FM"]
        for streams in (STREAMS, *((s,) for s in STREAMS)):
            save = {h: [100 * (1 - sum(r[h][s] for s in streams) / sum(r["FM"][s] for s in streams)) for r in scenes.values() if h in r] for h in names}
            line = [f"head of {h} {cell(v)}" for h, v in save.items()]
            if lam in save:
                line += [f"| {h} less than its own {cell([a - b for a, b in zip(save[lam], v)])}" for h, v in save.items() if h != lam and len(v) == len(save[lam])]
            print(f"rows of {lam} ({len(scenes)} scenes) {'+'.join(streams):12s}", "; ".join(line))


if __name__ == "__main__":
    main()
