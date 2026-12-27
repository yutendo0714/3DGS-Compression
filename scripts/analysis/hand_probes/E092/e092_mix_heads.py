"""mix_heads.py <checkpoint> <arms, comma> <rows folder> <out.pt> [rows a stream and part] [parts at most]: every symbol's bits under several heads that were trained side by side, on drawn rows of the
first part of each of dev's scenes (on the CPU), and what coding with a mixture of two heads' probabilities (equal weights) would take off. Points of FM's bits, every part's rows weighed as the
part's rows, mean +- SE over the scenes."""
import itertools, json, math, statistics as st, sys, time
from pathlib import Path
import torch
P = Path("/workspace/3DGS-Compression")
sys.path.insert(1, str(P / "src"))
from gsclab import fcgs_combined_train as CT
from gsclab import fcgs_error_train as ET
from gsclab import fcgs_final as FN
from gsclab.fcgs_error_memory import STREAMS, Columns, mixture_bits, model_mixture, unpack


@torch.no_grad()
def main():
    checkpoint, arms, rows_dir, out = sys.argv[1], sys.argv[2].split(","), Path(sys.argv[3]), Path(sys.argv[4])
    n, most = int(sys.argv[5]) if len(sys.argv) > 5 else 2048, int(sys.argv[6]) if len(sys.argv) > 6 else 20
    torch.set_num_threads(3)
    FN.install()
    trained, cfg = CT.load_readers(checkpoint, arms, device="cpu")
    files = sorted(p for p in rows_dir.glob("*_0.pt"))[:most]
    got = torch.load(out, weights_only=True) if out.exists() else {}
    for p in files:
        if p.stem in got:
            continue
        t0, item, rec = time.time(), ET.loaded(p), {}
        for s in STREAMS:
            v, col = item[s], Columns(s, "cpu")
            pick = slice(0, None, max(1, len(v["x"]) // n))
            f, x = unpack({k: t[pick] for k, t in v["f"].items()}, "cpu"), v["x"][pick].float()
            fm = sum(mixture_bits(x[:, here], *model_mixture(f, j, col, False)).double().sum() for j, here in enumerate(col.here))
            keep = {}
            for a in arms:
                r = trained[a][s]
                keep[a] = torch.cat([r.bits({k: t[i: i + 256] for k, t in f.items()}, x[i: i + 256]) for i in range(0, len(x), 256)]).half()
            rec[s] = {"FM": float(fm), "weight": v["part_rows"] / len(x), "stage": f["stage"].cpu(), "bits": keep}
        got[p.stem] = rec
        torch.save(got, out)
        print(p.stem[:8], f"{time.time() - t0:.0f} s", " ".join(f"{a} {100 * (1 - sum(float(rec[s]['bits'][a].double().sum()) * rec[s]['weight'] for s in STREAMS) / sum(rec[s]['FM'] * rec[s]['weight'] for s in STREAMS)):.2f}" for a in arms), flush=True)
    read(got, arms)


def read(got, arms):
    def points(bits_of, streams=STREAMS):
        v = []
        for rec in got.values():
            fm = sum(rec[s]["FM"] * rec[s]["weight"] for s in streams)
            v.append(100 * (1 - sum(float(bits_of(rec[s]["bits"]).double().sum()) * rec[s]["weight"] for s in streams) / fm))
        return v

    def mix(names):
        return lambda b: -(torch.logsumexp(torch.stack([-b[a].double() * math.log(2) for a in names]), 0) - math.log(len(names))) / math.log(2)

    def text(v):
        return f"{st.mean(v):+.3f} ± {st.stdev(v) / len(v) ** 0.5 if len(v) > 1 else 0:.3f}"

    alone = {a: {ss: points(lambda b: b[a], ss) for ss in (STREAMS, *((s,) for s in STREAMS))} for a in arms}
    for a in arms:
        print(f"{a:40s} less than FM " + "  ".join(f"{'all' if len(ss) > 1 else ss[0]} {text(v)}" for ss, v in alone[a].items()))
    sets = [*itertools.combinations(arms, 2), *([tuple(arms)] if len(arms) > 2 else [])]
    for names in sets:
        line = []
        for ss in (STREAMS, *((s,) for s in STREAMS)):
            best = max(names, key=lambda a: st.mean(alone[a][ss]))
            line.append(f"{'all' if len(ss) > 1 else ss[0]} {text([m - b for m, b in zip(points(mix(names), ss), alone[best][ss])])}")
        print(f"{' + '.join(names):60s} over its better one: " + "  ".join(line))


if __name__ == "__main__":
    main()
