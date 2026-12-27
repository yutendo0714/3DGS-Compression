"""compare.py <cap GB> <stream> <out.json> [files]: the final head's learner and its still head on the first files of a stored part, with torch.bmm as it is and with gsclab.fcgs_products: bits, and
the seconds a file takes (answers of the learner, steps, answers of the still head; the two ways taking turns at who comes first)."""
import json, os, sys, time
from pathlib import Path
P = Path("/workspace/3DGS-Compression")
sys.path.insert(0, str(P / "src"))
import torch
from gsclab import fcgs_combined_reader as CR, fcgs_combined_train as CT, fcgs_error_train as ET, fcgs_final as FN, fcgs_head_learning as HL, fcgs_products as PR, fcgs_replay as RP
from gsclab.fcgs_error_memory import unpack
from gsclab.fcgs_passes import Answers

ARM = os.environ.get("ARM", "VPADKGL.att+AT") + "@head=1e-3+fm=1e-4+const=10+decay=300+ramp=64+mean=1+white=1+thin=262144+geo:thin=524288"
CK = P / "outputs/E092/_interim/checkpoint.pt"
PARTS = P / "outputs/E092/_parts18"


def main():
    cap, s, out, many = float(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 16
    torch.cuda.set_per_process_memory_fraction(cap / 23.99)
    torch.set_num_threads(3)
    FN.install()
    plain, quick = CR.torch if not isinstance(CR.torch, PR.Torch) else torch, PR.Torch()
    arm, words = HL.split(ARM)
    trained, cfg = CT.load_readers(CK, [arm])
    shared = torch.load(PARTS / "shared.pt", map_location="cpu", weights_only=False)
    scene = sorted(d for d in PARTS.iterdir() if (d / "part.json").exists())[0]
    q, heads_out, coords = shared["q"][s].cuda(), shared["heads_out"][s].cuda(), FN.coordinates_of(CK, arm)[s]
    own = RP.words_of(words, s)
    ways, answers = {}, {}
    for name in ("before", "quick"):
        pool = torch.cuda.graph_pool_handle()
        ways[name] = RP.ReplayingReader(trained[arm][s], own, CT.file_rows_of(cfg), float(own.get("const") or cfg["constants_lr"]), float(cfg["clip"]), heads_out=heads_out, white=coords, pool=pool)
        answers[name] = Answers(True, pool=pool)
        ways[name].begin_stream(0, q)
    took, bits, still, steps = {n: [] for n in ways}, {n: [] for n in ways}, {n: [] for n in ways}, []
    for i in range(many):
        item = ET.loaded(scene / f"{s}_{i:03d}.pt")
        f, x = unpack(item["f"], "cuda"), item["x"].cuda().float()
        torch.cuda.synchronize()
        for name in list(ways)[:: 1 if i % 2 else -1]:
            CR.torch = quick if name == "quick" else plain                  # (a captured graph keeps the kernels it was captured with)
            r, t = ways[name], [time.time()]
            ask = lambda who: torch.cat([answers[name]({"r": who}, {a: v[k: k + ET.PIECE] for a, v in f.items()}, x[k: k + ET.PIECE], q)["r"][0] for k in range(0, len(x), ET.PIECE)]).double().cpu()  # noqa: E731
            bits[name].append(ask(r)); t.append(time.time())
            r.follow(f, x, 0, len(x)); torch.cuda.synchronize(); t.append(time.time())
            still[name].append(ask(trained[arm][s])); t.append(time.time())
            took[name].append([round(b - a, 3) for a, b in zip(t, t[1:])])
        steps.append(-(-len(x) // 1024))
    warm = range(4, many)
    total = lambda v: float(sum(b.sum() for b in v))  # noqa: E731
    a, b = (torch.cat(still[n]) for n in ways)
    la, lb = (torch.cat(bits[n]) for n in ways)
    rec = {"stream": s, "arm": ARM, "files": many, "bits still": {n: total(v) for n, v in still.items()}, "bits learning": {n: total(v) for n, v in bits.items()},
           "still: largest difference of a symbol's bits": float((a - b).abs().max()), "still: mean difference of a symbol's bits": float((a - b).abs().mean()),
           "learning: mean difference of a symbol's bits": float((la - lb).abs().mean()),
           "ms a step": {n: round(1e3 * sum(took[n][i][1] for i in warm) / sum(steps[i] for i in warm), 1) for n in ways},
           "s a file, answers of the learner": {n: round(sum(took[n][i][0] for i in warm) / len(warm), 3) for n in ways},
           "s a file, answers of the still head": {n: round(sum(took[n][i][2] for i in warm) / len(warm), 3) for n in ways},
           "seconds": took, "peak GiB": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "reserved GiB": round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)}
    out.write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: v for k, v in rec.items() if k not in ("seconds", "arm")}), flush=True)


if __name__ == "__main__":
    main()
