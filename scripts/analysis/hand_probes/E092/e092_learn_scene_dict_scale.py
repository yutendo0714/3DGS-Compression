"""dict_scale.py <cap GB> <out.json> [streams] [files]: what the 64 atoms of dict_<s>.pt are worth on training scenes that did not make them, and how large the information of a row really is.
From the first 1,024 or 6,144 rows of a file the posterior's mean c = h / (1 + n k m) for several k (1: the information m of the training scenes' median file; "own k": k times the scene's own level, which
comes from the spread of its passes' slopes); the bits of the file's last 2,048 rows with the weights moved by D c, against the still head."""
import json, math, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent))
import look4b as L                                                         # (e092_learn_look_coordinates.py and the class Posterior of e092_learn_look_few_steps.py)
from look4b import CT, ET, FN, Reader, whitened

KS, NS = ("own 1", "own 3", "own 10", "own 30", 1, 10), (1024, 6144)


def main():
    cap, out = float(sys.argv[1]), Path(sys.argv[2])
    streams = sys.argv[3].split(",") if len(sys.argv) > 3 else ["fea", "geo"]
    many = int(sys.argv[4]) if len(sys.argv) > 4 else 24
    torch.cuda.set_per_process_memory_fraction(cap / 23.99)
    torch.set_num_threads(3)
    FN.install()
    here, folder = Path(__file__).parent, L.P / "outputs/E092/_parts/R"
    trained, cfg = CT.load_readers(str(L.P / "outputs/E092/_probe14/R/checkpoint.pt"), ["EPADK.att"])
    shared = torch.load(folder / "shared.pt", map_location="cpu", weights_only=False)
    files = [p for i, p in enumerate(sorted((L.P / "outputs/E092/rows/R/seed0/train").glob("*.pt"))) if i % 3 == 1]        # (the dictionary has every third file, from the first)
    files = files[:: max(1, len(files) // many)][:many]
    res = json.loads(out.read_text()) if out.exists() else {}
    for s in streams:
        if s in res:
            continue
        t0 = time.time()
        moments = {k: v.cuda() for k, v in torch.load(here / f"moments_{s}.pt", weights_only=True).items()}
        slopes = {k: v.cuda() for k, v in torch.load(here / f"slopes_{s}.pt", weights_only=True).items()}
        a, b = (whitened(m, moments, prefix, 0.03, slopes, 0.03) for m, prefix in ((trained["EPADK.att"][s], "reader."), (shared["heads_out"][s].cuda(), "fm.")))
        r = Reader(a, {"head": 1e-3, "fm": 1e-4}, CT.file_rows_of(cfg), float(cfg["constants_lr"]), 1e9, heads_out=b)
        r.add_means([])
        r.begin_stream(0, shared["q"][s].cuda())
        found = torch.load(here / f"dict_{s}.pt", weights_only=True)
        D, m = found["of"][64]["D"].cuda(), found["of"][64]["m"].cuda()
        params = [p for ps in r.clipped for p in ps]
        names, sizes = {id(p): n for n, p in r.named_parameters()}, [p.numel() for p in params]
        assert [names[id(p)] for p in params] == list(found["names"])
        start = [p.detach().clone() for p in params]
        total = torch.zeros((), device="cuda", dtype=torch.double)

        def ask():
            with torch.no_grad():
                f = {k: v for k, v in r.given.items() if not k.startswith("_")}
                total.add_((r.bits(f, r.given["_x"]) * r.given["_counted"]).sum())

        def rows_of(item, at, n):
            return {k: v[at: at + n].cuda() for k, v in item["f"].items()}, item["x"][at: at + n].cuda().float()

        def bits(rows) -> float:
            total.zero_()
            for k in range(0, len(rows[1]), r.rows):
                r._show(*rows, slice(k, k + r.rows))
                r._do("ask", ask)
            return float(total)

        rec = {"files": [], "still": [], "level": {str(n): [] for n in NS}, "c": {str(n): [] for n in NS}, "bits": {f"{n}/{k}": [] for n in NS for k in KS}}
        with ThreadPoolExecutor(1) as reading:
            ahead = [reading.submit(ET.loaded, p) for p in files[:2]]
            for i in range(len(files)):
                item = ahead.pop(0).result()[s]
                if i + 2 < len(files):
                    ahead.append(reading.submit(ET.loaded, files[i + 2]))
                if len(item["x"]) < 8192:
                    continue
                r.of_step.fill_(1024)
                hs, seen, moves = [], torch.zeros(64, device="cuda"), {}
                for at in range(0, max(NS), 1024):
                    rows = rows_of(item, at, 1024)
                    for k in range(0, 1024, r.rows):
                        r._show(*rows, slice(k, k + r.rows))
                        if not r.captured:                              # once without a graph: CUDA's libraries wake up
                            with torch.enable_grad():
                                r._pass()
                            ask()
                            for p in params:
                                p.grad.zero_()
                            r.captured = True
                        with torch.enable_grad():
                            r._do("pass", r._pass)
                        now = -torch.cat([p.grad.flatten() for p in params]) @ D * (1024 * math.log(2))
                        hs.append(now - seen)
                        seen = now
                    for p in params:
                        p.grad.zero_()
                    seen = torch.zeros_like(seen)
                    if at + 1024 in NS:
                        each = torch.stack(hs)                          # [passes, 64]
                        moves[at + 1024] = (each.sum(0), float((each.var(0) / (r.rows * m)).mean()))
                last = rows_of(item, 6144, 2048)
                rec["files"].append(files[i].name)
                rec["still"].append(bits(last))
                for n, (hn, level) in moves.items():
                    rec["level"][str(n)].append(round(level, 3))
                    rec["c"][str(n)].append([round(float(v), 3) for v in hn / (1 + n * level * m)])
                    for k in KS:
                        move = (D @ (hn / (1 + n * (level * float(k[4:]) if isinstance(k, str) else k) * m))).split(sizes)
                        with torch.no_grad():
                            for p, p0, v in zip(params, start, move):
                                p.copy_(p0 + v.view_as(p))
                        rec["bits"][f"{n}/{k}"].append(bits(last))
                with torch.no_grad():
                    for p, p0 in zip(params, start):
                        p.copy_(p0)
        res[s] = rec
        out.write_text(json.dumps(res))
        still = torch.tensor(rec["still"], dtype=torch.double)
        print(f"{s}: {len(still)} files, {time.time() - t0:.0f} s, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB; saving on the last 2,048 rows, % of the still head's bits: mean (median, files with a gain)")
        for n in NS:
            print(f"  levels after {n} rows: {[round(v, 1) for v in sorted(rec['level'][str(n)])]}; c's rms {float(torch.tensor(rec['c'][str(n)]).square().mean().sqrt()):.2f}")
            print(f"  after {n} rows: " + ", ".join(f"k={k} {float((100 * (1 - torch.tensor(rec['bits'][f'{n}/{k}'], dtype=torch.double) / still)).mean()):+.3f} "
                  f"({float((100 * (1 - torch.tensor(rec['bits'][f'{n}/{k}'], dtype=torch.double) / still)).median()):+.3f}, {int((torch.tensor(rec['bits'][f'{n}/{k}'], dtype=torch.double) < still).sum())})" for k in KS), flush=True)
        del r, D
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
