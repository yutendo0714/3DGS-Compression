"""e092_learn_look.py <cap GB> <checkpoint> <arm> <folder of e092_learn_store.py> <out.json> <variants: "name:learn words;name:learn words"> [files of a stream at most] [streams]: ways of learning while
decoding side by side on the stored rows, by the very classes that would code (gsclab.fcgs_replay): a file's bits under every variant's weights as they are, then its steps. A variant with mean=1
gives two rows, "<name>~" the bits under the running mean of the weights and "<name>" those under the learning weights themselves (the way of the same variant without the mean)."""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch
P = Path("/workspace/3DGS-Compression")
SRC = P / "src"
sys.path.insert(1, str(SRC))
from gsclab import fcgs_combined_train as CT
from gsclab import fcgs_error_train as ET
from gsclab import fcgs_final as FN
from gsclab import fcgs_replay as RP
from gsclab.fcgs_error_memory import STREAMS, unpack
from gsclab.fcgs_head_learning import split
from gsclab import fcgs_head_learning as HL
from gsclab import fcgs_passes
from gsclab.fcgs_passes import Answers

_captured = fcgs_passes.captured


def captured(work, pool):
    """What the first calls without capture left cached cannot be freed during a capture: it goes before."""
    torch.cuda.empty_cache()
    return _captured(work, pool)


fcgs_passes.captured = HL.captured = captured


class Fast:
    """A learning reader asked with the weights that learn, not with their mean."""
    def __init__(self, of):
        self.__dict__["of"] = of

    def __getattr__(self, k):
        return getattr(self.of, k)

    def __call__(self, f, x=None):
        asked = self.of.reader, self.of.fm
        self.of.reader, self.of.fm = self.of.fast, self.of.fast_fm
        try:
            return self.of(f, x)
        finally:
            self.of.reader, self.of.fm = asked


class Reader(RP.ReplayingReader):
    """Shown its rows in the types of the files (a file of feq is 440 MB in single precision), in single precision a pass at a time."""
    def _show(self, f, x, at):
        super()._show(unpack({k: v[at] for k, v in f.items()}, "cuda"), x[at], slice(0, at.stop - at.start))


class Shared(RP.Decoded):
    """One learner's draws from the rows that all learners of the look share (each would keep the same ones: some GB of main memory)."""
    def __init__(self, of):
        self.of = of
        super().__init__(of.most, of.seed)

    rows = property(lambda self: self.of.rows, lambda self, v: None)
    types = property(lambda self: self.of.types)
    n = property(lambda self: self.of.n, lambda self, v: None)

    def add(self, f, x):
        pass


def main():
    cap, checkpoint, arm, folder, out, words = float(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4]), Path(sys.argv[5]), sys.argv[6]
    most = int(sys.argv[7]) if len(sys.argv) > 7 else 10 ** 6
    streams = sys.argv[8].split(",") if len(sys.argv) > 8 else STREAMS
    torch.cuda.set_per_process_memory_fraction(cap / 23.99)
    torch.set_num_threads(3)
    FN.install()
    ways = {name.strip(): split("x@" + learn.strip())[1] for name, learn in (w.split(":") for w in words.split(";"))}
    trained, cfg = CT.load_readers(checkpoint, [arm])
    shared = torch.load(folder / "shared.pt", map_location="cpu", weights_only=False)
    rows_kept = int(os.environ.get("KEPT", RP.KEPT))
    res = json.loads(out.read_text()) if out.exists() else {}
    scenes = [d for d in sorted(folder.iterdir()) if (d / "part.json").exists()]
    for d in scenes:
        rec = res.setdefault(d.name, {})
        meta = json.loads((d / "part.json").read_text())
        for s in streams:
            if s in rec:
                continue
            t0, q = time.time(), shared["q"][s].cuda()
            learners, pool = {}, torch.cuda.graph_pool_handle()            # (a pool all of whose graphs are gone cannot be used again)
            for name, learn in ways.items():
                start = CT.reader_of(arm, s, cfg["memory"], int(cfg["seed"]), cfg).cuda().eval().requires_grad_(False) if learn.get("fresh") else trained[arm][s]
                learners[name] = Reader(start, learn, CT.file_rows_of(cfg), float(cfg["constants_lr"]), float(cfg["clip"]), pool=pool,
                                                    heads_out=shared["heads_out"][s].cuda() if learn.get("fm") else None, kept=rows_kept)
                learners[name].begin_stream(0, q)
            common = RP.Decoded(rows_kept)
            for r in learners.values():
                r.known = Shared(common)
            asked = {"still": trained[arm][s]}
            for name, r in learners.items():
                asked[name + ("~" if r.pairs is not None else "")] = r
                if r.pairs is not None:
                    asked[name] = Fast(r)
            answers, bits = Answers(True, pool=pool), {k: [] for k in asked}
            stages, counts = meta[s]["stage"][:most], meta[s]["rows"][:most]
            paths = [d / f"{s}_{i:03d}.pt" for i in range(len(stages))]
            with ThreadPoolExecutor(1) as reading:
                ahead = [reading.submit(ET.loaded, p) for p in paths[:2]]
                for i, (g, n) in enumerate(zip(stages, counts)):
                    item = ahead.pop(0).result()
                    if i + 2 < len(paths):
                        ahead.append(reading.submit(ET.loaded, paths[i + 2]))
                    f, x = {k: v.cuda() for k, v in item["f"].items()}, item["x"].cuda().float()
                    assert len(x) == n
                    for k in range(0, n, ET.PIECE):                       # (the pieces of the whole-scene measurement)
                        got = answers(asked, unpack({a: v[k: k + ET.PIECE] for a, v in f.items()}, "cuda"), x[k: k + ET.PIECE], q)
                        for a, (b, _) in got.items():
                            bits[a].append(b.double().sum())
                    for a in bits:                                        # (one sum a file)
                        pieces = -(-n // ET.PIECE)
                        bits[a] = bits[a][:-pieces] + [torch.stack(bits[a][-pieces:]).sum()]
                    if any(r.replay for r in learners.values()):
                        common.add(f, x)
                    for r in learners.values():
                        with torch.enable_grad():
                            r._file(f, x)                                 # (what `follow` does once a file is full)
            rec[s] = {"FM": meta[s]["FM"][:most], "rows": counts, "stage": stages, **{a: torch.stack(b).tolist() for a, b in bits.items()}, "seconds": round(time.time() - t0)}
            fm = sum(rec[s]["FM"])
            print(f"{d.name[:6]} {s} still {100 * (1 - sum(rec[s]['still']) / fm):.2f}; " + ", ".join(f"{a} {100 * (sum(rec[s]['still']) - sum(rec[s][a])) / fm:+.3f}" for a in bits if a != "still")
                  + f"; {rec[s]['seconds']} s, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
            out.write_text(json.dumps(res))
            del learners, asked, answers, common
            torch.cuda.empty_cache()
        if set(rec) == set(STREAMS):
            fm = sum(sum(rec[s]["FM"]) for s in STREAMS)
            print(f"{d.name[:6]} all: " + ", ".join(f"{a} {100 * sum(sum(rec[s]['still']) - sum(rec[s][a]) for s in STREAMS) / fm:+.3f}" for a in rec["geo"] if a not in ("FM", "rows", "stage", "seconds", "still")), flush=True)


if __name__ == "__main__":
    main()
