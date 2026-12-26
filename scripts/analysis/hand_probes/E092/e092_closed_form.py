"""A closed form of learning while decoding (exploration of 2026-12-26, E091's note): behind the frozen head's mixture the normal score of a symbol is coded under N(a, s^2), a and log s
linear in features of the row (FM's representation, 256 whitened directions, and the head's last hidden layer), their weights the ridge regressions of the likelihood's two scores on all
rows decoded before. No step size, one pass. The rows of a scene's first part in the coding order, a coder file at a time, as in e092_adapt_probe.py, by whose functions the features are made.

Usage (repo root): python e092_closed_form.py cap_gb checkpoint arm out.json rows_dir scenes [rows of a part]
  rows_dir: the head's training row files (outputs/E092/rows/R/seed0/train): the whitened directions are fitted on eight files the head has not learnt from;
  scenes: "dev:0:2", or "0:4" of the training scenes the head has not learnt from.
Environment: NAMES, the variants ("<const|y|deep|both> <prior strength in rows><w: even in the whitened directions | r: in the raw ones>[ at: the place alone]"); PLAIN=1: no captured graphs."""
import json, math, os, sys, time
from pathlib import Path
import torch
P = Path(__file__).resolve().parents[4]
sys.path.insert(1, str(P / "src")); sys.path.insert(1, str(Path(__file__).parent))
import e092_adapt_probe as AP
from gsclab import fcgs_bridge as fb
from gsclab import fcgs_combined_train as CT
from gsclab import fcgs_error_train as ET
from gsclab.fcgs_error_memory import STREAMS, mixture_bits, unpack
from gsclab.fcgs_passes import captured
from gsclab.fcgs_refined_reader import between, score
from gsclab.fcgs_train import scene_id, splits

CHUNK = {"fea": 512, "feq": 256, "geo": 1024}
C0, KEEP = math.log(math.sqrt(2 * math.pi)), 1e-3
POOL = torch.cuda.graph_pool_handle()
NAMES = os.environ.get("NAMES", "still,deep 1e4w,both 3e3w,both 1e4w,both 3e4w,both 1e5w,both 3e4r,both 3e4w at").split(",")          # features, prior strength, its shape in the whitened directions (w: even; r: even in the raw ones)


def scores(low, high):
    mass = between(low, high).clamp_min(1e-9)
    pl, ph = torch.exp(-0.5 * low ** 2 - C0), torch.exp(-0.5 * high ** 2 - C0)
    mid, tight = 0.5 * (low + high), mass < 1e-6
    return torch.where(tight, mid, (pl - ph) / mass).clamp(-6, 6), torch.where(tight, mid ** 2 - 1, (low * pl - high * ph) / mass).clamp(-1, 20)


def coded(low, high, a, ls, bits):
    s, a = torch.exp(ls.clamp(-1.5, 1.5)), a.clamp(-2, 2)
    p = (1 - KEEP) * between((low - a) / s, (high - a) / s) + KEEP * 2.0 ** -bits
    return -torch.log2(p.clamp_min(1e-12))


class Closed:
    def __init__(self, stream, reader, files):
        self.stream, self.reader, self.warmed = stream, reader, False
        self.unit = reader.col.member.argmax(1)                          # each live channel's group
        self.C = reader.C
        reader.net[-1].register_forward_hook(lambda m, i, o: setattr(self, "last", i[0].detach()))
        self.basis = self._basis(files)
        self.names = NAMES
        self.graphs, self.captured, self.given = {}, False, None
        self.readers = {n: None for n in self.names}

    @torch.no_grad()
    def _ask(self, f, x):
        means, scales, probs = self.reader(f, x)
        low, high = (score(x + d, means, scales, probs) for d in (-0.5, 0.5))
        return low, high, mixture_bits(x, means, scales, probs), f["y"].float(), self.last.float()

    @torch.no_grad()
    def _basis(self, files):
        sums = [[0.0, 0.0, 0], [0.0, 0.0, 0]]
        for p in files:
            rows = ET.loaded(p)[self.stream]
            f = unpack({k: v[:2048] for k, v in rows["f"].items()}, "cuda")
            for i in range(0, 2048, CHUNK[self.stream]):
                got = self._ask({k: v[i: i + CHUNK[self.stream]] for k, v in f.items()}, rows["x"][i: i + CHUNK[self.stream]].cuda().float())
                for t, v in zip(sums, got[3:]):
                    v = v.double()
                    t[0], t[1], t[2] = t[0] + v.sum(0), t[1] + torch.einsum("ngd,nge->gde", v, v), t[2] + len(v)
        out = []
        for k, (m, c, n) in enumerate(sums):
            m = m / n
            ev, vec = torch.linalg.eigh((c / n - m[:, :, None] * m[:, None]).cpu())
            D = 256 if k == 0 else ev.shape[-1]
            ev, vec = ev.flip(-1)[:, :D], vec.flip(-1)[:, :, :D]
            ev = ev.clamp_min(1e-4 * ev[:, :1])
            out.append((m.float().cuda(), (vec / ev.sqrt()[:, None]).float().cuda(), (ev.mean(-1, keepdim=True) / ev).float().cuda()))
        return out

    def begin(self):
        dims = {"const": 1, "y": 1 + self.basis[0][1].shape[-1], "deep": 1 + self.basis[1][1].shape[-1]}
        dims["both"] = dims["y"] + dims["deep"] - 1
        dims = {k: v for k, v in dims.items() if any(n.split(" ")[0] == k for n in self.names)}
        self.A = {k: torch.zeros(self.C, d, d, device="cuda") for k, d in dims.items()}
        self.R = {k: torch.zeros(self.C, d, 2, device="cuda") for k, d in dims.items()}
        self.S, self.seen = torch.zeros(self.C, 2, device="cuda"), 0
        if self.given is None:                                           # tensors that never move
            self.beta = {k: torch.zeros(self.C, dims[k.split(" ")[0]], 2, device="cuda") for k in self.names[1:] if not k.endswith(" at")}
            self.new = {k: (torch.zeros_like(self.A[k]), torch.zeros_like(self.R[k])) for k in self.A}
            self.newS, self.sums = torch.zeros_like(self.S), {k: torch.zeros((), dtype=torch.float64, device="cuda") for k in self.names}
        for b in self.beta.values():
            b.zero_()

    def end(self):
        pass

    def warm(self, given):
        self.file({k: v[: 2 * CHUNK[self.stream]] for k, v in given.items()})
        self.begin()
        self.warmed, self.captured = True, os.environ.get("PLAIN") is None

    def _show(self, given, at):
        n, size = at.stop - at.start, CHUNK[self.stream]
        place = torch.arange(size, device="cuda")
        rows = {k: v[place.clamp_max(n - 1) + at.start] for k, v in given.items() if k == "_x" or not k.startswith("_")}
        rows["_counted"] = (place < n).float()
        if self.given is None:
            self.given = {k: v.clone() for k, v in rows.items()}
        for k, v in rows.items():
            self.given[k].copy_(v)

    def _work(self):
        f, x, m = {k: v for k, v in self.given.items() if not k.startswith("_")}, self.given["_x"], self.given["_counted"][:, None]
        low, high, bits, y, deep = self._ask(f, x)
        phi = self._features(y, deep)
        t = torch.stack(scores(low, high), -1) * m[..., None]
        self.sums["still"] += (bits * m).double().sum()
        for name in self.names[1:]:
            a = torch.einsum("ncd,cdt->nct", phi[name.split(" ")[0]], self.beta[name.removesuffix(" at")])
            self.sums[name] += (coded(low, high, a[..., 0], a[..., 1] * (0.0 if name.endswith(" at") else 1.0), bits) * m).double().sum()
        for k, v in ((k, v) for k, v in phi.items() if k in self.new):
            w = (v * m[..., None]).transpose(0, 1)
            self.new[k][0].add_(w.transpose(1, 2) @ w)
            self.new[k][1].add_(w.transpose(1, 2) @ t.transpose(0, 1))
        self.newS.add_((t ** 2).sum(0))

    def _features(self, y, deep):
        (my, vy, _), (md, vd, _) = self.basis
        y = torch.einsum("ngd,gde->nge", y - my, vy).clamp(-8, 8)[:, self.unit]                      # [n, C, 256]
        deep = torch.einsum("ncd,cde->nce", deep - md, vd).clamp(-8, 8)
        one = torch.ones(len(y), self.C, 1, device="cuda")
        return {"const": one, "y": torch.cat([one, y], -1), "deep": torch.cat([one, deep], -1), "both": torch.cat([one, y, deep], -1)}

    def _solve(self):
        info = (self.S + 2000 * torch.tensor([0.9, 1.5], device="cuda")) / (self.seen + 2000)        # Fisher information a row [C, 2]
        ry, rd = self.basis[0][2][self.unit], self.basis[1][2]
        raw = {"y": ry, "deep": rd, "both": torch.cat([ry, rd], -1), "const": ry[:, :0]}
        for name in self.beta:
            kind, lam = name.split(" ")
            shape, lam = lam[-1], float(lam[:-1])
            d = raw[kind] if shape == "r" else torch.ones_like(raw[kind])
            prior = torch.diag_embed(lam * torch.cat([torch.full((self.C, 1), 0.01, device="cuda"), d], -1))
            for t in (0, 1):
                L, _ = torch.linalg.cholesky_ex(info[:, t, None, None] * self.A[kind] + prior)
                self.beta[name][..., t].copy_(torch.cholesky_solve(self.R[kind][..., t: t + 1], L)[..., 0])

    @torch.no_grad()
    def file(self, given):
        n = len(given["_x"])
        for v in [*self.sums.values(), self.newS, *(x for pair in self.new.values() for x in pair)] if self.given is not None else ():
            v.zero_()
        for i in range(0, n, CHUNK[self.stream]):
            self._show(given, slice(i, min(i + CHUNK[self.stream], n)))
            if not self.captured:
                self._work()
                continue
            if "work" not in self.graphs:
                self.graphs["work"] = captured(self._work, POOL)
            self.graphs["work"].replay()
        for k in self.A:
            self.A[k] += self.new[k][0]
            self.R[k] += self.new[k][1]
        self.S, self.seen = self.S + self.newS, self.seen + n
        self._solve()
        return [self.sums[k].clone() for k in self.names]


def main():
    cap, ck, arm, out, folder, span = float(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4]), Path(sys.argv[5]), sys.argv[6]
    fb.STEP = int(sys.argv[7]) if len(sys.argv) > 7 else fb.STEP
    torch.cuda.set_per_process_memory_fraction(cap / 23.99)
    torch.set_num_threads(3)
    trained, cfg = CT.load_readers(ck, [arm])
    model, extras, heads = CT.frozen(cfg["memory"], int(cfg["seed"]), cfg)
    used = {p.name.rsplit("_", 1)[0] for p in (P / "outputs/E092/_rows_probe14").glob("*/seed0/train/*.pt")}
    files = [f for f in sorted(folder.glob("*.pt")) if f.name.rsplit("_", 1)[0] not in used]
    learners = {s: Closed(s, trained[arm][s], files[-8:]) for s in STREAMS}
    fresh = {f.name.rsplit("_", 1)[0] for f in files[:-8]}
    which, a, b = (["train"] + span.split(":"))[-3:]                      # "0:4" of the training scenes the head has not learnt from, "dev:0:2" of dev's
    a, b = int(a), int(b)
    plys = sorted((p for p in splits()["train"] if scene_id(p) in fresh), key=scene_id)[a:b] if which != "dev" else splits()["dev"][a:b]
    res = json.loads(out.read_text()) if out.exists() else {}
    for ply in plys:
        if scene_id(ply) in res:
            continue
        t0 = time.time()
        rec = AP.first_part(model, extras, heads, learners, ply, cfg)
        res[scene_id(ply)] = rec
        total = {k: {s: sum(rec[s][k]) for s in STREAMS} for k in ("FM", *learners["geo"].names)}
        fm = {s: total["FM"][s] for s in STREAMS}
        allfm = sum(fm.values())
        print(f"{scene_id(ply)[:10]} rows {[sum(rec[s]['rows']) for s in STREAMS]}, still {100 * (1 - sum(total['still'].values()) / allfm):.2f} fewer than FM, {time.time() - t0:.0f} s ({[rec[s]['seconds'] for s in STREAMS]}), peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
        for k in learners["geo"].names[1:]:
            print(f"   {k:14s} all {100 * (sum(total['still'].values()) - sum(total[k].values())) / allfm:+.3f}  " + "  ".join(f"{s} {100 * (total['still'][s] - total[k][s]) / fm[s]:+.3f}" for s in STREAMS), flush=True)
        out.write_text(json.dumps(res))


if __name__ == "__main__":
    main()
