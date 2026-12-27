"""sent.py <cap GB> <checkpoint> <arm> <folder of store_part.py> <out.json> <variants "name:words;…"> [passes over the files] [replay] [streams] [scene's first letters]: what an encoder could
SEND of a scene: it goes on teaching the trained head (and FM's output networks) on all rows of the part in any order, and the weights' changes go into the file; the decoder does not learn.

Every sixth file is held out of the learning. After it, the bits of the held-out and of as many learnt files under the weights as learnt and under changes as they could be sent (quantised by the
step that is best for a number of the tensor's mean curvature, their cost under a two-sided geometric with a mass of its own at 0, fitted per tensor and counted with 24 bits a tensor).

Words of a variant: head, fm (rates); low=<rank>: every linear layer's change is A B T with T the whitening of the training scenes' inputs (learn/moments_*.pt), a and b the rates of A and B;
white=<damping>: the full change learnt in white coordinates; const: how many times faster than the head its numbers per channel learn."""
import copy, json, math, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent))
import look4 as L3                                                        # (kept here as e092_learn_look_coordinates.py; its frozen copy of the project's modules)
from look4 import CT, ET, FN, HL, RP, Answers, Reader, Shared, linears, split, unpack, STREAMS
from gsclab import fcgs_passes


MOMENTS = Path(os.environ.get("MOMENTS", Path(__file__).parent))


class Low(torch.nn.Module):
    def __init__(self, of: torch.nn.Linear, moment: torch.Tensor, rank: int, damping: float = 0.03, slopes: torch.Tensor | None = None):
        super().__init__()
        self.inputs, self.has_bias = of.in_features, of.bias is not None
        self.in_features, self.out_features = of.in_features, of.out_features
        white = L3.White(of, moment, damping, slopes)
        d = white.T.shape[0]
        self.register_buffer("T", white.T.clone())
        self.register_buffer("U", None if white.U is None else white.U.clone())
        self.register_buffer("W0", torch.cat([of.weight, of.bias[:, None]], 1).detach().clone() if self.has_bias else of.weight.detach().clone())
        rank = min(rank, d, of.out_features)
        gen = torch.Generator().manual_seed(d * 1000 + of.out_features)
        rows = torch.linalg.qr(torch.randn(d, rank, generator=gen))[0].T.to(self.T.device)
        self.A = torch.nn.Parameter(torch.zeros(of.out_features, rank, device=self.T.device))
        self.B = torch.nn.Parameter(rows.contiguous().clone())
        self.b = torch.nn.Parameter(torch.zeros(of.out_features, device=self.T.device)) if self.has_bias else None

    def forward(self, x):
        w = (self.A if self.U is None else self.U @ self.A) @ (self.B @ self.T)
        w = self.W0 + w
        return torch.nn.functional.linear(x, w[:, :self.inputs], w[:, self.inputs] + self.b if self.has_bias else None)


def lowered(module, moments, prefix, rank, slopes=None):
    module = copy.deepcopy(module)
    for n, m in linears(module):
        parent = module.get_submodule(n.rpartition(".")[0]) if "." in n else module
        new, last = Low(m, moments[prefix + n], rank, slopes=slopes[prefix + n] if slopes else None).to(m.weight.device), n.rpartition(".")[2]
        if isinstance(parent, torch.nn.Sequential):
            parent[int(last)] = new
        elif isinstance(parent, torch.nn.ModuleDict):
            parent[last] = new
        else:
            setattr(parent, last, new)
    return module


def steps_planned(self, f, x):
    """HL.LearningReader._steps with the rates' share from `plan` (a cosine from 1 to 0 over the look's steps, 64 steps of a ramp)."""
    for i in range(0, len(x), self.step):
        n = min(self.step, len(x) - i)
        self.of_step.fill_(n)
        for k in range(i, i + n, self.rows):
            self._show(f, x, slice(k, min(k + self.rows, i + n)))
            self._do("pass", self._pass)
        self.steps += 1
        t = min(1.0, self.steps / self.plan)
        part = min(1.0, self.steps / 64) * 0.5 * (1 + math.cos(math.pi * t))
        for group, lr in zip(self.opt.param_groups, self.rates):
            group["lr"].fill_(lr * part)
        self._do("step", self._step)


def regroup(r, own: dict) -> None:
    """A and B of the low-rank changes have rates of their own."""
    names = {id(p): n for n, p in r.named_parameters()}
    groups = []
    for g, lr in zip(r.opt.param_groups, r.rates):
        for p in g["params"]:
            name = names[id(p)]
            share = own["fm"] / own["head"] if name.startswith("fm.") else 1.0
            low = {"A": own["a"] * share, "B": own["b"] * share, "b": own["a"] * share} if "low" in own else {}
            groups.append((p, low.get(name.rpartition(".")[2], lr)))
    rates = sorted({lr for _, lr in groups})
    r.opt = torch.optim.Adam([{"params": [p for p, v in groups if v == lr], "lr": torch.tensor(lr, device=r.device)} for lr in rates], **({"fused": True, "capturable": True} if r.device.type == "cuda" else {}))
    r.rates = rates


def cost(k: torch.Tensor) -> float:
    """Bits of integers under P(0) = z, P(±n) = (1 - z)/2 (1 - r) r^(n-1), z and r fitted (24 bits)."""
    n, zero = k.numel(), int((k == 0).sum())
    if zero == n:
        return 24.0
    a = k[k != 0].abs().double()
    m, total = len(a), float(a.sum())
    r = 1 - m / total
    z = zero / n
    bits = -(zero * math.log2(z) if zero else 0.0) - m * math.log2((1 - z) / 2) - m * math.log2(1 - r if r < 1 else 1.0) - ((total - m) * math.log2(r) if r > 0 else 0.0)
    return bits + 24.0


def changes(r, reader, heads_out, moments: dict, count: int) -> dict:
    """{kind: (values of the learner's parameters, their bits or None)}: as learnt, as it could be sent, and the full change without FM's networks or at a low rank."""
    params = [(n, p) for n, p in r.named_parameters() if p.requires_grad]
    begin, state = {n: r.start[n] for n, _ in params}, {n: p.detach().clone() for n, p in params}
    out = {"learnt": (state, None)}
    squares = {n: float((r.opt.state[p]["exp_avg_sq"] / (1 - 0.999 ** min(r.steps, 10 ** 5))).mean()) for n, p in params}
    for wide in (0.5, 1, 2, 4):
        new, total = {}, 0.0
        for n, p in params:
            h = math.log(2) * 1024 * squares[n]                                                   # a row's curvature in bits, from the steps' gradients (means of 1,024 rows)
            step = wide * math.sqrt(12 / (math.log(2) * count * h)) if h > 0 else 1e9
            ways = []
            for base in ([begin[n], 0 * begin[n]] if n.rpartition(".")[2] == "B" else [begin[n]]):        # (B's start is only a way to begin: whichever is shorter)
                k = torch.round((state[n] - base) / step)
                ways.append((cost(k), base + k * step))
            bits, new[n] = min(ways, key=lambda w: w[0])
            total += bits
        out[f"sent{wide}"] = new, total
    if "low" in r.own:
        return out
    out["head alone"] = {n: (state[n] if not n.startswith("fm.") else begin[n]) for n in state}, None
    groups = {"net": ("net.",), "attention": ("query", "key", "beta", "temper", "lin_like", "lin_apart"), "rep": ("rep", "emb"), "past": ("lin_past", "read_past"),
              "constants": ("bias", "lin", "lin_own")}
    of = lambda n: next((g for g, starts in groups.items() if any(n == "reader." + b or (n.startswith("reader." + b) and (b[-1] == "." or n[len("reader." + b)] == ".")) for b in starts)), "other")  # noqa: E731
    for g in (*groups, "other"):                                                                # a group of the numbers alone back at its start
        if any(n.startswith("reader.") and of(n) == g for n in state):
            out[f"without {g}"] = {n: (begin[n] if n.startswith("reader.") and of(n) == g else state[n]) for n in state}, None
    for rank in (2, 4, 8, 10 ** 4):                                                               # how low the rank of the full change is
        new = dict(state)
        for prefix, module in (("reader.", reader), ("fm.", heads_out)):
            for n, m in linears(module):
                if "white" in r.own:
                    key = f"{prefix}{n}.W"
                    U, z, V = torch.linalg.svd((state[key] - begin[key]).double(), full_matrices=False)
                    new[key] = begin[key] + ((U[:, :rank] * z[:rank]) @ V[:rank]).float()
                    continue
                w, b = f"{prefix}{n}.weight", f"{prefix}{n}.bias"
                D = (state[w] - begin[w]).double()
                T = L3.White(m, moments[prefix + n], 0.03).T.double().to(D.device)
                if b in state:
                    D = torch.cat([D, (state[b] - begin[b]).double()[:, None]], 1)
                U, z, V = torch.linalg.svd(torch.linalg.solve(T.T, D.T).T, full_matrices=False)
                D = ((U[:, :rank] * z[:rank]) @ V[:rank] @ T).float()
                new[w] = begin[w] + D[:, : m.in_features]
                if b in state:
                    new[b] = begin[b] + D[:, m.in_features]
        out[f"rank{rank}" if rank < 10 ** 4 else "all ranks"] = new, None
    return out


def main():
    cap, checkpoint, arm, folder, out, words = float(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4]), Path(sys.argv[5]), sys.argv[6]
    passes, replay = int(sys.argv[7]) if len(sys.argv) > 7 else 2, int(sys.argv[8]) if len(sys.argv) > 8 else 1
    streams = sys.argv[9].split(",") if len(sys.argv) > 9 else STREAMS
    only, most = sys.argv[10] if len(sys.argv) > 10 else "", int(sys.argv[11]) if len(sys.argv) > 11 else 10 ** 6
    torch.cuda.set_per_process_memory_fraction(cap / 23.99)
    torch.set_num_threads(3)
    FN.install()
    HL.LearningReader._steps = steps_planned
    trained, cfg = CT.load_readers(checkpoint, [arm])
    shared = torch.load(folder / "shared.pt", map_location="cpu", weights_only=False)
    res = json.loads(out.read_text()) if out.exists() else {}
    for d in [d for d in sorted(folder.iterdir()) if (d / "part.json").exists() and d.name.startswith(only)]:
        rec, meta = res.setdefault(d.name, {}), json.loads((d / "part.json").read_text())
        for s in streams:
            if s in rec:
                continue
            t0, q = time.time(), shared["q"][s].cuda()
            counts = meta[s]["rows"][:most]
            few = int(os.environ.get("LEARN", 0))
            learnt = [i for i in range(len(counts)) if i % 6 != 5]
            if few:
                learnt = learnt[:: max(1, len(learnt) // few)][:few]
            steps = passes * (1 + replay) * sum(-(-counts[i] // 1024) for i in learnt)
            moments = {k: v.cuda() for k, v in torch.load(MOMENTS / f"moments_{s}.pt", weights_only=True).items()}
            learners, pool = {}, torch.cuda.graph_pool_handle()
            commons = RP.Decoded(int(os.environ.get("KEPT", RP.KEPT)))
            for name, learn in (w.split(":") for w in words.split(";")):
                own = {k: float(v) for k, v in (p.split("=") for p in learn.split("+"))}
                start, heads_out = trained[arm][s], shared["heads_out"][s].cuda()
                slopes = {k: v.cuda() for k, v in torch.load(MOMENTS / f"slopes_{s}.pt", weights_only=True).items()} if "slopes" in own else None
                if "low" in own:
                    start, heads_out = (lowered(m, moments, prefix, int(own["low"]), slopes) for m, prefix in ((start, "reader."), (heads_out, "fm.")))
                elif "white" in own:
                    start, heads_out = (L3.whitened(m, moments, prefix, own["white"], slopes) for m, prefix in ((start, "reader."), (heads_out, "fm.")))
                r = Reader(start, {"head": own["head"], "fm": own["fm"], "replay": replay}, CT.file_rows_of(cfg), own.get("const", float(cfg["constants_lr"])), float(cfg["clip"]), pool=pool, heads_out=heads_out)
                r.add_means([])
                regroup(r, own)
                r.plan, r.own = steps, own
                r.begin_stream(0, q)
                r.known = Shared(commons)
                r.stores = [r.known]
                learners[name] = r
            gen = torch.Generator().manual_seed(1)
            order = [learnt[i] for _ in range(passes) for i in torch.randperm(len(learnt), generator=gen).tolist()]
            with ThreadPoolExecutor(2) as reading:
                paths = [d / f"{s}_{i:03d}.pt" for i in order]
                ahead = [reading.submit(ET.loaded, p) for p in paths[:3]]
                for i in range(len(paths)):
                    item = ahead.pop(0).result()
                    if i + 3 < len(paths):
                        ahead.append(reading.submit(ET.loaded, paths[i + 3]))
                    f, x = {k: v.cuda() for k, v in item["f"].items()}, item["x"].cuda().float()
                    if replay:
                        commons.add(f, x)
                    for r in learners.values():
                        with torch.enable_grad():
                            r._file(f, x)
            assert all(r.steps == steps for r in learners.values()), (steps, [r.steps for r in learners.values()])
            took = time.time() - t0
            asked, bits_sent, count = {}, {}, sum(counts)
            if os.environ.get("KEEP"):                                   # (what was learnt, to try ways of sending it later)
                torch.save({name: {n: (r.start[n].cpu(), p.detach().cpu(), (r.opt.state[p]["exp_avg_sq"] / (1 - 0.999 ** min(r.steps, 10 ** 5))).cpu()) for n, p in r.named_parameters()
                                   if p.requires_grad} for name, r in learners.items()}, Path(os.environ["KEEP"]) / f"learnt_{d.name[:8]}_{s}.pt")
            for name, r in learners.items():
                for kind, (state, bits) in changes(r, trained[arm][s], shared["heads_out"][s], moments, count).items():
                    asked[name, kind] = state
                    if bits is not None:
                        bits_sent[name, kind] = bits
            answers = Answers(True, pool=pool)
            looked = [i for i in range(len(counts)) if i % 6 in (2, 5)]
            if few:                                                      # (as many held out as learnt, a quarter of `few` each)
                held = [i for i in range(len(counts)) if i % 6 == 5]
                looked = sorted([*learnt[:: 4], *held[:: max(1, len(held) // (few // 4))][: few // 4]])
            got = {k: [] for k in asked}
            still = []
            with ThreadPoolExecutor(2) as reading:
                paths = [d / f"{s}_{i:03d}.pt" for i in looked]
                ahead = [reading.submit(ET.loaded, p) for p in paths[:3]]
                for i in range(len(paths)):
                    item = ahead.pop(0).result()
                    if i + 3 < len(paths):
                        ahead.append(reading.submit(ET.loaded, paths[i + 3]))
                    f, x = {k: v.cuda() for k, v in item["f"].items()}, item["x"].cuda().float()
                    sums = {}
                    for k in range(0, len(x), ET.PIECE):
                        piece, xs = unpack({a: v[k: k + ET.PIECE] for a, v in f.items()}, "cuda"), x[k: k + ET.PIECE]
                        b, _ = answers({"still": trained[arm][s]}, piece, xs, q)["still"]
                        sums["still"] = sums.get("still", 0) + b.double().sum()
                        for (name, kind), state in asked.items():
                            r = learners[name]
                            with torch.no_grad():
                                for n, p in r.named_parameters():
                                    if n in state:
                                        p.copy_(state[n])
                            b, _ = answers({name: r}, piece, xs, q)[name]
                            sums[name, kind] = sums.get((name, kind), 0) + b.double().sum()
                    still.append(sums["still"])
                    for k in got:
                        got[k].append(sums[k])
            fm = [meta[s]["FM"][i] for i in looked]
            rec[s] = {"files": looked, "rows": [counts[i] for i in looked], "FM": fm, "FM_all": sum(meta[s]["FM"][:most]), "still": torch.stack(still).tolist(),
                      "got": {f"{a} {k}": torch.stack(v).tolist() for (a, k), v in got.items()}, "sent": {f"{a} {k}": v for (a, k), v in bits_sent.items()},
                      "numbers": {a: sum(p.numel() for p in r.parameters() if p.requires_grad) for a, r in learners.items()}, "steps": steps, "seconds": [round(took), round(time.time() - t0)], "learnt": sum(counts[i] for i in learnt) / count}
            table(d.name, s, rec[s])
            out.write_text(json.dumps(res))
            del learners, asked, answers, commons, r, state
            torch.cuda.empty_cache()


def table(scene, s, r):
    held = [i for i, k in enumerate(r["files"]) if k % 6 == 5]
    known = [i for i, k in enumerate(r["files"]) if k % 6 != 5]
    of = lambda v, at: sum(v[i] for i in at)  # noqa: E731
    print(f"{scene[:6]} {s}: {r['steps']} steps, learnt in {r['seconds'][0]} s, all {r['seconds'][1]} s, numbers {r['numbers']}, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB")
    for k, v in r["got"].items():
        gains = [100 * (of(r["still"], at) - of(v, at)) / of(r["FM"], at) for at in (known, held)]
        sent, w = r["sent"].get(k), r.get("learnt", 5 / 6)
        whole = w * gains[0] + (1 - w) * gains[1]                        # over all rows of the part
        print(f"   {k:20s} learnt files {gains[0]:+.3f}  held out {gains[1]:+.3f}" + (f"  sent {sent / 8e3:7.1f} kB = {100 * sent / r['FM_all']:.3f}  left {whole - 100 * sent / r['FM_all']:+.3f}" if sent else ""), flush=True)


if __name__ == "__main__":
    main()
