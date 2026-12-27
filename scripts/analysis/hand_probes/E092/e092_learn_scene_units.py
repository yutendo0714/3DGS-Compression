"""film_share.py <folder of scene_grads.py> <checkpoint> <arm> <folder with shared.pt> [streams]: how much of a scene's own change of the head lies in one gain and one shift for every unit of the
linear layers and in the numbers per channel (a few thousand numbers instead of 600,000), to second order; and how much of that in the first k directions of the other scenes there. In so few
numbers the directions of 128 scenes are found with little noise. The information is that of the two-sided white coordinates (one number a layer)."""
import math, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent))
import look4b as L
from look4b import CT, FN, STREAMS, whitened


def pieces(module, prefix: str, names: list) -> dict:
    """{name in the file: (U^-1 or None, T^-1, [weight | bias])} of the white layers."""
    out = {}
    for n, m in module.named_modules():
        if hasattr(m, "W") and hasattr(m, "T"):
            T = m.T.double()
            w = m.W.detach().double() @ T
            U = None if m.U is None else m.U.double()
            out[f"{prefix}{n}.W"] = (None if U is None else torch.linalg.inv(U), torch.linalg.inv(T), w if U is None else U @ w, m.has_bias)
    return out


def main():
    folder, checkpoint, arm, parts = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
    streams = sys.argv[5].split(",") if len(sys.argv) > 5 else STREAMS
    torch.set_num_threads(4)
    FN.install()
    trained, _ = CT.load_readers(checkpoint, [arm], device="cpu")
    shared = torch.load(parts / "shared.pt", map_location="cpu", weights_only=False)
    here = Path(__file__).parent
    for s in streams:
        d = torch.load(folder / f"{s}.pt", weights_only=True)
        moments, slopes = (torch.load(here / f"{k}_{s}.pt", weights_only=True) for k in ("moments", "slopes"))
        a, b = (whitened(m, moments, prefix, 0.03, slopes, 0.03) for m, prefix in ((trained[arm][s], "reader."), (shared["heads_out"][s], "fm.")))
        known = {**pieces(a, "", d["names"]), **{"fm:" + k: v for k, v in pieces(b, "", d["names"]).items()}}
        ok = torch.tensor([n >= 1024 for n in d["piece"]])
        g, files = d["grads"][ok], [f for f, k in zip(d["files"], ok) if k]
        S, Q, _ = g.shape
        rows, at, per, sizes = 2 * float(d["piece"][0]), 0, {}, {}
        for n, k in zip(d["names"], d["sizes"]):
            sq, own = d["squares"][at: at + k], g[:, :, at: at + k].double()
            at += k
            first, rest = n.split(".", 1) if "." in n else ("", n)
            key = ("fm:" if first in ("fm", "fast_fm") else "") + rest
            if n.endswith(".W"):
                undo, back, w, bias = known[key]
                info = float(sq.mean()) * 1024 * math.log(2) ** 2
                o, i = w.shape
                G = own.view(S, Q, o, i) @ back                                                 # (the slope by the weight itself: U^-1 G~ T^-1)
                G = G if undo is None else undo @ G
                parts_ = [torch.einsum("sqoi,oi->sqo", G, w)] + ([G[..., -1]] if bias else [])
                TT, UU = back @ back, torch.eye(o, dtype=torch.double) if undo is None else undo @ undo
                dirs = [w] + ([torch.cat([torch.zeros(o, i - 1), torch.ones(o, 1)], 1).double()] if bias else [])
                M = torch.cat([torch.cat([UU * (p @ TT @ q.T) for q in dirs], 1) for p in dirs], 0) * info
                h = -torch.cat(parts_, -1) * math.log(2)
            else:
                info = (0.9 * sq + 0.1 * sq.mean()).double() * 1024 * math.log(2) ** 2
                M, h = torch.diag(info), -own * math.log(2)
            e, V = torch.linalg.eigh(M)
            keep = e > 1e-6 * e.max()
            z = h @ (V[:, keep] / e[keep].sqrt())                                                # natural coordinates
            group = "FM's networks" if key.startswith("fm:") else ("constants" if not n.endswith(".W") else rest.split(".")[0])
            per.setdefault(group, []).append(z)
            sizes[group] = sizes.get(group, 0) + z.shape[-1]
        say = lambda v: f"{float(v.mean()) / 2 / math.log(2):+.3f} +- {float(v.std()) / S ** 0.5 / 2 / math.log(2):.3f}"  # noqa: E731
        w = torch.cat([v for vs in per.values() for v in vs], -1)
        halves = torch.stack([w[:, :2].mean(1), w[:, 2:].mean(1)], 1)
        A, B = halves[:, 0], halves[:, 1]
        P = w.shape[-1]
        print(f"== {s}: {S} files; gains, shifts and constants: {P} numbers of {sum(d['sizes'])}; all of it {say((A * B).sum(1))} bits a row")
        at = 0
        for k, vs in per.items():
            z = torch.cat(vs, -1)
            h2 = torch.stack([z[:, :2].mean(1), z[:, 2:].mean(1)], 1)
            print(f"     {k}: {sizes[k]} numbers, {say((h2[:, 0] * h2[:, 1]).sum(1))}")
        mean = halves.mean((0, 1))
        print(f"   the mean over the scenes alone {(float(mean @ mean) - P / (S * 2 * rows)) / 2 / math.log(2):+.3f}")
        sid = [f.rsplit("_", 1)[0] for f in files]
        order = sorted(set(sid))
        fold = torch.tensor([order.index(x) % 5 for x in sid])
        both, ks = halves.mean(1), (1, 2, 4, 8, 16, 32, 64, 100)
        got, prior = {k: torch.zeros(S, dtype=torch.double) for k in ks}, torch.zeros(S, dtype=torch.double)
        means = torch.zeros(S, dtype=torch.double)
        for q in range(5):
            tr, te = both[fold != q], fold == q
            mu = tr.mean(0)
            means[te] = 2 * 0.5 * ((A[te] + B[te]) @ mu) - mu @ mu                                # (the mean of the others as a fixed step: its gain, twice)
            X = tr - mu
            val, vec = torch.linalg.eigh(X @ X.T)
            val, vec = val.flip(0), vec.flip(1)
            U = X.T @ vec[:, : min(ks[-1], len(val) - 1)]
            U = U / U.norm(dim=0)
            pa, pb = (A[te] - mu) @ U, (B[te] - mu) @ U
            for k in ks:
                got[k][te] = (pa[:, :k] * pb[:, :k]).sum(1)
        print(f"   the other scenes' mean as a fixed step {say(means)}; beyond it, in their first k directions: " + ", ".join(f"{k}: {say(v)}" for k, v in got.items()))
        left = halves - both.mean(0)
        print(f"   beyond the mean of all, in all {P} numbers: {say((left[:, 0] * left[:, 1]).sum(1) * S / (S - 1))}", flush=True)


if __name__ == "__main__":
    main()
