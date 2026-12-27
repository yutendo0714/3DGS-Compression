"""scene_grads_read.py <folder> [streams] [cuda|cpu]: how much a head of its own would give a scene (to second order), how much of it is common to all scenes (what more training would give), and
how much of the rest lies in the first k directions that the other scenes show (five folds by scene, the other scenes' mean taken off)."""
import sys, math
from pathlib import Path
import torch


def group_of(n: str) -> str:
    return "FM's networks" if n.startswith(("fm", "fast_fm")) else n.split(".")[1] if "." in n else n


def natural(d: dict, most: float = 5.0) -> tuple:
    """(minus the slopes of two halves of every file, over the root of a row's information [S, 2, P], rows a half, files). A row's information is the variance of its slope: from the spread
    of a file's quarters, the median over the files (one file in 160 has a million times the others' variance: a mean would measure that file alone), per tensor in the white layers, per number
    elsewhere with a tenth of the tensor's; files whose spread is more than `most` times the median in half of the tensors are left out."""
    ok = torch.tensor([n >= 1024 for n in d["piece"]])
    g, quarter = d["grads"][ok], float(torch.tensor(d["piece"])[ok][0])
    files, at, info, over = [f for f, k in zip(d["files"], ok) if k], 0, torch.empty_like(d["squares"]), []
    for n, k in zip(d["names"], d["sizes"]):
        v = g[:, :, at: at + k].var(1) * quarter                         # [S, k]
        each = v.mean(1)
        mid = each.median()
        over.append(each / mid)
        info[at: at + k] = mid if n.endswith(".W") else 0.9 * v.median(0).values * (mid / v.median(0).values.mean()) + 0.1 * mid
        at += k
    bad = torch.stack(over).median(0).values > most
    print(f"   left out: {[(files[i][:10], round(float(torch.stack(over)[:, i].median()), 1)) for i in bad.nonzero()[:, 0].tolist()]}")
    g, files = g[~bad], [f for f, k in zip(files, bad) if not k]
    root = (info * math.log(2) ** 2).clamp_min(1e-30).sqrt()
    w = torch.stack([g[:, :2].mean(1), g[:, 2:].mean(1)], 1)
    return w.mul_(-math.log(2)).div_(root), 2 * quarter, files


def main():
    folder, streams = Path(sys.argv[1]), sys.argv[2].split(",") if len(sys.argv) > 2 else ["fea", "feq", "geo"]
    dev = sys.argv[3] if len(sys.argv) > 3 else "cpu"
    torch.set_num_threads(4)
    for s in streams:
        d = torch.load(folder / f"{s}.pt", weights_only=True)
        names, sizes = d["names"], d["sizes"]
        w, half, files = natural(d)
        del d
        w = w.to(dev)
        a, b = w[:, 0], w[:, 1]
        S, P = a.shape
        nat = 1 / (2 * math.log(2))
        say = lambda v: f"{float(v.mean()) * nat:+.3f} +- {float(v.std()) / S ** 0.5 * nat:.3f}"  # noqa: E731
        each = (a * b).sum(1)
        both = w.mean(1)
        mean = both.mean(0)
        whole, noise = float(mean @ mean), P / (S * 2 * half)
        print(f"== {s}: {S} files of {len(set(f.rsplit('_', 1)[0] for f in files))} scenes, {P} numbers, rows a half {int(half)}; noise energy {P / half:.1f} nats^2")
        print(f"   a head of the scene's own would save (to second order) {say(each)} bits a row; common to all scenes {(whole - noise) * nat:+.3f}")
        rest = ((a - mean) * (b - mean)).sum(1) + noise * (1 - 0)                                 # (the mean's own noise is in both halves)
        rest = rest * S / (S - 1) - noise * S / (S - 1)
        print(f"   beyond the common part {say(rest)}")
        at, per, common, count = 0, {}, {}, {}
        for n, k in zip(names, sizes):
            key = group_of(n)
            sl = slice(at, at + k)
            per[key] = per.get(key, 0) + (a[:, sl] * b[:, sl]).sum(1)
            common[key], count[key] = common.get(key, 0) + float((mean[sl] ** 2).sum()), count.get(key, 0) + k
            at += k
        print("   by group (all / common): " + ", ".join(f"{k} {float(v.mean()) * nat:+.3f} / {(common[k] - count[k] / (S * 2 * half)) * nat:+.3f} ({count[k]})" for k, v in sorted(per.items(), key=lambda kv: -float(kv[1].mean()))))
        sid = [f.rsplit("_", 1)[0] for f in files]
        order = sorted(set(sid))
        fold = torch.tensor([order.index(x) % 5 for x in sid])
        ks = (1, 2, 4, 8, 16, 32, 64)
        got, alone, left = {k: torch.zeros(S) for k in ks}, torch.zeros(S), torch.zeros(S)
        for q in range(5):
            tr, te = both[(fold != q).to(dev)], (fold == q)
            mu = tr.mean(0)
            X = tr - mu
            val, vec = torch.linalg.eigh(X.double() @ X.double().T)
            val, vec = val.flip(0), vec.flip(1)
            U = (X.T.double() @ vec[:, : ks[-1]] / val[: ks[-1]].clamp_min(1e-30).sqrt()).float()      # [P, K]
            at_, bt = a[te.to(dev)], b[te.to(dev)]
            alone[te] = ((at_ + bt) @ mu - mu @ mu).cpu()                 # the others' mean as a step of fixed length: its gain (times 2, in nats)
            left[te] = ((at_ - mu) * (bt - mu)).sum(1).cpu()
            pa, pb = (at_ - mu) @ U, (bt - mu) @ U
            for k in ks:
                got[k][te] = (pa[:, :k] * pb[:, :k]).sum(1).cpu()
            if q == 0:
                n1 = P / (2 * half)
                print(f"   the first eigenvalues / files {[round(float(v) / len(X), 3) for v in val[:10]]}; what noise alone gives {(1 + (P / len(X)) ** 0.5) ** 2 / (2 * half):.3f} (noise a file {n1:.1f})")
        base = float(rest.mean())
        print(f"   the others' mean as a fixed step {say(alone)}; what is left for the scene after it {say(left)} (with that mean's own noise)")
        print("   beyond the mean, in the first k directions of the other scenes: " + ", ".join(f"{k}: {say(v)} = {100 * float(v.mean()) / base:.0f} %" for k, v in got.items()), flush=True)
        del w, a, b, both


if __name__ == "__main__":
    main()
