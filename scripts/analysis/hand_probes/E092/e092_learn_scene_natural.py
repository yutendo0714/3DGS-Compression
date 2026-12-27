"""scene_dict.py <folder of scene_grads.py> <out folder> [K,K,...] [streams]: a dictionary of scene deviations. In natural coordinates every training scene shows its best change of the weights with
noise (scene_grads.py). The first K directions of the scenes' changes (their mean taken off) with the variances they have beyond the noise are the prior; the information that a row gives about
the K coefficients comes from the two halves' differences. Saved: D [P, K] in the learner's own numbers with unit prior variances and diagonal information m [K] a row, so that after n rows the
posterior's mean moves by D (h / (1 + n m)), h = -D' (sum of the rows' slopes, nats)."""
import math, sys
from pathlib import Path
import torch


def natural(d: dict, dev, most: float = 5.0) -> tuple:
    """The quarters' slopes in natural coordinates; a row's information from the spread of the files' quarters, the median over the files (one file in 160 has a million times the others'
    variance), files with more than `most` times the median's spread or fewer rows left out."""
    full = torch.tensor([n == max(d["piece"]) for n in d["piece"]])
    g, quarter = d["grads"][full], float(max(d["piece"]))
    files, at, info, over = [f for f, k in zip(d["files"], full) if k], 0, torch.empty_like(d["squares"]), []
    for n, k in zip(d["names"], d["sizes"]):
        v = g[:, :, at: at + k].var(1) * quarter
        each = v.mean(1)
        mid = each.median()
        over.append(each / mid)
        info[at: at + k] = mid if n.endswith(".W") else 0.9 * v.median(0).values * (mid / v.median(0).values.mean()) + 0.1 * mid
        at += k
    bad = torch.stack(over).median(0).values > most
    root = (info * math.log(2) ** 2).clamp_min(1e-30).sqrt().to(dev)
    keep = (~bad).nonzero()[:, 0].tolist()
    return -g[~bad].to(dev) * math.log(2) / root, root, torch.full((len(keep),), quarter, device=dev), [files[i] for i in keep]


def spiked(value: float, noise: float, gamma: float) -> float:
    """The variance of a direction from its eigenvalue in the sample covariance (noise variance a number `noise`, `gamma` numbers a sample): Baik, Ben Arous, Peche."""
    b = value - noise * (1 + gamma)
    inner = b * b - 4 * gamma * noise ** 2
    return 0.0 if b <= 0 or inner <= 0 else (b + math.sqrt(inner)) / 2


def dictionary(w: torch.Tensor, root: torch.Tensor, n: torch.Tensor, K: int) -> dict:
    S, Q, P = w.shape                                                                            # quarters of n rows
    both = w.mean(1).double()
    mean = both.mean(0)
    both = both - mean
    val, vec = torch.linalg.eigh(both @ both.T / (S - 1))
    val, vec = val.flip(0), vec.flip(1)
    U = both.T @ vec[:, :K]
    U = U / U.norm(dim=0)
    apart = w - w.mean(1, keepdim=True)
    noise = float((apart.double() ** 2).sum() / (S * (Q - 1) * P)) / Q                           # of a file's mean, a number
    gamma = P / (S - 1)
    lam = torch.tensor([spiked(float(v), noise, gamma) for v in val[:K]], dtype=torch.double, device=w.device)
    keep = lam > 0
    U, lam = U[:, keep], lam[keep]
    lam = lam * ((1 - gamma * noise ** 2 / lam ** 2) / (1 + gamma * noise / lam)).clamp_min(0.02)       # (a sample's direction holds this share of the true one)
    diff = apart.double() @ U                                                                    # [S, Q, K]; a quarter's mean has the covariance M / n
    M = torch.einsum("sqk,s,sql->kl", diff, n.double(), diff) / (S * (Q - 1))
    r = lam.sqrt()
    m, V = torch.linalg.eigh(r[:, None] * M * r)
    D = (U * r) @ V / root[:, None].double()
    return {"D": D.float().cpu(), "m": m.float().cpu(), "variances": lam.cpu(), "eigenvalues": val[: K + 4].cpu(), "noise": noise, "gamma": gamma, "mean": (mean / root.double()).float().cpu(),
            "information": M.diagonal().cpu()}


def main():
    folder, out = Path(sys.argv[1]), Path(sys.argv[2])
    ks = [int(k) for k in (sys.argv[3] if len(sys.argv) > 3 else "8,32,64").split(",")]
    torch.set_num_threads(4)
    for s in (sys.argv[4] if len(sys.argv) > 4 else "fea,feq,geo").split(","):
        d = torch.load(folder / f"{s}.pt", weights_only=True)
        w, root, n, files = natural(d, "cpu")
        res = {K: dictionary(w, root, n, K) for K in ks}
        torch.save({"names": d["names"], "sizes": d["sizes"], "of": res}, out / f"dict_{s}.pt")
        r = res[ks[-1]]
        print(f"{s}: {len(files)} files; noise a number {r['noise']:.2e} (1 / rows: {1 / (4 * float(n[0])):.2e}); variances {[round(float(v), 4) for v in r['variances'][:16]]} ... {len(r['variances'])} of {ks[-1]} above the noise; "
              f"their sum {float(r['variances'].sum()):.3f}; information of the first {[round(float(v), 1) for v in r['information'][:8]]}; m {[round(float(v), 4) for v in r['m'].flip(0)[:8]]}", flush=True)


if __name__ == "__main__":
    main()
