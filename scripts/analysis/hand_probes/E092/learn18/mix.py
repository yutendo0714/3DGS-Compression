"""mix.py <symbols_*.pt> <A,B[,C]> [...]: what coding with a mixture of the learners' probabilities would take off the bits, from every symbol's bits under each (look9.py, KEEP=1): p = the sum
of w_k p_k, w per channel (and apart for stage 0 and the later stages), either fixed or as the decoded rows' responsibilities say (EM's running counts, a file of rows at a time, with a start worth
`PRIOR` rows of equal weights). All numbers in % of FM's bits need FM's sum: given are % of the still head's bits."""
import sys
import torch

PRIOR = 2000.0


def fixed(b, w):
    """bits of the mixture with the weights w [K] of the models' bits b [K, n, C]"""
    return -(torch.logsumexp(-b * 0.6931471805599453 + torch.log(w)[:, None, None], 0) / 0.6931471805599453)


def online(b, rows, stage, decay=None):
    """The weights learn from what is decoded: a file at a time."""
    K, _, C = b.shape
    counts = torch.full((2, K, C), PRIOR / K, dtype=torch.float64)
    out, at = [], 0
    for n, g in zip(rows, stage):
        r = min(g % 4, 1)
        part = b[:, at: at + n].double()
        w = counts[r] / counts[r].sum(0)
        log = -part * 0.6931471805599453 + torch.log(w)[:, None]
        total = torch.logsumexp(log, 0)
        out.append(-(total / 0.6931471805599453).sum(-1))
        resp = torch.exp(log - total).sum(1)
        if decay:
            counts[r] *= 0.5 ** (n / decay)
        counts[r] += resp
        at += n
    return torch.cat(out), counts


def main():
    for path in sys.argv[1:]:
        if not path.endswith(".pt"):
            continue
        d = torch.load(path, weights_only=True)
        names = [k for k in d if k not in ("stage", "rows")]
        base = d["still"].double().sum()
        print("==", path.split("/")[-1], f"{len(d['still'])} rows; alone, % less than still: " + ", ".join(f"{a} {100 * float(1 - d[a].double().sum() / base):+.3f}" for a in names))
        sets = [a for a in sys.argv[1:] if not a.endswith(".pt")]
        for s in sets:
            ks = s.split(",")
            if any(k not in d for k in ks):
                continue
            b = torch.stack([d[k].float() for k in ks])
            even = fixed(b, torch.full((len(ks),), 1 / len(ks))).double().sum()
            got, counts = online(b, d["rows"], d["stage"])
            w = (counts / counts.sum(1, keepdim=True)).mean(-1)
            half, _ = online(b, d["rows"], d["stage"], decay=100000)
            low = b.double().sum(1).min(0).values.sum()                   # (the better model of every channel, known in advance)
            print(f"  {s:40s} even {100 * float(1 - even / base):+.3f}, learnt weights {100 * float(1 - got.sum() / base):+.3f} (stage 0 / later: {' '.join(f'{v:.2f}' for v in w[0])} / "
                  f"{' '.join(f'{v:.2f}' for v in w[1])}), with a half-life {100 * float(1 - half.sum() / base):+.3f}, the best one of each channel {100 * float(1 - low / base):+.3f}")


if __name__ == "__main__":
    main()
