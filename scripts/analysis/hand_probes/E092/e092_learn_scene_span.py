"""scene_span.py <folder of scene_grads.py> <checkpoint> <arm> <folder with shared.pt> <out.json> [streams]: what the best k shared directions of the training scenes would give a new scene, in bits
a row, with the information inside these directions MEASURED (from the spread of the files' quarters) and not taken from one number a layer. Everything goes through the inner products of the
quarters' slopes. Spaces: all numbers; the head's; FM's networks'; and one gain and one shift a unit with the numbers per channel (`units`: a few thousand numbers)."""
import json, math, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent))
import look4b as L
from look4b import CT, FN, STREAMS, whitened
from film_share import pieces                                             # (kept here as e092_learn_scene_units.py)

NAT = 1 / (2 * math.log(2))


def scale_of(v: torch.Tensor, quarter: float, whole: bool) -> torch.Tensor:
    """A row's information of a tensor's numbers from the quarters' slopes [S, 4, k]: the median over the files."""
    var = v.var(1) * quarter
    mid = var.mean(1).median()
    return mid.expand(v.shape[-1]) if whole else 0.9 * var.median(0).values * (mid / var.median(0).values.mean()) + 0.1 * mid


def products(folder: Path, s: str, trained, shared, here: Path) -> tuple:
    """({space: the quarters' inner products [4 S, 4 S], in nats}, rows a quarter, files)."""
    d = torch.load(folder / f"{s}.pt", weights_only=True)
    g, quarter = d["grads"], float(max(d["piece"]))
    full = torch.tensor([n == max(d["piece"]) for n in d["piece"]])                               # (a scene may have too few rows of a stream)
    d["files"], g = [f for f, k in zip(d["files"], full) if k], g[full]
    at, over = 0, []
    for n, k in zip(d["names"], d["sizes"]):
        e = g[:, :, at: at + k].var(1).mean(1)
        over.append(e / e.median())
        at += k
    bad = torch.stack(over).median(0).values > 5
    files = [f for f, b in zip(d["files"], bad) if not b]
    g = g[~bad]
    S = len(g)
    moments, slopes = (torch.load(here / f"{k}_{s}.pt", weights_only=True) for k in ("moments", "slopes"))
    a, b = (whitened(m, moments, prefix, 0.03, slopes, 0.03) for m, prefix in ((trained[s], "reader."), (shared["heads_out"][s], "fm.")))
    known = {**{"reader." + k: v for k, v in pieces(a, "", None).items()}, **{"fm." + k: v for k, v in pieces(b, "", None).items()}}
    out = {k: torch.zeros(4 * S, 4 * S, dtype=torch.double) for k in ("all", "head", "FM's networks", "units", "units of the head", "constants")}
    count = {k: 0 for k in out}
    at = 0

    def add(keys, z):
        z = (z.reshape(4 * S, -1) * -math.log(2)).float()
        K = (z @ z.T).double()
        for k in keys:
            out[k] += K
            count[k] += z.shape[1]

    for n, k in zip(d["names"], d["sizes"]):
        v = g[:, :, at: at + k]
        at += k
        fm = n.startswith("fm.")
        info = scale_of(v, quarter, n.endswith(".W")) * math.log(2) ** 2
        add(["all", "FM's networks" if fm else "head"], v / info.clamp_min(1e-30).sqrt())
        if n.endswith(".W"):
            undo, back, w, bias = known[n]
            o, i = w.shape
            G = v.double().reshape(S, 4, o, i) @ back
            G = G if undo is None else undo @ G
            for z in [torch.einsum("sqoi,oi->sqo", G, w)] + ([G[..., -1]] if bias else []):
                add(["units"] + ([] if fm else ["units of the head"]), z / (scale_of(z, quarter, False) * math.log(2) ** 2).clamp_min(1e-30).sqrt())
        else:
            add(["units", "units of the head", "constants"], v / info.clamp_min(1e-30).sqrt())
    return out, count, quarter, files, [f for f, b in zip(d["files"], bad) if b]


def read(K: torch.Tensor, quarter: float, files: list, ks=(1, 2, 4, 8, 16, 32, 64)) -> dict:
    """Gains (bits a row, second order) of every scene from directions that the scenes of the other folds show."""
    S = len(files)
    mean = torch.kron(torch.eye(S), torch.full((1, 4), 0.25)).double()                            # [S, 4 S]
    halves = [torch.kron(torch.eye(S), torch.tensor([[0.5, 0.5, 0, 0]])).double(), torch.kron(torch.eye(S), torch.tensor([[0, 0, 0.5, 0.5]])).double()]
    spread = torch.eye(4 * S, dtype=torch.double) - torch.kron(torch.eye(S), torch.full((4, 4), 0.25)).double()
    fold = torch.arange(S) % 5                                                                    # (the files are sorted by the scenes' hashes: any split is a random one)
    got = {k: torch.zeros(S, dtype=torch.double) for k in ks}
    common, variances = torch.zeros(S, dtype=torch.double), []
    for q in range(5):
        tr, te = (fold != q).nonzero()[:, 0], (fold == q).nonzero()[:, 0]
        mu = mean[tr].mean(0, keepdim=True)                                                       # the others' mean, as a combination of the quarters
        X = mean[tr] - mu
        val, V = torch.linalg.eigh(X @ K @ X.T)
        keep = val > 1e-9 * val.max()
        U = (V[:, keep] / val[keep].sqrt()).T @ X                                                 # [r, 4 S]: orthonormal directions
        U = torch.cat([U, mu], 0)                                                                 # (the mean as the last one)
        in_ = lambda C: C @ K @ U.T  # noqa: E731
        rows = (tr[:, None] * 4 + torch.arange(4)).flatten()
        E = in_(spread[rows])                                                                     # the training files' quarters about their means
        size = E.reshape(len(tr), 4, -1).pow(2).sum((1, 2))
        E = E.reshape(len(tr), 4, -1) * (3 * size.median() / size).clamp_max(1).sqrt()[:, None, None]            # (a file with a wild spread counts as one of three times the median)
        dof = 3 * len(tr)
        M = torch.einsum("sqa,sqb->ab", E, E) * quarter / dof                                     # a row's information in these directions
        # the mean alone
        m = M[-1, -1]
        A, B = in_(halves[0][te]), in_(halves[1][te])
        step = float((mu @ K @ mu.T) / m)                                                         # as far as the others' mean says
        common[te] = ((A[:, -1] + B[:, -1]) / m * step - step ** 2 * m / m * m) if False else ((A[:, -1] + B[:, -1]) * (in_(mu)[0, -1] / m) - (in_(mu)[0, -1] ** 2) / m)
        # the others, orthogonal to the mean in the measured metric
        r = len(U) - 1
        W = torch.eye(r + 1, dtype=torch.double)[:r] - (M[:r, -1:] / m) @ torch.eye(r + 1, dtype=torch.double)[r:]
        Mr = W @ M @ W.T
        shrunk = 0.9 * Mr + 0.1 * torch.eye(r, dtype=torch.double) * Mr.diagonal().mean()
        e, R = torch.linalg.eigh(shrunk)
        root = R / e.sqrt()                                                                       # natural coordinates inside the span
        Xs = (in_(mean[tr] - mu) @ W.T) @ root
        val2, V2 = torch.linalg.eigh(Xs.T @ Xs / len(tr))
        V2 = V2.flip(1)
        variances.append(val2.flip(0)[:8])
        D = root @ V2                                                                             # [r, r]: the directions in turn
        muA, muB = (in_(h[te]) - in_(mu) for h in halves)
        for k in ks:
            Dk = D[:, : min(k, r)]
            Mk = Dk.T @ Mr @ Dk
            inv = torch.linalg.inv(Mk) * (dof - Dk.shape[1] - 1) / dof
            got[k][te] = (((muA @ W.T) @ Dk @ inv) * ((muB @ W.T) @ Dk)).sum(1)
    say = lambda v: [round(float(v.mean()) * NAT, 4), round(float(v.std()) / S ** 0.5 * NAT, 4)]  # noqa: E731
    return {"scenes": S, "the others' mean as a step": say(common), **{f"first {k}": say(v) for k, v in got.items()}, "variances": [round(float(v), 4) for v in torch.stack(variances).mean(0)]}


def made_up() -> None:
    torch.manual_seed(0)
    S, P, n = 160, 4000, 2048
    info = torch.exp(torch.randn(P))                                                              # a row's information, not told to the reading
    common = torch.randn(P); common *= 0.3 / common.norm()  # noqa: E702
    U = torch.linalg.qr(torch.randn(P, 3))[0]
    c, own = torch.randn(S, 3) * torch.tensor([0.8, 0.5, 0.4]), torch.randn(S, P) / P ** 0.5 * 0.7
    true = common + c @ U.T + own
    y = (true[:, None] + torch.randn(S, 4, P) / n ** 0.5) * info.sqrt()                           # slopes
    K = (y.reshape(4 * S, P) @ y.reshape(4 * S, P).T).double()
    print("true: common", round(0.09 * NAT, 3), "three directions", round(1.05 * NAT, 3), "own", round(0.49 * NAT, 3))
    print(read(K, n, [f"{i}" for i in range(S)]))


def main():
    if sys.argv[1] == "made-up":
        return made_up()
    folder, checkpoint, arm, parts, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4]), Path(sys.argv[5])
    streams = sys.argv[6].split(",") if len(sys.argv) > 6 else list(STREAMS)
    torch.set_num_threads(4)
    FN.install()
    trained, _ = CT.load_readers(checkpoint, [arm], device="cpu")
    shared = torch.load(parts / "shared.pt", map_location="cpu", weights_only=False)
    here = Path(__file__).parent
    res = json.loads(out.read_text()) if out.exists() else {}
    bits, part = {"fea": 16.4, "feq": 117.6, "geo": 46.5}, {"fea": 12.8, "feq": 36.1, "geo": 51.1}
    for s in streams:
        Ks, count, quarter, files, bad = products(folder, s, trained[arm], shared, here)
        res[s] = {"left out": bad}
        print(f"== {s}: {len(files)} files, left out {bad}; bits a row (second order)")
        for k, K in Ks.items():
            r = res[s][k] = {"numbers": count[k], **read(K, quarter, files)}
            print(f"   {k} ({count[k]}): the others' mean {r[chr(116) + 'he others' + chr(39) + ' mean as a step'][0]:+.3f}; first " + ", ".join(f"{n} {r[f'first {n}'][0]:+.3f}" for n in (1, 2, 4, 8, 16, 32, 64))
                  + f" +- {r['first 64'][1]:.3f} = {part[s] * r['first 64'][0] / bits[s]:+.3f} points; variances {r['variances'][:5]}", flush=True)
        out.write_text(json.dumps(res, indent=1))
    for k in res[streams[0]]:
        if k != "left out" and all(s in res for s in STREAMS):
            print(f"points of FM's main bits, {k}: mean {sum(part[s] * res[s][k][chr(116) + 'he others' + chr(39) + ' mean as a step'][0] / bits[s] for s in STREAMS):+.3f}, "
                  + ", ".join(f"first {n} {sum(part[s] * res[s][k][f'first {n}'][0] / bits[s] for s in STREAMS):+.3f}" for n in (1, 4, 16, 64)))


if __name__ == "__main__":
    main()
