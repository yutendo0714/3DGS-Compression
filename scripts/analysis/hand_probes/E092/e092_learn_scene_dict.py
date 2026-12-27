"""scene_dict2.py <folder of scene_grads.py> <out folder> [K] [streams]: the dictionary of scene deviations for the learner's trial, its directions chosen with the information measured inside the
span of the training scenes' changes (scene_span.py: natural coordinates there from the spread of the files' quarters), its prior variances what is left of the scenes' spread after the noise.
Saved as scene_dict.py's: D [P, K] in the learner's numbers with unit prior variances, m [K] the information a row."""
import math, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent))
from scene_dict import natural                                              # (kept here as e092_learn_scene_natural.py)


def main():
    folder, out, top = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 64
    torch.set_num_threads(4)
    for s in (sys.argv[4] if len(sys.argv) > 4 else "fea,feq,geo").split(","):
        d = torch.load(folder / f"{s}.pt", weights_only=True)
        w, root, quarter, files = natural(d, "cpu")                                              # [S, 4, P]
        names, sizes, quarter = d["names"], d["sizes"], float(quarter[0])
        del d
        S, _, P = w.shape
        x = w.mean(1)
        mean = x.mean(0)
        x -= mean
        val, V = torch.linalg.eigh((x @ x.T).double())
        keep = val > 1e-9 * val.max()
        C = (V[:, keep] / val[keep].sqrt()).float()                                              # directions = x^T C, orthonormal [S, r]
        r = C.shape[1]
        w -= w.mean(1, keepdim=True)
        E = torch.zeros(S, 4, r, dtype=torch.double)
        for at in range(0, P, 65536):                                                            # (x^T C a piece of the numbers at a time)
            E += (w[:, :, at: at + 65536] @ (x[:, at: at + 65536].T @ C)).double()
        size = E.pow(2).sum((1, 2))
        E = E * (3 * size.median() / size).clamp_max(1).sqrt()[:, None, None]
        M = torch.einsum("sqa,sqb->ab", E, E) * quarter / (3 * S)
        shrunk = 0.9 * M + 0.1 * torch.eye(r, dtype=torch.double) * M.diagonal().mean()
        e, R = torch.linalg.eigh(shrunk)
        half = R / e.sqrt()                                                                      # to natural coordinates inside the span
        Xs = (x @ x.T).double() @ C.double() @ half
        val2, V2 = torch.linalg.eigh(Xs.T @ Xs / (S - 1))
        val2, V2 = val2.flip(0), V2.flip(1)
        A = half @ V2[:, :top]                                                                   # [r, K]
        noise = (A.T @ M @ A).diagonal() / (4 * quarter)                                         # of a file's mean along them
        var = (val2[:top] - noise).clamp_min(0)
        good = var > 0.2 * noise
        A, var = A[:, good], var[good]
        D = torch.empty(P, A.shape[1])
        mix = C.double() @ (A * var.sqrt())
        for at in range(0, P, 65536):
            D[at: at + 65536] = (x[:, at: at + 65536].double().T @ mix).float()
        m = ((A * var.sqrt()).T @ M @ (A * var.sqrt())).diagonal()
        D /= root[:, None]
        torch.save({"names": names, "sizes": sizes, "of": {top: {"D": D, "m": m.float(), "variances": var, "eigenvalues": val2[: top + 4]}}}, out / f"dict_{s}.pt")
        print(f"{s}: {S} files, span {r}; kept {len(var)} of {top}; prior variances {[round(float(v), 5) for v in var[:10]]}, sum {float(var.sum()):.4f} = at most {float(var.sum()) / 2 / math.log(2):.3f} bits a row; "
              f"noise of a file along them {[round(float(v), 5) for v in noise[:4]]}; m {[round(float(v), 5) for v in m[:6]]}", flush=True)


if __name__ == "__main__":
    main()
