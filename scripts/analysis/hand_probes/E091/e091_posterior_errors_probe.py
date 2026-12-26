"""E091 hand probe 1 (descriptive; E086's and E091's criteria are unchanged): do the two gains over E084's M add up, the source
of a copy inferred from the row's symbols decoded before (E086's P) and the errors kept beside the values (E084's probe 11, ALL)?

Rows, M's outputs and ALL's constants are probe 11's (E069's 20 dev scenes, first part, 16,384 drawn rows a stream; the constants
of the ten scenes the fit did not see). feq and geo only: P leaves fea as M. Per channel group and block of channels (feq 4, geo 2):

  w'_k  prop. to  w_k exp(tau S_k),   S_k = the summed log-likelihoods of the row's symbols decoded before (earlier channel groups
  and blocks) under (1 - A) FM + A kernel_k, both as they were coded (E086's form C, tau 0.5).

  M, ALL      without the update (must repeat probe 11's bits)
  M+P         E086's P on these rows
  ALL+Pc      the updated weights for the 16 copies only
  ALL+Pa      the updated weights wherever ALL uses the candidates' weights: the copies, their average and its variance, the errors
              that shift FM's mean and set the widths and the share
  ALL+Pa at tau 0.25 and 1 (descriptive)
  ALL+Pa ev M (added 2026-12-26 after the first run: `second` as the last argument runs only M, ALL, ALL+Pa and this one)
              the same, the evidence under M's own mixture (FM and the head as they are, the kernels at the values): it needs none of
              ALL's numbers, so a learnt head could be given it ready made

Usage (PYTHONPATH src): python e091_posterior_errors_probe.py cap_gb cache probe11.json out.json [scenes [second]]
"""
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, "/workspace/3DGS-Compression/scripts/analysis/hand_probes/E084")
import e084_error_memory_probe as P11  # noqa: E402
from gsclab.fcgs_dict import channel_groups  # noqa: E402

BLOCK = {"feq": 4, "geo": 2}
CHUNK = 8192                             # rows at a time
K, NAMES = P11.K, P11.NAMES["ALL"]
FORMS = {"M": (False, None, 0.0), "M+P": (False, "copies", 0.5), "ALL": (True, None, 0.0), "ALL+Pc": (True, "copies", 0.5),
         "ALL+Pa": (True, "all", 0.5), "ALL+Pa t0.25": (True, "all", 0.25), "ALL+Pa t1": (True, "all", 1.0)}
SECOND = {**{k: FORMS[k] for k in ("M", "ALL", "ALL+Pa")}, "ALL+Pa ev M": (True, "all", 0.5)}


def rows_of(d: dict, has: torch.Tensor, device) -> dict:
    """The drawn rows `has` with a memory: every live channel, each group's candidates on every channel."""
    n, G = len(has), d["top"].shape[1]
    out = {k: d[k][has].to(device) for k in ("x", "m", "ls", "lw", "A", "h", "logw")}
    out["mu_p"], out["ls_p"] = P11.moments(out["m"], out["ls"], out["lw"])
    flat = d["top"][has].long().reshape(-1)                                                     # [n G K]
    out["v"] = d["X"][flat].float().view(n, G, K, -1).to(device)
    out["mu_k"], out["ls_k"] = (d[k][flat].view(n, G, K, -1).to(device) for k in ("MU", "LS"))
    near = d["near"][has].long().reshape(-1)
    z = (d["X"][near].float() - d["MU"][near]) * torch.exp(-d["LS"][near])
    out["l_all"] = torch.log(((z ** 2).clamp(max=36).mean(-1).view(n, K).mean(1) + 0.05) / 1.05).to(device)
    return out


@torch.no_grad()
def bits(d: dict, groups: list, size: int, pr: dict | None, update: str | None, tau: float, plain: bool = False) -> torch.Tensor:
    """[n, C] bits; `groups` the live channels of each channel group; pr ALL's constants per channel (None: M); `plain`: the
    evidence under M's own mixture."""
    n, C = d["x"].shape
    x, out = d["x"], torch.zeros(n, C, device=d["x"].device, dtype=torch.float64)
    p_fm, share, width = torch.zeros(n, C, device=x.device), torch.zeros(n, C, device=x.device), torch.zeros(n, C, device=x.device)
    done: list[int] = []

    def centres(j, cols, as_m=False):
        if pr is None or as_m:
            return d["v"][:, j][..., cols]
        mu, ratio = d["mu_p"][:, None, cols], torch.exp(pr["tau"][cols] * (d["ls_p"][:, None, cols] - d["ls_k"][:, j][..., cols]))
        k = d["mu_k"][:, j][..., cols]
        return mu + pr["kap"][cols] * (k - mu) + pr["rho"][cols] * ratio * (d["v"][:, j][..., cols] - k)

    def evidence(j, cols):
        kern = P11.bin_mass(x[:, None, cols], centres(j, cols, plain), width[:, None, cols])               # [n, K, c]
        lik = (1 - share[:, None, cols]).double() * p_fm[:, None, cols].double() + share[:, None, cols].double() * kern.double()
        return torch.log(lik.clamp_min(1e-300)).sum(-1)

    for j, own in enumerate(groups):
        S = torch.zeros(n, K, device=x.device, dtype=torch.float64)
        if update and done:
            S += evidence(j, done)
        for i in range(0, len(own), size):
            cols = own[i: i + size]
            w0 = d["logw"][:, j].exp()
            w = torch.softmax(d["logw"][:, j].double() + tau * S, -1).float() if update else w0
            r = (w if update == "all" else w0)[:, :, None]                                                 # where errors are read
            m, s, h, A = d["m"][:, cols], d["ls"][:, cols].exp(), d["h"][:, cols], d["A"][:, cols]
            centre = centres(j, cols)
            if pr is not None:
                z = (d["v"][:, j][..., cols] - d["mu_k"][:, j][..., cols]) * torch.exp(-d["ls_k"][:, j][..., cols])
                g = {k: v[cols] for k, v in pr.items()}
                l_c, l_all = torch.log(((r * (z ** 2).clamp(max=36)).sum(1) + 0.05) / 1.05), d["l_all"][:, None]
                m = m + (g["del"] * torch.exp(d["ls_p"][:, cols]) * (r * z.clamp(-3, 3)).sum(1))[..., None]
                s = s * torch.exp(g["b0"] + g["b1"] * l_c + g["b2"] * l_all)[..., None]
                h = h * torch.exp(g["c0"] + g["c1"] * l_c + g["c2"] * l_all)
                A = A + g["a0"] + g["a1"] * l_c + g["a2"] * l_all
            p_fm[:, cols] = (d["lw"][:, cols].exp() * P11.bin_mass(x[:, cols, None], m, s)).sum(-1)
            here = torch.sigmoid(A)
            coded = p_fm[:, cols]
            share[:, cols], width[:, cols] = here, h
            mem = (w[:, :, None] * P11.bin_mass(x[:, None, cols], centre, h[:, None])).sum(1)
            if pr is not None:
                avg = (r * centre).sum(1)
                var = (r * (centre - avg[:, None]) ** 2).sum(1)
                wide, u = torch.sqrt((h * torch.exp(g["d0"])) ** 2 + torch.exp(g["ks"]) * var), torch.sigmoid(g["u0"])
                mem = (1 - u) * mem + u * P11.bin_mass(x[:, cols], avg, wide)
            p = (1 - here) * coded + here * mem
            out[:, cols] = -torch.log2(p.clamp_min(1e-9)).double()
            if plain:                                                         # what the evidence reads: M's own numbers
                p_fm[:, cols] = (d["lw"][:, cols].exp() * P11.bin_mass(x[:, cols, None], d["m"][:, cols], d["ls"][:, cols].exp())).sum(-1)
                share[:, cols], width[:, cols] = torch.sigmoid(d["A"][:, cols]), d["h"][:, cols]
            if update:
                S += evidence(j, cols)
        done = done + own
    return out


def main() -> None:
    cap_gb, cache, eleven, out_path = float(sys.argv[1]), Path(sys.argv[2]), json.load(open(sys.argv[3])), sys.argv[4]
    P11.cap(cap_gb)
    ids = eleven["ids"][: int(sys.argv[5]) if len(sys.argv) > 5 else None]
    forms = SECOND if "second" in sys.argv[6:] else FORMS
    folds = [eleven["ids"][:10], eleven["ids"][10:]]
    res, t0 = {"ids": ids, "forms": list(forms), "streams": {}}, time.time()
    for s, size in BLOCK.items():
        live = P11.live_channels(s)
        groups = [[c for c, ch in enumerate(live) if ch in members] for members in channel_groups(s)]
        consts = []
        for k in range(2):                                                    # fold k's constants, one per channel, groups joined
            pr = {name: torch.zeros(len(live), device="cuda") for name in NAMES}
            for j, cols in enumerate(groups):
                fit = eleven["fits"][f"{s}/{j}/M.ALL/fold{k}"]
                for name in NAMES:
                    pr[name][cols] = torch.tensor(fit[name], device="cuda")
            consts.append(pr)
        res["streams"][s] = {}
        for sid in ids:
            pr = consts[1 if sid in folds[0] else 0]                          # the fold that did not fit on this scene
            d = torch.load(cache / f"{sid}_{s}.pt", weights_only=False)
            has = d["valid"].nonzero()[:, 0]
            stage = d["stage"][has].long().cuda()
            sums = {f: torch.zeros(4, dtype=torch.float64, device="cuda") for f in forms}
            for i in range(0, len(has), CHUNK):
                part = rows_of(d, has[i: i + CHUNK], "cuda")
                for f, (use, update, tau) in forms.items():
                    b = bits(part, groups, size, pr if use else None, update, tau, f.endswith("ev M")).sum(-1)
                    sums[f].index_add_(0, stage[i: i + CHUNK], b)
            old = eleven["streams"][s][sid]
            rec = {f: [old["fm"][0]] + v.tolist()[1:] for f, v in sums.items()}
            res["streams"][s][sid] = {"part_rows": old["part_rows"], "rows": old["rows"], "fm": old["fm"], **rec,
                                      "off": {f: abs(sum(rec[f]) / sum(old["M" if f == "M" else "M.ALL"]) - 1) for f in ("M", "ALL")}}
        worst = {f: max(v["off"][f] for v in res["streams"][s].values()) for f in ("M", "ALL")}
        print(f"[E091 probe 1] {s}: {time.time() - t0:.0f} s; against probe 11: M off by {worst['M']:.1e}, ALL by {worst['ALL']:.1e}; "
              f"peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
    res["streams"]["fea"] = {sid: {**{k: eleven["streams"]["fea"][sid][k] for k in ("part_rows", "rows", "fm", "M")},
                                   "ALL": eleven["streams"]["fea"][sid]["M.ALL"]} for sid in ids}
    json.dump(res, open(out_path, "w"))


if __name__ == "__main__":
    main()
