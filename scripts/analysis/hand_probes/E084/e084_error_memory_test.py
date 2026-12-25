"""CPU checks of e084_error_memory_probe.py's forms on made-up rows."""
import importlib.util, math, sys, time
import torch
spec = importlib.util.spec_from_file_location("probe11", sys.argv[1]); P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
from gsclab.fcgs_memory import group_bits
g = torch.Generator().manual_seed(0)
def rn(*s): return torch.randn(*s, generator=g)

# 1. zero coefficients on base M = the head's own mixture (group_bits); every form starts there
n, C = 400, 6
x = torch.round(rn(n, C) * 3)
base = [(rn(n, C) * 2, torch.exp(rn(n, C) * 0.7), rn(n, C)) for _ in range(4)]
means = torch.round(rn(n, 16, C) * 3); width = torch.exp(rn(n, C) * 0.5 - 0.7); logit = rn(n, C); logw = torch.log_softmax(rn(n, 16), -1)
ref = group_bits(x, torch.ones_like(x), base, (means, width, logit, logw))
m, ls, lw = P.in_steps(base, torch.ones(C), list(range(C)))
mu_k, ls_k = rn(n, 16, C) * 2, rn(n, 16, C) * 0.3
d = {"x": x, "m": m, "ls": ls, "lw": lw, "v": means, "mu_k": mu_k, "ls_k": ls_k, "logw": logw, "h": width,
     "A": logit - torch.logsumexp(torch.stack([b[2] for b in base], -1), -1), "l_all": rn(n), "stage": torch.ones(n, dtype=torch.long)}
d["mu_p"], d["ls_p"] = P.moments(m, ls, lw)
print("1. K with zeros vs the head's mixture, largest difference in bits:", (P.form_bits(d, "M", "K", {}, None) - ref).abs().max().item(), "of up to", ref.max().item())
for form in ("K", "C", "F", "CF"):                       # (S and ALL start with the averaged kernel's share at 0.12)
    pr = {k: torch.full((C,), P.START.get(k, 0.0)) for k in P.NAMES[form]}
    print("   ", form, "at its start:", (P.form_bits(d, "M", form, pr, None) - ref).abs().max().item())
f64 = [tuple(v.double() for v in b) for b in base]
ref64 = group_bits(x.double(), torch.ones_like(x).double(), f64, (means.double(), width.double(), logit.double(), logw.double()))
mine = P.form_bits(d, "M", "K", {}, None).double()
print("   in double precision: mine", (mine - ref64).abs().max().item(), "the head's own single precision", (ref.double() - ref64).abs().max().item())
fm = group_bits(x, torch.ones_like(x), base, None)
print("   FM alone:", (-torch.log2(P.fm_mass(x, m, ls, lw).clamp_min(1e-9)) - fm).abs().max().item())
pr = {k: torch.full((C,), {**P.START, "u0": -40.0}.get(k, 0.0)) for k in P.NAMES["ALL"]}
print("    ALL without the averaged kernel's share:", (P.form_bits(d, "M", "ALL", pr, None) - ref).abs().max().item())
pr["u0"] = torch.full((C,), 40.0)                        # the averaged kernel alone, against the direct formula
w = logw.exp()[:, :, None]; avg = (w * means).sum(1); var = (w * (means - avg[:, None]) ** 2).sum(1)
s = torch.sqrt(width ** 2 + var).double(); N = torch.distributions.normal.Normal(avg.double(), s)
share = torch.sigmoid(d["A"].double()); direct = (1 - share) * 2 ** (-(-torch.log2(P.fm_mass(x, m, ls, lw).clamp_min(1e-30))).double()) + share * (N.cdf(x.double() + .5) - N.cdf(x.double() - .5))
print("    ALL with only the averaged kernel vs the direct formula:", (P.form_bits(d, "M", "ALL", pr, None).double() + torch.log2(direct.clamp_min(1e-9))).abs().max().item())
for form in ("FK", "FF"):
    pr = {k: torch.zeros(C) for k in P.NAMES[form]}
    dd = {**d, "d2": rn(n, 16).abs().sort(1).values, "dbar": torch.tensor(1.0)}
    print("   ", form, "at its start:", (P.form_bits(dd, "G", form, pr, torch.zeros(())) - fm).abs().max().item())

# 2. rows whose error is a neighbour's error plus noise: the centre family must find (rho 1, kap 0); and rows that repeat a
#    neighbour's value: (1, 1); the scale of the errors shared with the neighbours: b1 > 0
def made(kind, n=2500, C=3):
    mu_p, mu_k = rn(n, C) * 6, rn(n, 16, C) * 6
    amp = torch.exp(rn(n, 1) * 0.8) if kind == "scale" else torch.ones(n, 1)
    e_k = rn(n, 16, C) * 2 * amp[:, None]
    v = torch.round(mu_k + e_k)
    pick = torch.randint(0, 16, (n,), generator=g)
    vk = v[torch.arange(n), pick]
    if kind == "error": x = torch.round(mu_p + (vk - mu_k[torch.arange(n), pick]) + rn(n, C) * 0.2)
    elif kind == "value": x = torch.round(vk + rn(n, C) * 0.2)
    elif kind == "mean":                                     # noisy copies of one value; the noise's size differs by row
        amp = torch.exp(rn(n, 1) * 0.8); truth = rn(n, C) * 6
        v = torch.round(truth[:, None] + rn(n, 16, C) * 2 * amp[:, None]); x = torch.round(truth + rn(n, C) * 2 * amp)
    else: x = torch.round(mu_p + rn(n, C) * 2 * amp)
    lsig = torch.full((n, C), math.log(2.0))
    dd = {"x": x, "m": mu_p[..., None].expand(n, C, 4).clone(), "ls": lsig[..., None].expand(n, C, 4).clone(), "lw": torch.full((n, C, 4), math.log(0.25)),
          "v": v, "mu_k": mu_k, "ls_k": torch.full((n, 16, C), 0.5 * math.log(4 + 1 / 12)), "d2": torch.ones(n, 16), "dbar": torch.tensor(1.0),
          "A": torch.zeros(()), "h": torch.ones(()), "stage": torch.ones(n, dtype=torch.long)}
    dd["mu_p"], dd["ls_p"] = P.moments(dd["m"], dd["ls"], dd["lw"])
    z = (v - mu_k) * torch.exp(-dd["ls_k"]); dd["l_all"] = torch.log(((z ** 2).clamp(max=36).mean((1, 2)) + .05) / 1.05)
    return dd
for kind in ("error", "value", "scale", "mean"):
    t0 = time.time(); dd = made(kind); c = dd["x"].shape[1]
    G = P.fit(dd, "G", "G", {"a0": torch.full((c,), -2.0)}, 100, 2500)
    go = {**G[0], "theta": G[1]}
    K = P.fit(dd, "G", "K", go, 30, 2500); go = {**K[0], "theta": K[1]}
    one, nil = torch.ones(c), torch.zeros(c)
    r = {"C": P.fit_from(dd, "G", "C", [{**go, "kap": one}, {**go, "kap": nil}], 100, 2500), "F": P.fit_from(dd, "G", "F", [go], 100, 2500),
         "S": P.fit_from(dd, "G", "S", [go], 100, 2500)}
    r["CF"] = P.fit_from(dd, "G", "CF", [{**go, **r["C"][0]}, {**go, **r["F"][0]}], 100, 2500)
    r["ALL"] = P.fit_from(dd, "G", "ALL", [{**go, **r["S"][0], **r["CF"][0]}, {**go, **r["S"][0]}], 100, 2500)
    fmb = -torch.log2(P.fm_mass(dd["x"], dd["m"], dd["ls"], dd["lw"]).clamp_min(1e-9)).mean().item()
    end = {k: P.form_bits(dd, "G", k, v[0], v[1]).mean().item() for k, v in {"G": G, "K": K, **r}.items()}
    print(f"2. {kind}: FM {fmb:.3f}", {k: round(v, 3) for k, v in end.items()}, "C rho/kap/tau", [[round(q, 2) for q in r["C"][0][k].tolist()[:3]] for k in ("rho", "kap", "tau")],
          "F b1/b2/del", [[round(q, 2) for q in r["F"][0][k].tolist()[:3]] for k in ("b1", "b2", "del")], f"{time.time() - t0:.0f} s")
