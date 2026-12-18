"""CPU checks of probe 10 (e084_window_adapt_probe.py), on freshly initialised extras and made-up rows, memories and
candidates:
  1. the learners (Ma1: M, one copy; Wa1: W, one copy; Wa2: W, stage 0 | stages 1-3) and the posterior they measure;
  2. every copy starts as FM's fourth component (feq's strided groups and geo);
  3. the posterior with a copy at its start (group_subs of FM's three and the copy's fourth) gives E086's posterior
     bits of FM's four components exactly (WPa equals WP before any step); after a step on W's mixture, it differs;
  4. Ma1's copy takes probe 7's Ma_H_0.0001 steps bit for bit (the same loss given to both);
  5. parking keeps the steps (as probe 9's check).
"""
import importlib.util
import sys

import torch

sys.path.insert(0, "/workspace/3DGS-Compression/src")
torch.set_num_threads(2)
torch.nn.Module.cuda = lambda self, *a, **k: self          # CPU only
SP = "/tmp/claude-0/-workspace-3DGS-Compression/9509fbe3-0ee3-460b-a4f5-fea0f5240a57/scratchpad"
ARCHIVE = "/workspace/3DGS-Compression/scripts/analysis/hand_probes/E084"


def load(name, where):
    spec = importlib.util.spec_from_file_location(name, f"{where}/{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


P10, P7 = load("e084_window_adapt_probe", SP), load("e084_adapt_probe", ARCHIVE)
from gsclab import fcgs_posterior as PO  # noqa: E402
from gsclab.fcgs_dict import SIZES, Extra  # noqa: E402
from gsclab.fcgs_memory import extra_with_y, group_bits, group_slices  # noqa: E402

assert list(P10.LEARNERS) == ["Ma1", "Wa1", "Wa2"] and P10.POSTERIOR == {"Wa1": "WPa1", "Wa2": "WPa2"}
torch.manual_seed(0)
extras = {}
for s in ("feq", "geo"):
    extras[s] = Extra(s, "mlp", seed=3)
    for p in extras[s].parameters():
        p.requires_grad_(False)
for name, (mix, k) in P10.LEARNERS.items():
    st = P10.Staged(extras["geo"], name)
    assert st.mixture == mix and len(st.copies) == k and st.map == P10.COPIES[k], name
st = P10.Staged(extras["geo"], "Wa2")
assert st.at(0) is st.copies[0] and all(st.at(g) is st.copies[1] for g in (1, 2, 3))
print("1 ok:", {n: (v[0], P10.COPIES[v[1]]) for n, v in P10.LEARNERS.items()})

n, m, K = 300, 4, 16
gen = torch.Generator().manual_seed(1)


def rows_of(s):
    ctx_dim, hyper_dim, channels = SIZES[s]
    q = torch.full((n, channels), 0.5)
    r = {"ctx": torch.randn(n, ctx_dim, generator=gen), "hyper": torch.randn(n, hyper_dim, generator=gen),
         "x": torch.round(torch.randn(n, channels, generator=gen) * 2 / q) * q, "q": q}
    with torch.no_grad():
        fm4, ys = extra_with_y(extras[s], r)
    three = [(torch.randn(n, channels, generator=gen), torch.rand(n, channels, generator=gen) + 0.3,
              torch.randn(n, channels, generator=gen)) for _ in range(3)]
    values = torch.round(torch.randn(n, K, channels, generator=gen) * 2 / 0.5) * 0.5
    mem, tops = [], {}
    for j, sl in enumerate(group_slices(s)):
        c = len(range(sl.start, sl.stop, sl.step))
        top = torch.stack([torch.randperm(K, generator=gen)[:m] for _ in range(n)])
        means = torch.gather(values[:, :, sl], 1, top[..., None].expand(n, m, c))
        mem.append((means, torch.rand(n, c, generator=gen) + 0.2, torch.randn(n, c, generator=gen),
                    torch.log_softmax(torch.randn(n, m, generator=gen), -1)))
        tops[j] = top
    return r, fm4, ys, three, values, mem, tops


post = PO.Posterior.of("C,0.5,4,0")
for s in ("feq", "geo"):
    r, fm4, ys, three, values, mem, tops = rows_of(s)
    slices = group_slices(s)
    channels = SIZES[s][2]
    st = P10.Staged(extras[s], "Wa2")
    for c in st.copies:
        m4, s4, l4 = c.component(ys, slices, channels)
        assert max(float((a - b).abs().max()) for a, b in zip((m4.detach(), s4.detach(), l4.detach()), fm4)) == 0.0
    wp = P10.posterior_bits(post, slices, r["x"], r["q"], P10.group_subs(three + [fm4], slices), mem, values, tops,
                            n, "cpu")
    copy0 = st.at(0)

    def comp_of(c):
        m4, s4, l4 = c.component(ys, slices, channels)
        return m4, s4, l4

    m4, s4, l4 = comp_of(copy0)
    wpa = P10.posterior_bits(post, slices, r["x"], r["q"],
                             P10.group_subs(three + [(m4.detach(), s4.detach(), l4.detach())], slices), mem, values,
                             tops, n, "cpu")
    assert torch.isfinite(wp) and float(wpa) == float(wp), (s, float(wp), float(wpa))
    tot = sum(group_bits(r["x"][:, sl], r["q"][:, sl], [(a[:, sl], b[:, sl], c[:, sl]) for a, b, c in three]
                         + [(m4[:, sl], s4[:, sl], l4[:, sl])], mem[j]).sum() for j, sl in enumerate(slices))
    copy0.step(tot / n)
    m4, s4, l4 = comp_of(copy0)
    wpa2 = P10.posterior_bits(post, slices, r["x"], r["q"],
                              P10.group_subs(three + [(m4.detach(), s4.detach(), l4.detach())], slices), mem, values,
                              tops, n, "cpu")
    assert float(wpa2) != float(wp)
    print(f"  {s}: WP {float(wp):.3f} bits = WPa at the start; after one step on W's mixture {float(wpa2):.3f}")
print("2, 3 ok: copies start as FM's fourth; WPa equals WP at the start, differs after a step")

r, fm4, ys, three, values, mem, tops = rows_of("geo")
slices = group_slices("geo")


def loss_of(c):
    m4, s4, l4 = c.component(ys, slices, 8)
    return sum(group_bits(r["x"][:, sl], r["q"][:, sl], [(a[:, sl], b[:, sl], cc[:, sl]) for a, b, cc in three]
                          + [(m4[:, sl], s4[:, sl], l4[:, sl])], mem[j]).sum() for j, sl in enumerate(slices)) / n


def flat(params):
    return torch.cat([p.detach().reshape(-1) for p in params])


one = P10.Staged(extras["geo"], "Ma1").copies[0]
ref = P7.Adapted(extras["geo"], "Ma_H_0.0001")
for _ in range(3):
    one.step(loss_of(one))
    ref.step(loss_of(ref))
assert torch.equal(flat(one.params), flat(ref.params))
print("4 ok: Ma1's copy takes probe 7's Ma_H_0.0001 steps bit for bit")

parked = P10.Staged(extras["geo"], "Wa1").copies[0]
kept = P10.Staged(extras["geo"], "Wa1").copies[0]
for _ in range(3):
    parked.step(loss_of(parked))
    kept.step(loss_of(kept))
    parked.park("cpu")
    assert all(p.grad is None for p in parked.params)
p0 = parked.params[0]
parked.park(torch.float64)
assert parked.params[0] is p0 and parked.opt.state[p0]["exp_avg"].dtype == torch.float64
parked.park(torch.float32)
parked.step(loss_of(parked))
kept.step(loss_of(kept))
assert torch.equal(flat(parked.params), flat(kept.params))
print("5 ok: parking keeps the steps")
