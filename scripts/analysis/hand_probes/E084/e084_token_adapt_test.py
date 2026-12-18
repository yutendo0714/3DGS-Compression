"""CPU checks of probe 8's new pieces (e084_token_adapt_probe.py), on synthetic rows and freshly initialised extras:
  1. token_values rebuilds gsclab.fcgs_token.quantise's values from the stored integers and the fit's largest magnitude;
  2. the sent token's component (represent + assemble with FM's heads) equals E077's TokenExtra with token_in the
     identity (FixedToken), for every stream (feq's groups are every third channel);
  3. To starts as FM's fourth (extra_with_y) and one step lowers the piece's bits; pTa starts as pT;
  4. FMa's state is FM's heads, adapted; the digests of two identical runs are equal and differ from the start.
"""
import copy
import sys

import torch
from torch import nn

sys.path.insert(0, "/workspace/3DGS-Compression/src")
sys.path.insert(0, "/tmp/claude-0/-workspace-3DGS-Compression/9509fbe3-0ee3-460b-a4f5-fea0f5240a57/scratchpad")
torch.set_num_threads(2)
import e084_token_adapt_probe as P  # noqa: E402
from gsclab.fcgs_dict import SIZES, Extra  # noqa: E402
from gsclab.fcgs_memory import extra_with_y, group_bits, group_slices  # noqa: E402
from gsclab.fcgs_token import FixedToken, TokenExtra, quantise  # noqa: E402

P.DEVICE = "cpu"
torch.manual_seed(0)

# 1
for _ in range(5):
    z = torch.randn(256) * 0.3
    ints, values = quantise(z)
    entry = {"ints": ints.tolist(), "scale": float(z.abs().max())}
    assert torch.equal(P.token_values(entry), values), "token_values"
print("1 ok: token_values equals quantise's values")


def rows(stream, n=300):
    ctx_dim, hyper_dim, channels = SIZES[stream]
    q = torch.full((n, channels), 0.5)                       # the quantisation step of every symbol
    x = torch.round(torch.randn(n, channels) * 2 / q) * q     # symbols on the step's grid
    return {"ctx": torch.randn(n, ctx_dim), "hyper": torch.randn(n, hyper_dim), "x": x, "q": q}


for s in ("geo", "feq", "fea"):
    extra = Extra(s, "mlp", seed=3)
    for prm in extra.parameters():
        prm.requires_grad_(False)
    r = rows(s)
    slices = group_slices(s)
    channels = r["x"].shape[1]
    t = P.token_values({"ints": quantise(torch.randn(256) * 0.2)[0].tolist(), "scale": 0.2})
    # 2: the sent token against E077's TokenExtra (token_in the identity)
    te = TokenExtra(s, "mlp", seed=3, token_dim=256)
    missing, unexpected = te.load_state_dict(extra.state_dict(), strict=False)
    assert not unexpected and all(k.startswith("token_in") for k in missing)
    te.token_in = nn.Identity()
    with torch.no_grad():
        ref = FixedToken(te, t)(r)
        queries = [extra.query(r, j) for j in range(len(slices))]
        hs = [extra.inp(q) for q in queries]
        skips = [extra.skip(q) for q in queries]
        pT = P.Variant(extra, "pT", 256)
        got = pT.component(extra, None, P.represent(extra, hs, skips, t), hs, skips, slices, channels)
    d = max(float((a - b).abs().max()) for a, b in zip(got, ref))
    assert d < 1e-6, (s, "pT", d)
    # 3: To starts as FM's fourth; one step lowers the piece's bits; pTa starts as pT
    with torch.no_grad():
        fm4, ys = extra_with_y(extra, r)
    to = P.Variant(extra, "To_0.01", 256)
    with torch.enable_grad():
        m4, s4, l4 = to.component(extra, ys, None, hs, skips, slices, channels)
    d0 = max(float((a - b).abs().max()) for a, b in zip((m4, s4, l4), fm4))
    assert d0 == 0.0, (s, "To start", d0)

    def bits(comp):
        tot = 0
        for gs in slices:
            tot = tot + group_bits(r["x"][:, gs], r["q"][:, gs], [tuple(c[:, gs] for c in comp)], None).sum()
        return tot

    before = bits((m4, s4, l4))
    for _ in range(20):
        with torch.enable_grad():
            loss = bits(to.component(extra, ys, None, hs, skips, slices, channels))
        to.step(loss / r["x"].shape[0])
    with torch.no_grad():
        after = bits(to.component(extra, ys, None, hs, skips, slices, channels))
    assert after < before, (s, "To step", float(before), float(after))
    ys_sent = P.represent(extra, hs, skips, t)
    pta = P.Variant(extra, "pTa_H_0.0001", 256)
    with torch.no_grad():
        a = pta.component(extra, ys, ys_sent, hs, skips, slices, channels)
        b = pT.component(extra, ys, ys_sent, hs, skips, slices, channels)
    assert max(float((u - v).abs().max()) for u, v in zip(a, b)) == 0.0, (s, "pTa start")
    # 4: FMa is FM's heads, adapted; repeat gives the same digest
    digests = []
    for rep in range(2):
        fma = P.Variant(extra, "FMa_H_0.0001", 256)
        start = fma.digest()
        for _ in range(3):
            with torch.enable_grad():
                loss = bits(fma.component(extra, ys, None, hs, skips, slices, channels))
            fma.step(loss / r["x"].shape[0])
        digests.append(fma.digest())
    assert digests[0] == digests[1] and digests[0] != start, (s, digests, start)
    assert all(not p.requires_grad for p in extra.parameters()), "FM's extra stays frozen"
    numbers = {n: sum(p.numel() for p in P.Variant(extra, n, 256).params) for n in P.ALL}
    print(f"{s}: 2 ok (pT vs TokenExtra {d:.1e}); 3 ok (To start 0, bits {float(before):.1f} -> {float(after):.1f}; "
          f"pTa starts as pT); 4 ok (digest repeats); numbers {numbers}")
print("all ok")
