"""E084 hand check (descriptive): which of fea's 256 latent channels are constant over the rows of dev's first scene
(part 0, first ROWS rows), E069's FM lambda 4e-4 seed 0 model. Probe 2 found C0.5s2 = C0.5 exactly in fea's bits:
true if the even channels of every group carry no evidence (the same symbol in every row and candidate).
    python e084_fea_channels.py <gpu GB> <rows>"""
import sys
import torch

from gsclab import fcgs_memory_train as T
from gsclab.fcgs_entropy import prepare
from gsclab.fcgs_train import parts_of, scene_id, splits

gb, rows = float(sys.argv[1]), int(sys.argv[2])
torch.cuda.set_per_process_memory_fraction(gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory)
model, extras = T.base(0)
ply = splits()["dev"][0]
xyz, fea, _ = parts_of(ply, device="cpu")
with torch.no_grad():
    p = prepare(model, xyz[:rows].cuda(), fea[:rows].cuda())
lat = p["lat_q"]
print(scene_id(ply)[:12], "fea rows", lat.shape[0], "channels", lat.shape[1], "dtype", lat.dtype)
const = (lat == lat[:1]).all(0).cpu()
nonzero = (lat != 0).double().mean(0).cpu()
absmean = lat.abs().double().mean(0).cpu()
lo, hi = lat.min(0).values.cpu(), lat.max(0).values.cpu()
for j in range(4):
    cs = range(64 * j, 64 * j + 64)
    cc = [c for c in cs if const[c]]
    print(f"group {j}: constant channels {len(cc)} (even {sum(c % 2 == 0 for c in cc)}, odd {sum(c % 2 == 1 for c in cc)}); "
          f"constant values {sorted(set(float(lat[0, c]) for c in cc))[:6]}")
    print("   nonzero share, even channels: mean %.4f, odd channels: mean %.4f" %
          (nonzero[list(cs)[0::2]].mean(), nonzero[list(cs)[1::2]].mean()))
print("first 16 channels: nonzero", [round(float(v), 4) for v in nonzero[:16]])
print("first 16 channels: range", [(float(a), float(b)) for a, b in zip(lo[:16], hi[:16])])
live = [c for c in range(256) if not const[c]]
print("live channels", live, "pairs (2i, 2i+1) both live", [c for c in live if c % 2 == 0 and c + 1 in live])
print("peak GiB", round(torch.cuda.max_memory_allocated() / 2 ** 30, 3))
