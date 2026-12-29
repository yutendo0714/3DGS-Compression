"""Whose slopes are right for long thin Gaussians right in front of the camera: the own kernels' (gsclab.fcgs_way_back) or the installed rasteriser's (twice: does it repeat itself)? A made-up scene of 20,000 (that of
the test test_fcgs_way_back_is_the_rasteriser_s_way) on the card; then the same picture and slopes in double precision on the processor. Exploratory.
e103_true_slopes.py [the scene's seed, default 2]"""
import math, os, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.append(str(Path(__file__).resolve().parents[4] / "tests"))
import test_gsclab as T
from gsclab import fcgs_render as fr, fcgs_restorer as R, fcgs_way_back as WB

if os.environ.get("GSCLAB_GPU_FRACTION"):
    torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
torch.set_num_threads(2)
seed, d = int((sys.argv[1:] or [2])[0]), torch.float64
pos, geo, colours, want, view = T._seen_scene(20000, seed, 415, 330, "cuda")
geo[:, 1:4] -= 1.2
W, H = view.width, view.height


def installed():
    g, c = geo.clone().requires_grad_(True), colours.clone().requires_grad_(True)
    shown = R.draw(pos, g, view, c)
    return torch.cat(torch.autograd.grad((shown.clamp(0, 1) - want).pow(2).mean(), (c, g)), 1)[:, 48:].cpu().to(d), shown.detach().cpu()


own, light, picture, _ = WB.way(WB.Eye(view), pos, geo, colours, want, 2 / want.numel(), shown=True)
own, picture, ((once, shown), (twice, _)) = own[:, 48:].cpu().to(d), picture.cpu(), (installed(), installed())

# ---------------------------------------------------------------- the same in double precision: every Gaussian on the tiles of its square of three standard deviations, with the rasteriser's limits
pos, geo, colours, want = (v.cpu().to(d) for v in (pos, geo, colours, want))
m, full, eye = (v.to(d) for v in fr.matrices(view, "cpu"))
tx, ty = math.tan(view.fovx / 2), math.tan(view.fovy / 2)
order = (pos.float() @ m[:3, :3].float() + m[3, :3].float())[:, 2].argsort(stable=True)
order = order[(pos @ m[:3, :3] + m[3, :3])[order, 2] > 0.2]
p, g = pos[order], geo[order].clone().requires_grad_(True)
to, at = p @ m[:3, :3] + m[3, :3], torch.cat([p, torch.ones(len(p), 1, dtype=d)], 1) @ full
w, x, y, z = torch.nn.functional.normalize(g[:, 4:8]).unbind(1)
turn = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x),
                    1 - 2 * (x * x + y * y)], 1).view(-1, 3, 3)
over, down, axes = (to[:, 0] / to[:, 2]).clamp(-1.3 * tx, 1.3 * tx), (to[:, 1] / to[:, 2]).clamp(-1.3 * ty, 1.3 * ty), m[:3, :3].T
t0, t1 = W / (2 * tx) / to[:, 2:3] * (axes[0] - over[:, None] * axes[2]), H / (2 * ty) / to[:, 2:3] * (axes[1] - down[:, None] * axes[2])
half = turn @ torch.diag_embed(torch.exp(g[:, 1:4]))
u, v = torch.einsum("ni,nij->nj", t0, half), torch.einsum("ni,nij->nj", t1, half)
a, b, c = (u * u).sum(1) + 0.3, (u * v).sum(1), (v * v).sum(1) + 0.3
det = 0.09 + 0.3 * ((u * u).sum(1) + (v * v).sum(1)) + torch.linalg.cross(u, v).pow(2).sum(1)
A, B, C, op = c / det, -b / det, a / det, torch.sigmoid(g[:, 0])
place = (((at[:, :2] / (at[:, 3:] + 1e-7) + 1) * torch.tensor([W, H], dtype=d) - 1) * 0.5).numpy()
rgb = (torch.einsum("nk,nkc->nc", R.harmonics(torch.nn.functional.normalize(p - eye, dim=1)), colours[order].view(-1, 16, 3)) + 0.5).clamp_min(0).numpy()
mid = ((a + c) / 2).detach()
radius = torch.ceil(3 * (mid + (mid * mid - det.detach()).clamp_min(0.1).sqrt()).sqrt()).numpy()
An, Bn, Cn, on = (q.detach().numpy() for q in (A, B, C, op))
rest, true, stopped, kept = np.ones((H, W)), np.zeros((3, H, W)), np.zeros((H, W), bool), {}


def square(i):
    lo = [max(0, int((place[i, k] - radius[i]) / 16)) for k in (0, 1)]
    hi = [min(-(-s // 16), max(0, int((place[i, k] + radius[i] + 15) / 16))) for k, s in ((0, W), (1, H))]
    return 16 * lo[0], min(W, 16 * hi[0]), 16 * lo[1], min(H, 16 * hi[1])


for i in range(len(p)):
    x0, x1, y0, y1 = square(i)
    if x0 >= x1 or y0 >= y1:
        continue
    dx, dy = place[i, 0] - np.arange(x0, x1)[None], place[i, 1] - np.arange(y0, y1)[:, None]
    G = np.exp(-0.5 * (An[i] * dx * dx + Cn[i] * dy * dy) - Bn[i] * dx * dy)
    alpha, before = np.minimum(0.99, on[i] * G), rest[y0:y1, x0:x1]
    alpha[(alpha < 1 / 255) | stopped[y0:y1, x0:x1]] = 0
    end = (before * (1 - alpha) < 1e-4) & (alpha > 0)
    stopped[y0:y1, x0:x1] |= end
    alpha[end] = 0
    if alpha.any():
        true[:, y0:y1, x0:x1] += rgb[i][:, None, None] * (alpha * before)
        kept[i] = alpha, before.copy(), G
        rest[y0:y1, x0:x1] = before * (1 - alpha)
s = 2 / want.numel() * (true - want.numpy()) * (true <= 1)
behind, by = np.zeros((H, W)), np.zeros((4, len(p)))
for i in sorted(kept, reverse=True):
    x0, x1, y0, y1 = square(i)
    alpha, before, G = kept[i]
    dx, dy = place[i, 0] - np.arange(x0, x1)[None], place[i, 1] - np.arange(y0, y1)[:, None]
    e = np.einsum("c,chw->hw", rgb[i], s[:, y0:y1, x0:x1]) - behind[y0:y1, x0:x1]
    k = np.where(alpha > 0, G * before * e, 0)
    by[:, i] = k.sum(), -0.5 * on[i] * (k * dx * dx).sum(), -on[i] * (k * dx * dy).sum(), -0.5 * on[i] * (k * dy * dy).sum()
    behind[y0:y1, x0:x1] += alpha * e
right = torch.zeros(len(pos), 8, dtype=d)
right[order] = torch.autograd.grad([op, A, B, C], [g], list(torch.from_numpy(by)))[0]

off = np.abs(true - picture.numpy()).max(0)
print(f"picture: own off by {np.abs(true - picture.numpy()).mean():.1e} on the average, by more than 1e-4 in {int((off > 1e-4).sum())} of {off.size} pixels; installed {np.abs(true - shown.numpy()).mean():.1e}, "
      f"{int((np.abs(true - shown.numpy()).max(0) > 1e-4).sum())} pixels; {int((light > 0).sum())} Gaussians with light")
for name, cols in (("opacity", slice(0, 1)), ("sizes", slice(1, 4)), ("orientation", slice(4, 8))):
    r = right[:, cols]
    has = r.norm(dim=1) > 1e-3 * r.norm(dim=1).max()
    for who, q in (("own", own), ("installed", once), ("installed, again", twice)):
        far = (q[:, cols] - r).norm(dim=1) / r.norm(dim=1).clamp_min(1e-30)
        print(f"  {name}, {who}: off by {float((q[:, cols] - r).norm() / r.norm()):.1e} in all; the {int(has.sum())} rows with a slope: median {float(far[has].median()):.1e}, 99 % {float(far[has].quantile(0.99)):.1e}")
worst = (once - right)[:, 1:4].norm(dim=1).argsort(descending=True)[:3].tolist()
for i in worst:
    print(f"  row {i}, slopes by the sizes: " + "; ".join(f"{who} " + " ".join(f"{v:.3e}" for v in q[i, 1:4].tolist()) for who, q in (("right", right), ("own", own), ("installed", once), ("again", twice))))
