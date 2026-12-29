"""Rendering FCGS's scenes (DL3DV-GS-960P) at the dataset's own views, for rendering distortion and image quality.

The views are the ones the pre-trained 3DGS were fitted to (gsclab.dl3dv_imgs: imgs_undist/<subset>/<scene>/
{images, sparse/0}). The conventions are FCGS's validation script's (third_party/FCGS/decode_single_scene_validate.py,
which follows 3DGS), re-implemented here so that a view loads one image at a time:

- views sorted by image name; every 8th view (index % 8 == 0) is a test view, the others train views (llffhold 8);
- PINHOLE or SIMPLE_PINHOLE cameras; field of view from the camera's intrinsics; the image's own size (978 x 544:
  under 1,600 pixels wide, so FCGS keeps the full size); znear 0.01, zfar 100;
- the standard rasteriser (diff_gaussian_rasterization), spherical harmonics of degree 3, black background;
- metrics on the rendering rounded to 8 bits (as the validation script): PSNR, SSIM (FCGS's utils.loss_utils.ssim) and
  LPIPS (VGG; the [0, 1] images passed as they are, as FCGS does), each averaged over views.

Attributes are FCGS's 56 columns (gsclab.fcgs_bridge.read_gaussians): DC 3, rest 45 (rest[:, 3 k + c], k the
coefficient, c the colour), opacity 1, scale 3, rotation 4, before activation.
"""
import math
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

LLFFHOLD = 8
ZNEAR, ZFAR = 0.01, 100.0
MODELS = {0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4)}


# ---------------------------------------------------------------- COLMAP binaries

def read_cameras(path: Path) -> dict[int, tuple[str, int, int, tuple[float, ...]]]:
    """camera id -> (model, width, height, params) of a COLMAP cameras.bin (pinhole models only)."""
    out = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            cid, model, w, h = struct.unpack("<iiQQ", f.read(24))
            assert model in MODELS, f"{path}: camera model {model} is not a pinhole model"
            name, count = MODELS[model]
            out[cid] = (name, w, h, struct.unpack(f"<{count}d", f.read(8 * count)))
    return out


def read_images(path: Path) -> list[tuple[str, np.ndarray, np.ndarray, int]]:
    """(name, qvec [4], tvec [3], camera id) of a COLMAP images.bin, in file order."""
    out = []
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            _, qw, qx, qy, qz, tx, ty, tz, cid = struct.unpack("<idddddddi", f.read(64))
            name = bytearray()
            while (c := f.read(1)) != b"\0":
                name += c
            points = struct.unpack("<Q", f.read(8))[0]
            f.seek(24 * points, 1)
            out.append((name.decode(), np.array([qw, qx, qy, qz]), np.array([tx, ty, tz]), cid))
    return out


def qvec2rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def focal2fov(focal: float, pixels: float) -> float:
    return 2 * math.atan(pixels / (2 * focal))


# ---------------------------------------------------------------- views

@dataclass
class View:
    name: str
    path: Path
    R: np.ndarray          # 3DGS's R: the transpose of the world-to-camera rotation
    T: np.ndarray
    fovx: float
    fovy: float
    width: int
    height: int


def views(scene_dir: Path, split: str = "test", images: str = "images") -> list[View]:
    """The scene's views ("test": every 8th by name, "train": the others, "all"), with the image size read from
    the first image's header (all images of a scene have one size). `images`: the folder of the images (3DGS's
    --images; the standard scenes' models were fitted to images_4 or images_2 of Mip-NeRF 360: gsclab.standard_scenes).
    The image's own size is used, as 3DGS's resolution -1 keeps an image under 1,600 pixels wide (a wider one, which
    3DGS would scale down, is refused)."""
    from PIL import Image

    scene_dir = Path(scene_dir)
    cams = read_cameras(scene_dir / "sparse" / "0" / "cameras.bin")
    rows = sorted(read_images(scene_dir / "sparse" / "0" / "images.bin"), key=lambda r: Path(r[0]).stem)
    out = []
    size = None
    for i, (name, q, t, cid) in enumerate(rows):
        if split == "test" and i % LLFFHOLD != 0 or split == "train" and i % LLFFHOLD == 0:
            continue
        model, w, h, params = cams[cid]
        fx, fy = (params[0], params[0]) if model == "SIMPLE_PINHOLE" else (params[0], params[1])
        path = scene_dir / images / Path(name).name
        if size is None:
            with Image.open(path) as im:
                size = im.size
            assert size[0] <= 1600, f"{path}: {size[0]} pixels wide (3DGS would scale it down: not done here)"
        out.append(View(Path(name).stem, path, np.transpose(qvec2rotmat(q)), t, focal2fov(fx, w), focal2fov(fy, h),
                        size[0], size[1]))
    return out


def image(view: View, device="cuda") -> torch.Tensor:
    """[3, H, W] in [0, 1]."""
    from PIL import Image

    with Image.open(view.path) as im:
        a = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    assert a.shape[:2] == (view.height, view.width), f"{view.path}: size {a.shape[:2]}"
    return torch.from_numpy(a).permute(2, 0, 1).contiguous().to(device)


def world_to_view(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    rt = np.zeros((4, 4))
    rt[:3, :3] = R.transpose()
    rt[:3, 3] = t
    rt[3, 3] = 1.0
    return np.float32(rt)


def projection(fovx: float, fovy: float) -> torch.Tensor:
    top, right = math.tan(fovy / 2) * ZNEAR, math.tan(fovx / 2) * ZNEAR
    p = torch.zeros(4, 4)
    p[0, 0] = 2.0 * ZNEAR / (2 * right)
    p[1, 1] = 2.0 * ZNEAR / (2 * top)
    p[3, 2] = 1.0
    p[2, 2] = ZFAR / (ZFAR - ZNEAR)
    p[2, 3] = -(ZFAR * ZNEAR) / (ZFAR - ZNEAR)
    return p


def matrices(view: View, device="cuda") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(world-view transform, full projection, camera centre) as FCGS's Camera computes them."""
    wv = torch.tensor(world_to_view(view.R, view.T)).transpose(0, 1).to(device)
    proj = projection(view.fovx, view.fovy).transpose(0, 1).to(device)
    full = wv.unsqueeze(0).bmm(proj.unsqueeze(0)).squeeze(0)
    return wv, full, wv.inverse()[3, :3]


# ---------------------------------------------------------------- FCGS's decoded scene without the entropy coder

@torch.no_grad()
def reconstruct(model, xyz: torch.Tensor, fea: torch.Tensor, chunk: int = 131072) -> tuple[torch.Tensor, ...]:
    """(positions, attributes [N, 56], fea-path mask [N]) that FCGS's compress() returns for one part (the scene
    its decoder reproduces), computed in row chunks: compress() also runs the context models over all rows at once
    (309,030 rows did not fit in 3 GiB). The steps are compress()'s own (FCGS_model.py, lines 342-381): positions
    voxelised and Morton-sorted, the rows shuffled by torch.manual_seed(1), the mask, the colour autoencoder for the
    mask's rows (the latent rounded with Q = 1; the clamp over all its rows cannot act on what it holds), the other rows' colours and every
    row's opacity, scale and rotation quantised with the learnt steps. A test checks equality with compress()."""
    from model.encodings_cuda import STE_multistep
    from model.gpcc_utils import sorted_orig_voxels

    def clamp(x, q):                                   # FCGS.clamp: around the mean of the whole tensor
        m = x.mean()
        return torch.clamp(x, min=m - 15_000 * q, max=m + 15_000 * q)

    xyz, fea = sorted_orig_voxels(xyz, fea)
    torch.manual_seed(1)
    order = torch.randperm(xyz.size(0))
    xyz, fea = xyz[order], fea[order]
    n = xyz.shape[0]

    def rows(f, x):                                    # f(x) in chunks, into one tensor (a list to join would need twice its room)
        out = f(x[:chunk])
        if len(x) <= chunk:
            return out
        whole = out.new_empty((len(x), *out.shape[1:]))
        whole[:chunk] = out
        for i in range(chunk, len(x), chunk):
            whole[i:i + chunk] = f(x[i:i + chunk])
        return whole

    mask = (rows(model.Encoder_mask, fea) > 0.01)[:, 0]
    largest = []

    def there_and_back(i):                             # (chunk by chunk: the latent of a part of 1,000,000 rows takes 1 GB)
        latent = STE_multistep.apply(model.Encoder_fea(fea[i]), model.Q)
        largest.append(latent.abs().max() if len(latent) else latent.new_zeros(()))
        out = model.Decoder_fea(latent)
        return torch.cat([model.head_f_dc(out), model.head_f_rst(out)], dim=-1)

    fe_dec = rows(there_and_back, mask.nonzero()[:, 0])
    assert 2 * torch.stack(largest).max() <= 15_000 * model.Q                     # (then the clamp around the mean of all rows, which lies between them, changes nothing)
    steps = {}
    for name, base in (("fe", model.Q_fe), ("op", model.Q_op), ("sc", model.Q_sc), ("ro", model.Q_ro)):
        ad = getattr(model, f"ad_{name}")
        steps[name] = (base * ad[:, 0:1] + ad[:, 1:2]) * (1 + torch.tanh(ad[:, 2:3]))      # [1, 1]
    fe, op, sc, ro = torch.split(fea, [48, 1, 3, 4], dim=-1)
    q = lambda x, s, width: clamp(STE_multistep.apply(x, s.repeat(x.shape[0], width)), s.repeat(x.shape[0], width))  # noqa: E731
    colours = torch.zeros([n, 48], dtype=torch.float32, device=fea.device)
    colours[mask] = fe_dec
    colours[~mask] = q(fe[~mask], steps["fe"], 48)
    geo = torch.cat([q(op, steps["op"], 1), q(sc, steps["sc"], 3), q(ro, steps["ro"], 4)], dim=-1)
    return xyz, torch.cat([colours, geo], dim=-1), mask


# ---------------------------------------------------------------- rendering

def render(xyz: torch.Tensor, fea: torch.Tensor, view: View, colours: torch.Tensor | None = None,
           background: torch.Tensor | None = None) -> torch.Tensor:
    """[3, H, W] rendering of Gaussians (xyz [N, 3], fea [N, 56] before activation). With `colours` ([N, 48], the
    DC and rest columns), those replace fea's (a tensor that may carry gradients); then fea may also be the
    geometry alone ([N, 8]: opacity, scale, rotation)."""
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

    device = xyz.device
    n = xyz.shape[0]
    wv, full, centre = matrices(view, device)
    settings = GaussianRasterizationSettings(
        image_height=view.height, image_width=view.width, tanfovx=math.tan(view.fovx * 0.5),
        tanfovy=math.tan(view.fovy * 0.5),
        bg=background if background is not None else torch.zeros(3, device=device), scale_modifier=1.0,
        viewmatrix=wv, projmatrix=full, sh_degree=3, campos=centre, prefiltered=False, debug=False)
    col = fea[:, :48] if colours is None else colours
    geo = fea[:, 48:56] if fea.shape[1] == 56 else fea
    assert geo.shape[1] == 8 and (colours is not None or fea.shape[1] == 56)
    shs = col.reshape(n, 16, 3)                        # (DC, then the 15 coefficients: a view of `colours`, no second copy)
    means2d = torch.zeros_like(xyz, requires_grad=False)
    out = GaussianRasterizer(raster_settings=settings)(
        means3D=xyz, means2D=means2d, shs=shs, colors_precomp=None, opacities=torch.sigmoid(geo[:, 0:1]),
        scales=torch.exp(geo[:, 1:4]), rotations=torch.nn.functional.normalize(geo[:, 4:8]), cov3D_precomp=None)
    return out[0] if isinstance(out, tuple) else out


# ---------------------------------------------------------------- metrics

_LPIPS = {}


def lpips_vgg(device="cuda"):
    if device not in _LPIPS:
        import lpips
        _LPIPS[device] = lpips.LPIPS(net="vgg", verbose=False).to(device).eval()
    return _LPIPS[device]


def lpips_of(net, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """lpips.LPIPS.forward(a, b): the same operations on the same numbers (to the bit), but a layer's features are let go of before the next layer is computed. The package keeps the
    features of all layers, as they are and normalised: some 4 GB for a picture of 1,558 x 1,038."""
    import lpips

    a, b, total = net.scaling_layer(a), net.scaling_layer(b), 0
    for part, lin in zip((net.net.slice1, net.net.slice2, net.net.slice3, net.net.slice4, net.net.slice5), net.lins, strict=True):
        a = part(a)
        b = part(b)
        apart = lpips.normalize_tensor(a)
        apart -= lpips.normalize_tensor(b)
        total = total + lin(apart.pow_(2)).mean([2, 3], keepdim=True)
        del apart
    return total


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = ((a - b) ** 2).mean().double().item()
    return 10 * math.log10(1.0 / mse) if mse > 0 else float("inf")


@torch.no_grad()
def pictures(xyz: torch.Tensor, fea: torch.Tensor, vs: list[View], colours: torch.Tensor | None = None) -> list[torch.Tensor]:
    """The views' renderings rounded to 8 bits ([3, H, W], on the CPU). `colours`: as for render."""
    out = []
    for v in vs:
        r = torch.round(render(xyz, fea, v, colours).clamp(0, 1).mul(255))
        assert bool(torch.isfinite(r).all()), f"{v.name}: the rendering holds numbers that are not finite"
        out.append(r.to(torch.uint8).cpu())
    return out


@torch.no_grad()
def scores(shown: list[torch.Tensor], vs: list[View], with_lpips: bool = True, device="cuda", photographs: list[torch.Tensor] | None = None) -> dict:
    """Mean PSNR, SSIM and LPIPS over views of 8-bit pictures, and per view PSNR. "psnr" is that of the whole picture's error, as 3DGS's metrics.py takes it; "psnr_channels" the mean
    of the three colours' own, as FCGS's validation script does (its pictures have no batch dimension): never smaller. photographs: what `image` gives for the views, where it is there already."""
    from .fcgs_bridge import fcgs

    fcgs()
    from utils.loss_utils import ssim

    out = {"views": len(vs), "psnr": 0.0, "psnr_channels": 0.0, "ssim": 0.0, "lpips": 0.0 if with_lpips else None, "per_view": {}}
    for k, (v, picture) in enumerate(zip(vs, shown, strict=True)):
        r, gt = picture.to(device).float() / 255.0, image(v, device) if photographs is None else photographs[k].to(device)
        p = psnr(r, gt)
        out["per_view"][v.name] = p
        out["psnr"] += p / len(vs)
        out["psnr_channels"] += sum(psnr(r[c], gt[c]) for c in range(3)) / 3 / len(vs)
        out["ssim"] += ssim(r, gt).mean().double().item() / len(vs)
        if with_lpips:
            # as FCGS's validation script: the [0, 1] images go in as they are (LPIPS expects [-1, 1]; kept so that
            # the values compare with FCGS's)
            out["lpips"] += lpips_of(lpips_vgg(device), r, gt).mean().double().item() / len(vs)
    return out


def quality(xyz: torch.Tensor, fea: torch.Tensor, vs: list[View], with_lpips: bool = True) -> dict:
    """Mean PSNR, SSIM and LPIPS over views of the rendering rounded to 8 bits, and per view PSNR."""
    return scores(pictures(xyz, fea, vs), vs, with_lpips, xyz.device)
