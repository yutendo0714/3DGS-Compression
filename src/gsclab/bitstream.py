"""Exact byte ledger of a COSA-GS `scene.bin`.

Walks the container written by `compress()` (float: scaffold_codec/model.py,
integer: scaffold_codec_int/model.py) and attributes every byte to exactly one
component, asserting that the components sum to `len(scene.bin)`. Research models that
append streams after the official container declare them in `model.footer_streams`
(each stream followed by its 4-byte little-endian length, read back to front; e.g.
`reco_codes` of gsclab.models.cosa_reco).
"""
import importlib
import json
from pathlib import Path

from .paths import ensure_cosa_importable

STREAM_NAMES_TAIL = ("offset_mask", "position_scaling", "offset", "gaussian_scaling", "feat")


def _stream_names(latent_channels: int) -> tuple[str, ...]:
    return ("geom", *(f"anchor_latent_{i}" for i in range(latent_channels)), *STREAM_NAMES_TAIL)


def _fixed_header_bytes(cfg) -> int:
    size = 12 + 12  # origin, coord_shape (int32 x 3 each)
    if cfg.physical_voxel_size == 0:
        size += 16
    if cfg.add_opacity_dist or cfg.add_cov_dist or cfg.add_color_dist:
        size += 4
    return size


def ledger(bitstream: bytes, model) -> dict[str, int]:
    """Per-component byte counts for `bitstream`, given a model built from the run's config.

    `model` is only used for its configuration and parameter shapes.
    """
    ensure_cosa_importable()
    cfg = model.cfg
    parts = {"header": _fixed_header_bytes(cfg)}
    if hasattr(model, "make_integer_modules"):
        from scaffold_codec_int.model import CODING_SCALES, RENDER_MODULES

        state = model.make_integer_modules(False).state_dict().values()
        parts["entropy_model"] = sum(t.numel() * t.element_size() for t in state)
        parts["render_mlp"] = sum(
            p.numel() * 2 for name in RENDER_MODULES for p in getattr(model, name).parameters())
        parts["coding_scales"] = len(CODING_SCALES) * 12
    else:
        entropy = render = scales = 0
        size_of = getattr(model, "coded_parameter_bytes", None)     # gsclab.models.quantized_networks (E058)
        for name, parameter in model.coded_model_parameters():
            size = size_of(name, parameter) if size_of else parameter.numel() * 2
            if name.startswith(("mlp_opacity.", "mlp_cov.", "mlp_color.", "mlp_set_")):   # mlp_set_*: E014 slot-free renderer
                render += size
            elif name.endswith("_coding_scale"):
                scales += size
            else:
                entropy += size
        parts.update(entropy_model=entropy, render_mlp=render, coding_scales=scales)
    mask_header = getattr(model, "mask_header_bytes", None)    # gsclab.models.features_first_mask (E056)
    if mask_header is None:
        parts["offset_mask_cdf"] = ((1 << cfg.n_offsets) - 1) * 2
    else:                                                     # its form byte and the form's side information
        parts["mask_head"] = mask_header(bitstream, sum(parts.values()))

    end, footers = len(bitstream), {}
    for name in reversed(tuple(getattr(model, "footer_streams", ()))):
        length = int.from_bytes(bitstream[end - 4:end], "little")
        footers[name] = length
        end -= 4 + length
    position = sum(parts.values())
    framing = 4 * len(footers)
    for name in _stream_names(cfg.anchor_latent_channels):
        length = int.from_bytes(bitstream[position:position + 4], "little")
        framing += 4
        parts[name] = length
        position += 4 + length
    parts.update(footers)
    parts["stream_framing"] = framing
    if position != end:
        raise ValueError(f"ledger covers {position + len(bitstream) - end} of {len(bitstream)} bytes")

    latent = sum(parts[f"anchor_latent_{i}"] for i in range(cfg.anchor_latent_channels))
    parts["anchor_latent"] = latent
    parts["total"] = len(bitstream)
    return parts


def components(parts: dict[str, int]) -> dict[str, int]:
    """Disjoint components (anchor latent channels merged) that sum to the total."""
    skip = {"total"} | {name for name in parts if name.startswith("anchor_latent_")}
    disjoint = {name: value for name, value in parts.items() if name not in skip}
    assert sum(disjoint.values()) == parts["total"]
    return disjoint


def model_and_config_loader(run_dir: Path, int_codec: bool):
    """The model class and config loader the run was trained with (from launch.json)."""
    launch = run_dir / "launch.json"
    record = json.loads(launch.read_text()) if launch.exists() else {}
    module = record.get("module", "")
    if module == "gsclab.models.warmstart":           # E040: the variant the warm run trained
        from .models.warmstart import target_module
        module = target_module(record.get("overrides", []))
    if module.startswith("gsclab.models."):
        variant = importlib.import_module(module)
        return variant.CompressedGaussianModel, variant.load_config
    if int_codec:
        from scaffold_codec_int import CompressedGaussianModel, load_config
    else:
        from scaffold_codec import CompressedGaussianModel, load_config
    return CompressedGaussianModel, load_config


def ledger_for_run(run_dir: str | Path, int_codec: bool = True) -> dict[str, int]:
    """Ledger of `<run_dir>/scene.bin` using `<run_dir>/config.yaml`."""
    ensure_cosa_importable()
    run_dir = Path(run_dir)
    model_class, load_config = model_and_config_loader(run_dir, int_codec)
    cfg = load_config(str(run_dir / "config.yaml"))
    model = model_class(cfg.model)
    return ledger((run_dir / "scene.bin").read_bytes(), model)
