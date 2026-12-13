"""Part of a shared render MLP set installed, the rest left as the scene's own MLPs (form 3, E072).

E042's SBF installs all three MLPs of a shared set (gsclab.models.shared_render) with a per-scene FiLM
(gsclab.models.film_render). E072 keeps some of them as the scene's own official MLPs (official structure and
initialisation, trained by the scene and sent) and installs the shared set, frozen and FiLMed, only for the others:
`own` names the scene's own ones (e.g. ("opacity",)), the rest are shared.

The helpers below act on the shared names only; `fingerprint` hashes the installed shared MLPs (the frozen set
inside their FiLMs) in shared_render.NAMES order, so the encoder and the decoder can check they agree on them.
"""
import hashlib

import torch
from torch import nn

from . import film_render, shared_render


def parse_own(text: str) -> tuple[str, ...]:
    """The scene's own MLPs named in a config string ("opacity", "opacity,cov"), in shared_render.NAMES order."""
    names = {n.strip() for n in str(text).split(",") if n.strip()}
    unknown = names - set(shared_render.NAMES)
    assert not unknown, f"unknown render MLPs {sorted(unknown)} (known: {shared_render.NAMES})"
    own = tuple(n for n in shared_render.NAMES if n in names)
    assert own, "name at least one of the scene's own MLPs"
    assert len(own) < len(shared_render.NAMES), "at least one MLP must stay shared"
    return own


def shared_names(own: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(n for n in shared_render.NAMES if n not in own)


def install(model, mlps: dict, names: tuple[str, ...], freeze: bool = True) -> None:
    """Put the set's MLPs `names` in the model in place of its own (shared_render.install for some of them)."""
    expected = shared_render.spec_of(model)
    want = {"opacity": expected["feat"] + 3 + expected["opacity_dist"],
            "cov": expected["feat"] + 3 + expected["cov_dist"],
            "color": expected["feat"] + 3 + expected["color_dist"] + expected["appearance_dim"]}
    for name in names:
        assert mlps[name][0].in_features == want[name], \
            f"shared {name} MLP takes {mlps[name][0].in_features}, the model feeds {want[name]}"
    if "opacity" in names:
        assert mlps["opacity"][2].out_features == expected["n_offsets"]
    for name in names:
        if freeze:
            mlps[name].requires_grad_(False)
        setattr(model, shared_render.ATTRS[name], mlps[name])


def wrap(model, names: tuple[str, ...]) -> None:
    """A FiLM (identity at the start) around each of the MLPs `names` (film_render.wrap for some of them)."""
    for name in names:
        attr = shared_render.ATTRS[name]
        module = getattr(model, attr)
        assert not isinstance(module, film_render.FiLMed), f"{attr} already has a FiLM"
        setattr(model, attr, film_render.FiLMed(module))


def shared_part(model, names: tuple[str, ...]) -> dict[str, nn.Module]:
    """The installed shared MLPs (inside their FiLMs when they have one)."""
    out = {}
    for name in names:
        module = getattr(model, shared_render.ATTRS[name])
        out[name] = module.shared if isinstance(module, film_render.FiLMed) else module
    return out


def fingerprint(parts: dict[str, nn.Module]) -> str:
    """sha256 of the given MLPs' weights (float32, in shared_render.NAMES order)."""
    digest = hashlib.sha256()
    for name in shared_render.NAMES:
        if name not in parts:
            continue
        digest.update(name.encode())
        for tensor in parts[name].state_dict().values():
            digest.update(tensor.detach().float().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def frozen(model, names: tuple[str, ...]) -> bool:
    return all(not p.requires_grad for m in shared_part(model, names).values() for p in m.parameters())


def film_count(model, names: tuple[str, ...]) -> int:
    return sum(getattr(model, shared_render.ATTRS[n]).gamma.numel() + getattr(model, shared_render.ATTRS[n]).beta.numel()
               for n in names)


def own_count(model, own: tuple[str, ...]) -> int:
    """Numbers in the scene's own MLPs."""
    return sum(p.numel() for n in own for p in getattr(model, shared_render.ATTRS[n]).parameters())


@torch.no_grad()
def film_stats(model, names: tuple[str, ...]) -> dict[str, dict[str, float]]:
    """film_render.stats for the FiLMed MLPs `names`."""
    out = {}
    for name in names:
        module = getattr(model, shared_render.ATTRS[name])
        out[name] = {"gamma_rms": float((module.gamma - 1).square().mean().sqrt()),
                     "beta_rms": float(module.beta.square().mean().sqrt())}
    return out
