"""An entropy model shared across scenes (the dictionary theme, stage C / form 2; E041).

COSA's entropy model reads, for every anchor, the geometry context g = coord_encoder(xyz) and the anchor latent:
the latent's own prior comes from g, the fused context c = fusion(g, latent_context(latent)) (plus the dictionary
block of gsclab.models.cosa_orbit_dict) feeds every attribute prior. Most of it is the shared prior here: learnt
on several scenes at once (gsclab.models.cosa_prior_pretrain), kept by the encoder and the decoder, not sent.

What stays per scene (trained and sent with the scene, 944 parameters, 1,888 B in fp16):
- the coordinate encoder: positions mean nothing across scenes;
- the parts that carry the scene's length unit: the encoder of the decoded log position scaling (an input in
  log world units) and the last layers of the position-scaling and Gaussian-scaling heads (COSA starts their
  means at log(4 x voxel size), the scene's unit).
The features enter the prior in the scene's own coordinates mapped by Orbit-L's z = M f
(gsclab.models.cosa_orbit_gl), which folds into the scene's render MLPs at compress and leaves the feature head
as it is (Orbit-T's channel steps would rewrite the head, which a shared prior forbids).

Shared parameters are named as model.named_parameters() names them; a shared prior is stored as

    {"version": 1, "names": [parameter names], "state": {name: tensor}, "fingerprint": sha256, "meta": {...}}

and installed into a model by name (shapes must match), frozen for a scene that uses it.
"""
import hashlib
from pathlib import Path

import torch
from torch import nn

PRIOR_MODULES = ("anchor_latent_entropy", "anchor_latent_context", "anchor_latent_fusion",
                 "position_scaling_entropy", "offset_prior_fusion", "gaussian_scaling_prior_fusion",
                 "offset_entropy", "gaussian_scaling_entropy", "feat_context_entropy")
DICT_MODULES = ("dict_table", "dict_query", "dict_key", "dict_log_tau", "dict_ffn")
SCENE_PARAMETERS = ("position_scaling_entropy.2.", "gaussian_scaling_entropy.2.")   # the scale heads' last layers
SCENE_MODULES = ("anchor_coord_encoder", "position_scaling_encoder")               # not in PRIOR_MODULES
VERSION = 1


def module_names(model) -> tuple[str, ...]:
    """The modules the shared prior draws from: COSA's prior and the dictionary if the model has one, or, for a
    model that names its own shared block (shared_module_names(), e.g. gsclab.models.cosa_orbit_geo), those."""
    own = getattr(model, "shared_module_names", None)
    if callable(own):
        return tuple(own())
    return PRIOR_MODULES + (DICT_MODULES if getattr(model, "dict_active", False) else ())


def is_shared(name: str, modules) -> bool:
    """Whether a parameter name (as model.named_parameters() gives it) is part of the shared prior."""
    if name.startswith(SCENE_PARAMETERS):
        return False
    return any(name == n or name.startswith(n + ".") for n in modules)


def shared_names(model) -> list[str]:
    modules = module_names(model)
    return [n for n, _ in model.named_parameters() if is_shared(n, modules)]


def shared_state(model) -> dict[str, torch.Tensor]:
    params = dict(model.named_parameters())
    return {n: params[n] for n in shared_names(model)}


def shared_parameters(model) -> list[nn.Parameter]:
    return list(shared_state(model).values())


def fingerprint(state: dict[str, torch.Tensor]) -> str:
    """sha256 of the shared tensors (float32, in name order): the encoder and the decoder must agree on it."""
    digest = hashlib.sha256()
    for key in sorted(state):
        digest.update(key.encode())
        digest.update(state[key].detach().float().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def current_fingerprint(model) -> str:
    return fingerprint(shared_state(model))


def save(path: str | Path, model, meta: dict | None = None) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().clone() for k, v in shared_state(model).items()}
    digest = fingerprint(state)
    torch.save({"version": VERSION, "names": sorted(state), "state": state, "fingerprint": digest,
                "meta": meta or {}}, path)
    return digest


def load(path: str | Path) -> dict:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    assert payload["version"] == VERSION, payload["version"]
    assert fingerprint(payload["state"]) == payload["fingerprint"], f"{path}: the stored prior does not match its fingerprint"
    return payload


@torch.no_grad()
def install(model, payload: dict, freeze: bool = True) -> None:
    """Copy a shared prior into the model's parameters of the same names (every shared one, the same shapes)."""
    own = shared_state(model)
    assert sorted(own) == list(payload["names"]), \
        f"the prior and the model disagree on the shared parameters (dictionary settings?): {sorted(set(own) ^ set(payload['names']))}"
    for key, value in payload["state"].items():
        assert own[key].shape == value.shape, f"{key}: {tuple(own[key].shape)} vs {tuple(value.shape)}"
        own[key].copy_(value.to(device=own[key].device, dtype=own[key].dtype))
    if freeze:
        for parameter in own.values():
            parameter.requires_grad_(False)


def _owner(model, name: str):
    *path, leaf = name.split(".")
    module = model
    for part in path:
        module = getattr(module, part)
    return module, leaf


def tie(models) -> list[nn.Parameter]:
    """Make every model use the first one's shared parameters (the same objects); the shared parameters."""
    first = models[0]
    state = shared_state(first)
    for other in models[1:]:
        assert shared_names(other) == list(state), "the models disagree on the shared parameters"
        for name, parameter in state.items():
            module, leaf = _owner(other, name)
            setattr(module, leaf, parameter)
    return list(state.values())


def frozen(model) -> bool:
    return all(not p.requires_grad for p in shared_parameters(model))
