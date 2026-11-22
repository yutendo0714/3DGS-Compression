"""A render MLP shared across scenes (the dictionary theme, form 3; docs/RESEARCH_PLAN.md section 7).

Scaffold-GS decodes every anchor's feature f (with the view direction and the distance divided by the scene's
extent) into its Gaussians through three small MLPs (opacity, covariance, colour) that COSA trains per scene and
sends in the file. Their first layer can absorb any invertible linear map of f, so features of different scenes
live in different coordinates and a dictionary learnt across scenes has nothing common to describe. With one set
of MLPs shared by every scene (learnt on other scenes, kept by the encoder and the decoder, not sent), the feature
space is common, as the latent space of an image codec is.

The MLPs keep the official structure (Linear, ReLU, Linear and the official output activation) with a free
hidden width (official: the feature width, 32). A shared set is stored as

    {"version": 1, "hidden": H, "spec": {feat, n_offsets, opacity_dist, cov_dist, color_dist, appearance_dim},
     "state": {"opacity" | "cov" | "color": state_dict}, "meta": {...}}

and installed into a model in place of its own MLPs (frozen for a scene that uses it).
"""
import hashlib
from pathlib import Path

import torch
from torch import nn

NAMES = ("opacity", "cov", "color")
ATTRS = {"opacity": "mlp_opacity", "cov": "mlp_cov", "color": "mlp_color"}
VERSION = 1


def spec_of(model) -> dict:
    """The input and output widths a Scaffold-GS model (flags as attributes) or a COSA model (flags in its cfg)
    expects of its render MLPs."""
    flags = getattr(model, "cfg", model)
    return {"feat": int(flags.anchor_feat_channels), "n_offsets": int(flags.n_offsets),
            "opacity_dist": bool(flags.add_opacity_dist), "cov_dist": bool(flags.add_cov_dist),
            "color_dist": bool(flags.add_color_dist), "appearance_dim": int(getattr(model, "appearance_dim", 0))}


def build(spec: dict, hidden: int, seed: int | None = None) -> dict[str, nn.Sequential]:
    """The three MLPs of the official structure with this hidden width (PyTorch's default initialisation,
    from `seed` if given)."""
    generator_state = torch.random.get_rng_state()
    if seed is not None:
        torch.manual_seed(seed)
    try:
        feat, k = spec["feat"], spec["n_offsets"]
        mlps = {
            "opacity": nn.Sequential(nn.Linear(feat + 3 + spec["opacity_dist"], hidden), nn.ReLU(True),
                                     nn.Linear(hidden, k), nn.Tanh()),
            "cov": nn.Sequential(nn.Linear(feat + 3 + spec["cov_dist"], hidden), nn.ReLU(True),
                                 nn.Linear(hidden, 7 * k)),
            "color": nn.Sequential(nn.Linear(feat + 3 + spec["color_dist"] + spec["appearance_dim"], hidden),
                                   nn.ReLU(True), nn.Linear(hidden, 3 * k), nn.Sigmoid()),
        }
    finally:
        if seed is not None:
            torch.random.set_rng_state(generator_state)
    return mlps


def hidden_of(mlps: dict) -> int:
    return int(mlps["opacity"][0].out_features)


def fingerprint(mlps: dict) -> str:
    """sha256 of the MLPs' weights (float32, in NAMES order): the encoder and the decoder must agree on it."""
    digest = hashlib.sha256()
    for name in NAMES:
        for tensor in mlps[name].state_dict().values():
            digest.update(tensor.detach().float().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def save(path: str | Path, mlps: dict, spec: dict, meta: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"version": VERSION, "hidden": hidden_of(mlps), "spec": spec,
                "state": {name: {k: v.detach().cpu() for k, v in mlps[name].state_dict().items()} for name in NAMES},
                "fingerprint": fingerprint(mlps), "meta": meta or {}}, path)


def load(path: str | Path, device="cuda") -> tuple[dict, dict]:
    """(MLPs on `device`, the stored payload)."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert payload["version"] == VERSION, payload["version"]
    mlps = build(payload["spec"], payload["hidden"])
    for name in NAMES:
        mlps[name].load_state_dict(payload["state"][name])
        mlps[name].to(device)
    assert fingerprint(mlps) == payload["fingerprint"], f"{path}: weights do not match their fingerprint"
    return mlps, payload


def install(model, mlps: dict, freeze: bool) -> None:
    """Put the MLPs in the model in place of its own (the objects themselves: models given the same dict share
    them); frozen ones get no gradient."""
    expected = spec_of(model)
    widths = {name: mlps[name][0].in_features for name in NAMES}
    want = {"opacity": expected["feat"] + 3 + expected["opacity_dist"],
            "cov": expected["feat"] + 3 + expected["cov_dist"],
            "color": expected["feat"] + 3 + expected["color_dist"] + expected["appearance_dim"]}
    assert widths == want, f"shared MLPs take {widths}, the model feeds {want}"
    assert mlps["opacity"][2].out_features == expected["n_offsets"]
    for name, attr in ATTRS.items():
        if freeze:
            mlps[name].requires_grad_(False)
        setattr(model, attr, mlps[name])


def frozen(model) -> bool:
    return all(not p.requires_grad for attr in ATTRS.values() for p in getattr(model, attr).parameters())
