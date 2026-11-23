"""A per-scene FiLM of a shared render MLP set (the dictionary theme, form 3; E042).

A shared set (gsclab.models.shared_render) is learnt on other scenes and frozen, so every scene's features are
read by the same first layer: the feature space is common. E035 found that the frozen set costs about 0.1 dB at
the Scaffold-GS stage. A FiLM (Perez et al., 2018) gives each scene a small correction without touching the
shared weights: the hidden pre-activation of each MLP is scaled and shifted per hidden unit,

    h = ReLU(gamma * (W1 x + b1) + beta),    then the shared second layer and output activation,

gamma (start 1) and beta (start 0) learnt by the scene and sent with it (2 x hidden numbers per MLP, three MLPs).
The first layer W1 stays shared, so what a feature means is still common to all scenes up to this per-unit map.
At the start (gamma = 1, beta = 0) the output is exactly the shared set's.

Every model attribute that holds a render MLP (mlp_opacity, mlp_cov, mlp_color) becomes a FiLMed module whose
`shared` is the frozen set's Sequential; its state_dict holds gamma, beta and shared.* (so the official
checkpoint, a traced module, carries them from the Scaffold-GS stage to the codec stage).
"""
import torch
from torch import nn

from . import shared_render


class FiLMed(nn.Module):
    """A shared render MLP (Linear, ReLU, Linear[, activation]) with a per-unit affine map of its hidden
    pre-activation."""

    def __init__(self, shared: nn.Sequential):
        super().__init__()
        hidden = shared[0].out_features
        device = shared[0].weight.device
        self.gamma = nn.Parameter(torch.ones(hidden, device=device))
        self.beta = nn.Parameter(torch.zeros(hidden, device=device))
        self.shared = shared

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        layers = iter(self.shared)
        h = next(layers)(x) * self.gamma + self.beta
        for layer in layers:
            h = layer(h)
        return h


def wrap(model) -> None:
    """Put a FiLM (identity at the start) around each of the model's render MLPs."""
    for attr in shared_render.ATTRS.values():
        module = getattr(model, attr)
        assert not isinstance(module, FiLMed), f"{attr} already has a FiLM"
        setattr(model, attr, FiLMed(module))


def shared_part(model) -> dict[str, nn.Sequential]:
    """The shared set inside the model's FiLMed MLPs, in shared_render's layout (for its fingerprint)."""
    return {name: getattr(model, attr).shared for name, attr in shared_render.ATTRS.items()}


def shared_frozen(model) -> bool:
    return all(not p.requires_grad for m in shared_part(model).values() for p in m.parameters())


def film_count(model) -> int:
    """Numbers the FiLM adds to the scene (all three MLPs)."""
    return sum(getattr(model, attr).gamma.numel() + getattr(model, attr).beta.numel()
               for attr in shared_render.ATTRS.values())


@torch.no_grad()
def stats(model) -> dict[str, dict[str, float]]:
    """How far each MLP's FiLM moved from the identity: RMS of gamma - 1 and of beta."""
    out = {}
    for name, attr in shared_render.ATTRS.items():
        module = getattr(model, attr)
        out[name] = {"gamma_rms": float((module.gamma - 1).square().mean().sqrt()),
                     "beta_rms": float(module.beta.square().mean().sqrt())}
    return out
