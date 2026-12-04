"""Quantised sent networks (E058, docs/experiments/E058_quantised_networks.md): COSA sends its networks (entropy
model and render MLPs, every coded nn.Linear) at fp16. Here each coded Linear weight is sent as b-bit integers with
one fp16 scale per output row (symmetric: q in [-(2^(b-1) - 1), 2^(b-1) - 1], w = q s, s = max |w_row| / (2^(b-1) - 1)
rounded to fp16); biases and the coding scales stay fp16. b = 16 is COSA's fp16 coding, bit for bit.

Training sees the quantised weights (fake quantisation, straight-through gradients), so the networks adapt. For an
Orbit-T arm (gsclab.models.cosa_orbit), whose compress() folds the gauge into the render MLPs' first layers
(W[:, :C] Q^T / d) and the feature head's rows (x d), the quantisation is applied to the folded weights and unfolded
again, so that training sees exactly what the decoder will (the decoder's networks are the folded ones).

    class Model(QuantizedNetworks, Arm)            # put it first; Arm's ModelConfig needs `network_bits`
"""
import math

import numpy as np
import torch
from torch import nn

RENDER_FIRST = ("mlp_opacity.0", "mlp_cov.0", "mlp_color.0")


def top(bits: int) -> int:
    return 2 ** (bits - 1) - 1


def row_scales(w: torch.Tensor, bits: int) -> torch.Tensor:
    """fp16-rounded per-row scales (as float32)."""
    s = w.detach().abs().amax(1, keepdim=True).clamp_min(1e-8) / top(bits)
    return s.half().float().clamp_min(6e-8)


def quantise(w: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(integers, scales) of a weight matrix."""
    s = row_scales(w, bits)
    return torch.clamp(torch.round(w.detach() / s), -top(bits), top(bits)), s


def fake(w: torch.Tensor, bits: int) -> torch.Tensor:
    """w quantised in the forward pass, identity in the backward pass."""
    q, s = quantise(w, bits)
    return w + (q * s - w).detach()


def pack(q: torch.Tensor, bits: int) -> bytes:
    v = q.reshape(-1).to(torch.int64).cpu().numpy()
    if bits == 8:
        return v.astype(np.int8).tobytes()
    assert bits == 4
    u = (v + 8).astype(np.uint8)                                     # 1..15
    if len(u) % 2:
        u = np.append(u, np.uint8(8))
    return (u[0::2] | (u[1::2] << 4)).astype(np.uint8).tobytes()


def unpack(data: bytes, count: int, bits: int) -> np.ndarray:
    if bits == 8:
        return np.frombuffer(data, dtype=np.int8)[:count].astype(np.float32)
    u = np.frombuffer(data, dtype=np.uint8)
    v = np.empty(2 * len(u), dtype=np.int64)
    v[0::2], v[1::2] = u & 15, u >> 4
    return (v[:count] - 8).astype(np.float32)


def packed_bytes(count: int, bits: int) -> int:
    return count if bits == 8 else (count + 1) // 2


class QuantizedNetworks:
    def __init__(self, cfg):
        super().__init__(cfg)
        self.network_bits = int(getattr(cfg, "network_bits", 16))
        assert self.network_bits in (16, 8, 4), self.network_bits
        if self.network_bits == 16:
            return
        coded = {name for name, _ in self.coded_model_parameters()}
        self.quantised_names = [f"{m}.weight" for m, module in self.named_modules()
                                if isinstance(module, nn.Linear) and f"{m}.weight" in coded]
        for m, module in self.named_modules():
            if f"{m}.weight" in self.quantised_names:
                module.forward = self._forward_of(m, module)

    # ------------------------------------------------------------ training: what the decoder will use

    def _gauge(self):
        """(Q, d) of an active Orbit-T gauge (compress() folds W[:, :C] Q^T / d and the head's rows x d), else None."""
        if not getattr(self, "orbit_active", False):
            return None
        q = self.orbit_q()
        d = self.feat_coding_scales() / (self.log_feat_coding_scale.exp() + 1e-8)
        return q, d

    def effective_weight(self, m: str, w: torch.Tensor) -> torch.Tensor:
        bits = self.network_bits
        gauge = self._gauge()
        c = self.cfg.anchor_feat_channels
        if gauge is not None and m in RENDER_FIRST:
            q, d = gauge
            folded = torch.cat([w[:, :c] @ q.T / d, w[:, c:]], 1)
            dq = fake(folded, bits)
            return torch.cat([(dq[:, :c] * d) @ q, dq[:, c:]], 1)
        if gauge is not None and m == "feat_context_entropy.2":
            _, d = gauge
            scale = torch.ones(w.shape[0], 1, device=w.device, dtype=w.dtype)
            scale[:c, 0] = d
            return fake(w * scale, bits) / scale
        return fake(w, bits)

    def _forward_of(self, m: str, module: nn.Linear):
        def forward(x):
            return nn.functional.linear(x, self.effective_weight(m, module.weight), module.bias)
        return forward

    # ------------------------------------------------------------ the container

    def _quantised(self, name: str) -> bool:
        return self.network_bits != 16 and name in getattr(self, "quantised_names", ())

    def coded_parameter_bytes(self, name: str, parameter: torch.Tensor) -> int:
        """Bytes one coded parameter takes in the container (gsclab.bitstream.ledger)."""
        if self._quantised(name):
            return packed_bytes(parameter.numel(), self.network_bits) + 2 * parameter.shape[0]
        return 2 * parameter.numel()

    def coded_model_bits(self) -> int:
        if self.network_bits == 16:
            return super().coded_model_bits()
        return 8 * sum(self.coded_parameter_bytes(n, p) for n, p in self.coded_model_parameters())

    @torch.no_grad()
    def coded_model_state(self) -> bytes:
        if self.network_bits == 16:
            return super().coded_model_state()
        out = []
        for name, p in self.coded_model_parameters():
            if self._quantised(name):
                q, s = quantise(p, self.network_bits)
                out += [pack(q, self.network_bits), s.reshape(-1).half().cpu().numpy().tobytes()]
            else:
                out.append(p.detach().reshape(-1).to(device="cpu", dtype=torch.float16).numpy().tobytes())
        return b"".join(out)

    @torch.no_grad()
    def load_coded_model_state(self, state: bytes):
        if self.network_bits == 16:
            return super().load_coded_model_state(state)
        at = 0
        for name, p in self.coded_model_parameters():
            if self._quantised(name):
                n = packed_bytes(p.numel(), self.network_bits)
                q = unpack(state[at:at + n], p.numel(), self.network_bits)
                at += n
                s = np.frombuffer(state[at:at + 2 * p.shape[0]], dtype=np.float16).astype(np.float32)
                at += 2 * p.shape[0]
                value = torch.from_numpy(q.reshape(p.shape[0], -1) * s[:, None])
            else:
                value = torch.from_numpy(np.frombuffer(state[at:at + 2 * p.numel()], dtype=np.float16).astype(
                    np.float32)).reshape(p.shape)
                at += 2 * p.numel()
            p.copy_(value.to(device=p.device, dtype=p.dtype))
        assert at == len(state), (at, len(state))
