"""Features-first conditional coding of COSA's offset mask (E056, docs/experiments/E056_mask_head.md).

COSA codes the offset mask (one bit per slot, 10 slots per anchor) as a 1,024-pattern symbol with one global table
whose CDF it sends (2,046 bytes). The anchor features are coded from the context alone, so a decoder can decode them
first; the mask is then coded with a small per-scene head on what the decoder already has, its parameters sent:

  x   per anchor: the decoded log position scaling, the renderer's response to the decoded features (per slot:
      opacity mean, max and fraction > 0 over 26 fixed view directions at distance context 1, sigmoid(scale) mean (3),
      color mean (3); per anchor: the slots' mean of the three opacity summaries), 1 + 10 x 9 + 3 = 94 numbers,
      standardised with the run's own statistics (float64 on the CPU, rounded to float32: the decoder computes them);
  head  base logits from x, plus a within-anchor autoregression on the earlier slots' bits
      (logit_k = base_k + sum_{j<k} a_kj m_j), the slots coded one after another.

Forms (the encoder codes the mask with each and keeps the fewest bytes; one byte names the form):
  0  COSA's table (its CDF, then COSA's stream: the official coding, kept as the fallback)
  1  per-slot logistic on the slot's own 9 numbers and the anchor's 4 (10 x 14) + autoregression (45)
  2  logistic on all 94 numbers (94 x 10 + 10) + autoregression (45)
Parameters are sent as fp16; the coder uses them rounded. Bits: COSA's rANS coder (16-bit frequencies, through
`quantize_categorical` of a two-symbol logit), one call per slot (rANS is last-in first-out: the encoder codes slot
9 first so that the decoder reads slot 0 first).

The encoder and decoder compute x and the logits with the same code on the same decoded values, so they agree bit
for bit on one machine (like COSA's own context model; `gsclab.mask_recode` checks the decoded mask).
"""
import math

import numpy as np
import torch

from .paths import ensure_cosa_importable

SLOT_NUMBERS = 9
DIRECTIONS = 26
TABLE, SLOT_LOGISTIC, LOGISTIC = 0, 1, 2
FORMS = (TABLE, SLOT_LOGISTIC, LOGISTIC)
FORM_NAMES = {TABLE: "table", SLOT_LOGISTIC: "slot_logistic", LOGISTIC: "logistic"}
LOG2 = math.log(2.0)


# ---------------------------------------------------------------- what the decoder has

@torch.no_grad()
def response(model, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per slot (n, k, 9) and per anchor (n, 3) summaries of the renderer's response to the features."""
    grid = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)]
    dtype = next(model.mlp_opacity.parameters()).dtype
    f = feat.to(dtype)
    dirs = torch.tensor(grid, dtype=dtype, device=f.device)
    dirs = dirs / dirs.norm(dim=1, keepdim=True)
    k, n = model.cfg.n_offsets, f.shape[0]
    op_sum = torch.zeros(n, k, dtype=torch.float32, device=f.device)
    op_max = torch.full((n, k), -2.0, dtype=torch.float32, device=f.device)
    op_pos = torch.zeros(n, k, dtype=torch.float32, device=f.device)
    sc_sum = torch.zeros(n, k, 3, dtype=torch.float32, device=f.device)
    co_sum = torch.zeros(n, k, 3, dtype=torch.float32, device=f.device)
    distance = torch.ones(n, 1, dtype=dtype, device=f.device)
    for d in dirs:
        fv = torch.cat([f, d.expand(n, 3)], 1)
        fvd = torch.cat([fv, distance], 1)
        op = model.mlp_opacity(fvd if model.cfg.add_opacity_dist else fv).float()
        op_sum += op
        op_max = torch.maximum(op_max, op)
        op_pos += (op > 0).float()
        cov = model.mlp_cov(fvd if model.cfg.add_cov_dist else fv).float().reshape(n, k, 7)
        sc_sum += torch.sigmoid(cov[:, :, :3])
        co_sum += model.mlp_color(fvd if model.cfg.add_color_dist else fv).float().reshape(n, k, 3)
    D = float(len(dirs))
    slot = torch.cat([(op_sum / D)[..., None], op_max[..., None], (op_pos / D)[..., None], sc_sum / D, co_sum / D], 2)
    anchor = torch.stack([(op_sum / D).mean(1), op_max.mean(1), (op_pos / D).mean(1)], 1)
    return slot, anchor


def standardised(x: torch.Tensor) -> torch.Tensor:
    """(x - mean) / std per column, the statistics in float64 on the CPU (numpy: one thread, a fixed order)."""
    values = x.double().cpu().numpy()
    mean = values.mean(0)
    std = np.maximum(values.std(0), 1e-6)
    mean, std = (torch.from_numpy(v.astype(np.float32)).to(x.device) for v in (mean, std))
    return (x.float() - mean) / std


@torch.no_grad()
def inputs(model, feat: torch.Tensor, log_position_scaling: torch.Tensor) -> torch.Tensor:
    """x (n, 94) from decoded values: [log position scaling, every slot's 9 numbers, the anchor's 3], standardised."""
    slot, anchor = response(model, feat)
    n = slot.shape[0]
    return standardised(torch.cat([log_position_scaling.float().reshape(n, 1), slot.reshape(n, -1), anchor], 1))


def slot_inputs(x: torch.Tensor, k: int) -> torch.Tensor:
    """(n, k, 13): each slot's own 9 numbers and the anchor's [log position scaling, 3 summaries]."""
    n = x.shape[0]
    slot = x[:, 1:1 + SLOT_NUMBERS * k].reshape(n, k, SLOT_NUMBERS)
    anchor = torch.cat([x[:, :1], x[:, 1 + SLOT_NUMBERS * k:]], 1)
    return torch.cat([slot, anchor[:, None].expand(n, k, anchor.shape[1])], 2)


# ---------------------------------------------------------------- heads

def shapes(form: int, k: int, width: int) -> list[tuple[int, ...]]:
    ar = (k * (k - 1) // 2,)
    if form == SLOT_LOGISTIC:
        return [(k, width - SLOT_NUMBERS * (k - 1)), (k,), ar]               # own 9 + the anchor's 4 = 13
    if form == LOGISTIC:
        return [(k, width), (k,), ar]
    raise ValueError(form)


def parameter_count(form: int, k: int, width: int) -> int:
    return sum(math.prod(s) for s in shapes(form, k, width))


def lower(ar: torch.Tensor, k: int) -> torch.Tensor:
    """The strictly lower triangle (k, k) from its k(k-1)/2 entries, row by row."""
    out = torch.zeros(k, k, dtype=ar.dtype, device=ar.device)
    rows, cols = torch.tril_indices(k, k, -1, device=ar.device)
    out[rows, cols] = ar
    return out


def base_logits(form: int, params: list[torch.Tensor], x: torch.Tensor, k: int) -> torch.Tensor:
    if form == SLOT_LOGISTIC:
        return (slot_inputs(x, k) * params[0]).sum(-1) + params[1]
    return x @ params[0].T + params[1]


def slot_logit(base: torch.Tensor, a: torch.Tensor, m: torch.Tensor, slot: int) -> torch.Tensor:
    """logit of `slot` given the bits of the earlier slots (columns < slot of m), summed in a fixed order."""
    out = base[:, slot].clone()
    for j in range(slot):
        out += a[slot, j] * m[:, j]
    return out


def fit(form: int, x: torch.Tensor, m: torch.Tensor) -> list[torch.Tensor]:
    """The head that minimises the mask's ideal length on this run (convex: L-BFGS from zero)."""
    k = m.shape[1]
    params = [torch.zeros(s, device=x.device, requires_grad=True) for s in shapes(form, k, x.shape[1])]
    optimiser = torch.optim.LBFGS(params, max_iter=200, history_size=20, line_search_fn="strong_wolfe")
    rows, cols = torch.tril_indices(k, k, -1, device=x.device)

    def closure():
        optimiser.zero_grad()
        base = base_logits(form, params, x, k)
        a = torch.zeros(k, k, device=x.device).index_put((rows, cols), params[2])
        logits = base + m @ a.T                                     # teacher forcing: m_j, j < k, are known
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, m)
        loss.backward()
        return loss

    for _ in range(3):
        optimiser.step(closure)
    return [p.detach().half().float() for p in params]             # the coder uses the fp16 values it sends


def ideal_bits(form: int, params: list[torch.Tensor], x: torch.Tensor, m: torch.Tensor) -> float:
    k = m.shape[1]
    base, a = base_logits(form, params, x, k), lower(params[2], k)
    total = 0.0
    for slot in range(k):
        logit = slot_logit(base, a, m, slot)
        total += torch.nn.functional.binary_cross_entropy_with_logits(logit, m[:, slot], reduction="sum").item()
    return total / LOG2


# ---------------------------------------------------------------- the coder

def frequencies(logit: torch.Tensor) -> torch.Tensor:
    ensure_cosa_importable()
    from scaffold_codec.entropy import quantize_categorical
    return quantize_categorical(torch.stack([torch.zeros_like(logit), logit], 1))


def encode(form: int, params: list[torch.Tensor], x: torch.Tensor, m: torch.Tensor) -> bytes:
    ensure_cosa_importable()
    from scaffold_codec.rans_coder import RansEncoder
    k = m.shape[1]
    base, a = base_logits(form, params, x, k), lower(params[2], k)
    encoder = RansEncoder()
    for slot in reversed(range(k)):                                 # last in, first out
        freq = frequencies(slot_logit(base, a, m, slot))
        symbols = m[:, slot].long()[:, None]
        selected = freq.gather(1, symbols)
        ends = freq.cumsum(1, dtype=torch.int32).gather(1, symbols)
        intervals = torch.cat((ends - selected, selected), 1).to(device="cpu", dtype=torch.uint16).contiguous()
        encoder.encode_categorical(intervals.numpy())
    return encoder.flush()


def decode(form: int, params: list[torch.Tensor], x: torch.Tensor, stream: bytes, k: int) -> torch.Tensor:
    ensure_cosa_importable()
    from scaffold_codec.rans_coder import RansDecoder
    n = x.shape[0]
    base, a = base_logits(form, params, x, k), lower(params[2], k)
    m = torch.zeros(n, k, device=x.device)
    decoder = RansDecoder()
    decoder.set_stream(stream)
    for slot in range(k):
        cdf = frequencies(slot_logit(base, a, m, slot)).cumsum(1, dtype=torch.int32)[:, :-1]
        cdf = cdf.to(device="cpu", dtype=torch.uint16).contiguous().numpy()
        m[:, slot] = torch.from_numpy(decoder.decode_categorical(cdf, n).astype(np.int64)).to(x.device).float()
    return m.bool()


def pack(params: list[torch.Tensor]) -> bytes:
    return torch.cat([p.reshape(-1) for p in params]).half().cpu().numpy().tobytes()


def unpack(data: bytes, form: int, k: int, width: int, device) -> list[torch.Tensor]:
    flat = torch.from_numpy(np.frombuffer(data, dtype=np.float16).copy()).float().to(device)
    out, start = [], 0
    for s in shapes(form, k, width):
        out.append(flat[start:start + math.prod(s)].reshape(s))
        start += math.prod(s)
    return out
