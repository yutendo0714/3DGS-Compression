"""How a run uses COSA's anchor latent: the bytes of each of its channels in the ledger (streams anchor_latent_0,
_1, ...). Training often leaves some channels coded in almost nothing (collapsed); which ones, and how many, can
differ between runs, and the feature stream's bytes move with it (E033's descriptive table).
"""
import json

COLLAPSED_B = 1000          # a channel coded in under 1 KB carries (almost) nothing


def channels(run) -> list[int]:
    """Bytes of the anchor latent's channels, in channel order."""
    ledger = json.loads((run / "ledger.json").read_text())
    keys = [k for k in ledger if k.startswith("anchor_latent_")]
    return [ledger[k] for k in sorted(keys, key=lambda k: int(k.rsplit("_", 1)[1]))]


def collapsed(values: list[int]) -> int:
    return sum(b < COLLAPSED_B for b in values)


def kb(values: list[int]) -> str:
    """The channels' KB, e.g. "60.0 · 0.04 · 0.04 · 43.7"."""
    return " · ".join(f"{b / 1000:.1f}" if b >= COLLAPSED_B else f"{b / 1000:.2f}" for b in values)
