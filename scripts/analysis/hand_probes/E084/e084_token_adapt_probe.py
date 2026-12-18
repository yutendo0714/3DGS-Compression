"""E084 hand probe 8 (descriptive; no reading uses it), 2026-12-18: does probe 7's decoder-side adaptation still lower
the bits on top of E077's sent token, and how much of it does a token-sized adaptation learnt at the decoder take?

Probe 7 (dev's first 10 scenes): the decoder retraining FM's output MLPs (heads_out, both layers; Adam 1e-4, one step
per 2,048-row piece after measuring it, the weights kept over the scene) lowered FM's bits by 1.091 % (10/10 scenes),
nothing sent. On the same scenes E077's FMpT (seed 0: per part and stream, the encoder fits 256 numbers added to the
first layer's output of FM's fourth component and sends them) lowered them by 0.762 % with the token's bits; the two
savings correlate over the scenes (+0.58). Two questions for RESEARCH_PLAN's candidate 22 (decided after E077 and E084;
this probe only measures):
  1. Does the adaptation still lower the bits on top of the sent token, and by how much?
  2. How much does a token of the same place and size (256 numbers per stream), learnt at the decoder from the rows it
     has decoded and never sent, take? (If a token-sized adaptation took it all, sending a token would do as well.)

Rows and order as probe 7 (every part of the first `dev` dev scenes, all three streams, every stage, the decoder's
order, E084's evaluation pieces of eval_chunk = 2,048 rows). FM's bits as E084's evaluation; M is not measured (every
variant here adapts FM).

Variants (each its own state per stream, kept over the scene; a learnt state measures each piece before its step):
  FMa_H_0.0001  probe 7's best again: heads_out (both layers) adapted, Adam 1e-4. Its bits are compared with probe 7's
                (the same computation once more: whether it repeats bit for bit on this GPU);
  pT            FM with E077's sent token of the part and stream (FMpT seed 0's dev evaluation; the values the decoder
                rebuilds from the 8-bit integers sent, as gsclab.fcgs_token.quantise) added to the first layer's
                output; nothing learnt at the decoder. Its bits are compared with E077's (ideal, per scene and stream);
  pTa_H_0.0001  pT with heads_out adapted as FMa_H_0.0001 (the token changes with the part; the heads carry over);
  To_0.001, To_0.01  a token learnt at the decoder: 256 numbers per stream added to the first layer's output (E077's
                place), from zero at the scene's start, Adam at 1e-3 or 1e-2 (the token's only state; the rest of FM
                frozen), nothing sent.
Adam's gradients are clipped at norm 1 and non-finite gradients set to 0, as probe 7.

Recorded per part, stream and stage: rows, FM's bits, each variant's bits. Per scene: FM's bits and rows against E084's
final dev evaluation; FMa_H_0.0001 against probe 7 (per part, stream and stage); pT against E077 (per stream); To's
start against FM's fourth (first piece of each stream); a SHA-256 of each learnt state at the scene's end (weights in
float32 bytes); the scene's seconds.

Usage (CWD third_party/COSA-GS, PYTHONPATH as gsclab.launch):
    python e084_token_adapt_probe.py cap_gb out.json run dev_scenes e084_results.json probe7.json e077_results.json \
        [variants=all|none|name,name] arm=M seed=0 steps=20000
"""
import copy
import hashlib
import json
import sys
import time

import torch

sys.path.insert(0, "/workspace/3DGS-Compression/src")
torch.set_num_threads(2)
CLIP = 1.0
DEVICE = "cuda"                                   # the unit test sets "cpu"
HALF = 127                                        # gsclab.fcgs_token.quantise: 8 bits a number, -127..127
ALL = ("FMa_H_0.0001", "pT", "pTa_H_0.0001", "To_0.001", "To_0.01")


def token_values(entry: dict) -> torch.Tensor:
    """E077's stored token (integers 0..254 as sent, the fit's largest magnitude) -> the values both sides use: the
    same arithmetic as gsclab.fcgs_token.quantise (the scale as float16, integers / 127 * scale)."""
    ints = torch.tensor(entry["ints"], dtype=torch.int64) - HALF
    scale = torch.tensor(entry["scale"], dtype=torch.float32).to(torch.float16).to(torch.float32).clamp_min(1e-8)
    return ints.to(torch.float32) / HALF * scale


def assemble(heads, ys: list, slices: list, channels: int) -> tuple:
    """(mean, scale, logit) [n, C] of the fourth component from y_j through `heads` (heads_out), group by group into
    the group's columns (feq's groups are every third channel), as gsclab.fcgs_memory.extra_with_y."""
    out = {}
    for name in ("mean", "scale", "logit"):
        t = ys[0].new_empty(ys[0].shape[0], channels, dtype=torch.float32)
        for j, sl in enumerate(slices):
            t[:, sl] = heads[name](ys[j].float())[:, : len(range(sl.start, sl.stop, sl.step))]
        out[name] = t
    return out["mean"], torch.nn.functional.softplus(out["scale"]) + 1e-6, out["logit"]


def represent(extra, hs: list, skips: list, t: torch.Tensor) -> list:
    """y_j with the token t added to the first layer's output (E077's TokenExtra with token_in the identity)."""
    return [torch.cat([skips[j], extra.post(extra.read(extra.pre(hs[j] + t)))], -1) for j in range(len(hs))]


class Variant:
    """One variant's state for one stream. kind: FMa (heads adapted on FM's y), pT (sent token, FM's heads), pTa
    (sent token, heads adapted), To (a token learnt at the decoder, FM's heads)."""

    def __init__(self, extra, name: str, width: int):
        self.name = name
        self.kind = name.split("_")[0]
        self.params = []
        self.heads = extra.heads_out
        if self.kind in ("FMa", "pTa"):
            self.heads = copy.deepcopy(extra.heads_out).to(DEVICE).float()
            for p in self.heads.parameters():
                p.requires_grad_(True)
            self.params = list(self.heads.parameters())
        elif self.kind == "To":
            self.token = torch.zeros(width, device=DEVICE, requires_grad=True)
            self.params = [self.token]
        self.opt = torch.optim.Adam(self.params, lr=float(name.split("_")[-1])) if self.params else None

    @property
    def needs_hs(self) -> bool:
        return self.kind in ("pT", "pTa", "To")

    def component(self, extra, ys, ys_sent, hs, skips, slices, channels):
        if self.kind == "FMa":
            return assemble(self.heads, ys, slices, channels)
        if self.kind in ("pT", "pTa"):
            return assemble(self.heads, ys_sent, slices, channels)
        return assemble(self.heads, represent(extra, hs, skips, self.token), slices, channels)

    def step(self, loss: torch.Tensor) -> None:
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        for p in self.params:                       # no wait for the GPU: a non-finite gradient becomes 0
            if p.grad is not None:
                p.grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
        torch.nn.utils.clip_grad_norm_(self.params, CLIP)
        self.opt.step()

    def digest(self) -> str | None:
        if not self.params:
            return None
        h = hashlib.sha256()
        for p in self.params:
            h.update(p.detach().float().cpu().numpy().tobytes())
        return h.hexdigest()[:16]


def main() -> int:
    cap, out_path, run, n_dev = float(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])
    ref_path, p7_path, e077_path = sys.argv[5], sys.argv[6], sys.argv[7]
    rest = sys.argv[8:]
    chosen = [a.split("=", 1)[1] for a in rest if a.startswith("variants=")]
    overrides = [a for a in rest if not a.startswith("variants=")]
    names = list(ALL) if not chosen or chosen[0] == "all" else ([] if chosen[0] == "none" else chosen[0].split(","))
    assert all(n in ALL for n in names), names
    card = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    torch.cuda.set_per_process_memory_fraction(cap / card)
    from gsclab import fcgs_memory_train as T
    from gsclab.fcgs_memory import group_bits, group_slices
    from gsclab.fcgs_train import parts_of, scene_id, splits

    root = "/workspace/3DGS-Compression"
    cfg = T.load_config(f"{root}/configs/fcgs/e084.yaml", overrides + [f"checkpoint={run}/checkpoint.pt"])
    model, extras, _ = T.trained_heads(cfg)
    for e in extras.values():
        for p in e.parameters():
            p.requires_grad_(False)
    chunk = cfg["eval_chunk"]
    keys = ["rows", "fm"] + names
    ref = json.load(open(ref_path))["fcgs"]["dev"]
    p7 = json.load(open(p7_path))["scenes"]
    e077 = json.load(open(e077_path))["fcgs_token"]["scenes"]
    width = extras["geo"].inp.out_features
    t0 = time.time()
    result = {"run": run, "variants": names, "clip": CLIP, "chunk": chunk, "start_check": {}, "scenes": {},
              "check_vs_e084": {}, "check_vs_probe7": {}, "check_vs_e077": {}, "hashes": {}, "scene_seconds": {},
              "numbers": {s: {n: sum(p.numel() for p in Variant(extras[s], n, width).params) for n in ALL}
                          for s in T.STREAMS}}
    for s in T.STREAMS:
        cols = sorted(c for sl in group_slices(s) for c in range(sl.start, sl.stop, sl.step))
        assert cols == list(range(len(cols))), s               # every channel in exactly one group

    @torch.no_grad()
    def stream_pass(p: dict, s: str, states: dict, acc: dict, check: dict, sent) -> None:
        """E084's stream_bits for one stream of one part (FM only), with the variants measured and stepped piece by
        piece; `sent` = E077's token of this part and stream (on the GPU) or None."""
        extra = extras[s]
        slices = group_slices(s)
        grids = T.Grids(model, p, s)
        needs_hs = any(v.needs_hs for v in states.values())
        for g in range(4):
            lo, hi = grids.cum[g], grids.cum[g + 1]
            if hi <= lo:
                continue
            built = grids.build(g) if g > 0 else None
            a = acc[g]
            for i in range(lo, hi, chunk):
                idx = torch.arange(i, min(i + chunk, hi), device=grids.xyz.device)
                ctx = (grids.read(built, grids.xyz[idx]) if built is not None
                       else grids.xyz.new_zeros(len(idx), 12 * grids.width))
                r = T._rows(p, s, grids, idx, torch.cat([ctx, grids.freq[idx]], -1))
                comps, ys = T.base_components(model, extra, s, r)
                x, q = r["x"], r["q"]
                a["rows"] += len(idx)
                for j, gs in enumerate(slices):
                    sub = [(m[:, gs], sc[:, gs], lg[:, gs]) for m, sc, lg in comps]
                    a["fm"] += group_bits(x[:, gs], q[:, gs], sub, None).double().sum()
                fixed = comps[:-1]
                hs = skips = ys_sent = None
                if needs_hs:
                    queries = [extra.query(r, j) for j in range(len(slices))]
                    hs = [extra.inp(qq) for qq in queries]
                    skips = [extra.skip(qq) for qq in queries]
                    if sent is not None:
                        ys_sent = represent(extra, hs, skips, sent)
                for name, st in states.items():
                    with torch.enable_grad():
                        m4, s4, l4 = st.component(extra, ys, ys_sent, hs, skips, slices, x.shape[1])
                        if st.kind == "To" and s not in check:   # once per stream and scene: To starts as FM's fourth
                            check[s] = max(float((m4 - comps[-1][0]).abs().max()),
                                           float((s4 - comps[-1][1]).abs().max()),
                                           float((l4 - comps[-1][2]).abs().max()))
                        tot = 0
                        for j, gs in enumerate(slices):
                            sub = [(m[:, gs], sc[:, gs], lg[:, gs]) for m, sc, lg in fixed] + \
                                [(m4[:, gs], s4[:, gs], l4[:, gs])]
                            tot = tot + group_bits(x[:, gs], q[:, gs], sub, None).sum()
                        a[name] += tot.detach().double()
                        if st.opt is not None:
                            st.step(tot / len(idx))
                del ctx, r, comps, ys, fixed, hs, skips, ys_sent
            del built

    sp = splits()
    for ply in sp["dev"][:n_dev]:
        ts = time.time()
        xyz, fea, count = parts_of(ply, device="cpu")
        sid = scene_id(ply)
        states = {s: {n: Variant(extras[s], n, width) for n in names} for s in T.STREAMS}   # kept over the scene
        check = {}
        parts = []
        for part in range(count):
            rows = slice(part * T.fb.STEP, (part + 1) * T.fb.STEP)
            whole = T.parked(T.prepare(model, xyz[rows].cuda(), fea[rows].cuda()))
            torch.cuda.empty_cache()
            rec = {}
            for s in T.STREAMS:
                sent = token_values(e077[sid]["tokens"][part][s]).cuda() if sid in e077 else None
                acc = {g: {k: torch.zeros((), dtype=torch.float64, device="cuda") for k in keys} for g in range(4)}
                stream_pass(T.stream_view(whole, s), s, states[s], acc, check, sent)
                rec[s] = {g: {k: v.item() for k, v in acc[g].items()} for g in acc}
                torch.cuda.empty_cache()
            del whole
            parts.append(rec)
            tot = {k: sum(rec[s][g][k] for s in rec for g in rec[s]) for k in keys}
            line = ", ".join(f"{n} {100 * (1 - tot[n] / tot['fm']):+.3f} %" for n in names)
            print(f"{sid[:8]} {part}: rows {tot['rows']:.0f}; against FM: {line}; {time.time() - t0:.0f} s; peak "
                  f"{torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
        result["scenes"][sid] = parts
        result["start_check"][sid] = check
        result["hashes"][sid] = {s: {n: v.digest() for n, v in states[s].items()} for s in T.STREAMS}
        result["scene_seconds"][sid] = round(time.time() - ts, 1)
        msg = []
        if sid in ref:                              # FM's bits and rows of the scene against E084's evaluation
            worst = 0.0
            for s in T.STREAMS:
                for key in ("fm", "rows"):
                    v = sum(rec[s][g][key] for rec in parts for g in rec[s])
                    worst = max(worst, abs(v - ref[sid][s][key]) / ref[sid][s][key])
            result["check_vs_e084"][sid] = worst
            msg.append(f"FM and rows against E084's evaluation {worst:.1e}")
        if "FMa_H_0.0001" in names and sid in p7:   # the same variant as probe 7, piece by piece the same steps
            worst = 0.0
            for rec, old in zip(parts, p7[sid]):
                for s in T.STREAMS:
                    for g in rec[s]:
                        new, was = rec[s][g]["FMa_H_0.0001"], old[s][str(g)]["FMa_H_0.0001"]
                        worst = max(worst, abs(new - was) / max(abs(was), 1e-30))
            result["check_vs_probe7"][sid] = worst
            msg.append(f"FMa_H_0.0001 against probe 7 {worst:.1e}")
        if "pT" in names and sid in e077:           # the sent token's bits against E077's evaluation
            worst = 0.0
            for s in T.STREAMS:
                v = sum(rec[s][g]["pT"] for rec in parts for g in rec[s])
                worst = max(worst, abs(v - e077[sid][s]["ideal"]) / e077[sid][s]["ideal"])
            result["check_vs_e077"][sid] = worst
            msg.append(f"pT against E077 {worst:.1e}")
        if check:
            msg.append("To's start against FM's fourth " + ", ".join(f"{s} {v:.1e}" for s, v in check.items()))
        print(f"{sid[:8]} checks: " + "; ".join(msg) + f"; scene {result['scene_seconds'][sid]:.0f} s", flush=True)
        json.dump(result, open(out_path, "w"))
    result["seconds"] = round(time.time() - t0)
    json.dump(result, open(out_path, "w"))
    print("done", result["seconds"], "s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
