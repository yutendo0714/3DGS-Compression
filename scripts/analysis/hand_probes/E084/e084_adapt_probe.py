"""E084 hand probe 7 (descriptive; no reading uses it), 2026-12-18: does the decoder lower the bits by retraining the
output layers of FM's fourth component on the rows it has already decoded (dynamic evaluation; nothing is sent)?

RESEARCH_PLAN's candidate 22 (its FCGS form, 12-16 01:40): before decoding more rows, the decoder retrains part of FM's
fourth component on the rows it has decoded, by a fixed procedure that the encoder repeats; no weights are sent
(dynamic evaluation of language models, Krause et al. 2018; NNCP and cmix in lossless text compression; CABAC's
context adaptation). E075's T (a 256-number token fitted per part and sent) lowered the main symbols by 0.84 % on
FM, and the token's own cost was only 0.005-0.022 %, so at the token's size not sending saves little: the question is
whether a form too large to send (E075's C, the whole component, overfitted 32,768 rows) is held by the amount of rows
the decoder has decoded. The plan decides the candidate after reading E077 and E084; this probe only measures.

Rows: every part of the first `dev` dev scenes, all three streams, every stage, in the decoder's order (part by part;
in a part, stream by stream, stage by stage, in E084's evaluation pieces of eval_chunk = 2,048 rows). The pass is
E084's evaluation (fcgs_memory_train.stream_bits): FM's bits and M's (E084's head, seed 0, 20,000 steps, as probes
2-6) are measured as there, and are checked against E084's final dev evaluation (its results.json, per scene and
stream) when the scene's every part was run.

Adaptation (the variants; each its own copy, kept over the whole scene: the decoder decodes the parts in order):
  form    L  the last linear layer of each of FM's three output MLPs (heads_out: mean, scale, logit; one MLP
             for all the stream's channel groups); geo 6,168 numbers, feq 12,336, fea 49,344; FM's representation
             y_j is unchanged;
          H  the whole output MLPs (two layers each); geo 400,152, feq 406,320, fea 443,328 numbers;
  target  FM the loss is the bits under FCGS's three components and the adapted fourth (FM alone, adapted);
          M  the loss is the bits under M's mixture with the adapted fourth (M's components are unchanged: its head
             reads y_j, which the adaptation does not change);
  lr      1e-4, 1e-3 (Adam, gradients clipped at norm 1, as E084's training; non-finite gradients set to 0).
After each piece of 2,048 rows is measured (with the variant's weights before the step: what the decoder has), the
variant takes one Adam step on that piece's rows (what the decoder has just decoded). Stage-0 rows have no candidates
(M's bits are FM's) and are measured and used as the others.

Recorded per part, stream and stage: rows, FM's and M's bits, each variant's bits. Printed per part: the variants'
saving against FM (FM target) and against M (M target).

Usage (CWD third_party/COSA-GS, PYTHONPATH as gsclab.launch):
    python e084_adapt_probe.py cap_gb out.json run dev_scenes ref_results.json arm=M seed=0 steps=20000
"""
import copy
import json
import sys
import time

import torch

sys.path.insert(0, "/workspace/3DGS-Compression/src")
torch.set_num_threads(2)
FORMS = ("L", "H")
TARGETS = ("FM", "M")
LRS = (1e-4, 1e-3)
CLIP = 1.0


def variant_names() -> list[str]:
    return [f"{t}a_{f}_{lr:g}" for t in TARGETS for f in FORMS for lr in LRS]


class Adapted:
    """One variant's copy of a stream's heads_out (FM's fourth component's output MLPs) and its Adam."""

    def __init__(self, extra, name: str):
        target, form, lr = name.split("_")
        self.target, self.form = target[:-1], form
        self.heads = copy.deepcopy(extra.heads_out).cuda().float()
        for seq in self.heads.values():
            last = len(seq) - 1
            for i, layer in enumerate(seq):
                for p in layer.parameters():
                    p.requires_grad_(form == "H" or i == last)
        self.params = [p for p in self.heads.parameters() if p.requires_grad]
        self.opt = torch.optim.Adam(self.params, lr=float(lr))

    def numbers(self) -> int:
        return sum(p.numel() for p in self.params)

    def component(self, ys: list, slices: list, channels: int) -> tuple:
        """(mean, scale, logit) [n, C] of the fourth component from y_j, group by group into the group's columns (feq's
        groups are every third channel), as gsclab.fcgs_memory.extra_with_y."""
        out = {}
        for name in ("mean", "scale", "logit"):
            t = ys[0].new_empty(ys[0].shape[0], channels, dtype=torch.float32)
            for j, sl in enumerate(slices):
                t[:, sl] = self.heads[name](ys[j].float())[:, : len(range(sl.start, sl.stop, sl.step))]
            out[name] = t
        return out["mean"], torch.nn.functional.softplus(out["scale"]) + 1e-6, out["logit"]

    def step(self, loss: torch.Tensor) -> None:
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        for p in self.params:                       # no wait for the GPU: a non-finite gradient becomes 0
            if p.grad is not None:
                p.grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
        torch.nn.utils.clip_grad_norm_(self.params, CLIP)
        self.opt.step()


def main() -> int:
    cap, out_path, run, n_dev, ref_path = (float(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]),
                                           sys.argv[5])
    overrides = sys.argv[6:]
    card = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    torch.cuda.set_per_process_memory_fraction(cap / card)
    from gsclab import fcgs_memory_train as T
    from gsclab.fcgs_memory import group_bits, group_slices
    from gsclab.fcgs_train import parts_of, scene_id, splits

    root = "/workspace/3DGS-Compression"
    cfg = T.load_config(f"{root}/configs/fcgs/e084.yaml", overrides + [f"checkpoint={run}/checkpoint.pt"])
    model, extras, heads = T.trained_heads(cfg)
    chunk = cfg["eval_chunk"]
    names = variant_names()
    keys = ["rows", "fm", "M"] + names
    ref = json.load(open(ref_path))["fcgs"]["dev"]
    t0 = time.time()
    result = {"run": run, "variants": names, "clip": CLIP, "chunk": chunk, "numbers": {}, "start_check": {},
              "scenes": {}}
    for s in T.STREAMS:
        cols = sorted(c for sl in group_slices(s) for c in range(sl.start, sl.stop, sl.step))
        assert cols == list(range(len(cols))), s               # every channel in exactly one group
        result["numbers"][s] = {f: Adapted(extras[s], f"FMa_{f}_1e-4").numbers() for f in FORMS}

    @torch.no_grad()
    def stream_pass(p: dict, s: str, states: dict, acc: dict, check: dict) -> None:
        """E084's stream_bits for one stream of one part, with the variants measured and stepped piece by piece."""
        extra, head = extras[s], heads[s]
        slices = group_slices(s)
        grids = T.Grids(model, p, s)
        pos = T.Positions(grids.xyz, grids.cum)
        _, x_all, _ = T._stream_tensors(p, s)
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
                found = T.find(pos, idx.cpu().numpy(), "M", cfg["candidates"], None)
                feats = None
                if found is not None:
                    feats = T.candidate_features(x_all, r["q"][0], found, pos.offsets(idx.cpu().numpy(), found),
                                                 x_all.device, None)
                comps, ys = T.base_components(model, extra, s, r)
                mem = head(ys, feats, r["q"][0])
                x, q = r["x"], r["q"]
                a["rows"] += len(idx)
                for j, gs in enumerate(slices):
                    sub = [(m[:, gs], sc[:, gs], lg[:, gs]) for m, sc, lg in comps]
                    a["M"] += group_bits(x[:, gs], q[:, gs], sub, mem[j]).double().sum()
                    a["fm"] += group_bits(x[:, gs], q[:, gs], sub, None).double().sum()
                fixed = comps[:-1]
                if s not in check:                  # once per stream and scene: the copies start as FM's fourth
                    m4, s4, l4 = states[names[0]].component(ys, slices, x.shape[1])
                    check[s] = max(float((m4 - comps[-1][0]).abs().max()), float((s4 - comps[-1][1]).abs().max()),
                                   float((l4 - comps[-1][2]).abs().max()))
                for name, st in states.items():
                    with torch.enable_grad():
                        m4, s4, l4 = st.component(ys, slices, x.shape[1])
                        tot = 0
                        for j, gs in enumerate(slices):
                            sub = [(m[:, gs], sc[:, gs], lg[:, gs]) for m, sc, lg in fixed] + \
                                [(m4[:, gs], s4[:, gs], l4[:, gs])]
                            tot = tot + group_bits(x[:, gs], q[:, gs], sub,
                                                   mem[j] if st.target == "M" else None).sum()
                        a[name] += tot.detach().double()
                        st.step(tot / len(idx))
                del ctx, r, feats, comps, ys, mem, fixed
            del built

    sp = splits()
    for ply in sp["dev"][:n_dev]:
        xyz, fea, count = parts_of(ply, device="cpu")
        sid = scene_id(ply)
        states = {s: {n: Adapted(extras[s], n) for n in names} for s in T.STREAMS}     # kept over the scene
        check = {}
        parts = []
        for part in range(count):
            rows = slice(part * T.fb.STEP, (part + 1) * T.fb.STEP)
            whole = T.parked(T.prepare(model, xyz[rows].cuda(), fea[rows].cuda()))
            torch.cuda.empty_cache()
            rec = {}
            for s in T.STREAMS:
                acc = {g: {k: torch.zeros((), dtype=torch.float64, device="cuda") for k in keys} for g in range(4)}
                stream_pass(T.stream_view(whole, s), s, states[s], acc, check)
                rec[s] = {g: {k: v.item() for k, v in acc[g].items()} for g in acc}
                torch.cuda.empty_cache()
            del whole
            parts.append(rec)
            tot = {k: sum(rec[s][g][k] for s in rec for g in rec[s]) for k in keys}
            line = ", ".join(f"{n} {100 * (1 - tot[n] / tot['fm' if n.startswith('FMa') else 'M']):+.3f} %"
                             for n in names)
            print(f"{sid[:8]} {part}: rows {tot['rows']:.0f}; M vs FM {100 * (1 - tot['M'] / tot['fm']):.3f} %; "
                  f"adapted vs its own (FMa vs FM, Ma vs M): {line}; {time.time() - t0:.0f} s; peak "
                  f"{torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
        result["scenes"][sid] = parts
        result["start_check"][sid] = check
        if sid in ref:                              # FM's and M's bits of the scene against E084's evaluation
            worst = 0.0
            for s in T.STREAMS:
                for key, rk in (("fm", "fm"), ("M", "ideal"), ("rows", "rows")):
                    v = sum(rec[s][g][key] for rec in parts for g in rec[s])
                    worst = max(worst, abs(v - ref[sid][s][rk]) / ref[sid][s][rk])
            result.setdefault("check_vs_e084", {})[sid] = worst
            print(f"{sid[:8]} check: FM, M and rows against E084's evaluation: worst relative difference "
                  f"{worst:.1e}; the copies' start against FM's fourth: "
                  + ", ".join(f"{s} {v:.1e}" for s, v in check.items()), flush=True)
        json.dump(result, open(out_path, "w"))
    result["seconds"] = round(time.time() - t0)
    json.dump(result, open(out_path, "w"))
    print("done", result["seconds"], "s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
