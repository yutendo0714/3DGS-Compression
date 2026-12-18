"""E084 hand probe 9 (descriptive; no reading uses it), 2026-12-18: does the decoder-side adaptation of probe 7 gain
more when stage 0 (rows coded with no spatial context) and the later stages adapt separate copies of the output MLPs?

Probe 7 (dev's first 10 scenes; one copy of FM's output MLPs, heads_out, both layers, Adam 1e-4, one step per 2,048-row
piece after measuring it, kept over the scene) saved 1.091 % on FM and 0.961 % on M. By stage (FM): stage 0 +2.350 %,
stage 1 +0.392 %, stage 2 +0.845 %, stage 3 +0.991 %; in part 0, stage 1 only +0.067 % (stage 0 +2.032 %). Stage-0 rows
have no spatial context (FCGS fills it with zeros; M has no candidates there) and each stream's stages are decoded in
order, so the one copy enters stage 1 just after about 80 steps on stage-0 rows. The question: is the small stage-1 gain
the cost of carrying the stage-0 regime's weights into the stages with context? If so, separate copies raise it.

Rows and order as probe 7 (every part of the first `dev` dev scenes, all three streams, every stage, in the decoder's
order and E084's evaluation pieces). FM's and M's bits as E084's evaluation (checked against its final dev evaluation).

Variants (H form and lr 1e-4 throughout, as probe 7's best; each copy has its own Adam and steps only on its stages'
rows; every copy is kept over the scene and starts as FM's fourth component's output MLPs):
  copies  1  one copy for all stages (probe 7's FMa_H_0.0001 / Ma_H_0.0001 again: compared with probe 7, bit for bit);
          2  one copy for stage 0, one for stages 1-3;
          4  one copy per stage;
  target  FM / M as probe 7 (FM: FCGS's three components and the adapted fourth; M: M's mixture with the adapted
          fourth, M's components unchanged).
Names: FMa1, FMa2, FMa4, Ma1, Ma2, Ma4.

Recorded per part, stream and stage: rows, FM's and M's bits, each variant's bits.

Memory (12-18 11:40, before any run): the 14 copies of a stream (weights, gradients, Adam's moments; about 0.26 GiB
for the three streams) wait on the CPU outside their stream's pass and move to the GPU for it (Adapted.park: the same
bytes, so the steps are those of copies kept on the GPU; the smoke test's check against probe 7 covers it). The GPU
then holds one stream's copies at a time and none while a part is prepared, so the probe runs within 3.5 GiB.

Usage (CWD third_party/COSA-GS, PYTHONPATH as gsclab.launch):
    python e084_stage_adapt_probe.py cap_gb out.json run dev_scenes ref_results.json probe7.json [skip=K] arm=M seed=0 \
        steps=20000

Resume (12-18 13:40, after the 13:23 reboot killed the full run during dev's second scene): `skip=K` leaves out dev's
first K scenes. Every scene starts from fresh copies of FM's output MLPs and nothing else carries between scenes (the
candidates and Adam are deterministic; probe 8 repeated the same computation bit for bit), so the remaining scenes'
numbers are those of one uninterrupted run; e084_stage_adapt_merge.py joins the two JSONs.
"""
import copy
import json
import sys
import time

import torch

sys.path.insert(0, "/workspace/3DGS-Compression/src")
torch.set_num_threads(2)
TARGETS = ("FM", "M")
COPIES = {1: (0, 0, 0, 0), 2: (0, 1, 1, 1), 4: (0, 1, 2, 3)}   # stage -> copy
LR = 1e-4
CLIP = 1.0
PROBE7 = {"FMa1": "FMa_H_0.0001", "Ma1": "Ma_H_0.0001"}         # the same computation in probe 7


def variant_names() -> list[str]:
    return [f"{t}a{k}" for t in TARGETS for k in COPIES]


class Adapted:
    """One copy of a stream's heads_out (FM's fourth component's output MLPs; both layers adapted) and its Adam."""

    def __init__(self, extra, target: str):
        self.target = target
        self.heads = copy.deepcopy(extra.heads_out).cuda().float()
        for p in self.heads.parameters():
            p.requires_grad_(True)
        self.params = list(self.heads.parameters())
        self.opt = torch.optim.Adam(self.params, lr=LR)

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

    def park(self, device) -> None:
        """Moves the copy's weights and Adam's moments to `device` (the same bytes; Adam's step counts stay on the CPU,
        where Adam keeps them) and drops the last gradients, which no one reads again: the next step sets them to None
        before its backward (zero_grad(set_to_none=True))."""
        for p in self.params:
            p.grad = None
            p.data = p.data.to(device)
            for k, v in self.opt.state.get(p, {}).items():
                if torch.is_tensor(v) and k != "step":
                    self.opt.state[p][k] = v.to(device)


class Staged:
    """A variant: its copies (FMa2: stage 0 | stages 1-3) and the stage -> copy map."""

    def __init__(self, extra, name: str):
        self.target = name[: name.index("a")]
        self.map = COPIES[int(name[name.index("a") + 1:])]
        self.copies = [Adapted(extra, self.target) for _ in range(max(self.map) + 1)]

    def at(self, g: int) -> Adapted:
        return self.copies[self.map[g]]

    def park(self, device) -> None:
        for c in self.copies:
            c.park(device)


def main() -> int:
    cap, out_path, run, n_dev, ref_path, p7_path = (float(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]),
                                                    sys.argv[5], sys.argv[6])
    skip = int(next((a.split("=", 1)[1] for a in sys.argv[7:] if a.startswith("skip=")), 0))
    overrides = [a for a in sys.argv[7:] if not a.startswith("skip=")]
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
    p7 = json.load(open(p7_path))["scenes"]
    t0 = time.time()
    result = {"run": run, "variants": names, "copies": {k: list(v) for k, v in COPIES.items()}, "lr": LR,
              "clip": CLIP, "chunk": chunk, "numbers": {}, "start_check": {}, "scenes": {}, "check_vs_probe7": {}}
    for s in T.STREAMS:
        cols = sorted(c for sl in group_slices(s) for c in range(sl.start, sl.stop, sl.step))
        assert cols == list(range(len(cols))), s               # every channel in exactly one group
        result["numbers"][s] = {n: sum(c.numbers() for c in Staged(extras[s], n).copies) for n in names}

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
                    m4, s4, l4 = states[names[0]].at(g).component(ys, slices, x.shape[1])
                    check[s] = max(float((m4 - comps[-1][0]).abs().max()), float((s4 - comps[-1][1]).abs().max()),
                                   float((l4 - comps[-1][2]).abs().max()))
                for name, stg in states.items():
                    st = stg.at(g)                  # the copy of this stage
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
    result["skip"] = skip
    for ply in sp["dev"][skip:n_dev]:
        xyz, fea, count = parts_of(ply, device="cpu")
        sid = scene_id(ply)
        states = {s: {n: Staged(extras[s], n) for n in names} for s in T.STREAMS}      # kept over the scene
        for per in states.values():                 # on the CPU outside their stream's pass
            for stg in per.values():
                stg.park("cpu")
        check = {}
        parts = []
        for part in range(count):
            rows = slice(part * T.fb.STEP, (part + 1) * T.fb.STEP)
            whole = T.parked(T.prepare(model, xyz[rows].cuda(), fea[rows].cuda()))
            torch.cuda.empty_cache()
            rec = {}
            for s in T.STREAMS:
                for stg in states[s].values():
                    stg.park("cuda")
                acc = {g: {k: torch.zeros((), dtype=torch.float64, device="cuda") for k in keys} for g in range(4)}
                stream_pass(T.stream_view(whole, s), s, states[s], acc, check)
                for stg in states[s].values():
                    stg.park("cpu")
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
        if sid in p7:                               # one copy = probe 7's variant: piece by piece the same steps
            worst = 0.0
            for rec, old in zip(parts, p7[sid]):
                for s in T.STREAMS:
                    for g in rec[s]:
                        for n, was in PROBE7.items():
                            new, ref7 = rec[s][g][n], old[s][str(g)][was]
                            worst = max(worst, abs(new - ref7) / max(abs(ref7), 1e-30))
            result["check_vs_probe7"][sid] = worst
            print(f"{sid[:8]} check: FMa1 and Ma1 against probe 7's FMa_H_0.0001 and Ma_H_0.0001: {worst:.1e}",
                  flush=True)
        json.dump(result, open(out_path, "w"))
    result["seconds"] = round(time.time() - t0)
    json.dump(result, open(out_path, "w"))
    print("done", result["seconds"], "s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
