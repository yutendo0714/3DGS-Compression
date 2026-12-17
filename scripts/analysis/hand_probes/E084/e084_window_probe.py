"""E084 hand probe 5 (descriptive; no reading uses it), 2026-12-17: the decoder's whole window, before any head is
trained for it.

Three hand probes each widened E084's M on one axis, with M's seed-0 head (20,000 steps) as trained, on every part
of the 20 dev scenes (ideal bits of the three streams, below M):
  P   E086's posterior over the copy source (fea M, feq C0.5 in blocks of 4, geo C0.5 in blocks of 2): +1.136 %;
  S4  each stage cut into 4 sub-stages at piece boundaries; a row's candidates are the rows before its sub-stage
      (probe 3): +1.416 %;
  MS  the scene's earlier parts as candidates too (E085's variant MS, gsclab.fcgs_scene_memory): +1.691 % (sum).
Here every combination on the same rows, to see how far they add up:
  candidate sets  M (E084's), S4 (probe 3's), MS (E085's scene_near over E084's positions), W (scene_near over the
                  sub-stage positions: every row the decoder has decoded before the row's sub-stage, in the part and
                  in the scene's earlier parts);
  mixtures        E084's (the head's) and E086's posterior (gsclab.fcgs_posterior.group_posterior with E086's plan),
                  named <set>P (fea has no posterior in the plan: <set>P equals <set> there).
M's head reads the new candidates as the earlier probes did: a stage-0 row with candidates reads stage 1 (the head
clamps the stage), a candidate of the row's own stage the gap 1, an earlier part's candidate the gap 3.

Per scene, part, stream and stage: rows, FM's ideal bits, the 8 variants' ideal bits, rows with candidates and
the bank's share of the candidates per set, seconds finding the candidates and making their features per set.
Checks (each where the reference exists): M against E084's evaluation (results.json); S4 against probe 3's JSON;
MS against the cross-part probe's JSON (later parts); MP against E086's trial (dev's first scene).

Usage (CWD third_party/COSA-GS, PYTHONPATH as gsclab.launch):
    python e084_window_probe.py cap_gb out.json run_dir scenes arm=M seed=0 steps=20000
"""
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/workspace/3DGS-Compression/src")
torch.set_num_threads(2)
ROOT = "/workspace/3DGS-Compression"
ARCHIVE = f"{ROOT}/scripts/analysis/hand_probes/E084"
SUB = 4
SETS = ("M", "S4", "MS", "W")
VARIANTS = SETS + tuple(f"{c}P" for c in SETS)
PLAN = {"fea": None, "feq": "C,0.5,4,0", "geo": "C,0.5,2,0"}      # configs/fcgs/e086.yaml
E086_TRIAL = f"{ROOT}/outputs/E086/_trial/eval/results.json"


def main() -> int:
    cap, out_path, run, scenes, overrides = (float(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]),
                                             sys.argv[5:])
    card = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    torch.cuda.set_per_process_memory_fraction(cap / card)
    from scipy.spatial import cKDTree

    from gsclab import fcgs_memory_train as T
    from gsclab import fcgs_posterior as PO
    from gsclab import fcgs_scene_memory as SM
    from gsclab.fcgs_memory import Positions, group_bits, group_slices
    from gsclab.fcgs_train import parts_of, scene_id, splits

    class SubPositions(Positions):
        """Positions whose candidates are the rows before the row's sub-stage (`parts` per stage, at piece
        boundaries): probe 3's class."""

        def __init__(self, xyz, cum, parts: int, chunk: int, workers: int = 4):
            super().__init__(xyz, cum, workers)
            starts = []
            for g in range(4):
                lo, hi = self.cum[g], self.cum[g + 1]
                starts += [lo + ((hi - lo) * s // parts) // chunk * chunk for s in range(parts)]
            self.starts = np.unique(np.asarray(starts, dtype=np.int64))
            self.subtrees = {}

        def subtree(self, u: int):
            if u not in self.subtrees:
                self.subtrees[u] = cKDTree(self.xyz[: self.starts[u]])
            return self.subtrees[u]

        def near(self, rows, k: int = 64) -> dict:
            rows = np.asarray(rows, dtype=np.int64)
            n = rows.shape[0]
            st = self.stages(rows)
            u = np.searchsorted(self.starts, rows, side="right") - 1
            out = {"i": np.full((n, k), -1, dtype=np.int64), "d2": np.zeros((n, k)),
                   "valid": np.zeros(n, dtype=bool), "stage": np.maximum(st, 1)}
            for uu in np.unique(u):
                if self.starts[uu] < k:
                    continue
                sel = np.nonzero(u == uu)[0]
                d, i = self.subtree(int(uu)).query(self.xyz[rows[sel]], k=k, workers=self.workers)
                out["i"][sel], out["d2"][sel], out["valid"][sel] = i, d ** 2, True
            cand = self.stages(np.where(out["i"] >= 0, out["i"], 0))
            out["gap"] = np.where(out["valid"][:, None], st[:, None] - cand, 1).clip(1, 3)
            return out

    cfg = T.load_config(f"{ROOT}/configs/fcgs/e084.yaml", overrides + [f"checkpoint={run}/checkpoint.pt"])
    arm = cfg["arm"]
    assert T.ARMS[arm][0] == "memory" and T.ARMS[arm][1] == "near" and not T.content_of(arm)
    K = int(cfg["candidates"])
    model, extras, heads = T.trained_heads(cfg)
    plan = {s: PO.Posterior.of(v) for s, v in PLAN.items()}
    dev = splits()["dev"][:scenes]
    keys = ("fm", *VARIANTS, *(f"rows_{c}" for c in SETS), "bank_MS", "bank_W", *(f"search_{c}" for c in SETS))

    def features(c: str, base, x_all, q, rows_np, view, device):
        if c in ("M", "S4"):
            found = T.find(base, rows_np, "M", K, None)
            return found, T.candidate_features(x_all, q, found, base.offsets(rows_np, found), device, None)
        found = SM.scene_near(base, rows_np, K, view)
        return found, SM.scene_features(x_all, q, found, SM.scene_offsets(base, rows_np, found, view), device, view,
                                        m_gaps=True)

    @torch.no_grad()
    def stream(extra, head, p: dict, s: str, view) -> list:
        grids = T.Grids(model, p, s)
        pos = {"M": Positions(grids.xyz, grids.cum), "S4": SubPositions(grids.xyz, grids.cum, SUB, cfg["eval_chunk"])}
        base_of = {"M": pos["M"], "S4": pos["S4"], "MS": pos["M"], "W": pos["S4"]}
        _, x_all, _ = T._stream_tensors(p, s)
        post = plan[s]
        out = []
        for g in range(4):
            lo, hi = grids.cum[g], grids.cum[g + 1]
            acc = {k: torch.zeros((), dtype=torch.float64, device=x_all.device) for k in ("fm", *VARIANTS)}
            other = {k: 0.0 for k in keys if k not in acc}
            if hi > lo:
                built = grids.build(g) if g > 0 else None
                for i in range(lo, hi, cfg["eval_chunk"]):
                    idx = torch.arange(i, min(i + cfg["eval_chunk"], hi), device=grids.xyz.device)
                    ctx = (grids.read(built, grids.xyz[idx]) if built is not None
                           else grids.xyz.new_zeros(len(idx), 12 * grids.width))
                    r = T._rows(p, s, grids, idx, torch.cat([ctx, grids.freq[idx]], -1))
                    rows_np = idx.cpu().numpy()
                    q = r["q"][0]
                    comps, ys = T.base_components(model, extra, s, r)
                    slices = group_slices(s)
                    subs = [[(m[:, sl], sc[:, sl], lg[:, sl]) for m, sc, lg in comps] for sl in slices]
                    for j, sl in enumerate(slices):
                        acc["fm"] += group_bits(r["x"][:, sl], r["q"][:, sl], subs[j], None).double().sum()
                    for c in SETS:
                        t0 = time.perf_counter()
                        found, feats = features(c, base_of[c], x_all, q, rows_np, view, x_all.device)
                        other[f"search_{c}"] += time.perf_counter() - t0
                        other[f"rows_{c}"] += float(found["valid"].sum())
                        if "bank" in found:
                            other[f"bank_{c}"] += float(found["bank"].mean(1).sum())
                        mem = head(ys, feats, q)
                        if post is not None:
                            tops = PO.piece_tops(head, ys, feats, range(len(slices)))
                            state = PO.zero_state(len(idx), feats["values"].shape[1], idx.device)
                        for j, sl in enumerate(slices):
                            x, qq = r["x"][:, sl], r["q"][:, sl]
                            mb = group_bits(x, qq, subs[j], mem[j]).double().sum()
                            acc[c] += mb
                            if post is None:
                                acc[f"{c}P"] += mb
                                continue
                            bits, state, _ = PO.group_posterior(post, x, qq, subs[j], mem[j],
                                                                feats["values"][:, :, sl], tops[j], state, None, None)
                            acc[f"{c}P"] += bits.sum()
                        del found, feats, mem
                        if post is not None:
                            del tops, state
                    del ctx, r, comps, ys, subs
                del built
            out.append({"rows": hi - lo, **{k: v.item() for k, v in acc.items()},
                        **{k: (round(v, 3) if k.startswith("search_") else v) for k, v in other.items()}})
        return out

    expected = json.load(open(f"{run}/results.json"))["fcgs"]["dev"]
    probe3 = json.load(open(f"{ARCHIVE}/e084_substage_probe_M_seed0.json"))["scenes"]
    cross = json.load(open(f"{ARCHIVE}/e084_crosspart_probe_M_seed0.json"))["scenes"]
    trial = json.load(open(E086_TRIAL))["fcgs"]["scenes"]
    result = {"run": run, "overrides": overrides, "variants": list(VARIANTS), "plan": PLAN, "sub_stages": SUB,
              "cap_gib": cap, "scenes": {}, "check": {}}
    t0 = time.time()
    for ply in dev:
        sid = scene_id(ply)
        xyz, fea, count = parts_of(ply, device="cpu")
        banks = {s: SM.Bank() for s in T.STREAMS}
        parts = []
        for k in range(count):
            t1 = time.time()
            rows = slice(k * T.fb.STEP, (k + 1) * T.fb.STEP)
            torch.cuda.reset_peak_memory_stats()
            p = T.prepare(model, xyz[rows].cuda(), fea[rows].cuda())
            world, lower, upper = SM.part_frame(model, p)
            whole = T.parked(p)
            del p
            torch.cuda.empty_cache()
            rec = {"gaussians": whole["n"]}
            for s in T.STREAMS:
                view = banks[s].view(lower, upper) if len(banks[s]) >= K else None
                rec[s] = stream(extras[s], heads[s], T.stream_view(whole, s), s, view)
                rec[f"bank_rows_{s}"] = 0 if view is None else len(view)
                del view
                torch.cuda.empty_cache()
            rec["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)
            rec["seconds"] = round(time.time() - t1)
            if k < count - 1:
                SM.add_part(banks, whole, world)
            del whole, world
            torch.cuda.empty_cache()
            parts.append(rec)
            line = {}
            for s in T.STREAMS:
                tot = {v: sum(st[v] for st in rec[s]) for v in ("fm", *VARIANTS)}
                line[s] = " ".join(f"{v} {100 * (1 - tot[v] / tot['fm']):.3f}" for v in VARIANTS)
            print(sid[:8], k, rec["seconds"], "s", rec["peak_gib"], "GiB", line, flush=True)
        result["scenes"][sid] = parts
        chk = {}
        for s in T.STREAMS:
            def total(v, ks=None):
                return sum(st[v] for kk, pr in enumerate(parts) if ks is None or kk in ks for st in pr[s])
            chk[f"M/{s}"] = [total("M"), expected[sid][s]["ideal"]]
            if sid in probe3:
                chk[f"S4/{s}"] = [total("S4"), sum(st["S4"] for pr in probe3[sid] for st in pr[s])]
            if cross.get(sid):
                later = [int(kk) for kk in cross[sid]]
                chk[f"MS/{s}"] = [total("MS", later), sum(st["cross"] for pr in cross[sid].values() for st in pr[s])]
            if sid in trial:
                chk[f"MP/{s}"] = [total("MP"), trial[sid][s]["ideal"]]
        result["check"][sid] = chk
        print(sid[:8], "check", {k: f"{abs(a - b) / b:.1e}" for k, (a, b) in chk.items()}, flush=True)
        json.dump(result, open(out_path, "w"))
        del xyz, fea, banks
        torch.cuda.empty_cache()
    worst = {}
    for chk in result["check"].values():
        for k, (a, b) in chk.items():
            v = k.split("/")[0]
            worst[v] = max(worst.get(v, 0.0), abs(a - b) / b)
    result["check_worst_relative"] = worst
    result["seconds"] = round(time.time() - t0)
    json.dump(result, open(out_path, "w"))
    print("done", result["seconds"], "s; worst relative differences", worst, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
