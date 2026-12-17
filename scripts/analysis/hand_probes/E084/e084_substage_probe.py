"""E084 hand probe 3 (descriptive; no reading uses it), 2026-12-17: memory inside a stage.

M's candidates are the 64 nearest rows of the earlier stages (FCGS's four stages of a part), so stage 0 (about a
sixth of the rows, 18 % of FM's bits) has no memory, and a stage's rows never read rows of their own stage. The
decoder decodes a stage's pieces of 2,048 rows in order, so a piece can read every row decoded before it. Here each
stage is cut into P sub-stages at piece boundaries; a row's candidates are the 64 nearest rows before its sub-stage
(the earlier stages and the earlier sub-stages of its own stage). FCGS's spatial context is unchanged (it reads the
earlier stages only). M's head as trained (seed 0, 20,000 steps; not trained for this): a stage-0 row that now has
candidates reads the stage feature of stage 1, and a candidate of the row's own stage the stage gap 1.

Variants: M (the earlier stages: E084's own candidates), S<P> (P sub-stages per stage). Per scene, part, stream and
stage: rows, each variant's memory rows, the ideal bits of fm and each variant (group_bits). S1 equals M (the smoke
test checks it).

Usage (CWD third_party/COSA-GS, PYTHONPATH as gsclab.launch):
    python e084_substage_probe.py cap_gb out.json run_dir scenes variants arm=M seed=0 steps=20000
(variants: comma-separated, e.g. M,S1 for the smoke test or M,S2,S4)
"""
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/workspace/3DGS-Compression/src")
torch.set_num_threads(2)


def main() -> int:
    cap, out_path, run, scenes, variants, overrides = (float(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]),
                                                       sys.argv[5].split(","), sys.argv[6:])
    card = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    torch.cuda.set_per_process_memory_fraction(cap / card)
    from scipy.spatial import cKDTree

    from gsclab import fcgs_memory_train as T
    from gsclab.fcgs_memory import NEAR, Positions, group_bits, group_slices
    from gsclab.fcgs_train import parts_of, scene_id, splits

    class SubPositions(Positions):
        """Positions whose candidates are the rows before the row's sub-stage (P per stage, at piece boundaries)."""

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

        def near(self, rows, k: int = NEAR) -> dict:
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

    root = "/workspace/3DGS-Compression"
    cfg = T.load_config(f"{root}/configs/fcgs/e084.yaml", overrides + [f"checkpoint={run}/checkpoint.pt"])
    arm = cfg["arm"]
    assert T.ARMS[arm][0] == "memory" and not T.content_of(arm)
    model, extras, heads = T.trained_heads(cfg)
    dev = splits()["dev"][:scenes]
    keys = ("fm", *variants, *(f"rows_{v}" for v in variants))

    @torch.no_grad()
    def probe(extra, head, p: dict, s: str, part_key: str) -> list:
        grids = T.Grids(model, p, s)
        pos = {v: (Positions(grids.xyz, grids.cum) if v == "M" else
                   SubPositions(grids.xyz, grids.cum, int(v[1:]), cfg["eval_chunk"])) for v in variants}
        _, x_all, _ = T._stream_tensors(p, s)
        out = []
        for g in range(4):
            lo, hi = grids.cum[g], grids.cum[g + 1]
            acc = {k: torch.zeros((), dtype=torch.float64, device=x_all.device) for k in keys}
            if hi > lo:
                built = grids.build(g) if g > 0 else None
                for i in range(lo, hi, cfg["eval_chunk"]):
                    idx = torch.arange(i, min(i + cfg["eval_chunk"], hi), device=grids.xyz.device)
                    ctx = (grids.read(built, grids.xyz[idx]) if built is not None
                           else grids.xyz.new_zeros(len(idx), 12 * grids.width))
                    r = T._rows(p, s, grids, idx, torch.cat([ctx, grids.freq[idx]], -1))
                    comps, ys = T.base_components(model, extra, s, r)
                    slices = group_slices(s)
                    for j, sl in enumerate(slices):
                        sub = [(m[:, sl], sc[:, sl], lg[:, sl]) for m, sc, lg in comps]
                        acc["fm"] += group_bits(r["x"][:, sl], r["q"][:, sl], sub, None).double().sum()
                    for v in variants:
                        found = T.find(pos[v], idx.cpu().numpy(), arm, cfg["candidates"],
                                       T.candidates_rng(int(cfg["seed"]), f"{part_key}/{g}/{i}", s))
                        feats = T.candidate_features(x_all, r["q"][0], found,
                                                     pos[v].offsets(idx.cpu().numpy(), found), x_all.device, None)
                        mem = head(ys, feats, r["q"][0])
                        acc[f"rows_{v}"] += float(found["valid"].sum())
                        for j, sl in enumerate(slices):
                            sub = [(m[:, sl], sc[:, sl], lg[:, sl]) for m, sc, lg in comps]
                            acc[v] += group_bits(r["x"][:, sl], r["q"][:, sl], sub, mem[j]).double().sum()
                        del feats, mem
                    del ctx, r, comps, ys
                del built
            out.append({"rows": hi - lo, **{k: v.item() for k, v in acc.items()}})
        return out

    expected = json.load(open(f"{run}/results.json"))["fcgs"]["dev"]
    result = {"run": run, "overrides": overrides, "variants": variants, "cap_gib": cap, "scenes": {}, "check": {}}
    t0 = time.time()
    for ply in dev:
        sid = scene_id(ply)
        xyz, fea, count = parts_of(ply, device="cpu")
        parts = []
        for k in range(count):
            t1 = time.time()
            rows = slice(k * T.fb.STEP, (k + 1) * T.fb.STEP)
            torch.cuda.reset_peak_memory_stats()
            whole = T.parked(T.prepare(model, xyz[rows].cuda(), fea[rows].cuda()))
            torch.cuda.empty_cache()
            rec = {"gaussians": whole["n"]}
            for s in T.STREAMS:
                rec[s] = probe(extras[s], heads[s], T.stream_view(whole, s), s, f"{sid}/{k}")
                torch.cuda.empty_cache()
            rec["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)
            rec["seconds"] = round(time.time() - t1)
            del whole
            parts.append(rec)
            line = {}
            for s in T.STREAMS:
                tot = {v: sum(st[v] for st in rec[s]) for v in ("fm", *variants)}
                line[s] = " ".join(f"{v} {100 * (1 - tot[v] / tot['fm']):.3f}" for v in variants)
            print(sid[:8], k, rec["seconds"], "s", rec["peak_gib"], "GiB", line, flush=True)
        result["scenes"][sid] = parts
        if "M" in variants:
            result["check"][sid] = {s: [sum(st["M"] for p in parts for st in p[s]), expected[sid][s]["ideal"]]
                                    for s in T.STREAMS}
        json.dump(result, open(out_path, "w"))
        del xyz, fea
        torch.cuda.empty_cache()
    if result["check"]:
        result["check_worst_relative"] = max(abs(a - b) / b for v in result["check"].values() for a, b in v.values())
    result["seconds"] = round(time.time() - t0)
    json.dump(result, open(out_path, "w"))
    print("done", result["seconds"], "s; M vs results.json", result.get("check_worst_relative"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
