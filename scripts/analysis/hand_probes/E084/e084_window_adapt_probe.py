"""E084 hand probe 10 (descriptive; no reading uses it), 2026-12-18: does the decoder-side adaptation of probe 7 still
save bits on the decoder's whole window (probe 5's W) and on E086's posterior over it (WP)?

Probe 7 (dev's first 10 scenes; FM's fourth component's output MLPs, heads_out, both layers, Adam 1e-4, one step per
2,048-row piece after measuring it, kept over the scene) saved 1.091 % on FM and 0.961 % on M (M's mixture with the
adapted fourth component; the scenes' gains on M and from the adaptation correlated +0.18). Probe 5 widened M's
candidates to the decoder's whole window, W (every row decoded before the row's sub-stage, in the part and in the
scene's earlier parts; M's seed-0 head as trained), and put E086's posterior on it (WP): on FM, M saved 4.089 %, W
6.573 %, WP 8.059 % (dev's 20 scenes). The memory line's codec will be W or WP (E087, E086); the question is whether
the adaptation adds to it, or whether a window that holds the scene's earlier parts already carries what the
adaptation learns (the scene's own statistics).

Rows and order as probes 5 and 7 (every part of the first `dev` dev scenes, all three streams, every stage, in the
decoder's order and E084's evaluation pieces). Candidate sets as probe 5: M (E084's) and W (gsclab.fcgs_scene_memory's
scene_near over probe 3's sub-stage positions, 4 per stage, with the scene's earlier parts as the bank); mixtures as
probe 5: the head's (M, W) and E086's posterior (gsclab.fcgs_posterior with E086's plan; fea has none: WP = W there).

Measured per part, stream and stage (ideal bits):
  fm, M, W, WP   as probe 5 (no learning);
  Ma1            M's mixture with one adapted copy (probe 7's Ma_H_0.0001 again: compared with probe 7 bit for bit);
  Wa1            W's mixture with one adapted copy, learnt on W's mixture bits;
  WPa1           E086's posterior over W's mixture with Wa1's copy as it is when the piece is measured (before the
                 piece's step; the posterior's bits do not train it);
  Wa2, WPa2      as Wa1 and WPa1 with two copies: one for stage 0, one for stages 1-3 (probe 9's FMa2 form).
Every copy: H form (both layers of heads_out), lr 1e-4, Adam, gradient clipped to norm 1, non-finite gradients set to
0, one step per piece after measuring it, kept over the scene, starting as FM's fourth component's output MLPs, on
the CPU outside its stream's pass (probe 9's park: the same bytes moved).

Checks: FM's and M's bits and rows against E084's final dev evaluation; W and WP against probe 5's JSON (per part,
stream and stage); Ma1 against probe 7's Ma_H_0.0001 (per part, stream and stage); the copies' start against FM's
fourth (once per stream and scene).

Usage (CWD third_party/COSA-GS, PYTHONPATH as gsclab.launch):
    python e084_window_adapt_probe.py cap_gb out.json run dev_scenes ref_results.json probe5.json probe7.json \
        arm=M seed=0 steps=20000
"""
import copy
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/workspace/3DGS-Compression/src")
torch.set_num_threads(2)
ROOT = "/workspace/3DGS-Compression"
SUB = 4
PLAN = {"fea": None, "feq": "C,0.5,4,0", "geo": "C,0.5,2,0"}      # configs/fcgs/e086.yaml (as probe 5)
COPIES = {1: (0, 0, 0, 0), 2: (0, 1, 1, 1)}                       # stage -> copy
LEARNERS = {"Ma1": ("M", 1), "Wa1": ("W", 1), "Wa2": ("W", 2)}    # name: (mixture, copies)
POSTERIOR = {"Wa1": "WPa1", "Wa2": "WPa2"}                        # the posterior measured with the learner's copy
KEYS = ("rows", "fm", "M", "W", "WP", "Ma1", "Wa1", "WPa1", "Wa2", "WPa2", "rows_W", "bank_W")
LR = 1e-4
CLIP = 1.0
PROBE7 = {"Ma1": "Ma_H_0.0001"}


class Adapted:
    """One copy of a stream's heads_out (FM's fourth component's output MLPs; both layers adapted) and its Adam
    (probe 9's class)."""

    def __init__(self, extra):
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
        """Moves the weights and Adam's moments to `device` (the same bytes; Adam's step counts stay on the CPU) and
        drops the last gradients (the next step sets them to None before its backward)."""
        for p in self.params:
            p.grad = None
            p.data = p.data.to(device)
            for k, v in self.opt.state.get(p, {}).items():
                if torch.is_tensor(v) and k != "step":
                    self.opt.state[p][k] = v.to(device)


class Staged:
    """A learner: its mixture (M or W), its copies and the stage -> copy map."""

    def __init__(self, extra, name: str):
        self.mixture, k = LEARNERS[name]
        self.map = COPIES[k]
        self.copies = [Adapted(extra) for _ in range(max(self.map) + 1)]

    def at(self, g: int) -> Adapted:
        return self.copies[self.map[g]]

    def park(self, device) -> None:
        for c in self.copies:
            c.park(device)


def group_subs(comps: list, slices: list) -> list:
    """Per channel group j: each component's (mean, scale, logit) in the group's columns (probe 5's subs)."""
    return [[(m[:, sl], sc[:, sl], lg[:, sl]) for m, sc, lg in comps] for sl in slices]


def posterior_bits(post, slices: list, x, q, subs: list, mem: list, values, tops: dict, n: int, device):
    """E086's posterior over a mixture, group by group from a fresh state (probe 5's loop): the piece's ideal bits."""
    from gsclab import fcgs_posterior as PO
    state = PO.zero_state(n, values.shape[1], device)
    tot = torch.zeros((), dtype=torch.float64, device=device)
    for j, sl in enumerate(slices):
        bits, state, _ = PO.group_posterior(post, x[:, sl], q[:, sl], subs[j], mem[j], values[:, :, sl], tops[j],
                                            state, None, None)
        tot += bits.sum()
    return tot


def main() -> int:
    cap, out_path, run, n_dev, ref_path, p5_path, p7_path = (float(sys.argv[1]), sys.argv[2], sys.argv[3],
                                                             int(sys.argv[4]), sys.argv[5], sys.argv[6], sys.argv[7])
    overrides = sys.argv[8:]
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
        boundaries): probe 3's class (as probe 5)."""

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
    chunk = cfg["eval_chunk"]
    model, extras, heads = T.trained_heads(cfg)
    plan = {s: PO.Posterior.of(v) for s, v in PLAN.items()}
    ref = json.load(open(ref_path))["fcgs"]["dev"]
    p5 = json.load(open(p5_path))["scenes"]
    p7 = json.load(open(p7_path))["scenes"]
    result = {"run": run, "overrides": overrides, "keys": list(KEYS),
              "learners": {k: list(v) for k, v in LEARNERS.items()},
              "copies": {k: list(v) for k, v in COPIES.items()}, "lr": LR, "clip": CLIP, "chunk": chunk, "plan": PLAN,
              "sub_stages": SUB, "cap_gib": cap, "numbers": {}, "scenes": {}, "start_check": {},
              "check_vs_e084": {}, "check_vs_probe5": {}, "check_vs_probe7": {}, "scene_seconds": {}}
    for s in T.STREAMS:
        cols = sorted(c for sl in group_slices(s) for c in range(sl.start, sl.stop, sl.step))
        assert cols == list(range(len(cols))), s               # every channel in exactly one group
        result["numbers"][s] = {n: sum(c.numbers() for c in Staged(extras[s], n).copies) for n in LEARNERS}

    def features(c: str, base, x_all, q, rows_np, view, device):
        """Probe 5's candidates and their features: M (E084's) or W (scene_near over the sub-stage positions)."""
        if c == "M":
            found = T.find(base, rows_np, "M", K, None)
            if found is None:
                return None, None
            return found, T.candidate_features(x_all, q, found, base.offsets(rows_np, found), device, None)
        found = SM.scene_near(base, rows_np, K, view)
        return found, SM.scene_features(x_all, q, found, SM.scene_offsets(base, rows_np, found, view), device, view,
                                        m_gaps=True)

    @torch.no_grad()
    def stream_pass(extra, head, p: dict, s: str, view, states: dict, acc: dict, check: dict) -> None:
        grids = T.Grids(model, p, s)
        pos_m = Positions(grids.xyz, grids.cum)
        pos_w = SubPositions(grids.xyz, grids.cum, SUB, chunk)
        _, x_all, _ = T._stream_tensors(p, s)
        post = plan[s]
        slices = group_slices(s)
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
                rows_np = idx.cpu().numpy()
                x, q = r["x"], r["q"]
                q0 = q[0]
                n = len(idx)
                comps, ys = T.base_components(model, extra, s, r)
                subs = group_subs(comps, slices)
                a["rows"] += n
                found_m, feats_m = features("M", pos_m, x_all, q0, rows_np, view, x_all.device)
                mem = {"M": head(ys, feats_m, q0)}
                del found_m, feats_m                # one set's candidates at a time (as probe 5)
                found_w, feats_w = features("W", pos_w, x_all, q0, rows_np, view, x_all.device)
                a["rows_W"] += float(found_w["valid"].sum())
                if "bank" in found_w:
                    a["bank_W"] += float(found_w["bank"].mean(1).sum())
                mem["W"] = head(ys, feats_w, q0)
                tops_w = PO.piece_tops(head, ys, feats_w, range(len(slices))) if post is not None else None
                for j, sl in enumerate(slices):
                    a["fm"] += group_bits(x[:, sl], q[:, sl], subs[j], None).double().sum()
                    a["M"] += group_bits(x[:, sl], q[:, sl], subs[j], mem["M"][j]).double().sum()
                    a["W"] += group_bits(x[:, sl], q[:, sl], subs[j], mem["W"][j]).double().sum()
                if post is not None:
                    a["WP"] += posterior_bits(post, slices, x, q, subs, mem["W"], feats_w["values"], tops_w, n,
                                              x.device)
                else:                               # fea: no posterior in E086's plan (WP = W, as probe 5)
                    a["WP"] += sum(group_bits(x[:, sl], q[:, sl], subs[j], mem["W"][j]).double().sum()
                                   for j, sl in enumerate(slices))
                fixed = comps[:-1]
                if s not in check:                  # once per stream and scene: the copies start as FM's fourth
                    m4, s4, l4 = states["Ma1"].at(g).component(ys, slices, x.shape[1])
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
                            tot = tot + group_bits(x[:, gs], q[:, gs], sub, mem[stg.mixture][j]).sum()
                        a[name] += tot.detach().double()
                        loss = tot / n              # in the graph, as probes 7 and 9 divide it
                    if name in POSTERIOR:           # the posterior with this copy, before the piece's step
                        if post is None:
                            a[POSTERIOR[name]] += tot.detach().double()
                        else:
                            asubs = group_subs(fixed + [(m4.detach(), s4.detach(), l4.detach())], slices)
                            a[POSTERIOR[name]] += posterior_bits(post, slices, x, q, asubs, mem["W"], feats_w["values"],
                                                                 tops_w, n, x.device)
                    with torch.enable_grad():       # the stream's pass runs without gradients (12-18 16:50: the
                        st.step(loss)               # first smoke test stepped outside this and stopped)
                    del loss
                del ctx, r, comps, ys, subs, mem, fixed, found_w, feats_w, tops_w
            del built

    t0 = time.time()
    for ply in splits()["dev"][:n_dev]:
        t_scene = time.time()
        sid = scene_id(ply)
        xyz, fea, count = parts_of(ply, device="cpu")
        banks = {s: SM.Bank() for s in T.STREAMS}
        states = {s: {n: Staged(extras[s], n) for n in LEARNERS} for s in T.STREAMS}   # kept over the scene
        for per in states.values():                 # on the CPU outside their stream's pass
            for stg in per.values():
                stg.park("cpu")
        check = {}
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
            rec = {}
            for s in T.STREAMS:
                view = banks[s].view(lower, upper) if len(banks[s]) >= K else None
                for stg in states[s].values():
                    stg.park("cuda")
                acc = {g: {key: torch.zeros((), dtype=torch.float64, device="cuda") for key in KEYS} for g in range(4)}
                stream_pass(extras[s], heads[s], T.stream_view(whole, s), s, view, states[s], acc, check)
                for stg in states[s].values():
                    stg.park("cpu")
                rec[s] = {g: {key: float(v) for key, v in acc[g].items()} for g in acc}
                del view
                torch.cuda.empty_cache()
            rec["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)
            rec["seconds"] = round(time.time() - t1)
            if k < count - 1:
                SM.add_part(banks, whole, world)
            del whole, world
            torch.cuda.empty_cache()
            parts.append(rec)
            tot = {key: sum(rec[s][g][key] for s in T.STREAMS for g in rec[s]) for key in KEYS}

            def gain(new, base):
                return 100 * (1 - tot[new] / tot[base])
            print(f"{sid[:8]} {k}: rows {tot['rows']:.0f}; vs FM: M {gain('M', 'fm'):+.3f}, W {gain('W', 'fm'):+.3f}, "
                  f"WP {gain('WP', 'fm'):+.3f} %; adapted vs its own: Ma1 {gain('Ma1', 'M'):+.3f}, "
                  f"Wa1 {gain('Wa1', 'W'):+.3f}, WPa1 {gain('WPa1', 'WP'):+.3f}, Wa2 {gain('Wa2', 'W'):+.3f}, "
                  f"WPa2 {gain('WPa2', 'WP'):+.3f} %; {rec['seconds']} s; peak {rec['peak_gib']} GiB", flush=True)
        result["scenes"][sid] = parts
        result["start_check"][sid] = check
        result["scene_seconds"][sid] = round(time.time() - t_scene)
        worst = 0.0                                 # FM's and M's bits and rows against E084's evaluation
        for s in T.STREAMS:
            for key, rk in (("fm", "fm"), ("M", "ideal"), ("rows", "rows")):
                v = sum(rec[s][g][key] for rec in parts for g in rec[s])
                worst = max(worst, abs(v - ref[sid][s][rk]) / ref[sid][s][rk])
        result["check_vs_e084"][sid] = worst
        if sid in p5:                               # W and WP against probe 5, per part, stream and stage
            worst5 = 0.0
            for rec, old in zip(parts, p5[sid]):
                for s in T.STREAMS:
                    for g in range(4):
                        for key in ("W", "WP"):
                            was = old[s][g][key]
                            worst5 = max(worst5, abs(rec[s][g][key] - was) / max(abs(was), 1e-30))
            result["check_vs_probe5"][sid] = worst5 if len(parts) == len(p5[sid]) else float("inf")
        if sid in p7:                               # Ma1 = probe 7's Ma_H_0.0001, piece by piece the same steps
            worst7 = 0.0
            for rec, old in zip(parts, p7[sid]):
                for s in T.STREAMS:
                    for g in rec[s]:
                        for n, was in PROBE7.items():
                            ref7 = old[s][str(g)][was]
                            worst7 = max(worst7, abs(rec[s][g][n] - ref7) / max(abs(ref7), 1e-30))
            result["check_vs_probe7"][sid] = worst7 if len(parts) == len(p7[sid]) else float("inf")
        print(f"{sid[:8]} check: FM, M and rows against E084's evaluation {worst:.1e}; W and WP against probe 5 "
              f"{result['check_vs_probe5'].get(sid, float('nan')):.1e}; Ma1 against probe 7 "
              f"{result['check_vs_probe7'].get(sid, float('nan')):.1e}; the copies' start against FM's fourth "
              + ", ".join(f"{s} {v:.1e}" for s, v in check.items()) + f"; {result['scene_seconds'][sid]} s", flush=True)
        json.dump(result, open(out_path, "w"))
        del xyz, fea, banks, states
        torch.cuda.empty_cache()
    result["seconds"] = round(time.time() - t0)
    json.dump(result, open(out_path, "w"))
    print("done", result["seconds"], "s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
