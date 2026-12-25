"""E083 hand probe 2 (descriptive; E083's readings are unchanged), 2026-12-25: is it the separate kernels, or only the
row's own width? Probe 1 (e083_gpcc_forms_probe.py): on E083's rows, 16 kernels at the nearest decoded rows' symbols (G)
save 1.194 % of FM's bits, one kernel at their distance-weighted average (GA) 0.827 %. But GA has one width per channel
for every row, while G widens by itself where the neighbours disagree. This adds, on the same rows, folds and fit
(E082's: Adam on the summed bits, 300 steps, lr 0.05):
  GS   one kernel at the same weighted average, its variance h^2 + kappa s^2: s^2 the weighted variance of the 16
       symbols around that average (per row and channel), kappa fitted per channel (kappa = 0: GA; kappa = 1: the single
       Gaussian with the mean and variance of G's mixture).
Rows without a memory keep FM's bits. Per dev scene, stream and stage: FM's bits and GS's on the fold it was not fitted
on; G's and GA's come from probe 1's file. Reading and checks: E083's note, 2026-12-25, before this probe runs.

Usage (PYTHONPATH src): python e083_spread_probe.py cap_gb probe1.json out.json [cpu <scenes> <steps>]
"""
import gc
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, "/workspace/3DGS-Compression/src")
torch.set_num_threads(2)


def spread_group(base):
    """GS on `base`'s tensors (gsclab.probes.fcgs_self_memory_room.SelfGroup)."""
    from gsclab.probes.fcgs_knn_room import base_bits, mixed_bits
    from gsclab.probes.fcgs_self_memory_room import SelfGroup

    class SpreadGroup(SelfGroup):
        log_kappa = None                                     # [C], set by the fit

        def bits(self, rows, form, a, eta, theta, dbar):
            v = self.v[rows]
            w = torch.softmax(-self.dist["S"][rows] / (torch.exp(theta) * dbar), -1)[:, :, None]
            avg = (w * v).sum(1, keepdim=True)
            var = (w * (v - avg) ** 2).sum(1, keepdim=True)
            h = torch.sqrt((torch.exp(eta) * self.q) ** 2 + torch.exp(self.log_kappa) * var)      # [n, 1, C]
            ones = torch.ones(len(rows), 1, device=v.device)
            b = mixed_bits(self.x[rows], self.q, self.p_fm[rows], self.c_fm[rows], avg, ones, torch.sigmoid(a), h)
            return torch.where(self.has[rows, None], b, base_bits(self.p_fm[rows], self.c_fm[rows]))

    g = SpreadGroup.__new__(SpreadGroup)
    g.__dict__.update(base.__dict__)
    return g


def fit(g, rows, steps: int, lr: float) -> dict:
    """gsclab.probes.fcgs_self_memory_room.fit_group with log kappa as one more parameter per channel (from 0)."""
    from gsclab.probes.fcgs_knn_room import A_START

    device = g.x.device
    rows = rows[g.has[rows]]
    c = len(g.cols)
    a = torch.full((c,), A_START, device=device, requires_grad=True)
    eta = torch.zeros(c, device=device, requires_grad=True)
    theta = torch.zeros((), device=device, requires_grad=True)
    g.log_kappa = torch.zeros(c, device=device, requires_grad=True)
    dbar = g.dist["S"][rows, 0].median().clamp_min(1e-12)
    optimiser = torch.optim.Adam([a, eta, theta, g.log_kappa], lr=lr)
    n_symbols, curve = max(1, len(rows) * c), []
    for step in range(steps):
        optimiser.zero_grad(set_to_none=True)
        total = torch.zeros((), dtype=torch.float64, device=device)
        for i in range(0, len(rows), g.chunk):
            b = g.bits(rows[i: i + g.chunk], g.form, a, eta, theta, dbar).sum() / n_symbols
            b.backward()
            total += b.detach().double()
        optimiser.step()
        if step % 50 == 0 or step == steps - 1:
            curve.append(round(total.item(), 6))
    g.log_kappa = g.log_kappa.detach()
    return {"a": a.detach(), "eta": eta.detach(), "theta": theta.detach(), "dbar": dbar, "curve": curve}


def main() -> int:
    cap, probe1, out_path = float(sys.argv[1]), json.load(open(sys.argv[2])), sys.argv[3]
    test = len(sys.argv) > 4 and sys.argv[4] == "cpu"
    if not test:
        torch.cuda.set_per_process_memory_fraction(cap / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
    from gsclab.fcgs_dict import STREAMS, channel_groups
    from gsclab.fcgs_train import scene_id
    from gsclab.probes import fcgs_memory_locality as E83
    from gsclab.probes.fcgs_knn_room import LR, STEPS
    from gsclab.probes.fcgs_self_memory_room import SelfGroup, dev_scenes, stage_sums

    device, steps, cache = "cpu" if test else "cuda", int(sys.argv[6]) if test else STEPS, E83.CACHE
    ids = [scene_id(p)[:12] for p in dev_scenes(20)][: int(sys.argv[5]) if test else 20]
    assert test or ids == list(probe1["streams"]["fea"]["scenes"])
    half = len(ids) // 2
    folds = [list(range(half)), list(range(half, len(ids)))]
    kept = Path(out_path + ".groups")
    kept.mkdir(exist_ok=True)
    t0 = time.time()

    def run_group(s: str, j: int, cols: list, base: list) -> dict:
        counts = [b["x"].shape[0] for b in base]
        n = len(counts)
        scene_of = torch.repeat_interleave(torch.arange(n), torch.tensor(counts)).to(device)
        fold_rows = [torch.cat([torch.arange(sum(counts[:i]), sum(counts[:i + 1])) for i in f]).to(device) for f in folds]
        shared = SelfGroup(E83.form_dev(cache, ids, s, j, "G", base), j, cols, "S", device)
        out = {"fits": {}, "base": stage_sums(shared, torch.arange(sum(counts), device=device), scene_of, n, None,
                                              None).tolist()}
        g = spread_group(shared)
        g.chunk = shared.chunk * 2
        held_out = torch.zeros(n, 4, dtype=torch.float64)
        for k in range(2):
            t1 = time.time()
            f = fit(g, fold_rows[k], steps, LR)
            held = stage_sums(g, fold_rows[1 - k], scene_of, n, "S", f).cpu()
            held_out[folds[1 - k]] = held[folds[1 - k]]
            kappa = torch.exp(g.log_kappa)
            out["fits"][f"GS/fold{k}/group{j}"] = {
                "curve": f["curve"], "alpha_mean": torch.sigmoid(f["a"]).mean().item(),
                "h_over_q_median": torch.exp(f["eta"]).median().item(), "tau_over_dbar": torch.exp(f["theta"]).item(),
                "kappa_median": kappa.median().item(), "kappa_min": kappa.min().item(), "kappa_max": kappa.max().item(),
                "seconds": round(time.time() - t1, 1)}
            print(f"[E083 probe 2] {s} group {j} GS fold {k}: {time.time() - t1:.1f} s, kappa median "
                  f"{kappa.median().item():.3f}", flush=True)
        out["held_out"] = held_out.tolist()
        if not test:
            out["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        return out

    result = {"steps": steps, "lr": LR, "streams": {}, "fits": {}, "check_fm_vs_probe1": 0.0}
    for s in STREAMS:
        base = [torch.load(E83.file_of(cache, sid, s), weights_only=False) for sid in ids]
        st = {sid: {"fm": [0.0] * 4, "GS": [0.0] * 4} for sid in ids}
        for j, cols in enumerate(channel_groups(s)):
            f = kept / f"{s}_{j}.json"
            if not f.exists():
                r = run_group(s, j, cols, base)
                gc.collect()
                if not test:
                    torch.cuda.empty_cache()
                tmp = f.with_suffix(".tmp")
                tmp.write_text(json.dumps(r))
                tmp.replace(f)
            r = json.loads(f.read_text())
            result["fits"].update({f"{s}/{k}": v for k, v in r["fits"].items()})
            for i, sid in enumerate(ids):
                for t in range(4):
                    st[sid]["fm"][t] += r["base"][i][t]
                    st[sid]["GS"][t] += r["held_out"][i][t]
        for sid in ids:
            was = sum(probe1["streams"][s]["scenes"][sid]["base_by_stage"])
            result["check_fm_vs_probe1"] = max(result["check_fm_vs_probe1"], abs(sum(st[sid]["fm"]) - was) / was)
        result["streams"][s] = st
        print(f"[E083 probe 2] {s} done; {time.time() - t0:.0f} s", flush=True)
    result["seconds"] = round(time.time() - t0)
    json.dump(result, open(out_path, "w"))

    def ms(v):
        m = sum(v) / len(v)
        return f"{m:+.3f} ± {math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v)):.3f} ({sum(x > 0 for x in v)}/{len(v)})"

    for name, ss in (("all", STREAMS), *((s, (s,)) for s in STREAMS)):
        fm = {i: sum(sum(result["streams"][s][i]["fm"]) for s in ss) for i in ids}
        b = {"GS": {i: sum(sum(result["streams"][s][i]["GS"]) for s in ss) for i in ids}}
        for form in ("G", "GA", "G1"):
            b[form] = {i: sum(sum(probe1["streams"][s]["scenes"][i]["held_out_by_stage"][form]) for s in ss) for i in ids}
        print(name, "saving vs FM (%):", {f: ms([100 * (1 - b[f][i] / fm[i]) for i in ids]) for f in ("G", "GS", "GA", "G1")},
              "G fewer than GS, points of FM:", ms([100 * (b["GS"][i] - b["G"][i]) / fm[i] for i in ids]),
              "GS fewer than GA:", ms([100 * (b["GA"][i] - b["GS"][i]) / fm[i] for i in ids]), flush=True)
    print("FM against probe 1: largest relative difference", result["check_fm_vs_probe1"], "; done", result["seconds"], "s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
