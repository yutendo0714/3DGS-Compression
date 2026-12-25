"""E083 hand probe 1 (descriptive; E083's readings are unchanged), 2026-12-19: the classical counterpart's forms on
E083's rows and fit. G-PCC predicts an attribute from already coded neighbours as one value (a distance-weighted
average, or one chosen neighbour) and codes the residual; E083's G keeps the 16 nearest neighbours' symbols apart, as
16 kernels of a mixture. Same rows, FM masses and 16 nearest earlier-stage rows in 3D (E083's cache), the same two
folds (dev's first 10 scenes / last 10) and E082's fit (Adam on the summed bits, 300 steps, lr 0.05: per channel the
memory's share alpha and the kernel width h, and the distance weights' temperature):
  G    E083's form again (16 kernels at the neighbours' symbols, weights softmax(-d / (e^theta dbar))), compared with
       E083's report (held-out bits per scene and stream);
  GA   one kernel at the distance-weighted average of the same 16 symbols (the same weights; theta fitted);
  G1   one kernel at the nearest row's symbols (no weights).
Rows without a memory keep FM's bits in every form. Measured per dev scene, stream and stage: FM's bits and each
form's bits on the fold it was not fitted on.

2026-12-25, after two runs out of memory (three copies of a group on the card; then one kept alive by a loop variable):
the three forms share one copy of the group's rows, each group runs in its own function, and a finished group is kept in
<out>.groups/ (a rerun goes on from there). Rows per chunk of the fit: 2x E083's for G, 4x for GA, 16x for G1 (one
kernel instead of 16): the sums are the same up to rounding; G is checked against E083's report as before.

Usage (CWD anywhere; PYTHONPATH src): python e083_gpcc_forms_probe.py cap_gb out.json [cpu <scenes> <steps>]
(the last three: a test of the flow on the CPU, without the check against E083's report)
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
FORMS = ("G", "GA", "G1")


def main() -> int:
    cap, out_path = float(sys.argv[1]), sys.argv[2]
    test = sys.argv[3] == "cpu" if len(sys.argv) > 3 else False
    if not test:
        card = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        torch.cuda.set_per_process_memory_fraction(cap / card)
    from gsclab.fcgs_dict import STREAMS, channel_groups
    from gsclab.fcgs_train import scene_id
    from gsclab.probes import fcgs_memory_locality as E83
    from gsclab.probes.fcgs_knn_room import LR, STEPS, base_bits, mixed_bits
    from gsclab.probes.fcgs_self_memory_room import SelfGroup, dev_scenes, fit_group, stage_sums

    class AvgGroup(SelfGroup):
        """GA: one kernel at the weighted average of the 16 neighbours' symbols (the form's distance weights)."""

        def bits(self, rows, form, a, eta, theta, dbar):
            v = self.v[rows]
            w = torch.softmax(-self.dist["S"][rows] / (torch.exp(theta) * dbar), -1)
            avg = (w[:, :, None] * v).sum(1, keepdim=True)
            ones = torch.ones(len(rows), 1, device=v.device)
            b = mixed_bits(self.x[rows], self.q, self.p_fm[rows], self.c_fm[rows], avg, ones, torch.sigmoid(a),
                           torch.exp(eta) * self.q)
            return torch.where(self.has[rows, None], b, base_bits(self.p_fm[rows], self.c_fm[rows]))

    class NearestGroup(SelfGroup):
        """G1: one kernel at the nearest neighbour's symbols."""

        def bits(self, rows, form, a, eta, theta, dbar):
            v = self.v[rows, 0][:, None]
            ones = torch.ones(len(rows), 1, device=v.device)
            b = mixed_bits(self.x[rows], self.q, self.p_fm[rows], self.c_fm[rows], v, ones, torch.sigmoid(a),
                           torch.exp(eta) * self.q)
            return torch.where(self.has[rows, None], b, base_bits(self.p_fm[rows], self.c_fm[rows]))

    device = "cpu" if test else "cuda"
    steps = int(sys.argv[5]) if test else STEPS
    cache = E83.CACHE
    dev_ids = [scene_id(p)[:12] for p in dev_scenes(20)][: int(sys.argv[4]) if test else 20]
    half = len(dev_ids) // 2
    folds = [list(range(half)), list(range(half, len(dev_ids)))]
    e083 = json.load(open("/workspace/3DGS-Compression/outputs/E083/memory_locality.json"))
    result = {"forms": list(FORMS), "steps": steps, "lr": LR, "folds": folds, "cap_gib": cap, "streams": {},
              "check_vs_e083": {}, "order_check": {}}
    kept = Path(out_path + ".groups")
    kept.mkdir(exist_ok=True)
    t0 = time.time()

    def run_group(s: str, j: int, cols: list, base: list) -> dict:
        """One channel group: FM's bits and each form's held-out bits per scene and stage, the fits, the order check."""
        counts = [b["x"].shape[0] for b in base]
        n = len(counts)
        scene_of = torch.repeat_interleave(torch.arange(n), torch.tensor(counts)).to(device)
        fold_rows = [torch.cat([torch.arange(sum(counts[:i]), sum(counts[:i + 1])) for i in f]).to(device) for f in folds]
        shared = SelfGroup(E83.form_dev(cache, dev_ids, s, j, "G", base), j, cols, "S", device)
        d = shared.dist["S"]
        out = {"order": float((d[:, :-1] - d[:, 1:]).clamp_min(0).max()), "held_out": {}, "fits": {},     # nearest first
               "base": stage_sums(shared, torch.arange(sum(counts), device=device), scene_of, n, None, None).tolist()}
        for form, cls, wider in (("G", SelfGroup, 2), ("GA", AvgGroup, 4), ("G1", NearestGroup, 16)):
            g = cls.__new__(cls)
            g.__dict__.update(shared.__dict__)                     # the same tensors: one copy on the card (1.75 GiB)
            g.chunk = shared.chunk * wider
            if form == "G1":
                g.form = "G1"                                      # fit_group: no temperature (G1 has no weights)
            held_out = torch.zeros(n, 4, dtype=torch.float64)
            for k in range(2):
                t1 = time.time()
                fitted = fit_group(g, fold_rows[k], steps, LR)
                held = stage_sums(g, fold_rows[1 - k], scene_of, n, "S", fitted).cpu()
                held_out[folds[1 - k]] = held[folds[1 - k]]
                alpha = torch.sigmoid(fitted["a"])
                out["fits"][f"{form}/fold{k}/group{j}"] = {
                    "curve": fitted["curve"], "alpha_mean": alpha.mean().item(),
                    "h_over_q_median": torch.exp(fitted["eta"]).median().item(),
                    "tau_over_dbar": torch.exp(fitted["theta"]).item(), "seconds": round(time.time() - t1, 1)}
                print(f"[E083 probe 1] {s} group {j} {form} fold {k}: {time.time() - t1:.1f} s", flush=True)
            out["held_out"][form] = held_out.tolist()
        if not test:
            out["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        return out

    for s in STREAMS:
        base = [torch.load(E83.file_of(cache, sid, s), weights_only=False) for sid in dev_ids]
        st = {"scenes": {sid: {"base_by_stage": [0.0] * 4, "held_out_by_stage": {f: [0.0] * 4 for f in FORMS}}
                         for sid in dev_ids}, "fits": {}}
        worst_order = 0.0
        for j, cols in enumerate(channel_groups(s)):
            f = kept / f"{s}_{j}.json"
            if not f.exists():
                g = run_group(s, j, cols, base)
                gc.collect()
                if not test:
                    torch.cuda.empty_cache()
                    print(f"[E083 probe 1] {s} group {j} done: peak {g['peak_gib']} GiB, "
                          f"{torch.cuda.memory_allocated() / 2 ** 30:.2f} GiB left on the card", flush=True)
                tmp = f.with_suffix(".tmp")
                tmp.write_text(json.dumps(g))
                tmp.replace(f)
            g = json.loads(f.read_text())
            worst_order = max(worst_order, g["order"])
            st["fits"].update(g["fits"])
            for i, sid in enumerate(dev_ids):
                for t in range(4):
                    st["scenes"][sid]["base_by_stage"][t] += g["base"][i][t]
                    for form in FORMS:
                        st["scenes"][sid]["held_out_by_stage"][form][t] += g["held_out"][form][i][t]
        result["order_check"][s] = worst_order
        worst = 0.0                                          # FM and G against E083's report, per scene
        for sid in dev_ids:
            was = e083["scenes"][sid]["streams"][s]
            worst = max(worst, abs(sum(st["scenes"][sid]["base_by_stage"]) - was["base_bits"]) / was["base_bits"],
                        abs(sum(st["scenes"][sid]["held_out_by_stage"]["G"]) - was["held_out"]["G"])
                        / was["held_out"]["G"])
        result["check_vs_e083"][s] = worst
        result["streams"][s] = st
        json.dump(result, open(out_path, "w"))
        print(f"[E083 probe 1] {s} done; G against E083's report {worst:.1e}; distances nearest first "
              f"(largest inversion {worst_order:.1e}); {time.time() - t0:.0f} s", flush=True)
    result["seconds"] = round(time.time() - t0)
    json.dump(result, open(out_path, "w"))

    def total(sid, key, form=None):
        return sum(sum(result["streams"][s]["scenes"][sid][key] if form is None else
                       result["streams"][s]["scenes"][sid][key][form]) for s in STREAMS)

    def ms(v):
        m = sum(v) / len(v)
        se = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v))
        return m, se, sum(x > 0 for x in v)

    for form in FORMS:
        v = [100 * (1 - total(sid, "held_out_by_stage", form) / total(sid, "base_by_stage")) for sid in dev_ids]
        print(f"{form} vs FM: {ms(v)[0]:+.3f} ± {ms(v)[1]:.3f} % ({ms(v)[2]}/{len(v)})", flush=True)
    for other in ("GA", "G1"):
        v = [100 * (total(sid, "held_out_by_stage", other) - total(sid, "held_out_by_stage", "G"))
             / total(sid, "base_by_stage") for sid in dev_ids]
        print(f"G - {other}: {ms(v)[0]:+.3f} ± {ms(v)[1]:.3f} points of FM ({ms(v)[2]}/{len(v)})", flush=True)
    print("done", result["seconds"], "s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
