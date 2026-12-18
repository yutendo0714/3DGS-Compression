"""E084 hand probe 4 (descriptive; no reading uses it), 2026-12-17: is geo's copy structure scene-specific or shared?

E084's memory copies the decoded rows of the same part (spatial neighbours), and E069's learnt dictionary (shared
across scenes) did no better than an MLP. This probe asks, for geo (55 % of FM's bits), whether rows of other scenes
retrieved by FM's representation (a datastore, as kNN-LM retrieves continuations by the context's representation)
are copies of a row as often as its spatial neighbours in its own part are:

  datastore  the training scenes (E069's split; never dev or test): the first part of the first `train` scenes, a
             random `keep` share of each part's geo rows: key = FM's representation y of the row's geo group
             (gsclab.fcgs_memory.extra_with_y; FM frozen, E069's seed 0), value = the row's 8 geo symbols;
  retrieval  keys projected to 64 principal directions (fitted on the datastore), unit length; a row's 16 nearest
             datastore rows by cosine;
  dev rows   every geo row of stages 1-3 of every part of the first `dev` dev scenes (the rows E084's memory reads).

Per stage: rows; rows with an exact copy (all 8 symbols equal) among the 16 retrieved rows, and among the 16 and the
64 nearest earlier-stage rows of the same part (M's candidates); FM's bits; M's bits (E084's head, seed 0); the bits
of FM mixed with the retrieved rows, (1 - lam) P_FM + lam sum_k w_k K(x; v_k, h q) with w the softmax of the cosines
/ 0.05, for lam 0.05 / 0.1 / 0.2 / 0.4 and h 0.5 / 1 (steps): decodable without side information (the datastore is
shared, the key is FM's representation from decoded context), but no part of FCGS.

Usage (CWD third_party/COSA-GS, PYTHONPATH as gsclab.launch):
    python e084_retrieval_probe.py cap_gb out.json run_dir train_scenes dev_scenes keep [ref=earlier.json] arm=M seed=0
        steps=20000

Fixes before any retrieval number was read: (1) 2026-12-17 15:52, the GPU's SVD of the keys did not converge: the
principal directions come from the covariance's eigenvectors (float64, CPU); (2) 2026-12-18 00:39, the full run gave NaN
for every retrieval mixture: the keys were kept in half precision, and a key of some training scene above 65,504 became
inf, so the mean and the covariance were NaN. The keys are now kept in float32; every training scene prints its keys'
largest magnitude and its rows above 65,504 or not finite; rows with a non-finite key are left out of the datastore
(counted), and the run stops if the covariance is not finite. With ref=, FM's and M's bits and the rows are checked
against an earlier run's JSON (the same dev rows).
"""
import json
import math
import sys
import time

import torch

sys.path.insert(0, "/workspace/3DGS-Compression/src")
torch.set_num_threads(2)
LAMS = (0.05, 0.1, 0.2, 0.4)
WIDTHS = (0.5, 1.0)
TOPK = 16
DIM = 64
TEMP = 0.05


def main() -> int:
    cap, out_path, run = float(sys.argv[1]), sys.argv[2], sys.argv[3]
    n_train, n_dev, keep, overrides = int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6]), sys.argv[7:]
    ref_path = next((o[4:] for o in overrides if o.startswith("ref=")), None)
    overrides = [o for o in overrides if not o.startswith("ref=")]
    card = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    torch.cuda.set_per_process_memory_fraction(cap / card)
    from gsclab import fcgs_memory_train as T
    from gsclab.fcgs_memory import _normal_mass, extra_with_y, group_bits
    from gsclab.fcgs_train import parts_of, scene_id, splits

    root = "/workspace/3DGS-Compression"
    cfg = T.load_config(f"{root}/configs/fcgs/e084.yaml", overrides + [f"checkpoint={run}/checkpoint.pt"])
    model, extras, heads = T.trained_heads(cfg)
    extra, head = extras["geo"], heads["geo"]
    chunk = cfg["eval_chunk"]
    sp = splits()
    t0 = time.time()

    @torch.no_grad()
    def rows_of_part(xyz, fea, part, fn):
        """fn(g, idx, r, comps, ys) for every piece of geo rows of one part (each stage's grids built once)."""
        rows = slice(part * T.fb.STEP, (part + 1) * T.fb.STEP)
        whole = T.parked(T.prepare(model, xyz[rows].cuda(), fea[rows].cuda()))
        p = T.stream_view(whole, "geo")
        grids = T.Grids(model, p, "geo")
        for g in range(4):
            lo, hi = grids.cum[g], grids.cum[g + 1]
            if hi <= lo:
                continue
            built = grids.build(g) if g > 0 else None
            for i in range(lo, hi, chunk):
                idx = torch.arange(i, min(i + chunk, hi), device=grids.xyz.device)
                ctx = (grids.read(built, grids.xyz[idx]) if built is not None
                       else grids.xyz.new_zeros(len(idx), 12 * grids.width))
                r = T._rows(p, "geo", grids, idx, torch.cat([ctx, grids.freq[idx]], -1))
                comps, ys = T.base_components(model, extra, "geo", r)
                fn(g, idx, r, comps, ys, p, grids)
            del built
        del p, whole
        torch.cuda.empty_cache()

    # ---------------------------------------------------------------- 1. the datastore
    keys, values = [], []
    gen = torch.Generator().manual_seed(84_004)
    key_stats = {}
    for ply in sp["train"][:n_train]:
        xyz, fea, _ = parts_of(ply, device="cpu")
        st = {"rows": 0, "big": 0, "nonfinite": 0, "max_abs": 0.0}

        def take(g, idx, r, comps, ys, p, grids):
            sel = torch.rand(len(idx), generator=gen) < keep
            if sel.any():
                s = sel.to(idx.device)
                k = ys[0][s].float()
                fin = torch.isfinite(k).all(1)
                st["rows"] += len(k)
                st["nonfinite"] += int((~fin).sum())
                st["big"] += int((k.abs() > 65_504).any(1).sum())
                if fin.any():
                    st["max_abs"] = max(st["max_abs"], float(k[fin].abs().max()))
                keys.append(k.cpu())
                values.append(torch.round(r["x"][s] / r["q"][s]).cpu())       # symbols in steps
        rows_of_part(xyz, fea, 0, take)
        key_stats[scene_id(ply)] = st
        print(f"datastore: {scene_id(ply)[:12]} {sum(len(k) for k in keys)} rows, {time.time() - t0:.0f} s; this "
              f"scene's keys: largest |y| {st['max_abs']:.4g}, rows above 65,504 {st['big']}, not finite "
              f"{st['nonfinite']}", flush=True)
    K = torch.cat(keys)
    V = torch.cat(values)
    fin = torch.isfinite(K).all(1)
    print(f"datastore: rows with a non-finite key left out: {int((~fin).sum())} of {len(K)}", flush=True)
    K, V = K[fin], V[fin].cuda()
    mean = K.mean(0)
    # the principal directions from the covariance's eigenvectors (float64 on the CPU): the GPU's SVD of the sample
    # did not converge on 24 scenes' keys (2026-12-17 15:52; many directions of FM's representation barely vary)
    sample = (K[torch.randperm(len(K), generator=gen)[:100_000]] - mean).double()
    cov = sample.T @ sample / len(sample)
    if not bool(torch.isfinite(cov).all()):
        print("datastore: the keys' covariance is not finite; stop", flush=True)
        return 1
    evals, evecs = torch.linalg.eigh(cov)                                              # ascending
    basis = evecs[:, -DIM:].flip(1).float().contiguous().cuda()                         # [D, DIM]
    live = int((evals > evals.max() * 1e-9).sum())
    share = {n: float(evals[-n:].sum() / evals.sum()) for n in (1, 8, DIM)}
    print(f"datastore: key directions with variance above 1e-9 of the largest: {live} of {len(evals)}; the largest "
          f"1 / 8 / {DIM} hold {share[1]:.4f} / {share[8]:.4f} / {share[DIM]:.6f} of the variance", flush=True)
    mean = mean.cuda()
    store = torch.cat([torch.nn.functional.normalize((K[a: a + 65_536].cuda() - mean) @ basis, dim=1).half()
                       for a in range(0, len(K), 65_536)])                              # [N, DIM]
    del K, sample, cov
    print(f"datastore: {len(store)} rows, key dim {basis.shape[0]} -> {DIM}", flush=True)

    def retrieve(y):
        """[n, TOPK] cosines and indices of the nearest datastore rows of the representations y [n, D]."""
        qn = torch.nn.functional.normalize((y.float() - mean) @ basis, dim=1).half()
        best_s, best_i = None, None
        for a in range(0, len(store), 131_072):
            s = qn @ store[a: a + 131_072].T
            v, i = torch.topk(s, TOPK, dim=1)
            i = i + a
            if best_s is None:
                best_s, best_i = v, i
            else:
                cs, ci = torch.cat([best_s, v], 1), torch.cat([best_i, i], 1)
                best_s, o = torch.topk(cs, TOPK, dim=1)
                best_i = torch.gather(ci, 1, o)
        return best_s.float(), best_i

    # ---------------------------------------------------------------- 2. dev rows
    names = ["rows", "copy_ret", "copy_spatial16", "copy_spatial64", "fm", "M"] + \
        [f"R{lam}_h{h}" for lam in LAMS for h in WIDTHS]
    result = {"run": run, "train": n_train, "keep": keep, "datastore": len(store), "left_out": int((~fin).sum()),
              "key_stats": key_stats, "live_directions": live, "variance_share": share, "scenes": {}}
    for ply in sp["dev"][:n_dev]:
        xyz, fea, count = parts_of(ply, device="cpu")
        sid = scene_id(ply)
        parts = []
        for part in range(count):
            acc = {g: {k: torch.zeros((), dtype=torch.float64, device="cuda") for k in names} for g in range(1, 4)}
            pos_holder = {}

            def measure(g, idx, r, comps, ys, p, grids):
                if g == 0:
                    return
                if "pos" not in pos_holder:
                    pos_holder["pos"] = T.Positions(grids.xyz, grids.cum)
                pos = pos_holder["pos"]
                _, x_all, _ = T._stream_tensors(p, "geo")
                found = T.find(pos, idx.cpu().numpy(), "M", cfg["candidates"], None)
                feats = T.candidate_features(x_all, r["q"][0], found, pos.offsets(idx.cpu().numpy(), found),
                                             x_all.device, None)
                mem = head(ys, feats, r["q"][0])
                x, q = r["x"], r["q"]
                steps = torch.round(x / q)
                a = acc[g]
                a["rows"] += len(idx)
                a["fm"] += group_bits(x, q, comps, None).double().sum()
                a["M"] += group_bits(x, q, comps, mem[0]).double().sum()
                spatial = torch.round(feats["values"] / q[:, None, :])                         # [n, 64, 8]
                eq_sp = (spatial == steps[:, None, :]).all(-1) & feats["valid"][:, None]
                a["copy_spatial64"] += eq_sp.any(1).double().sum()
                a["copy_spatial16"] += eq_sp[:, :16].any(1).double().sum()
                cos, ii = retrieve(ys[0])
                rv = V[ii]                                                                     # [n, 16, 8] steps
                a["copy_ret"] += (rv == steps[:, None, :]).all(-1).any(1).double().sum()
                w = torch.softmax(cos / TEMP, 1).double()                                      # [n, 16]
                L = torch.stack([c[2] for c in comps], -1)
                mass_b = torch.stack([_normal_mass(x, m, s, q) for m, s, _ in comps], -1)
                p_fm = (torch.softmax(L, -1) * mass_b).sum(-1).double()                        # [n, 8]
                for h in WIDTHS:
                    kern = _normal_mass(x[..., None], (rv * q[:, None, :]).transpose(1, 2), h * q[..., None],
                                        q[..., None]).double()                                 # [n, 8, 16]
                    mix = (kern * w[:, None, :]).sum(-1)
                    for lam in LAMS:
                        pr = (1 - lam) * p_fm + lam * mix
                        a[f"R{lam}_h{h}"] += (-torch.log2(pr.clamp_min(1e-9))).sum()
            rows_of_part(xyz, fea, part, measure)
            rec = {g: {k: v.item() for k, v in acc[g].items()} for g in acc}
            parts.append(rec)
            tot = {k: sum(rec[g][k] for g in rec) for k in names}
            best = min((k for k in names if k.startswith("R")), key=lambda k: tot[k])
            print(f"{sid[:8]} {part}: rows {tot['rows']:.0f}; exact copy: retrieved {tot['copy_ret'] / tot['rows']:.4f}, "
                  f"spatial16 {tot['copy_spatial16'] / tot['rows']:.4f}, spatial64 {tot['copy_spatial64'] / tot['rows']:.4f}; "
                  f"vs FM: M {100 * (1 - tot['M'] / tot['fm']):.3f} %, best retrieval {best} "
                  f"{100 * (1 - tot[best] / tot['fm']):.3f} %; {time.time() - t0:.0f} s", flush=True)
        result["scenes"][sid] = parts
        json.dump(result, open(out_path, "w"))
    if ref_path:                                    # FM's and M's bits and the rows against an earlier run
        ref = json.load(open(ref_path))["scenes"]
        worst = 0.0
        for sid, parts in result["scenes"].items():
            for k, rec in enumerate(parts):
                for g, v in rec.items():
                    for key in ("fm", "M", "rows"):
                        b = ref[sid][k][str(g)][key]
                        worst = max(worst, abs(v[key] - b) / b)
        result["check_vs_ref"] = worst
        print(f"check: FM, M and rows against {ref_path}: worst relative difference {worst:.1e}", flush=True)
    result["seconds"] = round(time.time() - t0)
    json.dump(result, open(out_path, "w"))
    print("done", result["seconds"], "s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
