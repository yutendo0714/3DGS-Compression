"""E084 hand probe 6 (descriptive; no reading uses it), 2026-12-18: does the scene's own decoded window hold rows that
FM's representation finds better than 3D proximity does?

Probe 4 retrieved rows of other scenes by FM's representation y (kNN-LM's datastore) and mixed them into FM with a
fixed kernel; it lost a little, but it had no control: the same reader on the spatial neighbours E084's memory reads.
This probe holds the reader and the pool fixed and changes only how candidates are chosen. For geo rows of stages 1-3
(the rows E084's M reads; dev's first `dev` scenes, every part, as probe 4):

  pool    the part's rows of the earlier stages (M's pool); "+bank": also every row of the scene's earlier parts
  S16     the 16 nearest in 3D (M's first 16 candidates)
  Y16     the 16 nearest by the cosine of FM's representation (y projected to 64 principal directions, fitted once
          on training scenes' rows: the decoder holds the same projection)
  U16     S16's first 8 and Y16's first 8
  YB16    Y16 over the pool +bank
  reader  (1 - lam) P_FM + lam sum_k w_k K(x; v_k, h q) per channel, K the normal mass of x's bin around the
          candidate's value v_k with width h steps; w the softmax of the cosines / 0.05 ("c"), or uniform ("u", S16
          only); lam 0.05 / 0.1 / 0.2 / 0.4, h 0.5 / 1 (probe 4's reader and grid).

Per stage: rows; FM's and M's bits (E084's head; equal to probe 4's on the same rows); each source's reader bits on
the grid; rows with a candidate whose 8 symbols are all within one step of the row's ("near copy"); channels whose
best candidate equals the row's symbol; the share of Y16's candidates that are among M's 64 spatial candidates.

Usage (CWD third_party/COSA-GS, PYTHONPATH as gsclab.launch):
    python e084_context_probe.py cap_gb out.json run_dir basis_scenes basis_keep dev_scenes [probe4.json] arm=M seed=0 steps=20000
"""
import json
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
CHUNK_POOL = 65_536
READERS = ("S16c", "S16u", "Y16c", "U16c", "YB16c")


def main() -> int:
    cap, out_path, run = float(sys.argv[1]), sys.argv[2], sys.argv[3]
    n_basis, basis_keep, n_dev = int(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6])
    rest = sys.argv[7:]
    ref_path = rest.pop(0) if rest and rest[0].endswith(".json") else None
    overrides = rest
    card = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    torch.cuda.set_per_process_memory_fraction(cap / card)
    from gsclab import fcgs_memory_train as T
    from gsclab.fcgs_memory import _normal_mass, group_bits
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
        """fn(g, idx, r, comps, ys, p, grids) for every piece of geo rows of one part, in coding order (probe 4's)."""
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

    # ---------------------------------------------------------------- 1. the projection (training scenes only)
    keys = []
    gen = torch.Generator().manual_seed(84_006)
    for ply in sp["train"][:n_basis]:
        xyz, fea, _ = parts_of(ply, device="cpu")

        def take(g, idx, r, comps, ys, p, grids):
            sel = torch.rand(len(idx), generator=gen) < basis_keep
            if sel.any():
                keys.append(ys[0][sel.to(idx.device)].float().cpu())
        rows_of_part(xyz, fea, 0, take)
        print(f"basis: {scene_id(ply)[:12]} {sum(len(k) for k in keys)} rows, {time.time() - t0:.0f} s", flush=True)
    K = torch.cat(keys)
    mean = K.mean(0)
    centred = (K - mean).double()
    evals, evecs = torch.linalg.eigh(centred.T @ centred / len(centred))                 # ascending, float64, CPU
    basis = evecs[:, -DIM:].flip(1).float().contiguous().cuda()
    print(f"basis: {len(K)} keys; directions above 1e-9 of the largest variance: "
          f"{int((evals > evals.max() * 1e-9).sum())} of {len(evals)}; the {DIM} kept hold "
          f"{float(evals[-DIM:].sum() / evals.sum()):.4f} of the variance", flush=True)
    mean = mean.cuda()
    del K, centred, keys

    def project(y):
        return torch.nn.functional.normalize((y.float() - mean) @ basis, dim=1).half()

    def nearest(qn, pool):
        """[n, TOPK] cosines and indices of the rows of `pool` [N, DIM] nearest to qn [n, DIM] (N >= TOPK)."""
        best_s, best_i = None, None
        for a in range(0, len(pool), CHUNK_POOL):
            s = qn @ pool[a: a + CHUNK_POOL].T
            v, i = torch.topk(s, min(TOPK, s.shape[1]), dim=1)
            i = i + a
            if best_s is None:
                best_s, best_i = v, i
            else:
                cs, ci = torch.cat([best_s, v], 1), torch.cat([best_i, i], 1)
                best_s, o = torch.topk(cs, TOPK, dim=1)
                best_i = torch.gather(ci, 1, o)
        return best_s.float(), best_i

    # ---------------------------------------------------------------- 2. dev rows
    grid = [f"{rd}_l{lam}_h{h}" for rd in READERS for lam in LAMS for h in WIDTHS]
    stats = [f"near_{s}" for s in ("S16", "Y16", "YB16")] + [f"chan_{s}" for s in ("S16", "Y16", "YB16")] + \
        ["y16_in_m64", "yb16_bank", "no_memory"]
    names = ["rows", "fm", "M"] + grid + stats
    result = {"run": run, "basis_scenes": n_basis, "basis_keep": basis_keep, "readers": list(READERS),
              "lams": list(LAMS), "widths": list(WIDTHS), "scenes": {}}
    for ply in sp["dev"][:n_dev]:
        xyz, fea, count = parts_of(ply, device="cpu")
        sid = scene_id(ply)
        parts = []
        bank_keys, bank_steps = [], []                         # earlier parts: projected keys, symbols in steps
        for part in range(count):
            acc = {g: {k: torch.zeros((), dtype=torch.float64, device="cuda") for k in names} for g in range(1, 4)}
            hold = {}
            bank_k = torch.cat(bank_keys) if bank_keys else None                  # earlier parts, once per part
            bank_s = torch.cat(bank_steps) if bank_steps else None

            def measure(g, idx, r, comps, ys, p, grids):
                if "pos" not in hold:
                    hold["pos"] = T.Positions(grids.xyz, grids.cum)
                    hold["keys"] = torch.zeros(grids.n, DIM, dtype=torch.half, device="cuda")
                    hold["steps"] = torch.zeros(grids.n, 8, device="cuda")
                x, q = r["x"], r["q"]
                steps = torch.round(x / q)
                qn = project(ys[0])
                hold["keys"][idx], hold["steps"][idx] = qn, steps                  # this row joins the pool after
                if g == 0:
                    return
                pos = hold["pos"]
                rows_np = idx.cpu().numpy()
                _, x_all, _ = T._stream_tensors(p, "geo")
                found = T.find(pos, rows_np, "M", cfg["candidates"], None)
                feats = T.candidate_features(x_all, q[0], found, pos.offsets(rows_np, found), x_all.device, None)
                mem = head(ys, feats, q[0])
                a = acc[g]
                a["rows"] += len(idx)
                a["fm"] += group_bits(x, q, comps, None).double().sum()
                a["M"] += group_bits(x, q, comps, mem[0]).double().sum()
                # candidates: indices into this part's rows (spatial, within-part y) or into the bank
                valid = torch.as_tensor(found["valid"], device="cuda")                # rows with M's candidates
                a["no_memory"] += (~valid).double().sum()
                si = torch.as_tensor(found["i"][:, :TOPK], device="cuda").clamp_min(0)  # [n, 16] nearest first
                lo = grids.cum[g]
                yc, yi = nearest(qn, hold["keys"][:lo])                               # the part's earlier stages
                sources = {}
                s_steps = hold["steps"][si]                                           # [n, 16, 8]
                s_cos = (qn[:, None, :].float() * hold["keys"][si].float()).sum(-1)    # [n, 16]
                sources["S16"] = (s_steps, s_cos)
                sources["Y16"] = (hold["steps"][yi], yc)
                sources["U16"] = (torch.cat([s_steps[:, :8], hold["steps"][yi[:, :8]]], 1),
                                  torch.cat([s_cos[:, :8], yc[:, :8]], 1))
                if bank_k is not None:
                    bc, bi = nearest(qn, bank_k)                                      # earlier parts, merged
                    cs, o = torch.topk(torch.cat([bc, yc], 1), TOPK, dim=1)
                    from_bank = torch.gather(torch.cat([torch.ones_like(bi, dtype=torch.bool),
                                                        torch.zeros_like(yi, dtype=torch.bool)], 1), 1, o)
                    ci = torch.gather(torch.cat([bi, yi], 1), 1, o)
                    steps_b = torch.where(from_bank[..., None], bank_s[ci.clamp_max(len(bank_s) - 1)],
                                          hold["steps"][ci.clamp_max(grids.n - 1)])
                    sources["YB16"] = (steps_b, cs)
                    a["yb16_bank"] += from_bank.double().mean(1).sum()
                else:
                    sources["YB16"] = sources["Y16"]
                m64 = torch.as_tensor(found["i"], device="cuda")                      # [n, 64]
                a["y16_in_m64"] += (yi[:, :, None] == m64[:, None, :]).any(-1).double().mean(1).sum()
                for name in ("S16", "Y16", "YB16"):
                    v = sources[name][0]
                    ok = valid if name == "S16" else torch.ones_like(valid)
                    a[f"near_{name}"] += (((v - steps[:, None, :]).abs() <= 1).all(-1).any(1) & ok).double().sum()
                    a[f"chan_{name}"] += ((v == steps[:, None, :]).any(1).double().mean(1) * ok).sum()
                L = torch.stack([c[2] for c in comps], -1)
                mass = torch.stack([_normal_mass(x, m, s, q) for m, s, _ in comps], -1)
                p_fm = (torch.softmax(L, -1) * mass).sum(-1).double()                 # [n, 8]
                for rd in READERS:
                    v, cos = sources[rd[:-1]]
                    w = (torch.softmax(cos / TEMP, 1) if rd.endswith("c")
                         else torch.full_like(cos, 1.0 / cos.shape[1])).double()
                    if rd.startswith(("S16", "U16")):                                 # no spatial candidates: FM
                        w = w * valid[:, None].double()
                    for h in WIDTHS:
                        kern = _normal_mass(x[..., None], (v * q[:, None, :]).transpose(1, 2), h * q[..., None],
                                            q[..., None]).double()                    # [n, 8, k]
                        mix = (kern * w[:, None, :]).sum(-1)
                        for lam in LAMS:
                            pr = (1 - lam) * p_fm + lam * mix
                            a[f"{rd}_l{lam}_h{h}"] += (-torch.log2(pr.clamp_min(1e-9))).sum()
            rows_of_part(xyz, fea, part, measure)
            rec = {g: {k: v.item() for k, v in acc[g].items()} for g in acc}
            parts.append(rec)
            bank_keys.append(hold["keys"])
            bank_steps.append(hold["steps"])
            tot = {k: sum(rec[g][k] for g in rec) for k in names}
            best = {rd: min((k for k in grid if k.startswith(rd + "_")), key=lambda k: tot[k]) for rd in READERS}
            print(f"{sid[:8]} {part}: rows {tot['rows']:.0f}; vs FM: M {100 * (1 - tot['M'] / tot['fm']):.3f} %, "
                  + ", ".join(f"{rd} {100 * (1 - tot[best[rd]] / tot['fm']):+.3f} % ({best[rd][len(rd) + 1:]})"
                              for rd in READERS)
                  + f"; near copy S16 {tot['near_S16'] / tot['rows']:.4f} Y16 {tot['near_Y16'] / tot['rows']:.4f} "
                  f"YB16 {tot['near_YB16'] / tot['rows']:.4f}; Y16 in M's 64 {tot['y16_in_m64'] / tot['rows']:.3f}; "
                  f"{time.time() - t0:.0f} s; peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
            del hold
        result["scenes"][sid] = parts
        json.dump(result, open(out_path, "w"))
    if ref_path:                                    # FM's and M's bits against probe 4's on the same rows
        ref = json.load(open(ref_path))["scenes"]
        worst = 0.0
        for sid, parts in result["scenes"].items():
            for k, rec in enumerate(parts):
                for g, v in rec.items():
                    for key in ("fm", "M", "rows"):
                        b = ref[sid][k][str(g)][key]
                        worst = max(worst, abs(v[key] - b) / b)
        result["check_vs_probe4"] = worst
        print(f"check: FM, M and rows against probe 4: worst relative difference {worst:.1e}", flush=True)
    result["seconds"] = round(time.time() - t0)
    json.dump(result, open(out_path, "w"))
    print("done", result["seconds"], "s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
