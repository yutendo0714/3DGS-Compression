"""The single-file codec's first GPU check (gsclab.fcgs_codec; not an experiment, no criterion): F0, E069's FM
(lambda 4e-4, seed 0, 80k) and E084's M (phase 1, seed 0, 40k) on the first 30,000 Gaussians of the first dev
scene's first part; E085's S and E087's W (their trial checkpoints, 300 steps: any head checks the codec) on the
first 30,000 Gaussians of each of the scene's first 2 parts (part 1's candidates include part 0's decoded rows);
E086's P (M's head, E086's posterior) on the first part, and E087's WP (W's trial head, its run's posterior) on 2.
Each arm: encode to one file in a new process, decode that file in another new process, compare
every digest (the encoder's copy of the decoder's state: "all_equal"; FCGS's own symbols from prepare:
"fcgs_equal"); the file's bytes and ledger; the main streams' bytes against their ideal bits on the same prepared
rows (fcgs_dict.stream_bits; for M fcgs_memory_train.stream_bits, which also gives FM's bits of the same rows); times
and peaks. One CUDA process at a time, each with its allocator capped at CAP_GIB (GSCLAB_GPU_FRACTION).

usage: codec_roundtrip_probe.py <out.json> <work dir>
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path("/workspace/3DGS-Compression")
sys.path.insert(0, str(ROOT / "src"))

from gsclab import fcgs_codec as C          # noqa: E402

ROWS = 30_000
LAM = 0.0004
CAP_GIB = 1.8
TOTAL_MIB = 24463                           # the GPU's memory (nvidia-smi, 2026-12-19): no CUDA in this process yet
FRACTION = CAP_GIB * 1024 / TOTAL_MIB
FM_CKPT = ROOT / "outputs/E069/lmb0.0004/FM_seed0_80k/checkpoint.pt"
M_CKPT = ROOT / "outputs/E084/phase1/lmb0.0004/M_seed0_40k/checkpoint.pt"
W_CKPT = ROOT / "outputs/E087/_trial/W/checkpoint.pt"
ARMS = {                                        # label -> (arm, lambda, checkpoint, parts, chunk_fea)
    "F0": ("F0", LAM, None, 1, None),
    "FM": ("FM", LAM, FM_CKPT, 1, None),
    "E084:M": ("E084:M", None, M_CKPT, 1, None),
    "E086:P": ("E086:P", None, M_CKPT, 1, None),
    "E085:S": ("E085:S", None, ROOT / "outputs/E085/_trial/S/checkpoint.pt", 2, None),
    "E087:W": ("E087:W", None, W_CKPT, 2, None),
    "E087:WP": ("E087:WP", None, W_CKPT, 2, None),
    "F0/fea65536": ("F0", LAM, None, 1, 65536),           # fea's sub-streams of 65,536 symbols: bytes and times
    "E084:M/fea65536": ("E084:M", None, M_CKPT, 1, 65536)}


def run(args: list) -> tuple:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "GSCLAB_GPU_FRACTION": f"{FRACTION:.6f}",
           "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
    t = time.time()
    r = subprocess.run([sys.executable, "-m", "gsclab.fcgs_codec", *args], env=env, capture_output=True, text=True)
    return r, round(time.time() - t, 1)


def ideal(arm: str, lam, ckpt, ply) -> tuple:
    """(ideal bits per main stream of the arm's mixture, FM's bits of the same rows or None) on the rows coded."""
    from gsclab import fcgs_dict as D
    from gsclab import fcgs_memory_train as MT
    from gsclab.fcgs_entropy import prepare

    a = C.load_arm(arm, lam, str(ckpt) if ckpt else None)
    xyz, fea = C.scene_parts(ply, ROWS)[0]
    p = prepare(a.model, xyz.cuda(), fea.cuda())
    if isinstance(a, C.MemoryArm) and any(v is not None for v in a.plan.values()):
        from gsclab import fcgs_posterior as PO

        whole = MT.parked(p)
        bits = {s: PO.stream_bits(MT, a.model, a.extras[s], a.heads[s], MT.stream_view(whole, s), s, a.cfg,
                                  C.part_key(0), a.plan[s], None, False) for s in C.STREAMS}
        out = ({s: b["ideal"] for s, b in bits.items()}, {s: b["fm"] for s, b in bits.items()})
    elif isinstance(a, C.MemoryArm):
        whole = MT.parked(p)
        bits = {s: MT.stream_bits(a.model, a.extras[s], a.heads[s], MT.stream_view(whole, s), s, a.arm, a.cfg,
                                  C.part_key(0), False) for s in C.STREAMS}
        out = ({s: b["ideal"] for s, b in bits.items()}, {s: b["fm"] for s, b in bits.items()})
    else:
        out = ({s: D.stream_bits(a.model, p, s, a.extras.get(s))["ideal"] for s in C.STREAMS}, None)
    del a, p
    torch.cuda.empty_cache()
    return out


def main(out: Path, work: Path) -> int:
    from gsclab import fcgs_train as FT

    work.mkdir(parents=True, exist_ok=True)
    ply = FT.splits()["dev"][0]
    res = {"ply": str(ply), "rows": ROWS, "cap_gib": CAP_GIB, "arms": {}}
    for label, (arm, lam, ckpt, parts, chunk_fea) in ARMS.items():
        name = label.replace(":", "_").replace("/", "_")
        binf, decf = work / f"{name}.bin", work / f"{name}.dec.pt"
        args = ["encode", str(ply), str(binf), "--arm", arm, "--parts", str(parts), "--rows", str(ROWS)]
        args += (["--lam", str(lam)] if lam else []) + (["--checkpoint", str(ckpt)] if ckpt else [])
        args += ["--chunk-fea", str(chunk_fea)] if chunk_fea else []
        r, secs = run(args)
        row = {"encode_rc": r.returncode, "encode_process_seconds": secs}
        if r.returncode != 0:
            row["encode_stderr"] = r.stderr[-4000:]
        else:
            info = json.loads(Path(str(binf) + ".json").read_text())
            row.update(bytes=info["bytes"], ledger=info["ledger"], piece=info["piece"], encode_peak_gib=info["peak_gib"],
                       encode_steps=info["seconds"])
            r, secs = run(["decode", str(binf), str(decf)] + (["--checkpoint", str(ckpt)] if ckpt else []))
            row.update(decode_rc=r.returncode, decode_process_seconds=secs)
            if r.returncode != 0:
                row["decode_stderr"] = r.stderr[-4000:]
            else:
                chk = C.check(binf, decf)
                row.update(all_equal=chk["all_equal"], fcgs_equal=chk["fcgs_equal"],
                           per_part_decoder=chk["per_part_decoder"], per_part_fcgs=chk["per_part_fcgs"])
                dec = json.loads(Path(str(decf) + ".json").read_text())
                row.update(decode_peak_gib=dec["peak_gib"], decode_steps=dec["seconds"])
        res["arms"][label] = row
        print(label, json.dumps({k: row.get(k) for k in ("all_equal", "fcgs_equal", "bytes", "encode_rc", "decode_rc",
                                                       "encode_peak_gib", "decode_peak_gib")}), flush=True)
        out.write_text(json.dumps(res, indent=1))
    # ideal bits of the same rows, in this process (after the coding processes): coded / ideal per main stream
    torch.cuda.set_per_process_memory_fraction(FRACTION)
    for label, (arm, lam, ckpt, parts, chunk_fea) in ARMS.items():
        row = res["arms"][label]
        if "bytes" not in row or parts > 1:          # the scene arms: the round trip only
            continue
        try:
            row["ideal_bits"], row["fm_bits"] = ideal(arm, lam, ckpt, ply)
            row["coded_over_ideal"] = {s: 8 * row["ledger"][s] / row["ideal_bits"][s] for s in C.STREAMS}
        except Exception as e:                       # the check above is the point; the ratio is descriptive
            row["ideal_error"] = repr(e)[-2000:]
        print(label, "coded/ideal", json.dumps(row.get("coded_over_ideal")), flush=True)
        out.write_text(json.dumps(res, indent=1))
    ok = all(a.get("all_equal") and a.get("fcgs_equal") for a in res["arms"].values())
    print("all arms equal:", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
