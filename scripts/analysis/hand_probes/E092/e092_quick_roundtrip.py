"""The quick codec (gsclab.fcgs_quick_codec; not an experiment, no criterion) on the first `rows` Gaussians of each of the first `parts` parts of a dev scene: the file is
written in one new process and decoded in another; every digest is compared with the encoder's copy of the decoder's state and with FCGS's own symbols; the same without
captured graphs (`plain`): the same bytes? Times and peaks, and the ledger beside the plain codec's (gsclab.fcgs_combined_codec) of the same rows if `beside` is given.

usage: e092_quick_roundtrip.py <checkpoint> <arm, e.g. E092:R.EPADKG.att> <out.json> <work dir> [parts [rows [cap in GiB of each process [kinds, default graphs,plain [scene]]]]]
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/workspace/3DGS-Compression")
SRC = os.environ.get("GSCLAB_SRC", str(ROOT / "src"))
sys.path.insert(0, SRC)
from gsclab import fcgs_codec as C  # noqa: E402
from gsclab import fcgs_train as FT  # noqa: E402

TOTAL_GIB = 24463 / 1024


def run(args: list, cap: float) -> tuple:
    env = {**os.environ, "PYTHONPATH": SRC, "GSCLAB_GPU_FRACTION": f"{cap / TOTAL_GIB:.6f}", "OMP_NUM_THREADS": "3", "MKL_NUM_THREADS": "3"}
    t = time.time()
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "gsclab.fcgs_quick_codec", *args], env=env, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-3500:], flush=True)
    return r.returncode, round(time.time() - t, 1)


def main(ckpt: str, arm: str, out: str, work: str, parts: str = "2", rows: str = "30000", cap: str = "2.6", kinds: str = "graphs,plain", scene: str = "") -> int:
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    dev = FT.splits()["dev"]
    ply = next(p for p in dev if FT.scene_id(p).startswith(scene)) if scene else dev[0 if int(parts) == 1 else 2]                # (the third dev scene has 3 parts)
    res = {"ply": str(ply), "arm": arm, "checkpoint": ckpt, "parts": int(parts), "rows": int(rows), "kinds": {}}
    for kind in kinds.split(","):
        binf, decf = work / f"{kind}.bin", work / f"{kind}.dec.pt"
        how = ["--plain"] if kind == "plain" else []
        cut = ["--rows", rows] if int(rows) else []
        rc, secs = run(["encode", str(ply), str(binf), "--arm", arm, "--parts", parts, *cut, "--checkpoint", ckpt, *how], float(cap))
        row = {"encode_rc": rc, "encode_process_seconds": secs}
        if rc == 0:
            info = json.loads(Path(f"{binf}.json").read_text())
            row.update({k: info[k] for k in ("bytes", "ledger")}, encode_peak_gib=info["peak_gib"], encode_steps=info["seconds"])
            rc, secs = run(["decode", str(binf), str(decf), "--checkpoint", ckpt, *how], float(cap))
            row.update(decode_rc=rc, decode_process_seconds=secs)
            if rc == 0:
                chk, dec = C.check(binf, decf), json.loads(Path(f"{decf}.json").read_text())
                row.update(all_equal=chk["all_equal"], fcgs_equal=chk["fcgs_equal"], decode_peak_gib=dec["peak_gib"], decode_steps=dec["seconds"], decode_seconds=dec["decode_seconds"])
        res["kinds"][kind] = row
        print(kind, json.dumps({k: row.get(k) for k in ("all_equal", "fcgs_equal", "bytes", "encode_rc", "decode_rc", "encode_peak_gib", "decode_peak_gib", "decode_seconds", "decode_steps")}), flush=True)
        Path(out).write_text(json.dumps(res, indent=1))
    files = [work / f"{k}.bin" for k in kinds.split(",")]
    if len(files) == 2 and all(f.exists() for f in files):
        res["same_bytes"] = files[0].read_bytes() == files[1].read_bytes()
        print("the two files are the same to the byte:", res["same_bytes"])
        Path(out).write_text(json.dumps(res, indent=1))
    return 0 if all(r.get("all_equal") and r.get("fcgs_equal") for r in res["kinds"].values()) else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
