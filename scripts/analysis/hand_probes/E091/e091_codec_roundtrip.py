"""The single-file codec on E091's arms (gsclab.fcgs_codec's ErrorArm; not an experiment, no criterion): each arm of a
checkpoint of gsclab.fcgs_error_train writes the first 30,000 Gaussians of each of the first `parts` parts of the first dev
scene to one file in a new process; another new process decodes it from the file and the checkpoint; every digest is compared
(codec/codec_roundtrip_probe.py's `run`). Then, for the one-part arms, the file's main streams against the ideal bits of the
measurement (fcgs_error_train.stream_bits) on the same prepared rows, beside FM's and M's bits.

usage: e091_codec_roundtrip.py <checkpoint> <out.json> <work dir>
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "codec"))
import codec_roundtrip_probe as RT  # noqa: E402
from gsclab import fcgs_codec as C  # noqa: E402

ARMS = {"E091:E.const": 1, "E091:E.net": 1, "E091:V.net": 1, "E091:E.att": 1, "E091:V.att": 2}      # -> parts


def ideal(names: list, ckpt: str, ply: Path) -> dict:
    """{stream: {FM, M, every arm: ideal bits}} on the first part's coded rows."""
    from gsclab import fcgs_error_train as ET
    from gsclab import fcgs_memory_train as MT
    from gsclab.fcgs_entropy import prepare

    arms = {n: C.load_arm(n, None, ckpt) for n in names}
    a = arms[names[0]]
    xyz, fea = C.scene_parts(ply, RT.ROWS)[0]
    whole = MT.parked(prepare(a.model, xyz.cuda(), fea.cuda()))
    readers = {n: b.readers for n, b in arms.items()}
    return {s: ET.stream_bits(a.model, a.extras[s], a.heads[s], readers, MT.stream_view(whole, s), s, [])["ideal"] for s in C.STREAMS}


def main(ckpt: str, out: Path, work: Path) -> int:
    from gsclab import fcgs_train as FT

    work.mkdir(parents=True, exist_ok=True)
    ply = FT.splits()["dev"][0]
    res = {"ply": str(ply), "rows": RT.ROWS, "checkpoint": ckpt, "arms": {}}
    for arm, parts in ARMS.items():
        name = arm.replace(":", "_").replace(".", "_")
        binf, decf = work / f"{name}.bin", work / f"{name}.dec.pt"
        r, secs = RT.run(["encode", str(ply), str(binf), "--arm", arm, "--parts", str(parts), "--rows", str(RT.ROWS), "--checkpoint", ckpt])
        row = {"parts": parts, "encode_rc": r.returncode, "encode_process_seconds": secs}
        if r.returncode != 0:
            row["encode_stderr"] = r.stderr[-4000:]
        else:
            info = json.loads(Path(str(binf) + ".json").read_text())
            row.update(bytes=info["bytes"], ledger=info["ledger"], piece=info["piece"], encode_peak_gib=info["peak_gib"], encode_steps=info["seconds"])
            r, secs = RT.run(["decode", str(binf), str(decf), "--checkpoint", ckpt])
            row.update(decode_rc=r.returncode, decode_process_seconds=secs)
            if r.returncode != 0:
                row["decode_stderr"] = r.stderr[-4000:]
            else:
                chk = C.check(binf, decf)
                dec = json.loads(Path(str(decf) + ".json").read_text())
                row.update(all_equal=chk["all_equal"], fcgs_equal=chk["fcgs_equal"], decode_peak_gib=dec["peak_gib"], decode_steps=dec["seconds"])
        res["arms"][arm] = row
        print(arm, json.dumps({k: row.get(k) for k in ("parts", "all_equal", "fcgs_equal", "bytes", "encode_rc", "decode_rc", "encode_peak_gib",
                                                       "decode_peak_gib", "decode_process_seconds")}), flush=True)
        for k in ("encode_stderr", "decode_stderr"):
            if k in row:
                print(row[k][-1500:], flush=True)
        out.write_text(json.dumps(res, indent=1))
    torch.cuda.set_per_process_memory_fraction(RT.FRACTION)
    one = [a for a, n in ARMS.items() if n == 1]
    res["ideal"] = ideal(one, ckpt, ply)
    for arm in one:
        row = res["arms"][arm]
        if "ledger" in row:
            row["coded_over_ideal"] = {s: 8 * row["ledger"][s] / res["ideal"][s][arm] for s in C.STREAMS}
            print(arm, "coded/ideal", json.dumps(row["coded_over_ideal"]), flush=True)
    out.write_text(json.dumps(res, indent=1))
    ok = all(a.get("all_equal") and a.get("fcgs_equal") for a in res["arms"].values())
    print("all arms equal:", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])))
