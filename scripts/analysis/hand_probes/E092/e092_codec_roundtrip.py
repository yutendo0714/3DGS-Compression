"""The single-file codec on E092's arms (gsclab.fcgs_combined_codec; not an experiment, no criterion): every arm of a checkpoint of
gsclab.fcgs_combined_train writes the first 30,000 Gaussians of each of the first `parts` parts of a dev scene to one file in a new
process; another new process decodes it from the file and the checkpoint; every digest is compared (codec/codec_roundtrip_probe.py's
`run`). Then the file's main streams against the measurement's bits of the same rows (fcgs_scene_errors.scene_record: ideal, and as
FCGS's coder writes them; the two containers differ by their heads).

usage: e092_codec_roundtrip.py <checkpoint> <out.json> <work dir> [parts [arms ("": the checkpoint's) [cap in GiB of each process, default 1.8]]]
An arm `EPADKG.att@head=3e-4` goes on learning on the decoded files (gsclab.fcgs_head_learning), in the file as in the measurement.
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "codec"))
import codec_roundtrip_probe as RT  # noqa: E402
from gsclab import fcgs_bridge as fb  # noqa: E402
from gsclab import fcgs_codec as C  # noqa: E402
from gsclab import fcgs_combined_train as CT  # noqa: E402
from gsclab import fcgs_scene_errors as SE  # noqa: E402
from gsclab import fcgs_train as FT  # noqa: E402
from gsclab.fcgs_head_learning import learning, split  # noqa: E402


def main(ckpt: str, out: Path, work: Path, parts: int, arms: str = "", cap: str = "") -> int:
    if cap:                                                             # a piece of 8,192 rows holds the features of four pieces of 2,048
        RT.FRACTION = float(cap) * 1024 / RT.TOTAL_MIB
    work.mkdir(parents=True, exist_ok=True)
    cfg = torch.load(ckpt, map_location="cpu", weights_only=False)["cfg"]
    memory, names = cfg["memory"], [a.strip() for a in (arms or cfg["arms"]).split(",")]
    ply = FT.splits()["dev"][0 if parts == 1 else 2]                    # the third dev scene has 3 parts
    res = {"ply": str(ply), "rows": RT.ROWS, "parts": parts, "checkpoint": ckpt, "arms": {}}
    for name in names:
        arm, stem = f"E092:{memory}.{name}", f"{memory}_{name}".replace(".", "_").replace("@", "_").replace("=", "")
        binf, decf = work / f"{stem}.bin", work / f"{stem}.dec.pt"
        r, secs = RT.run(["encode", str(ply), str(binf), "--arm", arm, "--parts", str(parts), "--rows", str(RT.ROWS), "--checkpoint", ckpt])
        row = {"encode_rc": r.returncode, "encode_process_seconds": secs}
        if r.returncode != 0:
            print(r.stderr[-2500:], flush=True)
        else:
            info = json.loads(Path(str(binf) + ".json").read_text())
            row.update(bytes=info["bytes"], ledger=info["ledger"], encode_peak_gib=info["peak_gib"], encode_steps=info["seconds"])
            r, secs = RT.run(["decode", str(binf), str(decf), "--checkpoint", ckpt])
            row.update(decode_rc=r.returncode, decode_process_seconds=secs)
            if r.returncode != 0:
                print(r.stderr[-2500:], flush=True)
            else:
                chk, dec = C.check(binf, decf), json.loads(Path(str(decf) + ".json").read_text())
                row.update(all_equal=chk["all_equal"], fcgs_equal=chk["fcgs_equal"], decode_peak_gib=dec["peak_gib"], decode_steps=dec["seconds"])
        res["arms"][name] = row
        print(arm, json.dumps({k: row.get(k) for k in ("all_equal", "fcgs_equal", "bytes", "encode_rc", "decode_rc", "encode_peak_gib",
                                                       "decode_peak_gib", "decode_process_seconds")}), flush=True)
        out.write_text(json.dumps(res, indent=1))
    torch.cuda.set_per_process_memory_fraction(RT.FRACTION)
    cut = C.scene_parts(ply, RT.ROWS)[:parts]
    fb.STEP = RT.ROWS
    SE.parts_of = lambda ply, device="cpu": (torch.cat([a for a, _ in cut]), torch.cat([b for _, b in cut]), len(cut))
    frozen, readers = CT.frozen(memory, int(cfg["seed"]), cfg), {}
    for name in names:
        plain, learn = split(name)
        per = CT.load_readers(ckpt, [plain])[0][plain]
        readers[name] = learning(per, learn, frozen[1], cfg, CT.file_rows_of(cfg)) if learn else per
    rec = SE.scene_record(*frozen, readers, ply, names, memory, CT.file_rows_of(cfg))
    res["measured"] = {s: rec[s] for s in C.STREAMS}
    for name in names:
        row = res["arms"][name]
        if "ledger" in row:
            row["file_over"] = {k: {s: 8 * row["ledger"][s] / rec[s][k][name] for s in C.STREAMS} for k in ("ideal", "coded")}
            print(name, "the file's bits over the measured", json.dumps({k: {s: round(v, 5) for s, v in per.items()} for k, per in row["file_over"].items()}), flush=True)
    out.write_text(json.dumps(res, indent=1))
    ok = all(a.get("all_equal") and a.get("fcgs_equal") for a in res["arms"].values())
    print("all arms equal:", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 1, *sys.argv[5:7]))
