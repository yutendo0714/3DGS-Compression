"""The quick codec's decoder with PyTorch's small kernels and with gsclab.fcgs_fast_codec's two single ones in their place: the same symbols from the same file? How long does either take, by kind of
work? A cut of a dev scene is written once and decoded in turns.

    e098_fast_codec.py <out.json> [rows, default 60000] [ways, default still,learning] [turns, default 2]          (a guest of the card: 3 GB)
"""
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
import yaml  # noqa: E402

from gsclab import fcgs_fast_codec as FC  # noqa: E402
from gsclab import fcgs_quick_codec as Q  # noqa: E402
from gsclab import fcgs_times as TI  # noqa: E402
from gsclab.fcgs_combined_train import plys_of  # noqa: E402
from gsclab.fcgs_train import scene_id  # noqa: E402

CHECKPOINT = str(ROOT / "outputs/E093/head/seed0/checkpoint.pt")


def main() -> None:
    out, rows = Path(sys.argv[1]), int((sys.argv[2:] or ["60000"])[0])
    ways, turns = (sys.argv[3:] or ["still,learning"])[0].split(","), int((sys.argv[4:] or ["2"])[0])
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    ply = next(p for p in plys_of("dev") if scene_id(p).startswith("23a1c8101358"))
    runs = yaml.safe_load((ROOT / "configs/fcgs/e093_scenes.yaml").read_text())["runs"]
    out.parent.mkdir(parents=True, exist_ok=True)
    found = {"scene": scene_id(ply), "rows": rows, "ways": {}}
    for way in ways:
        name, file = "E092:R." + runs[way].format(head="VPADKGL.att+AT"), out.with_name(f"{out.stem}_{way}_{rows}.bin")
        if not file.exists():
            FC.install(False)
            info = Q.encode_scene(Q.load(name, CHECKPOINT), ply, file, None, rows)
            print(way, "written:", info["bytes"], "bytes,", info["seconds"], flush=True)
            torch.cuda.empty_cache()
        data, rec = file.read_bytes(), {"plain": [], "fast": []}
        for turn in range(2 * turns):
            kind = ("plain", "fast")[turn % 2]
            FC.install(kind == "fast")
            arm = Q.load(name, CHECKPOINT)
            first = Q.decode_scene(arm, data)[-1]                                 # (captures the graphs; the second time only the work itself is left)
            with TI.Split(SimpleNamespace(arm=arm, Q=Q)) as split:
                torch.cuda.synchronize()
                t0 = time.time()
                *_, info = Q.decode_scene(arm, data)
                torch.cuda.synchronize()
                kinds = split.of(time.time() - t0)
            assert info["digests"] == first["digests"], (way, kind, "the second time other symbols")
            rec[kind].append({"seconds": info["decode_seconds"], "first": first["decode_seconds"], "split": kinds, "digests": info["digests"], "peak_gib": info["peak_gib"]})
            print(way, kind, first["decode_seconds"], "s, then", info["decode_seconds"], "s", kinds, f"peak {info['peak_gib']:.2f} GiB", "the same symbols", rec[kind][-1]["digests"] == rec["plain"][0]["digests"], flush=True)
            del arm
            torch.cuda.empty_cache()
        found["ways"][way] = {"bytes": len(data), **rec}
        out.write_text(json.dumps(found, indent=1))


if __name__ == "__main__":
    main()
