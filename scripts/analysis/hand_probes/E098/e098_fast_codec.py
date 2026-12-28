"""The quick codec's decoder with PyTorch's small kernels and with gsclab.fcgs_fast_codec's two single ones in their place: the same symbols from the same file? How long does either take, by kind of
work? A cut of a dev scene is written once and decoded in turns, each turn a process of its own (an arm's captured graphs keep the card's memory as long as the process lives).

    e098_fast_codec.py <out.json> [rows, default 60000] [ways, default still,learning] [turns, default 2]          (a guest of the card: 4.5 GB, as the codec itself)
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
CHECKPOINT = str(ROOT / "outputs/E093/head/seed0/checkpoint.pt")
SCENE = "23a1c8101358"


def name_of(way: str) -> str:
    import yaml

    return "E092:R." + yaml.safe_load((ROOT / "configs/fcgs/e093_scenes.yaml").read_text())["runs"][way].format(head="VPADKGL.att+AT")


def one(kind: str, way: str, file: Path, rows: int) -> dict:
    """In a process of its own: the file written (kind "write"), or decoded twice with the small or the single kernels, the second time split into kinds of work."""
    import torch

    from gsclab import fcgs_fast_codec as FC
    from gsclab import fcgs_quick_codec as Q
    from gsclab import fcgs_times as TI
    from gsclab.fcgs_combined_train import plys_of
    from gsclab.fcgs_train import scene_id

    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    FC.install(kind == "fast")
    arm = Q.load(name_of(way), CHECKPOINT)
    if kind == "write":
        ply = next(p for p in plys_of("dev") if scene_id(p).startswith(SCENE))
        info = Q.encode_scene(arm, ply, file, None, rows)
        return {"bytes": info["bytes"], "seconds": info["seconds"]}
    data = file.read_bytes()
    first = Q.decode_scene(arm, data)[-1]                                         # (captures the graphs; the second time only the work itself is left)
    with TI.Split(SimpleNamespace(arm=arm, Q=Q)) as split:
        torch.cuda.synchronize()
        t0 = time.time()
        *_, info = Q.decode_scene(arm, data)
        torch.cuda.synchronize()
        kinds = split.of(time.time() - t0)
    assert info["digests"] == first["digests"], (way, kind, "the second time other symbols")
    return {"seconds": info["decode_seconds"], "first": first["decode_seconds"], "split": kinds, "digests": info["digests"], "peak_gib": info["peak_gib"]}


def main() -> None:
    if sys.argv[1] == "--one":
        kind, way, file, rows, out = sys.argv[2:7]
        Path(out).write_text(json.dumps(one(kind, way, Path(file), int(rows))))
        return
    out, rows = Path(sys.argv[1]), int((sys.argv[2:] or ["60000"])[0])
    ways, turns = (sys.argv[3:] or ["still,learning"])[0].split(","), int((sys.argv[4:] or ["2"])[0])
    out.parent.mkdir(parents=True, exist_ok=True)
    answer = out.with_name(f"{out.stem}_answer.json")

    def ask(kind: str, way: str, file: Path) -> dict:
        subprocess.run([sys.executable, "-W", "ignore", __file__, "--one", kind, way, str(file), str(rows), str(answer)], check=True, stderr=subprocess.STDOUT)
        return json.loads(answer.read_text())

    found = {"scene": SCENE, "rows": rows, "ways": {}}
    for way in ways:
        file = out.with_name(f"{out.stem}_{way}_{rows}.bin")
        if not file.exists():
            print(way, "written:", ask("write", way, file), flush=True)
        rec = {"plain": [], "fast": []}
        for turn in range(2 * turns):
            kind = ("plain", "fast")[turn % 2]
            r = ask(kind, way, file)
            rec[kind].append(r)
            print(way, kind, r["first"], "s, then", r["seconds"], "s", r["split"], f"peak {r['peak_gib']:.2f} GiB; the same symbols", r["digests"] == rec["plain"][0]["digests"], flush=True)
        found["ways"][way] = {"bytes": file.stat().st_size, "same": all(r["digests"] == rec["plain"][0]["digests"] for k in rec for r in rec[k]), **rec}
        out.write_text(json.dumps(found, indent=1))


if __name__ == "__main__":
    main()
