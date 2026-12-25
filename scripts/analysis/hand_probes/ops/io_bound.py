"""Were the trainings waiting for the dataset drive? (2026-12-25; no experiment, only logs and file sizes)

E074's trainings (gsclab.fcgs_geo_train) read one whole scene file from /datasets every 50 steps, in an order the seed fixes
(GeoBuffer.read: random.Random(seed), one choice and one randrange per file). So the bytes read during every 100 steps
between two records of metrics.jsonl are known. If a training waits for the drive, the seconds of the 100 steps follow the
bytes, and the slope is one over the drive's speed; if it waits for the GPU, they do not.

    .venv/bin/python scripts/analysis/hand_probes/ops/io_bound.py <run folder> <seed> [hours per bin]
"""
import json
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
SIZES = ROOT / "logs" / "e074_train_sizes.json"
FIRST = 12              # files read before step 1 (buffer_parts); then one at every 50th step


def sizes() -> list:
    """[(bytes, parts)] of the training scenes in the training's own order."""
    if SIZES.exists():
        return [tuple(x) for x in json.loads(SIZES.read_text())]
    from gsclab.fcgs_train import splits
    out = []
    for ply in splits()["train"]:
        head = ply.open("rb").read(4096)
        n = int(head.split(b"element vertex ")[1].split(b"\n")[0])
        out.append((ply.stat().st_size, -(-n // 1_000_000)))
    SIZES.write_text(json.dumps(out))
    return out


def loads(seed: int, count: int, scene_list: list) -> list:
    rng, out = random.Random(seed), []
    index = list(range(len(scene_list)))
    for _ in range(count):
        i = rng.choice(index)
        rng.randrange(scene_list[i][1])
        out.append(scene_list[i][0])
    return out


def fit(x: list, y: list) -> tuple:
    """Least squares y = a + b x, without the slowest 5 % (dev evaluations, saves); (a, b, R^2)."""
    keep = sorted(range(len(y)), key=lambda i: y[i])[: int(0.95 * len(y))]
    x, y = [x[i] for i in keep], [y[i] for i in keep]
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxx, sxy = sum((a - mx) ** 2 for a in x), sum((a - mx) * (b - my) for a, b in zip(x, y))
    b = sxy / sxx
    a = my - b * mx
    return a, b, sxy ** 2 / (sxx * sum((v - my) ** 2 for v in y))


def main():
    folder, seed = Path(sys.argv[1]), int(sys.argv[2])
    width = float(sys.argv[3]) if len(sys.argv) > 3 else 12.0
    s = sizes()
    start = datetime.fromisoformat(json.loads((folder / "launch.json").read_text())["started"][:19])
    rec = [json.loads(l) for l in (folder / "metrics.jsonl").read_text().splitlines() if '"seconds"' in l and l.endswith("}")]
    order = loads(seed, FIRST + rec[-1]["iteration"] // 50 + 2, s)
    print(f"{folder.name}: {len(s)} training files, mean {sum(x[0] for x in s) / len(s) / 1e6:.0f} MB; {len(rec)} records")
    print("  from (UTC)     n   s per 100 steps   = a + b x MB read      R^2   1/b MB/s   MB read per s")
    bins, prev = {}, None
    for r in rec:
        if prev is not None and r["iteration"] - prev["iteration"] == 100:
            m = r["iteration"] // 100
            mb = (order[FIRST - 1 + 2 * m - 1] + order[FIRST - 1 + 2 * m]) / 1e6
            bins.setdefault(int(r["seconds"] / 3600 // width), []).append((mb, r["seconds"] - prev["seconds"]))
        prev = r
    for k in sorted(bins):
        v = bins[k]
        if len(v) < 20:
            continue
        a, b, r2 = fit([x[0] for x in v], [x[1] for x in v])
        t = start + timedelta(hours=k * width)
        print(f"  {t:%m-%d %H:%M}  {len(v):4d}   {sum(x[1] for x in v) / len(v):10.0f}   {a:8.1f} + {b:.4f} x      {r2:.2f}   "
              f"{1 / b if b > 0 else float('inf'):7.1f}   {sum(x[0] for x in v) / sum(x[1] for x in v):8.1f}")


if __name__ == "__main__":
    main()
