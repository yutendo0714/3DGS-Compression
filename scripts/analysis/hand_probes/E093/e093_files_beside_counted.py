"""The untaught head's real files (gsclab.fcgs_rapid through gsclab.fcgs_rate_files) beside its counted bits (outputs/E093/fresh/seed0), scene by scene; and learning against it, where that arm's files are
there too (E094's check, or E093's own files).

    CUDA_VISIBLE_DEVICES= PYTHONPATH=src .venv/bin/python scripts/analysis/hand_probes/E093/e093_files_beside_counted.py <results.json or scenes.jsonl of the untaught head's files> [<that of learning's files>]"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

from gsclab.analysis.fcgs_posterior_source import STREAMS, cell, stats  # noqa: E402
from gsclab.analysis.fcgs_rapid_rates import MAIN, size  # noqa: E402


def scenes(path: Path) -> dict:
    if path.suffix == ".jsonl":
        return {r["scene"]: r["record"] for r in map(json.loads, path.read_text().splitlines())}
    return json.loads(path.read_text())["fcgs"]["scenes"]


def counted(*folders: str) -> dict:
    out = {}
    for folder in folders:
        path = ROOT / "outputs/E093" / folder / "seed0/scenes.jsonl"
        out.update(scenes(path) if path.exists() else {})
    return out


def main() -> None:
    files = scenes(Path(sys.argv[1]))
    others = scenes(Path(sys.argv[2])) if len(sys.argv) > 2 else scenes(ROOT / "outputs/E094/rapid_check/learning/encode/results.json")
    fresh, learning = counted("fresh"), counted("scenes", "scenes_fused")
    bits = lambda rec, test, kind: sum(next(b for n, b in rec[s][kind].items() if test(n)) for s in STREAMS) / 8      # noqa: E731
    print("| scene | Gaussians | fresh: file (main) | counted | ideal | file / ideal - 1 (%) | learning takes off fresh, files (%) | counted (%) | difference |\n" + "|---" * 9 + "|")
    apart = []
    for sid in sorted(set(files) & set(fresh)):
        a, b, c = size(files[sid], MAIN), bits(fresh[sid], lambda n: "fresh=1" in n, "coded"), bits(fresh[sid], lambda n: "fresh=1" in n, "ideal")
        row = [f"{sid[:12]}", f"{files[sid]['gaussians']:,}", f"{a:,}", f"{b:,.0f}", f"{c:,.0f}", f"{100 * (a / c - 1):+.3f}"]
        if sid in others and sid in learning:
            x = 100 * (1 - size(others[sid], MAIN) / a)
            y = 100 * (1 - bits(learning[sid], lambda n: "@" in n, "coded") / b)
            apart.append(x - y)
            row += [f"{x:+.3f}", f"{y:+.3f}", f"{x - y:+.3f}"]
        print("| " + " | ".join(row) + " |")
    if len(apart) > 1:
        print("mean difference (points):", cell(stats(apart)))


if __name__ == "__main__":
    main()
