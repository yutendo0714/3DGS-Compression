"""One result out of a measurement of whole scenes that was begun with one version of the code and finished with another: E092's and E093's scenes on heldout100f, begun with the heads' plain kernels
(gsclab.fcgs_final, gsclab.fcgs_combined_train) and gone on with fused ones (gsclab.fcgs_fused; docs/experiments/E098_fcgs_times.md, 2026-12-28).

A run keeps each finished scene beside its result (gsclab.scene_store) and by itself never mixes two versions. Here the versions are put together openly: every scene from the first folder that holds
it, if together they hold the whole set, were asked for the same (seed, memory, arms, weights) and FM, which both calculate alike, needs the same ideal bits wherever a scene was measured twice. What
the versions make of those scenes is said arm by arm.

    python -m gsclab.analysis.scenes_joined <out folder> <set> <run's folder> [<run's folder> ...]        writes <out folder>/results.json, which the analyses read
    python -m gsclab.analysis.scenes_joined - <set> <run's folder> <run's folder>                         only compares the scenes measured twice

It ends with 1, and writes nothing, while scenes of the set are missing.
"""
import json
import sys
from pathlib import Path

STREAMS = ("fea", "feq", "geo")
ASKED = ("seed", "memory", "arms", "coded", "share", "everywhere", "checkpoint")
SAME = 1e-9                                                             # how far FM's ideal bits may be apart, as a share of them


def run(folder: Path) -> dict:
    """What a run was asked for (its launch.json) and the scenes it has finished: {"folder", "module", "asked", "url", "started", "records": {scene: record}}. A stop may have cut the last line."""
    launch = json.loads((folder / "launch.json").read_text())
    given = dict(o.split("=", 1) for o in launch["overrides"])
    kept = folder / "scenes.jsonl"
    data = kept.read_bytes() if kept.exists() else b""
    lines = [json.loads(line) for line in data[: data.rfind(b"\n") + 1].splitlines()]
    assert len({json.dumps(d["key"], sort_keys=True) for d in lines}) <= 1, f"{folder}: records of two versions in one file"
    return {"folder": str(folder), "module": launch["module"], "asked": {k: given.get(k, "") for k in ASKED}, "url": (launch.get("wandb") or {}).get("url"), "started": launch["started"],
            "records": {d["scene"]: d["record"] for d in lines}}


def twice(runs: list[dict]) -> dict:
    """{scene: (its record in the first run that holds it, in the next one)} of the scenes that two runs hold."""
    out = {}
    for a, one in enumerate(runs):
        for other in runs[a + 1:]:
            out.update({s: (r, other["records"][s]) for s, r in one["records"].items() if s in other["records"] and s not in out})
    return out


def apart(a: dict, b: dict) -> dict:
    """{(kind, arm): how much more bits the second record needs, as a share of the first's}, over the streams."""
    total = lambda rec, kind, arm: sum(rec[s][kind][arm] for s in STREAMS)              # noqa: E731
    return {(kind, arm): total(b, kind, arm) / total(a, kind, arm) - 1 for kind in ("ideal", "coded") for arm in a["geo"][kind]}


def joined(scenes: list[str], name: str, runs: list[dict]) -> dict:
    """The result over the set `name`, or an AssertionError that says what is wrong."""
    first = runs[0]
    for r in runs[1:]:
        assert r["asked"] == first["asked"], f"{r['folder']} was asked for something else than {first['folder']}: {[k for k in ASKED if r['asked'][k] != first['asked'][k]]}"
    for s, (a, b) in twice(runs).items():
        assert (a["gaussians"], a["parts"], [a[t]["rows"] for t in STREAMS]) == (b["gaussians"], b["parts"], [b[t]["rows"] for t in STREAMS]), f"{s}: not the same rows"
        assert abs(apart(a, b)["ideal", "FM"]) <= SAME, f"{s}: FM's bits differ"
    source = {s: next((r for r in runs if s in r["records"]), None) for s in scenes}
    missing = [s for s, r in source.items() if r is None]
    assert not missing, f"{len(missing)} of {len(scenes)} scenes are missing, first {missing[0][:12]}"
    split = lambda text: [v for v in text.split(",") if v]              # noqa: E731
    asked = first["asked"]
    return {"seed": int(asked["seed"]), "memory": asked["memory"], "set": name, "arms": split(asked["arms"]), "coded": split(asked["coded"]), "checkpoint": asked["checkpoint"],
            "scenes": {s: source[s]["records"][s] for s in scenes},
            "joined": [{k: r[k] for k in ("folder", "module", "url", "started")} | {"scenes": [s for s in scenes if source[s] is r]} for r in runs]}


def compared(runs: list[dict]) -> str:
    """A line for each scene measured twice: the second version's bits against the first's, per arm."""
    text = []
    for s, (a, b) in twice(runs).items():
        text.append(f"{s[:12]} ({a['gaussians']:,} Gaussians, {a['seconds']} and {b['seconds']} s): " + ", ".join(f"{arm} {kind} {100 * v:+.5f} %" for (kind, arm), v in apart(a, b).items()))
    return "\n".join(text)


def main(argv=None) -> int:
    from ..fcgs_final import plys_of
    from ..fcgs_train import scene_id

    out, name, *folders = sys.argv[1:] if argv is None else argv
    runs = [run(Path(f)) for f in folders]
    print(compared(runs) or "no scene was measured twice")
    if out == "-":
        return 0
    try:
        result = joined([scene_id(p) for p in plys_of(name)], name, runs)
    except AssertionError as why:
        print(f"not joined: {why}")
        return 1
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "results.json").write_text(json.dumps({"fcgs": result}, indent=1))
    (Path(out) / "per_view.json").write_text(json.dumps({"fcgs": {}}))
    print(f"{out}/results.json: " + ", ".join(f"{len(j['scenes'])} scenes of {j['folder']} ({j['module']})" for j in result["joined"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
