"""A held-out set's files are hashed once; after that a queue only looks whether they are still the same files.

Every start of a queue of E092 and E093 read the set's 36 GB again to compare the SHA-256 of its 100 files: a quarter of an hour of the whole disk, which the trainings read from too. Here a file that has
passed keeps its size and its time of change (in ns) in outputs/verified/<set>.json; as long as both, its path and the manifest's hash stay the same, it is not read again. Any other file of the set is
hashed, and the set passes only if every file does.

    python -m gsclab.verified heldout100f                                        # 0: every file is (still) the one of the manifest
    python -m gsclab.verified heldout100f passed=2026-12-28T07:20:00             # takes over a full verification that had passed at this UTC time (its line stands in a queue's log): it counts for the files
                                                                                 # whose last change is older
"""
import datetime as dt
import json
import sys
from pathlib import Path

from . import dl3dv_gs_heldout_late as late
from .dl3dv_gs import DATA, sha256
from .paths import ROOT

KEPT = ROOT / "outputs" / "verified"


def state(path: Path, entry: dict) -> list:
    s = path.stat()
    return [entry["relative_ply"], s.st_size, s.st_mtime_ns, entry.get("ply_sha256")]


def check(manifest: Path, kept: Path, passed: float | None = None, data: Path = DATA) -> int:
    """0 if every file of the manifest is as it was when it passed, or passes now. `passed`: the time (s) at which a full verification elsewhere had passed."""
    scenes = json.loads(manifest.read_text())["scenes"]
    known = json.loads(kept.read_text())["files"] if kept.exists() else {}
    bad, read = [], 0
    for scene, entry in scenes.items():
        path = data / entry["relative_ply"]
        if not path.exists() or path.stat().st_size != entry["ply_bytes"]:
            bad.append(scene)
            continue
        now = state(path, entry)
        if known.get(scene) == now or (passed is not None and now[2] / 1e9 < passed):
            known[scene] = now
            continue
        read += 1
        if entry.get("ply_sha256") and sha256(path) == entry["ply_sha256"] and state(path, entry) == now:
            known[scene] = now
        else:
            bad.append(scene)
    for scene in bad:
        known.pop(scene, None)
    kept.parent.mkdir(parents=True, exist_ok=True)
    new = kept.with_name(kept.name + ".new")
    new.write_text(json.dumps({"manifest": manifest.name, "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "files": known}, indent=1))
    new.replace(kept)
    print(f"[verified] {manifest.name}: {len(scenes) - len(bad)}/{len(scenes)} match ({read} read again, the others unchanged since they passed); mismatched or unhashed {bad}", flush=True)
    return 1 if bad else 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    name, options = argv[0], dict(a.split("=", 1) for a in argv[1:])
    assert set(options) <= {"passed"}, options
    passed = dt.datetime.fromisoformat(options["passed"]).replace(tzinfo=dt.timezone.utc).timestamp() if "passed" in options else None
    return check(late.more.manifest_of(name), KEPT / f"{name}.json", passed)


if __name__ == "__main__":
    raise SystemExit(main())
