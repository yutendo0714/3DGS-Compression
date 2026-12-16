"""The FCGS line's later held-out sets, each drawn by its experiment's pre-registered rule (written in the notes before
any run; this module only implements them):

  heldout100b  E077's phase 2 (docs/experiments/E077_fcgs_part_token.md): FCGS's official training list minus E069's
               500 scenes and heldout100 (6,239 scenes), default_rng(20261215).choice(6239, 100, replace=False).
  heldout100c  E080's phase 2 (docs/experiments/E080_fcgs_joint_fea.md): minus heldout100b as well (6,139),
               default_rng(20261216).
  heldout100d  E084's phase 2 (docs/experiments/E084_fcgs_memory_form.md): minus heldout100c as well (6,039),
               default_rng(20261217).
  heldout100e  E085's phase 2 (docs/experiments/E085_fcgs_scene_memory.md): minus heldout100d as well (5,939),
               default_rng(20261218).

Every pool is sorted by scene id and the picks are listed in pool order (gsclab.dl3dv_gs_heldout.draw, the rule of
heldout100). An earlier set is taken from its file when written, otherwise from its rule (the same scenes). A set's
file (configs/fcgs/<name>.json, the scene ids only) is written when its experiment's phase 2 runs, or earlier when a
later set needs it; its scenes are fetched only when its own experiment's phase 2 runs, and no experiment reads them
before its pre-registration names them as its final evaluation. gsclab.dl3dv_gs_heldout (heldout100, read by E074's
phase-2 jobs while they run) is not changed.

    python -m gsclab.dl3dv_gs_heldout_more pools                  # the pool sizes (no file written)
    python -m gsclab.dl3dv_gs_heldout_more draw heldout100d       # configs/fcgs/heldout100d.json (refuses to redraw)
    python -m gsclab.dl3dv_gs_heldout_more fetch heldout100d --staging <folder>
    python -m gsclab.dl3dv_gs_heldout_more verify heldout100d
"""
import argparse
import datetime as dt
import json
import time
from pathlib import Path

from . import dl3dv_gs
from .dl3dv_gs import DATA, MEMBER, REPO, ply_path
from .dl3dv_gs_heldout import COUNT, DRAW as HELDOUT100, E069_MANIFEST, draw
from .dl3dv_gs_heldout import pool as base_pool
from .paths import ROOT

# name: (seed, the sets it excludes besides E069's 500, the experiment, its pool size as the note writes it)
DRAWS = {
    "heldout100b": (20261215, ("heldout100",), "E077", 6239),
    "heldout100c": (20261216, ("heldout100", "heldout100b"), "E080", 6139),
    "heldout100d": (20261217, ("heldout100", "heldout100b", "heldout100c"), "E084", 6039),
    "heldout100e": (20261218, ("heldout100", "heldout100b", "heldout100c", "heldout100d"), "E085", 5939),
}


def path_of(name: str) -> Path:
    return HELDOUT100 if name == "heldout100" else ROOT / "configs" / "fcgs" / f"{name}.json"


def manifest_of(name: str) -> Path:
    return DATA / "manifests" / f"fcgs_{name}_seed{DRAWS[name][0]}.json"


def picked(name: str) -> list[dict]:
    """The set's scenes ({"scene_id", "subset"} in pool order): from its file if written, otherwise by its rule."""
    p = path_of(name)
    if p.exists():
        return json.loads(p.read_text())["scenes"]
    if name not in DRAWS:
        raise FileNotFoundError(p)
    return draw(pool(name), COUNT, DRAWS[name][0])


def pool(name: str, manifest: Path = E069_MANIFEST) -> list[tuple[str, str]]:
    """(scene id, subset) of the official training list outside E069's 500 and the earlier sets, sorted by id."""
    excluded = {r["scene_id"] for prev in DRAWS[name][1] for r in picked(prev)}
    return [c for c in base_pool(manifest) if c[0] not in excluded]


def plys(name: str) -> list[Path]:
    return [ply_path(r["subset"], r["scene_id"]) for r in json.loads(path_of(name).read_text())["scenes"]]


def write_draw(name: str) -> int:
    p = path_of(name)
    if p.exists():
        print(f"[heldout] {p} exists: the draw is made once", flush=True)
        return 1
    seed, excluded, experiment, size = DRAWS[name]
    for e in excluded:                         # the earlier sets this one depends on are fixed in files first
        if not path_of(e).exists():
            raise SystemExit(f"{name}: write {e}'s draw first (python -m gsclab.dl3dv_gs_heldout_more draw {e})")
    candidates = pool(name)
    assert len(candidates) == size, f"{name}: pool of {len(candidates)}, the note says {size}"
    record = {"purpose": f"{experiment}'s phase 2 (final evaluation); no experiment reads these before its "
                         "pre-registration names them",
              "list": "third_party/FCGS/dataset/hash_name_train.txt",
              "excluded": [str(E069_MANIFEST)] + [f"{e} (configs/fcgs/{e}.json)" for e in excluded],
              "pool": len(candidates), "seed": seed,
              "rule": f"pool sorted by scene id; numpy default_rng({seed}).choice(len(pool), {COUNT}, replace=False); "
                      "listed in pool order",
              "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
              "scenes": draw(candidates, COUNT, seed)}
    p.write_text(json.dumps(record, indent=1) + "\n")
    print(f"[heldout] drew {COUNT} of {len(candidates)} into {p}", flush=True)
    return 0


def fetch_all(name: str, staging: Path) -> int:
    """As gsclab.dl3dv_gs_heldout.fetch_all, for the named set (its file must be written)."""
    dl3dv_gs.STAGING = staging
    manifest = manifest_of(name)
    record = json.loads(manifest.read_text()) if manifest.exists() else {
        "dataset_repo": REPO, "split": name, "draw": str(path_of(name).relative_to(ROOT)), "member": MEMBER,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "scenes": {}}
    rows = json.loads(path_of(name).read_text())["scenes"]
    for i, r in enumerate(rows, 1):
        subset, scene = r["subset"], r["scene_id"]
        if scene in record["scenes"] and record["scenes"][scene].get("ply_sha256"):
            continue
        if ply_path(subset, scene).exists():
            raise SystemExit(f"{scene}: already in {DATA} although outside E069's 500: check before fetching")
        t0 = time.time()
        for attempt in (1, 2, 3):
            try:
                entry = dl3dv_gs.fetch(subset, scene)
                entry["split"] = name
                record["scenes"][scene] = entry
                break
            except Exception as error:                          # noqa: BLE001 (network): retry, then record
                print(f"[heldout] {scene[:16]} attempt {attempt}: {type(error).__name__}: {error}", flush=True)
                time.sleep(30 * attempt)
        else:
            record["scenes"][scene] = {"scene_id": scene, "subset": subset, "downloaded": False, "error": "3 attempts"}
        manifest.write_text(json.dumps(record, indent=1))
        print(f"[heldout] {name} {i}/{len(rows)} {scene[:16]} {time.time() - t0:.0f} s", flush=True)
    missing = [r["scene_id"] for r in rows if not record["scenes"].get(r["scene_id"], {}).get("ply_sha256")]
    print(f"[heldout] {name}: fetched {len(rows) - len(missing)}/{len(rows)}; missing {missing}", flush=True)
    return 1 if missing else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["pools", "draw", "fetch", "verify"])
    parser.add_argument("name", nargs="?", choices=sorted(DRAWS))
    parser.add_argument("--staging", default=None, help="an empty folder for the archives (fetch)")
    args = parser.parse_args(argv)
    if args.action == "pools":
        for name, (seed, excluded, experiment, size) in DRAWS.items():
            print(f"{name} ({experiment}, seed {seed}): pool {len(pool(name))} (note: {size})")
        return 0
    assert args.name, "name the set"
    if args.action == "draw":
        return write_draw(args.name)
    if args.action == "fetch":
        assert args.staging, "--staging <folder>"
        staging = Path(args.staging)
        staging.mkdir(parents=True, exist_ok=True)
        return fetch_all(args.name, staging)
    return dl3dv_gs.verify(manifest_of(args.name))


if __name__ == "__main__":
    raise SystemExit(main())
