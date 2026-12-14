"""A held-out set for the FCGS line's final evaluations after E069 (docs/research_log/2026-12-14_review_response.md;
docs/experiments/E074_fcgs_geo_context.md). E069's official 100 test scenes become dev-like once E069 has read
them, so later experiments' final evaluations get 100 scenes that no experiment here has used.

The pool: FCGS's official training list (third_party/FCGS/dataset/hash_name_train.txt, 6,839 scenes) minus the 500
of that list in /datasets/DL3DV-GS-960P (E069's 480 training and 20 dev scenes; the official test list is apart).
DL3DV-GS-960P on Hugging Face holds exactly FCGS's two lists (6,939 scenes, checked 12-14), so no scene is new to
FCGS's own released networks; these are new to every part this repository trains, and every arm shares FCGS's
transform, so no arm is favoured.
The draw: the pool sorted by scene id, 100 indices from numpy's default_rng(20261214) without replacement, kept in
configs/fcgs/heldout100.json (written once, before any fetch, and committed). No experiment reads these scenes
before its own pre-registration names them as its final evaluation.
Fetching: gsclab.dl3dv_gs.fetch (one new staging folder per archive, only the ply is read and its member path
checked; the staging folder on the Linux disk here, less load on /datasets while training loaders read it), a
manifest with sizes and SHA-256 in /datasets/DL3DV-GS-960P/manifests.

    python -m gsclab.dl3dv_gs_heldout draw       # configs/fcgs/heldout100.json (refuses to draw again)
    python -m gsclab.dl3dv_gs_heldout fetch --staging <folder>
    python -m gsclab.dl3dv_gs_heldout verify
"""
import argparse
import datetime as dt
import json
import time
from pathlib import Path

import numpy as np

from . import dl3dv_gs
from .dl3dv_gs import DATA, MEMBER, REPO, official, ply_path, sha256
from .paths import ROOT

SEED = 20261214
COUNT = 100
DRAW = ROOT / "configs" / "fcgs" / "heldout100.json"
E069_MANIFEST = DATA / "manifests" / "fcgs_official_train500_test9_seed20260917.json"
MANIFEST = DATA / "manifests" / "fcgs_heldout100_seed20261214.json"


def pool(manifest: Path = E069_MANIFEST) -> list[tuple[str, str]]:
    """(scene id, subset) of the training list's scenes outside E069's 500, sorted by scene id."""
    used = {r["scene_id"] for r in json.loads(manifest.read_text())["train"]}
    return sorted((scene, subset) for subset, scene in official("train") if scene not in used)


def draw(candidates: list[tuple[str, str]], count: int = COUNT, seed: int = SEED) -> list[dict]:
    picked = np.random.default_rng(seed).choice(len(candidates), size=count, replace=False)
    return [{"scene_id": candidates[i][0], "subset": candidates[i][1]} for i in sorted(int(j) for j in picked)]


def scenes(path: Path = DRAW) -> list[tuple[str, str]]:
    """(subset, scene id) of the drawn held-out scenes."""
    return [(r["subset"], r["scene_id"]) for r in json.loads(path.read_text())["scenes"]]


def plys(path: Path = DRAW) -> list[Path]:
    return [ply_path(subset, scene) for subset, scene in scenes(path)]


def write_draw(path: Path = DRAW) -> int:
    if path.exists():
        print(f"[heldout] {path} exists: the draw is made once", flush=True)
        return 1
    candidates = pool()
    record = {"purpose": "final evaluations of the FCGS line after E069 (no experiment reads these before its "
                         "pre-registration names them)",
              "list": "third_party/FCGS/dataset/hash_name_train.txt", "excluded": str(E069_MANIFEST),
              "pool": len(candidates), "seed": SEED, "rule": "pool sorted by scene id; numpy default_rng(seed)."
              "choice(len(pool), 100, replace=False); listed in pool order",
              "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
              "scenes": draw(candidates)}
    path.write_text(json.dumps(record, indent=1) + "\n")
    print(f"[heldout] drew {COUNT} of {len(candidates)} into {path}", flush=True)
    return 0


def fetch_all(staging: Path, manifest: Path = MANIFEST) -> int:
    dl3dv_gs.STAGING = staging                         # dl3dv_gs.fetch reads its module's STAGING at call time
    record = json.loads(manifest.read_text()) if manifest.exists() else {
        "dataset_repo": REPO, "split": "heldout", "draw": str(DRAW.relative_to(ROOT)), "member": MEMBER,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "scenes": {}}
    for i, (subset, scene) in enumerate(scenes(), 1):
        if scene in record["scenes"] and record["scenes"][scene].get("ply_sha256"):
            continue
        if ply_path(subset, scene).exists():
            raise SystemExit(f"{scene}: already in {DATA} although outside E069's 500: check before fetching")
        t0 = time.time()
        for attempt in (1, 2, 3):
            try:
                entry = dl3dv_gs.fetch(subset, scene)
                entry["split"] = "heldout"
                record["scenes"][scene] = entry
                break
            except Exception as error:                          # noqa: BLE001 (network): retry, then record
                print(f"[heldout] {scene[:16]} attempt {attempt}: {type(error).__name__}: {error}", flush=True)
                time.sleep(30 * attempt)
        else:
            record["scenes"][scene] = {"scene_id": scene, "subset": subset, "downloaded": False, "error": "3 attempts"}
        manifest.write_text(json.dumps(record, indent=1))
        print(f"[heldout] {i}/{COUNT} {scene[:16]} {time.time() - t0:.0f} s", flush=True)
    missing = [s for _, s in scenes() if not record["scenes"].get(s, {}).get("ply_sha256")]
    print(f"[heldout] fetched {COUNT - len(missing)}/{COUNT}; missing {missing}", flush=True)
    return 1 if missing else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["draw", "fetch", "verify"])
    parser.add_argument("--staging", default=None, help="an empty folder for the archives (fetch)")
    args = parser.parse_args(argv)
    if args.action == "draw":
        return write_draw()
    if args.action == "fetch":
        assert args.staging, "--staging <folder>"
        staging = Path(args.staging)
        staging.mkdir(parents=True, exist_ok=True)
        return fetch_all(staging)
    return dl3dv_gs.verify(MANIFEST)


if __name__ == "__main__":
    raise SystemExit(main())
