"""DL3DV-GS-960P (FCGS's dataset; Hugging Face DL3DV/DL3DV-GS-960P, gated, the machine's cached login): fetch the
scenes of FCGS's official split (third_party/FCGS/dataset/hash_name_{train,test}.txt) that are not yet in
/datasets/DL3DV-GS-960P, keeping only each scene's point_cloud/iteration_30000/point_cloud.ply in the same layout as
the scenes already there (3DGS/<subset>/<scene id>/...). Each archive is fetched into its own new staging folder,
treated as untrusted (only the one member is read, its path checked), and deleted after. A manifest records what
was fetched (sizes, SHA-256). For E069's test set (all 100 official test scenes; docs/experiments/E069_*.md).

    python -m gsclab.dl3dv_gs --split test
    python -m gsclab.dl3dv_gs --split test --verify   # re-hash every ply against the manifest
"""
import argparse
import datetime as dt
import hashlib
import json
import shutil
import time
import zipfile
from pathlib import Path

from .paths import ROOT

REPO = "DL3DV/DL3DV-GS-960P"
DATA = Path("/datasets/DL3DV-GS-960P")
STAGING = Path("/datasets/_dl3dv_gs_staging")
MEMBER = "point_cloud/iteration_30000/point_cloud.ply"
LISTS = ROOT / "third_party" / "FCGS" / "dataset"


def official(split: str) -> list[tuple[str, str]]:
    """(subset, scene id) of FCGS's official list, in its order."""
    out = []
    for line in (LISTS / f"hash_name_{split}.txt").read_text().splitlines():
        if line.strip():
            _, subset, scene = line.strip().split("/")
            out.append((subset, scene))
    return out


def ply_path(subset: str, scene: str) -> Path:
    return DATA / "3DGS" / subset / scene / MEMBER


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def fetch(subset: str, scene: str) -> dict:
    from huggingface_hub import hf_hub_download

    folder = STAGING / scene
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    archive = Path(hf_hub_download(repo_id=REPO, filename=f"3DGS/{subset}/{scene}.zip", repo_type="dataset",
                                   local_dir=str(folder)))
    entry = {"scene_id": scene, "subset": subset, "split": "test", "archive_bytes": archive.stat().st_size,
             "archive_sha256": sha256(archive), "source_archive": f"3DGS/{subset}/{scene}.zip"}
    target = ply_path(subset, scene)
    with zipfile.ZipFile(archive) as z:
        names = [n for n in z.namelist() if n.endswith(MEMBER)]
        assert len(names) == 1, f"{scene}: {len(names)} members end with {MEMBER}"
        name = names[0]
        assert not name.startswith("/") and ".." not in Path(name).parts, f"{scene}: unsafe member {name!r}"
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_suffix(".ply.part")
        with z.open(name) as src, part.open("wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 22)
        part.rename(target)
    shutil.rmtree(folder)
    entry.update(relative_ply=str(target.relative_to(DATA)), ply_bytes=target.stat().st_size, ply_sha256=sha256(target),
                 downloaded=True)
    return entry


def verify(manifest: Path) -> int:
    """Re-hash every ply of the manifest; 0 if all sizes and SHA-256 match."""
    record = json.loads(manifest.read_text())
    bad = []
    for scene, e in record["scenes"].items():
        path = DATA / e["relative_ply"]
        ok = path.exists() and path.stat().st_size == e["ply_bytes"] and sha256(path) == e.get("ply_sha256")
        if not ok:
            bad.append(scene)
    print(f"[dl3dv_gs] verify {manifest.name}: {len(record['scenes']) - len(bad)}/{len(record['scenes'])} match; "
          f"mismatched or unhashed {bad}", flush=True)
    return 1 if bad else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="test", choices=["test", "train"])
    parser.add_argument("--verify", action="store_true", help="re-hash every ply and compare with the manifest")
    parser.add_argument("--manifest", default=None, help="manifest path (default: today's name)")
    args = parser.parse_args(argv)
    scenes = official(args.split)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d")
    manifest = Path(args.manifest) if args.manifest else DATA / "manifests" / f"fcgs_official_{args.split}{len(scenes)}_{stamp}.json"
    if args.verify:
        return verify(manifest)
    record = json.loads(manifest.read_text()) if manifest.exists() else {
        "dataset_repo": REPO, "split": args.split, "list": str((LISTS / f"hash_name_{args.split}.txt").relative_to(ROOT)),
        "member": MEMBER, "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "scenes": {}}
    for i, (subset, scene) in enumerate(scenes, 1):
        if scene in record["scenes"] or ply_path(subset, scene).exists():
            if scene not in record["scenes"]:
                record["scenes"][scene] = {"scene_id": scene, "subset": subset, "split": args.split,
                                           "relative_ply": str(ply_path(subset, scene).relative_to(DATA)),
                                           "ply_bytes": ply_path(subset, scene).stat().st_size, "downloaded": False,
                                           "note": "already present before this download"}
            e = record["scenes"][scene]
            if "ply_sha256" not in e and ply_path(subset, scene).exists():
                e.update(ply_sha256=sha256(ply_path(subset, scene)),
                         hashed_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
                manifest.write_text(json.dumps(record, indent=1))
            continue
        t0 = time.time()
        for attempt in (1, 2, 3):
            try:
                record["scenes"][scene] = fetch(subset, scene)
                break
            except Exception as error:                          # noqa: BLE001 (network): retry, then record
                print(f"[dl3dv_gs] {scene[:16]} attempt {attempt}: {type(error).__name__}: {error}", flush=True)
                time.sleep(30 * attempt)
        else:
            record["scenes"][scene] = {"scene_id": scene, "subset": subset, "downloaded": False, "error": "3 attempts"}
        manifest.write_text(json.dumps(record, indent=1))
        e = record["scenes"][scene]
        print(f"[dl3dv_gs] {i}/{len(scenes)} {subset}/{scene[:16]}: archive {e.get('archive_bytes', 0) / 1e9:.2f} GB, "
              f"ply {e.get('ply_bytes', 0) / 1e6:.0f} MB, {time.time() - t0:.0f} s", flush=True)
    manifest.write_text(json.dumps(record, indent=1))
    missing = [s for s, e in record["scenes"].items() if not ply_path(e["subset"], s).exists()]
    print(f"[dl3dv_gs] done: {len(scenes) - len(missing)}/{len(scenes)} present; missing {missing}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
