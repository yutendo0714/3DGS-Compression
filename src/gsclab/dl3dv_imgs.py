"""DL3DV-GS-960P's undistorted images and camera poses (Hugging Face DL3DV/DL3DV-GS-960P, imgs_undist/<subset>/<scene
id>.zip, gated, the machine's cached login): the views the dataset's pre-trained 3DGS were fitted to. For rendering
FCGS's decoded scenes (rendering distortion, PSNR): E069's scenes (dev 20 + train 480, the order of
gsclab.fcgs_train.splits) or a list of "<subset>/<scene id>" lines.

Each archive is fetched into its own new staging folder and treated as untrusted: only the expected members are
read (<scene>/images/*.png and <scene>/sparse/0/{cameras,images,points3D}.bin), every path is checked, nothing in it is
run, and the folder is deleted after. Kept in /datasets/DL3DV-GS-960P/imgs_undist/<subset>/<scene id>/{images,sparse/0}.
A manifest records what was fetched (archive size and SHA-256, the number of images, bytes kept).

Checked by hand on 12-15 (one train scene, 55cd9e67891d): the poses (images.bin) are identical to the ones of our own
undistortion in /datasets/DL3DV, but its images are 978 x 543 against these 978 x 544 (cameras.bin here keeps the full
3912 x 2175 intrinsics). These are the images the 3DGS were trained on, so this module keeps them.

    python -m gsclab.dl3dv_imgs --scenes e069            # dev first, then train
    python -m gsclab.dl3dv_imgs --list scenes.txt --name heldout100c
"""
import argparse
import datetime as dt
import hashlib
import json
import re
import shutil
import time
import zipfile
from pathlib import Path

REPO = "DL3DV/DL3DV-GS-960P"
DATA = Path("/datasets/DL3DV-GS-960P")
ROOT = DATA / "imgs_undist"
STAGING = Path("/datasets/_dl3dv_imgs_staging")
E069_MANIFEST = DATA / "manifests" / "fcgs_official_train500_test9_seed20260917.json"
DEV_COUNT = 20                       # gsclab.fcgs_train.DEV_COUNT
SPARSE = ("cameras.bin", "images.bin", "points3D.bin")
IMAGE = re.compile(r"frame_\d{5}\.png")


def e069_scenes(manifest: Path = E069_MANIFEST) -> list[tuple[str, str]]:
    """(subset, scene id) of E069's dev (first) and train scenes, in gsclab.fcgs_train.splits' order (read from the
    manifest here so that this module needs no torch; a test checks the two agree)."""
    m = json.loads(manifest.read_text())
    rows = sorted(m["train"], key=lambda r: hashlib.sha256(r["scene_id"].encode()).hexdigest())
    return [(Path(r["relative_ply"]).parts[1], r["scene_id"]) for r in rows]


def listed(path: Path) -> list[tuple[str, str]]:
    out = []
    for line in path.read_text().splitlines():
        if line.strip():
            subset, scene = line.strip().strip("/").split("/")[-2:]
            out.append((subset, scene))
    return out


def scene_dir(subset: str, scene: str) -> Path:
    return ROOT / subset / scene


def complete(subset: str, scene: str) -> bool:
    d = scene_dir(subset, scene)
    return all((d / "sparse" / "0" / n).exists() for n in SPARSE) and (d / "images").is_dir() \
        and (d / ".complete").exists()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def members(names: list[str], scene: str) -> dict[str, str]:
    """{archive member: relative target} of the members kept; asserts that every member is one of the expected
    names under <scene>/ (no absolute path, no '..')."""
    keep = {}
    for name in names:
        parts = Path(name).parts
        assert not name.startswith("/") and ".." not in parts, f"{scene}: unsafe member {name!r}"
        if name.endswith("/"):
            continue
        assert parts[0] == scene, f"{scene}: member outside the scene folder {name!r}"
        rel = parts[1:]
        if len(rel) == 2 and rel[0] == "images" and IMAGE.fullmatch(rel[1]):
            keep[name] = "/".join(rel)
        elif len(rel) == 3 and rel[:2] == ("sparse", "0") and rel[2] in SPARSE:
            keep[name] = "/".join(rel)
        elif len(rel) == 3 and rel[:2] == ("sparse", "0") and rel[2] == "points3D.ply":
            continue                                             # the same points as points3D.bin
        else:
            raise AssertionError(f"{scene}: unexpected member {name!r}")
    return keep


def fetch(subset: str, scene: str) -> dict:
    from huggingface_hub import hf_hub_download

    folder = STAGING / scene
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    source = f"imgs_undist/{subset}/{scene}.zip"
    archive = Path(hf_hub_download(repo_id=REPO, filename=source, repo_type="dataset", local_dir=str(folder)))
    entry = {"scene_id": scene, "subset": subset, "source_archive": source, "archive_bytes": archive.stat().st_size,
             "archive_sha256": sha256(archive)}
    target = scene_dir(subset, scene)
    if target.exists():
        shutil.rmtree(target)                                    # a partial earlier attempt
    kept = 0
    with zipfile.ZipFile(archive) as z:
        keep = members(z.namelist(), scene)
        for name, rel in keep.items():
            out = target / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as src, out.open("wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 22)
            kept += out.stat().st_size
    shutil.rmtree(folder)
    images = sum(1 for rel in keep.values() if rel.startswith("images/"))
    assert all((target / "sparse" / "0" / n).exists() for n in SPARSE), f"{scene}: sparse/0 incomplete"
    (target / ".complete").write_text(dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds") + "\n")
    entry.update(images=images, kept_bytes=kept, relative_dir=str(target.relative_to(DATA)), downloaded=True)
    return entry


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--scenes", choices=["e069"], help="E069's dev (first) and train scenes")
    source.add_argument("--list", type=Path, help='a file of "<subset>/<scene id>" lines')
    parser.add_argument("--name", help="the manifest's name (default: e069, or the list's stem)")
    parser.add_argument("--limit", type=int, default=0, help="fetch at most this many scenes (0: all)")
    args = parser.parse_args(argv)
    scenes = e069_scenes() if args.scenes else listed(args.list)
    name = args.name or (args.scenes if args.scenes else args.list.stem)
    manifest = DATA / "manifests" / f"imgs_undist_{name}.json"
    record = json.loads(manifest.read_text()) if manifest.exists() else {
        "dataset_repo": REPO, "name": name, "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "scenes": {}}
    fetched = 0
    for i, (subset, scene) in enumerate(scenes, 1):
        if complete(subset, scene):
            continue
        if args.limit and fetched >= args.limit:
            break
        t0 = time.time()
        for attempt in (1, 2, 3):
            try:
                record["scenes"][scene] = fetch(subset, scene)
                break
            except Exception as error:                          # noqa: BLE001 (network): retry, then record
                print(f"[dl3dv_imgs] {scene[:16]} attempt {attempt}: {type(error).__name__}: {error}", flush=True)
                time.sleep(30 * attempt)
        else:
            record["scenes"][scene] = {"scene_id": scene, "subset": subset, "downloaded": False, "error": "3 attempts"}
        fetched += 1
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps(record, indent=1))
        e = record["scenes"][scene]
        print(f"[dl3dv_imgs] {i}/{len(scenes)} {subset}/{scene[:16]}: archive {e.get('archive_bytes', 0) / 1e9:.2f} GB, "
              f"{e.get('images', 0)} images, {time.time() - t0:.0f} s", flush=True)
    missing = [s for sub, s in scenes if not complete(sub, s)]
    print(f"[dl3dv_imgs] done: {len(scenes) - len(missing)}/{len(scenes)} present; missing {len(missing)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
