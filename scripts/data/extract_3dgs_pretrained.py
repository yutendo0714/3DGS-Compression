"""Checks and extracts the official 3DGS pretrained models (models.zip, scripts/data/fetch_3dgs_pretrained.sh).

The archive is downloaded data, so it is untrusted: run this with `python -I` from outside the archive's directory.
Nothing in the archive is executed or evaluated (cfg_args is kept as text). The archive's members must be exactly
the expected ones: 13 scene directories, each holding cameras.json, cfg_args, input.ply, and
point_cloud/iteration_{7000,30000}/point_cloud.ply, plus the directory entries. The run stops on:

- a name that is absolute, holds '..' or a backslash, or names a scene outside the 13,
- a symbolic link,
- a missing or extra member.

Each file is streamed to a temporary name in the output directory and renamed once whole. zipfile checks the member's
CRC-32 at its end and raises on a mismatch. The manifest records every file's size, CRC-32 and SHA-256, each PLY's
header (vertex count, properties) and each cfg_args text.

    .venv/bin/python -I scripts/data/extract_3dgs_pretrained.py /datasets/3DGS-pretrained/_archives/models.zip \\
        /datasets/3DGS-pretrained/models /datasets/3DGS-pretrained/manifests/models_zip.json
"""
import hashlib
import json
import os
import stat
import sys
import time
import zipfile
from pathlib import Path

URL = "https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/pretrained/models.zip"
SIZE = 14660630999
SCENES = ("bicycle", "bonsai", "counter", "flowers", "garden", "kitchen", "room", "stump", "treehill",   # Mip-NeRF 360
          "train", "truck",                                                                              # Tanks and Temples
          "drjohnson", "playroom")                                                                       # Deep Blending
FILES = ("cameras.json", "cfg_args", "input.ply", "point_cloud/iteration_7000/point_cloud.ply",
         "point_cloud/iteration_30000/point_cloud.ply")
DIRS = ("", "point_cloud/", "point_cloud/iteration_7000/", "point_cloud/iteration_30000/")
CHUNK = 1 << 24


def expected() -> tuple[set, set]:
    files = {f"{s}/{f}" for s in SCENES for f in FILES}
    dirs = {f"{s}/{d}" for s in SCENES for d in DIRS}
    return files, dirs


def check_names(z: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    files, dirs = expected()
    seen = set()
    out = []
    for info in z.infolist():
        name = info.filename
        parts = name.split("/")
        if name.startswith("/") or "\\" in name or ".." in parts or (len(name) > 1 and name[1] == ":"):
            raise SystemExit(f"unsafe name in the archive: {name!r}")
        mode = (info.external_attr >> 16) & 0o170000
        if mode == stat.S_IFLNK:
            raise SystemExit(f"symbolic link in the archive: {name!r}")
        if name in seen:
            raise SystemExit(f"member named twice: {name!r}")
        seen.add(name)
        if name in dirs:
            continue
        if name not in files:
            raise SystemExit(f"unexpected member: {name!r}")
        out.append(info)
    missing = sorted((files | dirs) - seen)
    if missing:
        raise SystemExit(f"members missing: {missing[:10]}")
    return out


def ply_header(path: Path) -> dict:
    """The ASCII header of a PLY file: its format, each element's count and properties."""
    with path.open("rb") as f:
        head = f.read(65536)
    end = head.find(b"end_header\n")
    if not head.startswith(b"ply\n") or end < 0:
        return {"error": "no PLY header"}
    lines = head[:end].decode("ascii", errors="replace").splitlines()[1:]
    out = {"format": None, "elements": {}, "header_bytes": end + len(b"end_header\n")}
    current = None
    for line in lines:
        words = line.split()
        if not words:
            continue
        if words[0] == "format":
            out["format"] = " ".join(words[1:])
        elif words[0] == "element" and len(words) == 3:
            current = words[1]
            out["elements"][current] = {"count": int(words[2]), "properties": []}
        elif words[0] == "property" and current is not None:
            out["elements"][current]["properties"].append(" ".join(words[1:]))
    return out


def main(argv: list[str]) -> int:
    archive, root, manifest = Path(argv[1]), Path(argv[2]), Path(argv[3])
    size = archive.stat().st_size
    if size != SIZE:
        raise SystemExit(f"{archive}: {size} bytes, not {SIZE}")
    sha_file = archive.with_name(archive.name + ".sha256")
    archive_sha = sha_file.read_text().split()[0] if sha_file.exists() else None
    root.mkdir(parents=True, exist_ok=True)
    records = []
    t0 = time.time()
    with zipfile.ZipFile(archive) as z:
        infos = check_names(z)
        print(f"{len(infos)} files to extract, {sum(i.file_size for i in infos)} bytes", flush=True)
        for k, info in enumerate(infos, 1):
            dest = root / info.filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".part")
            h = hashlib.sha256()
            n = 0
            with z.open(info) as src, tmp.open("wb") as out:      # ZipExtFile checks the CRC-32 at the end
                while True:
                    block = src.read(CHUNK)
                    if not block:
                        break
                    h.update(block)
                    out.write(block)
                    n += len(block)
            if n != info.file_size:
                raise SystemExit(f"{info.filename}: {n} bytes extracted, the archive says {info.file_size}")
            os.replace(tmp, dest)
            rec = {"name": info.filename, "size": n, "crc32": f"{info.CRC:08x}", "sha256": h.hexdigest()}
            if dest.suffix == ".ply":
                rec["ply"] = ply_header(dest)
            if dest.name == "cfg_args":
                rec["text"] = dest.read_text(errors="replace").strip()
            records.append(rec)
            print(f"[{k}/{len(infos)}] {info.filename} {n} bytes ({time.time() - t0:.0f} s)", flush=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({
        "source": URL, "archive": str(archive), "archive_bytes": size, "archive_sha256": archive_sha,
        "last_modified": "Wed, 05 Jul 2023 22:10:27 GMT", "extracted": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "root": str(root), "scenes": list(SCENES), "files": records}, indent=1) + "\n")
    print(f"manifest: {manifest}; {len(records)} files, every CRC-32 checked", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
