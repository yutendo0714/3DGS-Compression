"""Compare every file entry of a zip (by CRC32 and size) with a local directory tree."""
import sys, zipfile, zlib
from pathlib import Path

archive, local_root, prefix_map = sys.argv[1], Path(sys.argv[2]), dict(a.split("=", 1) for a in sys.argv[3:])
ok = missing = mismatch = 0
extra_local = set()
with zipfile.ZipFile(archive) as zf:
    entries = [i for i in zf.infolist() if not i.is_dir()]
    seen = set()
    for info in entries:
        name = info.filename
        for src, dst in prefix_map.items():
            if name.startswith(src):
                name = dst + name[len(src):]
        path = local_root / name
        seen.add(path)
        if not path.exists():
            missing += 1
            if missing <= 5: print("missing:", name)
            continue
        data = path.read_bytes()
        if len(data) != info.file_size or (zlib.crc32(data) & 0xFFFFFFFF) != info.CRC:
            mismatch += 1
            if mismatch <= 5: print("mismatch:", name)
        else:
            ok += 1
    tops = {p.parts[0] for p in (Path(e.filename) for e in entries)}
print(f"zip entries={len(entries)} identical={ok} missing={missing} mismatched={mismatch} top-level={sorted(tops)}")
local_files = [p for p in local_root.rglob("*") if p.is_file()]
extra = [p for p in local_files if p not in seen]
print(f"local files={len(local_files)} not-in-zip={len(extra)}")
for p in extra[:10]: print("  local-only:", p.relative_to(local_root))
