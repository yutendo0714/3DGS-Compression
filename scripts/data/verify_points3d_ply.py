"""Check that each scene's sparse/0/points3D.ply equals COSA-GS's own conversion of points3D.bin."""
import sys, tempfile
from pathlib import Path
import numpy as np
from plyfile import PlyData
sys.path.insert(0, ".")  # run with CWD = third_party/COSA-GS
from scene.colmap_loader import read_points3D_binary
from scene.dataset_readers import storePly

for scene in map(Path, sys.argv[1:]):
    existing = scene / "sparse/0/points3D.ply"
    if not existing.exists():
        print(f"{scene}: no points3D.ply (loader will create it)")
        continue
    xyz, rgb, _ = read_points3D_binary(str(scene / "sparse/0/points3D.bin"))
    with tempfile.TemporaryDirectory() as tmp:
        reference = Path(tmp) / "ref.ply"
        storePly(str(reference), xyz, rgb)
        a = PlyData.read(str(existing))["vertex"].data
        b = PlyData.read(str(reference))["vertex"].data
    same = a.dtype == b.dtype and a.shape == b.shape and all(np.array_equal(a[n], b[n]) for n in a.dtype.names)
    print(f"{scene}: {'IDENTICAL to COSA conversion' if same else 'DIFFERENT'} ({len(a)} points)")
