"""The DL3DV scenes the shared parts are learnt on (E041, E045, E047: six scenes; E046: 24).

- E035_SCENES: the eight scenes E035 learnt its shared render MLPs on (/datasets/DL3DV, in its list order); E041
  took the first six (the last two have 46-56 万 anchors after Scaffold-GS 15K).
- candidates(): every other DL3DV scene, sorted by name and then permuted by numpy's default_rng(seed): the order
  E046 takes its 18 new scenes in (a scene is skipped when its official Scaffold-GS 15K fails or has more than
  MAX_ANCHORS anchors, as E041 left out E035's last two).
- anchors(ply): the number of anchors of a Scaffold-GS stage (its point_cloud.ply header);
- select(stages, count): walks the candidates in order over a folder of Scaffold-GS 15K stages
  (<stages>/<name[:16]>/point_cloud/iteration_15000, or a file `failed` there): the next candidate that has
  neither (it needs its stage), or None once `count` are accepted; and the record of accepted and skipped scenes.
  The pretraining's scenes are E041's six (with E041's lambdas) and then the accepted ones in order, their lambdas
  0.0006, 0.002, 0.008 in turn.

    python -m gsclab.dl3dv                                     # the candidates in order, one name per line
    python -m gsclab.dl3dv next <stages> 18                    # the next scene that needs its stage ('' when done)
    python -m gsclab.dl3dv write <stages> 18 <out.json>        # the record, once done
    python -m gsclab.dl3dv field <out.json> sources|scaffolds|lambdas    # a bracketed list for the configs
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path("/datasets/DL3DV")
E035_SCENES = ("074b65972001df859504b51561de914b800856c49debd41ded904ed1b2e196bd",
               "43975facb299a5806ef8dff56bef08a7992c23fc6246aff203e1894b8c56a334",
               "6fbb0354e2b939279dfe3e25a1d94217e9daa94da7377efeb0a39ded1dfe27ad",
               "9689fea83d4cb285a0c58c9fa4fab8d6bc7c24ccd304b40a1f6dd894856ea1fe",
               "a9b62a7796b03c591b1cf55f4dcd7b26e39853eb4ab9c1ea7143785a269feeee",
               "bc292846ddda1896ed49dca9adb6d12b997a84846b53e4b4d13d150dbd4ae123",
               "bd0f9df661fc4a9fb14fa4283c929030ecf92bda6e774ea679f7c3298158970e",
               "c54e29f37afa1e39674e91579ec6738eb24ca300acc7c50b5ab02b0f626d8569")
E041_SCENES = E035_SCENES[:6]
SEED = 20261123
MAX_ANCHORS = 400_000


def candidates(root=ROOT, seed: int = SEED) -> list[str]:
    """The DL3DV scenes outside E035's eight, sorted by name, in the order of default_rng(seed).permutation."""
    names = sorted(n for n in os.listdir(root) if (Path(root) / n).is_dir() and n not in E035_SCENES)
    return [names[i] for i in np.random.default_rng(seed).permutation(len(names))]


def anchors(ply) -> int:
    """The vertex count in a binary PLY's header (a Scaffold-GS point_cloud.ply: one vertex per anchor)."""
    with open(ply, "rb") as file:
        for line in file:
            if line.startswith(b"element vertex"):
                return int(line.split()[2])
            if line.strip() == b"end_header":
                break
    raise ValueError(f"no vertex count in {ply}")


def stage(stages, name: str) -> Path:
    return Path(stages) / name[:16] / "point_cloud" / "iteration_15000"


def select(stages, count: int, root=ROOT, seed: int = SEED) -> tuple[str | None, dict]:
    """(the next candidate without a stage or a `failed` mark, or None once `count` are accepted; the record)."""
    accepted, skipped = [], []
    for name in candidates(root, seed):
        if len(accepted) == count:
            break
        path = stage(stages, name)
        if (path.parent.parent / "failed").exists():
            skipped.append({"scene": name, "reason": "Scaffold-GS 15K failed"})
        elif (path / "extra_params.pt").exists():
            n = anchors(path / "point_cloud.ply")
            if n > MAX_ANCHORS:
                skipped.append({"scene": name, "anchors": n, "reason": f"more than {MAX_ANCHORS} anchors"})
            else:
                accepted.append({"scene": name, "anchors": n})
        else:
            return name, {}
    if len(accepted) < count:
        raise RuntimeError(f"only {len(accepted)} of {count} DL3DV scenes can be taken")
    return None, {"seed": seed, "max_anchors": MAX_ANCHORS, "accepted": accepted, "skipped": skipped}


def pretraining_scenes(record: dict, stages, e041_stages, root=ROOT) -> dict:
    """The pretraining's sources, scaffolds and lambdas: E041's six scenes (E041's lambdas) and the accepted ones."""
    lambdas = ("0.0006", "0.002", "0.008")
    names = [*E041_SCENES, *(a["scene"] for a in record["accepted"])]
    return {"sources": [str(Path(root) / n) for n in names],
            "scaffolds": [str(stage(e041_stages, n)) for n in E041_SCENES]
                         + [str(stage(stages, a["scene"])) for a in record["accepted"]],
            "lambdas": [lambdas[i % 3] for i in range(len(E041_SCENES))]
                       + [lambdas[i % 3] for i in range(len(record["accepted"]))]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", choices=("next", "write", "field"))
    parser.add_argument("args", nargs="*")
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--e041-stages", default=str(Path(__file__).resolve().parents[2] / "outputs" / "E041"
                                                    / "scaffold15k" / "dl3dv"))
    args = parser.parse_args(argv)
    if args.command is None:
        print("\n".join(candidates(args.root)))
    elif args.command == "next":
        name, _ = select(args.args[0], int(args.args[1]), args.root)
        print(name or "")
    elif args.command == "write":
        stages, count, out = args.args
        name, record = select(stages, int(count), args.root)
        assert name is None, f"{name} still needs its Scaffold-GS 15K"
        record.update(pretraining_scenes(record, stages, args.e041_stages, args.root))
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(record, indent=2))
        print(f"{len(record['sources'])} scenes ({len(record['skipped'])} skipped) -> {out}")
    else:
        path, key = args.args
        print("[" + ",".join(json.loads(Path(path).read_text())[key]) + "]")


if __name__ == "__main__":
    main()
