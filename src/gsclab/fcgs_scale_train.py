"""E078 (docs/experiments/E078_fcgs_extra_scaling.md): E069's training run (gsclab.fcgs_train, called unchanged: E069's
test phase uses that file) with one more override, train_scenes = n: the run learns from the first n of E069's 480
training scenes (gsclab.fcgs_train.splits' order, the scenes' SHA-256 order). dev and test stay E069's. The arm's other
changes are fcgs_train's own overrides (width, steps); the override stays in the run's config (checkpoint, results).

    python -m gsclab.fcgs_scale_train configs/fcgs/e078.yaml arm=FM seed=0 train_scenes=240 data.model_path=...
"""
import sys

from . import fcgs_train as ft


def limited(n: int):
    """fcgs_train.splits with its training list cut to the first n scenes."""
    original = ft.splits

    def splits(*args, **kwargs):
        s = original(*args, **kwargs)
        assert 0 < n <= len(s["train"]), f"train_scenes={n}: E069 has {len(s['train'])} training scenes"
        return {**s, "train": s["train"][:n]}

    return splits


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    cfg = ft.load_config(argv[0], argv[1:])
    n = int(cfg.get("train_scenes", 480))
    ft.splits = limited(n)
    return ft.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
