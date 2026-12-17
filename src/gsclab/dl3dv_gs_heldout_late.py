"""Held-out sets of the FCGS line drawn after heldout100e, each by its experiment's pre-registered rule (written in the
note before any run; this module only implements it). gsclab.dl3dv_gs_heldout_more (heldout100b .. e) is not
changed while E085's queue uses it: this module adds the later sets to its table in this process and uses its
functions (the same pool, draw, file, fetch and verify):

  heldout100f  E086's phase 2 (docs/experiments/E086_fcgs_posterior_source.md): FCGS's official training list minus
               E069's 500 scenes, heldout100 and heldout100b .. e (5,839 scenes), sorted by scene id,
               default_rng(20261219).choice(5839, 100, replace=False), listed in pool order.

    python -m gsclab.dl3dv_gs_heldout_late pools
    python -m gsclab.dl3dv_gs_heldout_late draw heldout100f      # configs/fcgs/heldout100f.json (b .. e first if absent)
    python -m gsclab.dl3dv_gs_heldout_late fetch heldout100f --staging <folder>
    python -m gsclab.dl3dv_gs_heldout_late verify heldout100f
"""
from . import dl3dv_gs_heldout_more as more

LATE = {
    "heldout100f": (20261219, ("heldout100", "heldout100b", "heldout100c", "heldout100d", "heldout100e"), "E086", 5839),
}
more.DRAWS.update(LATE)

pool, picked, plys, path_of, write_draw = more.pool, more.picked, more.plys, more.path_of, more.write_draw


def draw_with_earlier(name: str) -> int:
    """Write the earlier sets' files by their rules if they are absent (their scenes are not fetched), then this one."""
    for earlier in LATE[name][1]:
        if earlier != "heldout100" and not path_of(earlier).exists():
            more.write_draw(earlier)
    return write_draw(name)


def main(argv=None) -> int:
    import sys

    argv = sys.argv[1:] if argv is None else argv
    if len(argv) >= 2 and argv[0] == "draw" and argv[1] in LATE:
        return draw_with_earlier(argv[1])
    return more.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
