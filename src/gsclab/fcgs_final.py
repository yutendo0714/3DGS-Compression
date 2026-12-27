"""gsclab.fcgs_combined_train for the heads that came after E092's: the refined ones (gsclab.fcgs_refined_reader: letters after a `+`), their third stage in whole scenes too
(gsclab.fcgs_third_stage), and the ways of learning while decoding of gsclab.fcgs_replay (the words after an `@`):

    EPADKGL.att+T                                              a refined head as it was trained;
    EPADKGL.att+T@head=1e-3+fm=1e-4+ramp=64+replay=3           the same, going on learning on the rows that are decoded, three more steps on earlier rows for each step on new ones;
    ...+fresh=1                                                the same steps from weights that no other scene has taught.

E092's modules stay as they are while its runs last (their files' digests are in its results), so what is new is put in their place here (`install`), for this module's runs
and for gsclab.fcgs_combined_codec's and fcgs_quick_codec's arms.

Usage: python -m gsclab.launch --exp E093 --name ... --module gsclab.fcgs_final --config configs/fcgs/<cfg>.yaml -- mode=... (as fcgs_combined_train)
"""
from __future__ import annotations

from . import fcgs_combined_train as CT
from . import fcgs_passes, fcgs_replay, fcgs_third_stage
from .fcgs_error_memory import STREAMS
from .fcgs_head_learning import split
from .fcgs_refined_train import reader_of


def asked_readers(path: str, arms: list[str], everywhere: list[str], share: int, extras_of) -> tuple[dict, dict, object]:
    """fcgs_combined_train.asked_readers for the ways of learning of gsclab.fcgs_replay too."""
    names = {a: split(a) for a in arms}
    trained, cfg = CT.load_readers(path, list(dict.fromkeys(base for base, _ in names.values())))
    frozen = extras_of(cfg)
    out, known = {}, {s: fcgs_replay.stores() for s in STREAMS}         # (the decoded rows, once for all arms)
    for a, (base, learn) in names.items():
        assert not learn or not share or a in everywhere, f"{a} learns on every file: it cannot be measured on a share of them"
        out[a] = learning(trained[base], learn, frozen[1], cfg, base, known) if learn else trained[base]
    return out, cfg, frozen


def learning(readers: dict, learn: dict, extras: dict, cfg: dict, base: str, known: dict | None = None) -> dict:
    """The trained readers of the arm `base` as readers that go on learning."""
    def fresh(stream: str):
        r = reader_of(base, stream, cfg["memory"], int(cfg["seed"]), cfg)
        return r.to(next(readers[stream].parameters()).device).eval().requires_grad_(False)

    return fcgs_replay.learning(readers, learn, extras, cfg, CT.file_rows_of(cfg), fresh, known)


def install() -> None:
    CT.reader_of, CT.asked_readers, fcgs_passes.answer = reader_of, asked_readers, fcgs_third_stage.answer


def main(argv=None) -> int:
    install()
    return CT.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
