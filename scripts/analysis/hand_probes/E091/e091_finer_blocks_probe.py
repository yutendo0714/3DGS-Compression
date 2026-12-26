"""E091 hand probe 4 (descriptive; E091's criteria are unchanged): the shape of the head that both infers the source and reads the
row's own errors (EPA of probe 3), with probe 3's loop, batches and rows of dev:

  EPA fine   blocks of 2 live channels for feq and fea and 1 for geo (EPA: 4, the whole channel group and 2)
  EPA one    every live channel by itself
  EPA att    the form att: learnt attentions over the 64 candidates, updated by the row's symbols too
  VPA        the memory keeps the symbols only (E091's control V) under the same head

Usage (PYTHONPATH src): python e091_finer_blocks_probe.py cap_gb rows_dir probe2.json out.json [steps [dev files]]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e091_row_context_probe as P3  # noqa: E402
from gsclab.fcgs_combined_reader import CombinedReader  # noqa: E402


def head(own=True, form="net", **block):
    return lambda stream, _form, _own, post, seed, past: CombinedReader(stream, form, own, post, seed=seed, past=past, block=block.get(stream))


P3.ARMS = {"EPA fine": (head(fea=2, feq=2, geo=1), True, True), "EPA one": (head(fea=1, feq=1, geo=1), True, True),
           "EPA att": (head(form="att"), True, True), "VPA": (head(own=False), True, True)}

if __name__ == "__main__":
    P3.main()
