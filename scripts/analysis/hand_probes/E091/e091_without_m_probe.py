"""E091 hand probe 7 (descriptive; E091's criteria are unchanged): what E084's own head is still worth under the head that infers the
source of a copy, with probe 3's loop, batches and rows of dev and one live channel per block:

  EPA att    the form att over E084's outputs (the pair that hand probe 4 did not hold: one-channel blocks with the attention)
  EPAD att   without E084's head (gsclab.fcgs_combined_reader.by_distance): the candidates weighed by 1 / d^2, the 16 nearest copied
  EPAD net   the same without the learnt attention

Usage (PYTHONPATH src): python e091_without_m_probe.py cap_gb rows_dir probe2.json out.json [steps [dev files]]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e091_row_context_probe as P3  # noqa: E402
from gsclab.fcgs_combined_reader import CombinedReader  # noqa: E402


def head(form, alone):
    return lambda stream, _form, own, post, seed, past: CombinedReader(stream, form, own, post, seed=seed, past=past, block=1, alone=alone)


P3.ARMS = {"EPA one att": (head("att", False), True, True), "EPAD one att": (head("att", True), True, True), "EPAD one": (head("net", True), True, True)}

if __name__ == "__main__":
    P3.main()
