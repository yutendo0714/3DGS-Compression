"""E103's look at the sent layer as the encoder makes it (hand_probes/E103/e103_table.py: its arguments, its output) on SPZ's numbers (gsclab.spz_restorer) in the place of FCGS's. A Gaussian's bytes are
those of the format's version 4 on dev's scenes (docs/research_log/2026-12-29_positions_and_spz_values.md). Exploratory, dev only."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "E103"))
import e103_sent
import e103_table as look

from gsclab import spz_restorer

if __name__ == "__main__":
    spz_restorer.install()
    look.fb = e103_sent.fb = spz_restorer.Base()
    look.A_GAUSSIAN = {6.5: 28.2, 5.4: 23.7, 4.3: 20.1}
    look.main()
