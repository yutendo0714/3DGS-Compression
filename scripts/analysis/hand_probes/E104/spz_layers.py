"""E103's look at the sent layer (hand_probes/E103/e103_layers.py: its arguments, its output) on SPZ's numbers (gsclab.spz_restorer) in the place of FCGS's. Exploratory, dev only."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "E103"))
import e103_layers as look
import e103_sent

from gsclab import spz_restorer

if __name__ == "__main__":
    spz_restorer.install()
    look.fb = e103_sent.fb = spz_restorer.Base()
    look.main()
