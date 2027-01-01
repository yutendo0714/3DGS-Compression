"""What SPZ's own choice of bits for the harmonics buys on dev's scenes: hand_probes/E103/e103_exchange.py (its arguments, its output) with the format's settings in the place of FCGS's rates. Exploratory, dev only.
The sizes are those of the format's version 4 on two dev scenes (docs/research_log/2026-12-29_positions_and_spz_values.md), on the mean."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "E103"))
import e103_exchange as look

from gsclab import spz_restorer

if __name__ == "__main__":
    spz_restorer.SETTINGS |= {7.6: (7, 6), 3.2: (3, 2)}
    spz_restorer.install()
    look.fb, look.RATES = spz_restorer.Base(), (7.6, 6.5, 5.4, 4.3)
    look.BYTES = {"SPZ 4": (33.03, 28.20, 23.79, 20.11)}
    look.main()
