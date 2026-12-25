"""When does Windows lower the budget it gives a process, and to what? (2026-12-25; read only, no GPU memory)

Reads the budget and the memory all processes have committed on the card, 20 times a second. A process without memory (this
one) is told 22.82 GB, the whole card, or a low value. Printed: the most committed while the budget was high and the least
while it was low (a threshold between them), and budget + committed while low (constant: the low budget is what is left).

    .venv/bin/python scripts/analysis/hand_probes/ops/budget_rule.py [seconds]
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))
from gsclab.wddm import Card                                     # noqa: E402

card, rows, end = Card(), [], time.time() + float(sys.argv[1] if len(sys.argv) > 1 else 90)
while time.time() < end:
    a = card.segment(card.own)["committed"]
    b = card.budget()
    s = card.segment(card.own)
    if abs(s["committed"] - a) < 0.02:                            # committed did not move around the budget's reading
        rows.append((b, s["committed"], s["resident"]))
    time.sleep(0.05)
high, low = [r for r in rows if r[0] >= 15], [r for r in rows if r[0] < 15]
q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]
print(time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()), f"{len(rows)} readings, {len(low)} with a low budget; card limit "
      f"{card.segment(card.own)['limit']:.2f} GB")
if high:
    print(f"budget high: committed up to {max(r[1] for r in high):.2f} GB (99 %: {q([r[1] for r in high], .99):.2f})")
if low:
    total = [r[0] + r[1] for r in low]
    print(f"budget low: committed from {min(r[1] for r in low):.2f} GB (1 %: {q([r[1] for r in low], .01):.2f}); budget + "
          f"committed {min(total):.2f} to {max(total):.2f}, median {q(total, .5):.2f}")
print(f"resident / committed: least {min(r[2] / r[1] for r in rows):.4f}")
