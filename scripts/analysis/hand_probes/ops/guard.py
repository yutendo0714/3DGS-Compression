"""The guard of guarded_run_ranked.sh as a program of its own, for a guest whose guard has ended (2026-12-27 08:26: the driver did not answer
one of its questions in time; the training went on without it):

    PYTHONPATH=src python3 scripts/analysis/hand_probes/ops/guard.py <pid the guest was started with> <readings in a row>
"""
import os
import signal
import sys
import time

from gsclab.wddm import Card

pid, most, card, bad, top = int(sys.argv[1]), int(sys.argv[2]), Card(), 0, 0.0
while os.path.exists(f"/proc/{pid}"):
    try:
        s = card.segment(card.own)
    except OSError as error:                       # (no answer after several questions: no reading)
        print(time.strftime("%H:%M:%S", time.gmtime()), f"guard: {error}", flush=True)
        time.sleep(10)
        continue
    top = max(top, s["committed"])
    bad = bad + 1 if s["resident"] < 0.97 * s["committed"] or s["committed"] > 22 else 0
    if bad >= most:
        print(time.strftime("%H:%M:%S", time.gmtime()), f"guard: {s['resident']:.2f} of {s['committed']:.2f} GB resident: "
              "the guest is stopped", flush=True)
        os.killpg(pid, signal.SIGKILL)
        break
    time.sleep(2)
print(f"guard: the most the card held was {top:.2f} GB", flush=True)
