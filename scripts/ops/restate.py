"""restate.py <guest> <gb>: the reservation of one of my own guests, written anew in one step."""
import json, os, sys
f = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"../../logs/gpu_reservations/{sys.argv[1]}.json")
d = json.load(open(f)); old = d["gb"]; d["gb"] = float(sys.argv[2])
open(f + ".tmp", "w").write(json.dumps(d)); os.replace(f + ".tmp", f)
print(sys.argv[1], old, "->", d["gb"])
