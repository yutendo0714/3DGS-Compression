"""battery_log.py: the laptop's battery as Windows shows it to WSL (/sys/class/power_supply), a line a minute into logs/battery.jsonl. The card's power limit falls from about 150 W to 55 W for an hour and
more at a time (logs/gpu_health.jsonl since 12-25, W&B's system metrics); this tells whether that goes with the battery being charged again after the adapter could not carry the whole load. Reads three
small files; asks neither the card nor the driver.   tmux new-session -d -s battery "exec .venv/bin/python scripts/analysis/hand_probes/ops/battery_log.py" """
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SUPPLY = Path("/sys/class/power_supply")


def value(path: Path):
    try:
        text = path.read_text().strip()
    except OSError:
        return None
    return int(text) if text.lstrip("-").isdigit() else text


while True:
    line = {"at": time.strftime("%FT%T", time.gmtime()), "ac": value(SUPPLY / "AC1/online"), **{k: value(SUPPLY / "BAT1" / k) for k in ("status", "capacity", "energy_now", "energy_full", "power_now")},
            "load": float(Path("/proc/loadavg").read_text().split()[0])}
    with open(ROOT / "logs" / "battery.jsonl", "a") as f:
        f.write(json.dumps(line) + "\n")
    time.sleep(60)
