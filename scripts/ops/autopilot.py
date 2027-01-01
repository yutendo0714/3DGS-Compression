"""The registered experiments in their order without Claude, and the one alarm clock that wakes Claude when it is needed (docs/HANDOFF.md).

  scripts/train/tmux_run.sh autopilot .venv/bin/python scripts/ops/autopilot.py run     starts the steps of configs/autopilot.yaml as room allows, starts a failed one again, writes logs/autopilot/STATUS.md.
                                                                               After a restart of the machine this one command brings everything back (every step goes on from what it has finished)
  .venv/bin/python scripts/ops/autopilot.py status                                      that page as it is now
  .venv/bin/python scripts/ops/autopilot.py wait                                        as a background task of a Claude session: it ends, and so wakes the session, when there is something to do. At once if
                                                                               nothing can go on without Claude; otherwise `quiet_hours` after it was started at the earliest, with all that has come
                                                                               together by then. Only the newest one counts: an older one (of a session that was left open) sleeps on and wakes nobody
  .venv/bin/python scripts/ops/autopilot.py again <step>                       what failed three times may be tried again (after its cause has been mended)
  .venv/bin/python scripts/ops/autopilot.py hold | go                                   start nothing new (what runs, runs on) | go on

No torch, and no question to the card (no nvidia-smi: gsclab.wddm says why). Steps are tmux sessions of scripts/train/tmux_run.sh; the queues find room on the card among themselves (gsclab.gpuroom).
"""
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/autopilot.yaml"
HOME = ROOT / "logs/autopilot"
AGAIN_S, TRIES, GAP_S = 900, 3, 300               # a failed step is started again after so long, so often; between two starts (the first asks for its room before the second does)
STILL_S, DEAD_S = 4 * 3600, 1800                  # nothing written by any running step for so long, the autopilot's own sign of life so old: trouble
MARK = {"done": "済", "running": "実行中", "failed": "失敗", "ready": "次に始める", "waiting": "前の実験を待つ", "again": "やり直しを待つ"}


def utc(at=None) -> str:
    return time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(at))


def alive(session: str) -> bool:
    """Whether the session exists and its command still runs (ended ones stay listed)."""
    r = subprocess.run(["tmux", "list-panes", "-t", f"={session}:", "-F", "#{pane_dead}"], capture_output=True, text=True)
    return r.returncode == 0 and "0" in r.stdout.split()


def tail(session: str, size: int = 200_000) -> str:
    path = ROOT / f"logs/{session}.log"
    if not path.exists():
        return ""
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - size))
        return f.read().decode(errors="replace")


def finished(step: dict) -> bool:
    """`files`: they all exist; `line`: the step's log holds it."""
    return all((ROOT / f).exists() for f in step["files"]) if "files" in step else step["line"] in tail(step["name"])


def parts(step: dict) -> list[Path]:
    return [p for pattern in step.get("parts", []) for p in ROOT.glob(pattern)]


def progress(step: dict) -> str:
    """The finished runs out of all (`parts`, `of`), and how far a running training is (the last record of the newest file of `metrics`, out of `steps`)."""
    said = [f"{len(parts(step))}/{step['of']}"] if "of" in step else []
    files = sorted((p for pattern in step.get("metrics", []) for p in ROOT.glob(pattern)), key=lambda p: p.stat().st_mtime)
    if files:
        with files[-1].open("rb") as f:
            f.seek(max(0, files[-1].stat().st_size - 20_000))
            found = re.findall(r'"iteration": (\d+)', f.read().decode(errors="replace"))
        said += [f"{int(found[-1]):,}/{step['steps']:,}歩"] if found else []
    return "、".join(said)


def launch(step: dict) -> None:
    subprocess.run(["tmux", "kill-session", "-t", f"={step['name']}"], capture_output=True)        # (an ended one that is still listed)
    subprocess.run(["scripts/train/tmux_run.sh", step["name"], *shlex.split(step["run"])], cwd=ROOT, check=True)


def event(step: str, kind: str, text: str, urgent: bool = False) -> None:
    with (HOME / "events.jsonl").open("a") as f:
        f.write(json.dumps({"at": utc(), "step": step, "kind": kind, "text": text, "urgent": urgent}, ensure_ascii=False) + "\n")
    print(f"[{utc()}] {step}: {kind}. {text}", flush=True)


def turn(config: dict, state: dict, now: float, hold: bool) -> dict:
    """One look at every step: what ended is noted, what failed is started again, and what has room is started. Returns the steps' states by name."""
    steps, known, seen = config["step"], state.setdefault("steps", {}), {}
    for s in steps:
        k = known.setdefault(s["name"], {"tries": 0, "state": "waiting"})
        if k["state"] in ("done", "failed") and not alive(s["name"]):
            seen[s["name"]] = k["state"]
        elif alive(s["name"]):
            seen[s["name"]] = "running"
        elif finished(s):
            seen[s["name"]] = "done"
            event(s["name"], "done", s.get("todo", ""))
        elif k["state"] == "running":                                        # it ended without its sign
            k["tries"], k["ended"] = k["tries"] + 1, now
            last = [x for x in tail(s["name"], 20_000).splitlines() if x.strip()][-3:]
            seen[s["name"]] = "failed" if k["tries"] >= TRIES else "again"
            if k["tries"] >= TRIES:
                event(s["name"], "failed", f"{TRIES}回終わった（logs/{s['name']}.log）：" + " / ".join(x[:160] for x in last))
        else:
            seen[s["name"]] = "again" if k["tries"] else "waiting"
    busy = {kind: sum(seen[s["name"]] == "running" and s.get("kind", "queue") == kind for s in steps) for kind in ("queue", "guest")}
    for s in steps:
        if seen[s["name"]] not in ("waiting", "again") or not all(seen[n] == "done" for n in s.get("needs", [])):
            continue
        seen[s["name"]] = "again" if seen[s["name"]] == "again" else "ready"
        kind, k = s.get("kind", "queue"), known[s["name"]]
        if hold or busy[kind] >= config[f"{kind}s_at_once"] or now - state.get("started", 0) < GAP_S or (k["tries"] and now - k["ended"] < AGAIN_S):
            continue
        launch(s)
        state["started"], busy[kind], seen[s["name"]] = now, busy[kind] + 1, "running"
        print(f"[{utc()}] {s['name']}: started", flush=True)
    for name, v in seen.items():
        known[name]["state"] = v
    nothing = not any(v in ("running", "ready", "again") for v in seen.values()) and not hold
    what = "all" if all(v == "done" for v in seen.values()) else "stuck"
    if nothing and state.get("nothing") != what:
        event("autopilot", what, "並べた実験は、全部終わった。次を並べる" if what == "all" else "Claudeなしで始められる実験がない（失敗を直すか、次を並べる）。カードが遊ぶ", urgent=True)
    state["nothing"] = what if nothing else ""
    return seen


def newest(config: dict, state: dict, seen: dict) -> float:
    """When a running step last wrote something: its log, or one of the files named in `metrics`; or when the last one was started."""
    at = [state.get("started", 0.0)]
    for s in config["step"]:
        if seen[s["name"]] == "running":
            at += [p.stat().st_mtime for p in [ROOT / f"logs/{s['name']}.log", *(q for pattern in s.get("metrics", []) for q in ROOT.glob(pattern))] if p.exists()]
    return max(at)


def page(config: dict, seen: dict, hold: bool) -> str:
    rows = ["| 実験 | 状態 | 進み | ログの最後の行 |", "|---|---|---|---|"]
    for s in config["step"]:
        v = seen.get(s["name"], "waiting")
        last = next((x for x in reversed(tail(s["name"], 20_000).splitlines()) if x.strip()), "") if v in ("running", "failed", "again") else ""
        rows.append(f"| {s['name']}：{s['title']} | {MARK[v]} | {progress(s)} | {last[:110].replace('|', '/')} |")
    return f"# 実験の状態（{utc()}。自動で書いている）\n\n" + ("**止めてある（新しい実験を始めない）**\n\n" if hold else "") + "\n".join(rows) + "\n"


def ensure(config: dict) -> None:
    """The keeper of empty places (without it long trainings leave the card at every end of a queue's job; it ends after 48 hours) and the records of the machine's state."""
    for name, command in config.get("beside", {}).items():
        if not alive(name):
            subprocess.run(["tmux", "kill-session", "-t", f"={name}"], capture_output=True)
            subprocess.run(["tmux", "new-session", "-d", "-s", name, f"cd {ROOT} && {command} >> logs/{name}.log 2>&1"], check=True)
            print(f"[{utc()}] {name}: started", flush=True)


def write(path: Path, text: str) -> None:
    path.with_suffix(".new").write_text(text)
    os.replace(path.with_suffix(".new"), path)


def read_state() -> dict:
    path = HOME / "state.json"
    return json.loads(path.read_text()) if path.exists() else {}


def run() -> None:
    state, still = read_state(), False
    subprocess.run([".venv/bin/python", "scripts/ops/clear_reservations.py"], cwd=ROOT)
    while True:
        config, hold, now = yaml.safe_load(CONFIG.read_text()), (HOME / "HOLD").exists(), time.time()       # (the list may be changed while it runs)
        ensure(config)
        if (HOME / "AGAIN").exists():                                         # (`again`: as if they had never been tried)
            for name in (HOME / "AGAIN").read_text().split():
                state.get("steps", {}).pop(name, None)
            (HOME / "AGAIN").unlink()
        seen = turn(config, state, now, hold)
        quiet = any(v == "running" for v in seen.values()) and now - newest(config, state, seen) > STILL_S
        if quiet and not still:
            event("autopilot", "still", f"動いているはずの実験が、{STILL_S // 3600}時間、何も書いていない", urgent=True)
        still, state["beat"] = quiet, now
        write(HOME / "state.json", json.dumps(state))
        write(HOME / "STATUS.md", page(config, seen, hold))
        time.sleep(60)


def wait() -> None:
    config, me, began = yaml.safe_load(CONFIG.read_text()), str(os.getpid()), time.time()
    waiter, shown, events = HOME / "waiter", HOME / "shown", HOME / "events.jsonl"
    waiter.write_text(me)
    while True:
        if waiter.read_text() != me:                                         # another session is the one to be woken
            time.sleep(600)
            continue
        lines = events.read_text().splitlines() if events.exists() else []
        new = [json.loads(x) for x in lines[int(shown.read_text()) if shown.exists() else 0:]]
        # (an end that asks for nothing, such as a training's that another step waits for, wakes nobody)
        gone = time.time() - read_state().get("beat", began) > DEAD_S
        hours = (time.time() - began) / 3600
        if gone or any(e["urgent"] for e in new) or (any(e["text"] for e in new) and hours >= config["quiet_hours"]) or hours >= config["longest_hours"]:
            break
        time.sleep(60)
    shown.write_text(str(len(lines)))
    print("自動運転が止まっている：tmuxのautopilotを見る" if gone else f"Claudeを起こす：{len(new)}件（眠ってから{hours:.1f}時間）")
    for e in new:
        print(f"- {e['at']} {e['step']} {e['kind']}：{e['text']}")
    print((HOME / "STATUS.md").read_text() + "\n手順は docs/HANDOFF.md の「起きたら」")


def main() -> None:
    HOME.mkdir(parents=True, exist_ok=True)
    what = sys.argv[1] if len(sys.argv) > 1 else "status"
    if what in ("hold", "go"):
        (HOME / "HOLD").touch() if what == "hold" else (HOME / "HOLD").unlink(missing_ok=True)
    elif what == "again":
        with (HOME / "AGAIN").open("a") as f:
            f.write(" ".join(sys.argv[2:]) + "\n")
    elif what == "status":
        config, state = yaml.safe_load(CONFIG.read_text()), read_state()
        print(page(config, {n: k["state"] for n, k in state.get("steps", {}).items()}, (HOME / "HOLD").exists()))
        print(f"自動運転の最後の印：{utc(state['beat'])}" if "beat" in state else "自動運転は、まだ始まっていない")
    else:
        {"run": run, "wait": wait}[what]()


if __name__ == "__main__":
    main()
