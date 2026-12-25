"""Going on with a stopped training exactly where it was, for training loops that a second run repeats bit for bit
(the plan's rule of 2026-12-19 04:29: a resumed training must equal an uninterrupted one, or start from step 1).

E074's loop (gsclab.fcgs_geo_train) repeats: after the reboot of 2026-12-25 two trainings started again from step 1 gave
every record of the stopped ones to the last digit. E084's loop does not (its rows depend on the threads' timing), so it
does not use this.

The loop hands over everything that decides its next steps (networks, optimiser, schedule, generators, what its buffer
is made of) every EVERY steps; resume.pt keeps it with the step and the seconds so far. A later attempt in the same
folder uses it only if the config, the repository's loaded modules, torch and the GPU are the same, and it is checked
twice: the loop rebuilds its buffer and compares it with the saved digest, and every record after the saved step that
the stopped attempt had already logged must come out the same (but its seconds). If anything differs, resume.pt is set
aside and the attempt ends with NotExact; the next one starts from step 1, as before this existed.

An attempt that starts from step 1 over an earlier one's metrics.jsonl sets that file aside and counts, for the record
only, how many of its records it repeats.
"""
import hashlib
import json
import os
import random
import time
from pathlib import Path

import torch

from .scene_store import identity

EVERY = 2000                     # steps between two saves (E074: 17 minutes to 2 hours)


class NotExact(RuntimeError):
    """A resumed training did not follow the stopped one; its state is set aside, the next attempt starts from step 1."""


def digest_of(part: dict) -> str:
    """A digest of a dict of CPU tensors and plain values: names, types, shapes and every bit."""
    h = hashlib.sha256()
    for name in sorted(part):
        value = part[name]
        if torch.is_tensor(value):
            h.update(f"{name} {value.dtype} {tuple(value.shape)};".encode())
            if value.numel():
                h.update(memoryview(value.contiguous().numpy()).cast("B"))
        else:
            h.update(f"{name} {value!r};".encode())
    return h.hexdigest()


def random_state() -> dict:
    """Every global generator's state."""
    import numpy as np

    return {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def set_random_state(state: dict):
    import numpy as np

    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def _kind(record: dict) -> tuple:
    return int(record.get("iteration", 0)), any(k.startswith("test_") for k in record)


def _values(record: dict) -> dict:
    """What must repeat, as metrics.jsonl holds it."""
    return {k: v for k, v in json.loads(json.dumps(record)).items() if k != "seconds"}


class ExactResume:
    def __init__(self, out, cfg: dict, every: int = EVERY):
        self.out, self.every = Path(out), int(every)
        self.path = self.out / "resume.pt"
        self.key = {**identity(cfg, []), "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "none"}
        self.step = 0                          # the step the attempt starts after
        self.expected: dict = {}               # the earlier attempt's records after it
        self.compared, self.unequal = 0, []

    # ---------------------------------------------------------------- at the start

    def finished(self) -> dict | None:
        """checkpoint.pt if this training ended before (a stop during its last evaluation), else None."""
        path = self.out / "checkpoint.pt"
        if not path.exists():
            return None
        state = torch.load(path, map_location="cpu", weights_only=False)
        if state.get("key") != self.key:
            return None
        print(f"[resume] {path}: the training ended in an earlier attempt; only its evaluation runs", flush=True)
        return state

    def begin(self) -> dict | None:
        """The saved state to go on from, or None (step 1). metrics.jsonl keeps its records up to that step; the
        whole earlier file stays beside it (metrics.stopped_<step>_<unix time>.jsonl). Before metrics.jsonl opens."""
        state = None
        if self.path.exists():
            try:
                saved = torch.load(self.path, map_location="cpu", weights_only=False)
                changed = [k for k in self.key if saved["key"].get(k) != self.key[k]]
            except Exception as error:                   # cut or damaged
                saved, changed = None, [f"the file is unreadable ({error!r:.120}), so everything"]
            if changed:
                self.aside(f"{', '.join(changed)} changed since")
            else:
                state = saved
        self.step = int(state["step"]) if state else 0
        metrics = self.out / "metrics.jsonl"
        if metrics.exists():
            text, keep = metrics.read_text(), []
            for line in text.splitlines(keepends=True):
                try:
                    record = json.loads(line) if line.endswith("\n") else None
                except ValueError:
                    record = None
                if not isinstance(record, dict):
                    continue                             # a line the stop cut
                if record.get("iteration", 0) <= self.step:
                    keep.append(line)
                else:
                    self.expected[_kind(record)] = _values(record)
            if "".join(keep) != text:
                (self.out / f"metrics.stopped_{self.step}_{int(time.time())}.jsonl").write_text(text)
                tmp = self.out / "metrics.jsonl.tmp"
                tmp.write_text("".join(keep))
                os.replace(tmp, metrics)
        if state is not None:
            print(f"[resume] {self.out}: goes on after step {self.step} ({state['seconds']} s of training); "
                  f"{len(self.expected)} later records of the stopped attempt to repeat", flush=True)
        return state

    def aside(self, why: str):
        name = f"resume.unused_{int(time.time())}.pt"
        os.replace(self.path, self.out / name)
        print(f"[resume] {self.path}: {why}; set aside as {name}: the training starts from step 1", flush=True)

    # ---------------------------------------------------------------- while it trains

    def require(self, same: bool, what: str):
        """Something rebuilt from the saved state must be what it was."""
        if not same:
            self.aside(f"{what} did not come out the same")
            raise NotExact(f"{self.out}: {what}")

    def check(self, record: dict):
        """A record about to be logged against the earlier attempt's."""
        other = self.expected.pop(_kind(record), None)
        if other is None:
            return
        self.compared += 1
        if _values(record) != other:
            self.unequal.append(int(record["iteration"]))
            if self.step:
                self.require(False, f"the record of step {record['iteration']}")

    def due(self, step: int, steps: int) -> bool:
        return self.every > 0 and step % self.every == 0 and step < steps

    def save(self, step: int, seconds: int, state: dict):
        tmp = self.out / "resume.pt.tmp"
        with open(tmp, "wb") as f:                       # on the disk before it replaces the last one
            torch.save({**state, "key": self.key, "step": step, "seconds": int(seconds)}, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)

    def done(self):
        """After checkpoint.pt."""
        self.path.unlink(missing_ok=True)

    def summary(self) -> dict:
        """For results.json: nothing for a training without an earlier attempt."""
        if not self.step and not self.compared:
            return {}
        return {"earlier_attempt": {"resumed_after_step": self.step, "records_compared": self.compared,
                                    "records_unequal": self.unequal}}
