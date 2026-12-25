"""The finished scenes of a held-out evaluation, kept in its output folder as it goes, so that an evaluation the
machine stops (reboots on 2026-12-03, 12-11, 12-18 and 12-25; the last one cost 16.9 h of E085's M seed 1 and 9.7 h of
E077's FMpT) goes on from its next scene when its queue tries it again.

It changes no number. The evaluations compute every scene from the frozen networks and that scene's file alone, with
random numbers drawn anew per scene (E077's token fit: from the seed, the scene's place in the list and the part), and
a record is kept as the JSON text results.json would hold, whose floats read back exactly. This is not the resuming of
a training, which the plan keeps out of registered experiments (2026-12-19 04:29): there the draws after the stop
differ.

Records of an earlier attempt are used only if everything that decides them is the same: the config (but its output
folder), the scenes (ids, order and file sizes), the weights files named, the repository's modules this process has
loaded (gsclab and FCGS, by content) and torch's version. Otherwise the file is set aside and every scene is measured
again: two versions of the code never mix in one result.

    store = SceneStore(out, cfg, scenes, weights=[cfg["checkpoint"]])
    for ply in scenes:
        if store.has(ply):
            continue
        ...                                  # the scene's record, as without a store
        store.keep(ply, record)
    result = store.records_of(scenes)        # in the list's order
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from .paths import ROOT

NAME = "scenes.jsonl"


def digest(data) -> str:
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def file_digest(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def loaded_modules(root: Path = ROOT) -> dict:
    """{path under the repository: its content's digest} of the modules this process has loaded from src/gsclab and
    third_party/FCGS (without this one: it computes nothing)."""
    out = {}
    folders = tuple(f"{root / folder}{os.sep}" for folder in ("src/gsclab", "third_party/FCGS"))
    for module in list(sys.modules.values()):
        name = getattr(module, "__file__", None) or ""
        if name.startswith(folders) and name.endswith(".py") and name != __file__:
            out[name[len(str(root)) + 1:]] = file_digest(name)
    return dict(sorted(out.items()))


def identity(cfg: dict, scenes: list, weights=()) -> dict:
    """What decides an evaluation's records, one digest per kind (so that a mismatch can be named)."""
    import torch

    from .fcgs_train import scene_id

    config = {k: v for k, v in cfg.items() if k != "data.model_path"}
    return {"config": digest(json.dumps(config, sort_keys=True, default=str)),
            "scenes": digest(json.dumps([[scene_id(p), Path(p).stat().st_size] for p in scenes])),
            "weights": digest(json.dumps([file_digest(p) for p in weights])),
            "code": digest(json.dumps(loaded_modules())),
            "torch": torch.__version__}


class SceneStore:
    def __init__(self, out, cfg: dict, scenes: list, weights=()):
        self.path = Path(out) / NAME
        self.key = identity(cfg, scenes, weights)
        self.records: dict = {}
        self._load()
        self.reused = len(self.records)
        if self.reused:
            print(f"[scenes] {self.path}: {self.reused} of {len(scenes)} scenes kept from an earlier attempt",
                  flush=True)

    def _load(self):
        if not self.path.exists():
            return
        data = self.path.read_bytes()
        whole = data.rfind(b"\n") + 1                   # a line the stop cut has no newline
        lines = [json.loads(line) for line in data[:whole].splitlines()]
        other = next((d["key"] for d in lines if d["key"] != self.key), None)
        if other is not None:
            changed = [k for k in self.key if other.get(k) != self.key[k]]
            aside = self.path.with_name(f"scenes.unused_{int(time.time())}.jsonl")
            self.path.rename(aside)
            print(f"[scenes] {self.path}: an earlier attempt's records differ in {', '.join(changed)}: set aside as "
                  f"{aside.name}, every scene is measured again", flush=True)
            return
        if whole < len(data):
            with open(self.path, "r+b") as f:
                f.truncate(whole)
        self.records = {d["scene"]: d["record"] for d in lines}

    def has(self, ply) -> bool:
        from .fcgs_train import scene_id

        return scene_id(ply) in self.records

    def keep(self, ply, record: dict):
        """Written to the disk before the next scene starts."""
        from .fcgs_train import scene_id

        text = json.dumps(record)
        line = json.dumps({"key": self.key, "scene": scene_id(ply),
                           "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "record": json.loads(text)})
        with open(self.path, "ab") as f:
            f.write(line.encode() + b"\n")
            f.flush()
            os.fsync(f.fileno())
        self.records[scene_id(ply)] = json.loads(text)

    def records_of(self, scenes: list) -> dict:
        """{scene id: its record}, in the list's order."""
        from .fcgs_train import scene_id

        return {scene_id(p): self.records[scene_id(p)] for p in scenes}
