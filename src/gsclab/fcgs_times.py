"""How long a scene takes to write and to read back, and how much of the card's memory that needs (docs/experiments/E098_fcgs_times.md), on a card that does nothing else.

    way               what runs
    fcgs              FCGS's released network and its own coder, called as its two scripts do (encode_single_scene.py, decode_single_scene.py), the positions by G-PCC;
    fm                E069's FM in the plain codec (gsclab.fcgs_codec: FCGS's coder, everything in one file);
    still, learning   E093's final head in the quick codec (gsclab.fcgs_quick_codec), as it was trained and learning while it codes; any other name of the config's `arms` the same way ({arm, checkpoint}).

One process a way: the networks are loaded once, then every scene is written and read back `rounds` times, the smallest scene first (the scenes of `once` only one time: a large one, when the smaller
ones have set the codec up). The clock runs from the Gaussians in the main memory to the file's
bytes, and from the bytes to the Gaussians in the main memory; reading the .ply and loading the networks are outside. What only checks (the digests of the symbols on both sides, the network's identity) is
done in every round, but its time is taken off. The first round of the first scene also sets up what later ones reuse (the quick codec's captured graphs): it is given apart, as what a single scene costs.
With each round go the file's ledger and the seconds of each stream, and, for the smallest scene in the quick codec, one more round in which the card is waited for between the kinds of work (`Split`):
its shares say where the time goes, its total is not a time of the codec.

FCGS's own decoder computes its probabilities in other batches than its encoder, and trusts that both give the same bits. On this machine they do not always (E098's note: cuts of 30,000 and 60,000
Gaussians came back wrong): for the way `fcgs` a round that does not come back as it was written is recorded as such, for the others it ends the run.

The card must do nothing else (`alone: true`: the run ends if another process has it open), and is timed itself before the first round and after every one with products of two matrices (`speed`), since
this machine's power limit moves.

    python -m gsclab.launch --exp E098 --name times/still --module gsclab.fcgs_times --config configs/fcgs/e098.yaml --output outputs/E098/times/still --no-ledger --job-type time -- way=still
"""
from __future__ import annotations

import json
import os
import resource
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from . import fcgs_bridge as fb
from . import fcgs_codec as C

WAYS = ("fcgs", "fm", "still", "learning")                              # the note's four; the config's `arms` may name more


# ---------------------------------------------------------------- the card

WATCHER = "wandb-symon"                              # W&B's reader of the card's sensors (the record of its power and clock comes from it): a launched run has one, and it computes nothing there


def _above(pid: int) -> list[int]:
    """The process and those it came from."""
    out = []
    while pid > 1:
        out.append(pid)
        pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
    return out


def others() -> list[int]:
    """The processes of this machine's Linux side, but for this one, its parents and what it started itself (torch.compile's workers inherit the open card), that have the card open; W&B's WATCHER is
    not counted."""
    me = os.getpid()
    mine, out = set(_above(me)), []
    for p in Path("/proc").glob("[0-9]*"):
        try:
            if int(p.name) not in mine and (p / "comm").read_text().strip() != WATCHER and any("dxg" in os.readlink(f) or "nvidia" in os.readlink(f) for f in (p / "fd").iterdir()) and me not in _above(int(p.name)):
                out.append(int(p.name))
        except OSError:                                                 # (gone meanwhile, or not ours to read)
            continue
    return sorted(out)


def speed(size: int = 4096, seconds: float = 1.0) -> float:
    """TFLOP/s of the products of two matrices of 32-bit numbers: how fast the card is just now."""
    a = torch.randn(size, size, device="cuda")
    b = a @ a
    torch.cuda.synchronize()
    t0, n = time.time(), 0
    while time.time() - t0 < seconds:
        for _ in range(5):
            b = a @ a
        torch.cuda.synchronize()
        n += 5
    del b
    return round(2 * size ** 3 * n / (time.time() - t0) / 1e12, 2)


class Checks:
    """The checks inside the codecs run as ever, but the time that they take is known."""

    def __init__(self):
        self.seconds, self.digests = 0.0, C.part_digests
        C.part_digests = self.of

    def of(self, *a, **k):
        torch.cuda.synchronize()
        t0 = time.time()
        out = self.digests(*a, **k)
        self.seconds += time.time() - t0
        return out

    def end(self) -> None:
        C.part_digests = self.digests


class Split:
    """Where the quick codec's time goes, in seconds by kind of work: the card is waited for before and after every piece. Pieces that call others count alone."""

    def __init__(self, way):
        self.seconds, self.inside, self.undo, self.arm, self.Q = {}, False, [], way.arm, way.Q

    def __enter__(self):
        arm, Q = self.arm, self.Q
        places = [(Q.OnCard, "get", "search"), (Q.OnCard, "__init__", "search"), (Q.LeanGrids, "build", "FM"), (C, "_contexts", "FM"), (arm, "features", "FM"), (arm, "_still", "coder"),
                  (C, "encode_positions", "positions"), (C, "decode_positions", "positions")]
        for s in C.STREAMS:
            places += [(arm.steps[s], "group", "first pass"), (arm.steps[s], "net", "channels"), (arm.steps[s], "take", "channels"), (arm.steps[s], "show", "FM")]
            places += [(arm.readers[s], "follow", "learning")] if hasattr(arm.readers[s], "follow") else []
        for side in (arm.writing, arm.reading):
            places += [(side, f, "coder") for f in ("open", "file", "block", "end_file", "close") if hasattr(side, f)]
        for owner, name, kind in places:
            self._wrap(owner, name, kind)
        return self

    def _wrap(self, owner, name: str, kind: str) -> None:
        work, own = getattr(owner, name), name in vars(owner)

        def counted(*a, **k):
            if self.inside:
                return work(*a, **k)
            self.inside = True
            torch.cuda.synchronize()
            t0 = time.time()
            try:
                return work(*a, **k)
            finally:
                torch.cuda.synchronize()
                self.seconds[kind] = self.seconds.get(kind, 0.0) + time.time() - t0
                self.inside = False

        self.undo.append((owner, name, work if own else None))
        setattr(owner, name, counted)

    def __exit__(self, *_) -> None:
        for owner, name, work in reversed(self.undo):
            setattr(owner, name, work) if work is not None else vars(owner).pop(name)
        self.undo = []

    def of(self, whole: float) -> dict:
        """{kind: seconds} of a call that took `whole` seconds."""
        got, self.seconds = self.seconds, {}
        return {**{k: round(v, 3) for k, v in got.items()}, "rest": round(whole - sum(got.values()), 3)}


def added(times: list) -> dict:
    """The seconds of a scene's parts by step (fcgs_codec._seconds)."""
    return {k: round(sum(t.get(k, 0.0) for t in times), 3) for k in dict.fromkeys(k for t in times for k in t)}


# ---------------------------------------------------------------- the ways: write(parts) -> (what `read` takes, bytes, what to compare with, {"ledger", "steps"}); read(that) -> (positions, attributes, what to compare, {"steps"})

class Fcgs:
    """FCGS's two scripts, without their reading and writing of .ply files."""

    chunks = [2_000_000, 1_000_000, 1_000_000]

    def __init__(self, cfg: dict):
        self.lam = float(cfg["lam"])
        self.model = fb.codec(self.lam, gpcc=True)
        self.folder = tempfile.TemporaryDirectory()

    def cut(self, xyz, fea) -> list:
        n = len(xyz)
        step = 1_100_000 if 1_000_000 < n < 1_100_000 else 1_000_000
        return [(xyz[a: a + step], fea[a: a + step]) for a in range(0, n, step)]

    def write(self, parts: list) -> tuple:
        folders, kept = [], []
        for k, (xyz, fea) in enumerate(parts):
            folder = Path(self.folder.name) / str(k)
            folder.mkdir(exist_ok=True)
            got = self.model.compress(xyz.cuda(), fea.cuda(), root_path=str(folder), chunk_size_list=list(self.chunks), determ_codec=1)
            folders.append(folder)
            kept.append((got[0], got[1]))
        files = [f for folder in folders for f in [*folder.glob("*.b"), *folder.glob("xyz_gpcc.bin")]]
        size = lambda *starts: sum(f.stat().st_size for f in files if f.name.startswith(starts))                              # noqa: E731
        ledger = {"xyz": size("xyz_gpcc"), "mask": size("mask"), "fea_hyp": size("g_fea_enc_q_hyp"), "feq_hyp": size("fe_q_hyp"), "geo_hyp": size("geo_q_hyp"),
                  "fea": size("g_fea_enc_q_sp"), "feq": size("fe_q_sp"), "geo": size("geo_q_sp")}
        return folders, sum(fb.file_bits(f) for f in folders) // 8, [tuple(t.cpu() for t in k) for k in kept], {"ledger": ledger}

    def read(self, folders: list) -> tuple:
        got = [self.model.decomprss(root_path=str(f), chunk_size_list=list(self.chunks)) for f in folders]
        out = [tuple(t.cpu() for t in g) for g in got]
        return torch.cat([x for x, _ in out]), torch.cat([f for _, f in out]), out, {}

    @staticmethod
    def exact(written: list, read: list) -> bool:
        return len(written) == len(read) and all(torch.equal(a, b) for w, r in zip(written, read) for a, b in zip(w, r))


class Coded:
    """What the two codecs of this project share: parts of a million Gaussians, digests."""

    def cut(self, xyz, fea) -> list:
        return [(xyz[a: a + fb.STEP], fea[a: a + fb.STEP]) for a in range(0, len(xyz), fb.STEP)]

    @staticmethod
    def exact(written: list, read: list) -> bool:
        return len(written) == len(read) and all(w[side][k] == r[k] for w, r in zip(written, read) for side in ("decoder", "fcgs") for k in w[side])


class Plain(Coded):
    def __init__(self, cfg: dict):
        self.lam, self.arm = float(cfg["lam"]), C.load_arm("FM", float(cfg["lam"]), str(cfg["fm"]))
        self.identity = self.arm.identity()

    def write(self, parts: list) -> tuple:
        a, streams, digests, steps = self.arm, [], [], []
        a.begin_scene()
        for k, (xyz, fea) in enumerate(parts):
            s, dig, sec = C.encode_part(a, xyz.cuda(), fea.cuda(), C.CHUNK, a.piece, C.part_key(k), C.CHUNK)
            streams.append(s)
            digests.append(dig)
            steps.append(sec)
            torch.cuda.empty_cache()
        data = C.write_container("FM", self.identity, self.lam, C.CHUNK, a.piece, streams, C.CHUNK)
        return data, len(data), digests, {"ledger": C.ledger(data), "steps": added(steps)}

    def read(self, data: bytes) -> tuple:
        c, xyzs, feas, digests, steps = C.read_container(data), [], [], [], []
        assert c["model_id"] == self.identity
        self.arm.begin_scene()
        for k, streams in enumerate(c["parts"]):
            xyz, fea, dig, sec = C.decode_part(self.arm, streams, c["chunk"], c["piece"], C.part_key(k), chunk_fea=c["chunk_fea"])
            xyzs.append(xyz.cpu())
            feas.append(fea.cpu())
            digests.append(dig)
            steps.append(sec)
            torch.cuda.empty_cache()
        return torch.cat(xyzs), torch.cat(feas), digests, {"steps": added(steps)}


class Quick(Coded):
    def __init__(self, cfg: dict):
        from . import fcgs_quick_codec as Q

        asked = cfg["arms"][cfg["way"]]
        asked = asked if isinstance(asked, dict) else {"arm": asked, "checkpoint": cfg["checkpoint"]}
        self.Q, self.arm = Q, Q.load(str(asked["arm"]), str(asked["checkpoint"]))
        one = self.arm.identity()
        self.arm.identity = lambda: one                                 # (a hash over all weights, asked for at every file)
        self.folder = tempfile.TemporaryDirectory()

    def write(self, parts: list) -> tuple:
        file, read = Path(self.folder.name) / "scene.bin", C.scene_parts
        C.scene_parts = lambda ply, rows=None: parts                    # (they are in the main memory already)
        try:
            info = self.Q.encode_scene(self.arm, Path("scene.ply"), file)
        finally:
            C.scene_parts = read
        data = file.read_bytes()
        assert len(data) == info["bytes"] == sum(v for k, v in info["ledger"].items() if k != "total")
        return data, len(data), info["digests"], {"ledger": info["ledger"], "steps": added(info["seconds"])}

    def read(self, data: bytes) -> tuple:
        xyz, fea, info = self.Q.decode_scene(self.arm, data)
        return xyz, fea, info["digests"], {"steps": added(info["seconds"])}


def way_of(cfg: dict):
    return {"fcgs": Fcgs, "fm": Plain}.get(cfg["way"], Quick)(cfg)


# ---------------------------------------------------------------- the clock

def timed(work, checks: Checks) -> tuple:
    """(what `work` returns, its seconds without the checks', the card's memory at most: held by tensors, and taken from the card, GiB)."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    before, t0 = checks.seconds, time.time()
    out = work()
    torch.cuda.synchronize()
    return out, time.time() - t0 - (checks.seconds - before), torch.cuda.max_memory_allocated() / 2 ** 30, torch.cuda.max_memory_reserved() / 2 ** 30


@torch.no_grad()
def scene_round(way, parts: list, checks: Checks, split: Split | None = None) -> dict:
    """One writing and one reading. `split`: a Split that is on; its two shares go along."""
    shares = {}
    cpu = [time.process_time()]
    (data, size, written, wrote), enc, held_e, taken_e = timed(lambda: way.write(parts), checks)
    if split:
        shares["encode"] = split.of(enc)
    cpu.append(time.process_time())
    (xyz, fea, read, back), dec, held_d, taken_d = timed(lambda: way.read(data), checks)
    if split:
        shares["decode"] = split.of(dec)
    cpu.append(time.process_time())
    n = sum(len(x) for x, _ in parts)
    assert xyz.shape == (n, 3) and fea.shape == (n, 56), (xyz.shape, fea.shape, n)
    assert sum(v for k, v in wrote["ledger"].items() if k != "total") == size, (wrote["ledger"], size)
    return {"encode": round(enc, 3), "decode": round(dec, 3), "bytes": int(size), "exact": bool(way.exact(written, read)), "encode_gib": [round(held_e, 3), round(taken_e, 3)],
            "decode_gib": [round(held_d, 3), round(taken_d, 3)], "cpu": [round(b - a, 2) for a, b in zip(cpu, cpu[1:])], "ledger": wrote["ledger"],
            "steps": {k: v["steps"] for k, v in (("encode", wrote), ("decode", back)) if "steps" in v}, **({"split": shares} if split else {})}


def rounds_of(cfg: dict, sid: str, first: bool) -> int:
    once = {str(s) for s in cfg.get("once") or ()}
    assert not (first and sid in once), "the first round of the first scene sets the codec up: it needs a second one"
    return 1 if sid in once else int(cfg["rounds"])


def run(cfg: dict, log=print) -> dict:
    from .fcgs_combined_train import plys_of
    from .fcgs_train import scene_id

    assert cfg["way"] in {*WAYS, *cfg["arms"]}, cfg["way"]
    alone = bool(cfg.get("alone", True))
    assert not (alone and others()), f"the card is not free: {others()}"
    plys = {scene_id(p): p for p in plys_of(str(cfg["scene_set"]))}
    asked = sorted((plys[s] for s in cfg["scenes"]), key=lambda p: p.stat().st_size)
    out = Path(cfg["data.model_path"])
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    way = way_of(cfg)
    result = {"way": cfg["way"], "lam": float(cfg["lam"]), "load_seconds": round(time.time() - t0, 1), "gpu": torch.cuda.get_device_name(), "speed": [speed()], "scenes": {}}
    checks = Checks()
    for k, ply in enumerate(asked):
        xyz, fea = fb.read_gaussians_cpu(ply)
        if cfg.get("rows"):                                             # (a trial: the scene's first Gaussians only)
            xyz, fea = xyz[: int(cfg["rows"])], fea[: int(cfg["rows"])]
        parts, rounds = way.cut(xyz, fea), []
        for r in range(rounds_of(cfg, scene_id(ply), k == 0)):
            assert not (alone and others()), f"the card is not free any more: {others()}"
            rounds.append(scene_round(way, parts, checks))
            result["speed"].append(speed())
            log(f"[times] {cfg['way']} {scene_id(ply)[:12]} ({len(xyz)} Gaussians), round {r + 1}: {rounds[-1]}")
            assert rounds[-1]["exact"] or cfg["way"] == "fcgs", "the decoder does not give back what was written"
        result["scenes"][scene_id(ply)] = {"gaussians": len(xyz), "parts": len(parts), "rounds": rounds}
        if k == 0 and isinstance(way, Quick):
            with Split(way) as split:
                result["split"] = {"scene": scene_id(ply), **scene_round(way, parts, checks, split)}
            result["speed"].append(speed())
            log(f"[times] {cfg['way']}: {result['split']['split']}")
        with (out / "metrics.jsonl").open("a") as f:
            f.write(json.dumps({"iteration": k + 1, "test_gaussians": len(xyz), "test_encode_seconds": rounds[-1]["encode"], "test_decode_seconds": rounds[-1]["decode"]}) + "\n")
    checks.end()
    result["main_memory_gib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2)
    return result


def main(argv=None) -> int:
    from .fcgs_memory_train import load_config

    argv = sys.argv[1:] if argv is None else argv
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    cfg = load_config(argv[0], argv[1:])
    result = run(cfg, lambda t: print(t, flush=True))
    out = Path(cfg["data.model_path"])
    (out / "results.json").write_text(json.dumps({"times": result}, indent=1) + "\n")
    (out / "per_view.json").write_text(json.dumps({"times": {}}))
    steady = [(s["gaussians"], np.mean([r["encode"] for r in s["rounds"][-1:]]), np.mean([r["decode"] for r in s["rounds"][-1:]])) for s in result["scenes"].values()]
    print(f"[times] {cfg['way']}: " + ", ".join(f"{n / 1e6:.2f} M {e:.1f}/{d:.1f} s" for n, e, d in steady), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
