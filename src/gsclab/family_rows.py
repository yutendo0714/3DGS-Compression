"""What the memory of a scene's decoded rows is worth without a row's relatives (docs/experiments/E097_family_tree.md): the still final head on the drawn rows of scenes that were trained with every
Gaussian's family on record (gsclab.family_tree). Two Gaussians are relatives if they descend from the same point of the sparse cloud. From one pass over a scene, the same rows under seven memories:

    all            R's 64 nearest decoded rows (gsclab.fcgs_scene_errors.Reach);
    no_kin         the 64 nearest decoded rows that are not relatives of the row;
    as_far         64 decoded rows as far away as no_kin's, whoever they are (each drawn from the places, nearest first, around one of no_kin's);
    only_kin       the 64 nearest decoded relatives (where there are fewer, all of them and the nearest other rows);
    fewer_kin      R's 64 without some of the row's relatives, the next nearest rows, of either kind, behind them;
    fewer_others   R's 64 without as many of its other candidates, the same next nearest rows behind them;
    none           no candidates at all: the head as it reads the rows of a scene's first stage, which have nothing decoded before them.

`fewer_kin` and `fewer_others` are a pair: in every row and every range of ranks (RANKS) the rarer kind goes, all of it, in the one, and as many of the other kind, those next to them by rank, in the
other. Both memories so lose the same number of candidates at about the same distances, and differ in who went only. `as_far` splits what no_kin loses: from `all` to `as_far` the candidates move away, from
`as_far` to `no_kin` the relatives go.

For every drawn row and stream: its bits under FM and under the head with each of the six; for `all` how close each candidate is, the step since which its line and the row's are two (-1: never one),
the source's weights over the 64 once all channels but the last are decoded, and how far each candidate's symbols are from the row's; for every memory the mean distance of its 64 and how many of
them are relatives.

    python -m gsclab.family_rows configs/fcgs/e097_rows.yaml data.model_path=<out>          (through gsclab.launch; one file per scene, scenes that have theirs are left alone)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .family_tree import parted, roots
from .fcgs_scene_errors import Reach

WIDE, FARTHEST, AT_ONCE = 256, {"no_kin": 16384, "as_far": 16384, "only_kin": 1024}, 512  # how many of a row's nearest are looked at: at first, and at most, where there are too few of the kind; rows of such a look
RANKS = ((0, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 64))
MEMORIES = ("all", "no_kin", "as_far", "only_kin", "fewer_kin", "fewer_others")   # those that have candidates of their own
MEASURED = (*MEMORIES, "none")
STREAMS = ("fea", "feq", "geo")
LAST = 2                                                                # the range of the 64 nearest candidates, all with the same weight before any symbol is known (fcgs_combined_reader: M's, the nearest, the attentions)


# ---------------------------------------------------------------- who may be a candidate

def pairs(kin: np.ndarray, generator: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Two [n, 64] of the nearest rows, `kin` [n, 64] which of them are relatives: the relatives and the others that go in the two memories of the pair. In every row and range of ranks the rarer kind
    goes; each of its rows, one after another in random order, takes the row of the other kind that is next to it by rank and not taken yet."""
    gone = {True: np.zeros(kin.shape, bool), False: np.zeros(kin.shape, bool)}
    for a, b in RANKS:
        here, place = kin[:, a:b], np.arange(b - a)
        fewer = here.sum(1) <= (~here).sum(1)                           # the relatives are the rarer kind (or both are as many)
        left, free = np.where(fewer[:, None], here, ~here), np.where(fewer[:, None], ~here, here)
        order = np.where(left, generator.random(here.shape), -1.0)
        while (order >= 0).any():
            row = np.flatnonzero((order >= 0).any(1))
            one = order[row].argmax(1)
            off = np.where(free[row], np.abs(place - one[:, None]) + 0.5 * generator.random((len(row), b - a)), np.inf)
            other = off.argmin(1)
            for r, at, kind in ((row, one, fewer[row]), (row, other, ~fewer[row])):
                gone[True][r[kind], a + at[kind]] = True
                gone[False][r[~kind], a + at[~kind]] = True
            order[row, one], free[row, other] = -1.0, False
    return gone[True], gone[False]


def first(fits: np.ndarray, k: int) -> np.ndarray:
    """[n, k] the places, nearest first, of the k nearest that fit; where fewer do, all of them and the nearest others."""
    return np.sort(np.argsort(~fits, axis=1, kind="stable")[:, :k], axis=1)


def around(places: np.ndarray, width: int, generator: np.random.Generator) -> np.ndarray:
    """[n, k] places among the `width` nearest that are spread as the places [n, k] (rising in each row) are, whoever is there: each of these stands for the places up to half-way to its neighbours, and one
    of those is drawn. No place is drawn twice."""
    first_, last = places[:, 0] - (places[:, 1] - places[:, 0]) // 2, places[:, -1] + (places[:, -1] - places[:, -2]) // 2
    middle = (places[:, :-1] + places[:, 1:] - generator.integers(2, size=(len(places), places.shape[1] - 1))) // 2         # the last place of the nearer one (a place half-way goes to either)
    low = np.concatenate([np.maximum(first_, 0)[:, None], middle + 1], 1)
    high = np.concatenate([middle, np.minimum(last, width - 1)[:, None]], 1)
    return low + np.floor(generator.random(places.shape) * (high - low + 1)).astype(np.int64)


def whole(inner, rows: np.ndarray, wide: int, k: int) -> np.ndarray:
    """[n] for which rows a look for `wide` rows sees all that one for k does: fcgs_scene_memory.scene_near leaves out the part's rows, or the earlier parts', where they are fewer than it is asked for."""
    own, bank = inner.pos.starts[inner.pos.sub_stages(rows)], 0 if inner.view is None else len(inner.view)
    return ((own < k) | (own >= wide)) & (bank < k or bank >= wide) & ((own >= wide) | (bank >= wide))


def coded_order(xyz: torch.Tensor) -> np.ndarray:
    """The .ply rows of a part in the coding order (fcgs_entropy.prepare's: sorted by voxel, then the permutation of torch seed 1)."""
    from .fcgs_bridge import fcgs

    fcgs()
    from model.gpcc_utils import sorted_voxels, voxelize

    grid = voxelize(means=xyz.detach().cpu().numpy().astype(np.float32))[0]
    at = sorted_voxels(voxelized_means=grid, other_params=np.arange(len(grid)))[1]
    return at[torch.randperm(len(grid), generator=torch.Generator().manual_seed(1)).numpy()]


class Kinship:
    """Who the rows of a scene's parts are, stream by stream in the coding order (`add`: each part before its rows are drawn), and what was found for the drawn rows of the last part."""

    def __init__(self, table: dict, seed: int = 0):
        self.parent, self.birth, self.root, self.seed = table["parent"], table["birth"], roots(table["parent"]), seed
        self.parts, self.seen = [], {}

    def add(self, who: np.ndarray, p: dict) -> None:
        self.parts.append({"geo": who, **{s: who[p[f"mask_{s}"].cpu().numpy()] for s in ("fea", "feq")}})
        self.seen = {}

    def of(self, stream: str, found: dict) -> np.ndarray:
        """[n, k] the individuals that the candidates are (those of a row without candidates mean nothing)."""
        i, bank = np.maximum(found["i"], 0), found["bank"]
        out = self.parts[-1][stream][np.where(bank, 0, i)]
        if bank.any():
            out[bank] = np.concatenate([p[stream] for p in self.parts[:-1]])[i[bank]]
        return out

    def related(self, stream: str, rows: np.ndarray, found: dict) -> np.ndarray:
        return self.root[self.of(stream, found)] == self.root[self.parts[-1][stream][rows]][:, None]

    def around(self, stream: str, inner, rows: np.ndarray, k: int) -> dict:
        """The WIDE nearest of the stream's drawn rows, once for all memories, and how the first k are related to them."""
        if stream not in self.seen:
            found, plain, sees = inner.near(rows, WIDE), inner.near(rows, k), whole(inner, rows, WIDE, k)
            assert (found["valid"] == plain["valid"]).all(), "a row has candidates, but fewer than are looked at"
            assert np.allclose(found["d2"][sees, :k], plain["d2"][sees]), "the first of the many nearest are not the nearest"
            kin = self.related(stream, rows, found) & found["valid"][:, None]
            near = {f: found[f][:, :k] for f in ("i", "bank")}
            who = self.parts[-1][stream][rows]
            since = parted(self.parent, self.birth, np.repeat(who[:, None], k, 1), self.of(stream, near))
            since[~found["valid"]] = -2                                 # no candidates
            assert since.max(initial=-2) < 2 ** 15, "a row is its own candidate"
            self.seen[stream] = {"rows": rows, "inner": inner, "found": found, "kin": kin, "since": since.astype(np.int16),
                                 "d2": found["d2"][:, :k].astype(np.float32), "short": found["valid"] & ~sees, "looks": {}}
            draw = np.random.default_rng([self.seed, len(self.parts), STREAMS.index(stream)])
            self.seen[stream]["gone"] = dict(zip(("fewer_kin", "fewer_others"), (g & found["valid"][:, None] for g in pairs(kin[:, :k], draw))))
        got = self.seen[stream]
        assert np.array_equal(got["rows"], rows), "other rows were drawn"
        return got


class Kin(Reach):
    """A Reach that offers candidates by their relation to the row."""

    def __init__(self, stream: str, how: str, kinship: Kinship, **reach):
        super().__init__(stream, **reach)
        assert how in MEMORIES, how
        self.how, self.kinship = how, kinship


class KinPositions:
    """fcgs_scene_errors.ScenePositions for a Kin."""

    def __init__(self, inner, head: Kin):
        self.inner, self.head = inner, head

    def offsets(self, rows: np.ndarray, found: dict) -> np.ndarray:
        return self.inner.offsets(rows, found)

    def near(self, rows: np.ndarray, k: int = 64) -> dict:
        head, rows = self.head, np.asarray(rows, dtype=np.int64)
        got = head.kinship.around(head.stream, self.inner, rows, k)
        found, fits, draw = got["found"], np.ones(got["kin"].shape, bool), np.random.default_rng([head.kinship.seed, len(head.kinship.parts), STREAMS.index(head.stream), 1])
        chosen = lambda at, width: around(at, width, draw) if head.how == "as_far" else at          # noqa: E731
        if head.how in got["gone"]:
            fits[:, :k] = ~got["gone"][head.how]
        elif head.how != "all":
            fits = got["kin"] if head.how == "only_kin" else ~got["kin"]
        at, fields = chosen(first(fits, k), WIDE), ("i", "d2", "gap", "bank")
        out = {f: np.take_along_axis(found[f], at, 1) for f in fields}
        left, wide = np.flatnonzero((fits.sum(1) < k) & found["valid"]), WIDE
        while len(left) and wide < FARTHEST[head.how]:                  # rows with fewer than k of the kind so near: they look farther
            wide, still = 4 * wide, []
            for some in np.array_split(left, -(-len(left) // AT_ONCE)):
                more = got["inner"].near(rows[some], wide)
                fits = (head.kinship.related(head.stream, rows[some], more) == (head.how == "only_kin")) & more["valid"][:, None]
                at, all_seen = chosen(first(fits, k), wide), whole(got["inner"], rows[some], wide, k)          # (where there are not that many rows, what the last look found stays)
                for f in fields:
                    out[f][some[all_seen]] = np.take_along_axis(more[f], at, 1)[all_seen]
                still.append(some[(fits.sum(1) < k) & all_seen])
            left = np.concatenate(still)
        mates = head.kinship.related(head.stream, rows, out) & found["valid"][:, None]
        if head.how == "no_kin":                                        # (a few may stay with a relative among their 64: the comparisons leave them out)
            got["short"] |= mates.any(1)
        got["looks"][head.how] = np.stack([np.sqrt(out["d2"]).mean(1), mates.sum(1)], 1).astype(np.float32)
        return {**out, "valid": found["valid"], "stage": found["stage"]}


# ---------------------------------------------------------------- one scene

def about(folder: Path) -> dict:
    """What gsclab.family_tree says of the scene it left there."""
    return json.loads((folder / "results.json").read_text())["family"]


@torch.no_grad()
def seen(r, f: dict, x: torch.Tensor) -> tuple:
    """Two [n, 64] of the candidates: the source's weights once all channels but the last are decoded, and how far their symbols are from the row's, in FM's widths there (at most 6), on the mean
    over the channels (as scripts/analysis/hand_probes/E093/e093_where_rows.py)."""
    f, s = r.read(f)
    ev = r.evidence(f, s, r.mixture(f, s, r.by_group, wide=True), x, slice(None))
    w = torch.softmax(r.so_far(ev, len(r.by_block.here) - 1, f)["S"][:, 0, LAST], -1)
    return w.half(), ((x[:, None] - f["v"]).abs() * torch.exp(-s["lp"][:, None])).clamp(max=6).mean(-1).half()


@torch.no_grad()
def measured(readers: dict, rows: dict, kinship: Kinship) -> dict:
    """Per stream the drawn rows' bits [n] under FM and the head with each memory, and what `all` looked like. rows: {memory: {stream: fcgs_scene_errors.drawn_rows' record}}."""
    from .fcgs_error_memory import mixture_bits, unpack
    from .fcgs_error_train import PIECE, in_parts

    out = {}
    for s in STREAMS:
        r, known = readers[s], kinship.seen[s]
        bits, source = {}, []
        for name in MEASURED:
            v = rows["all" if name == "none" else name][s]
            assert v["fm0"] == 0 and len(v["x"]) == len(known["rows"]), "a row without candidates was left out"
            for i in range(0, len(v["x"]), PIECE):
                f = unpack({k: t[i: i + PIECE] for k, t in v["f"].items()}, "cuda")
                x = v["x"][i: i + PIECE].cuda().float()
                if name == "none":
                    f["bare"] = torch.ones_like(f["bare"])
                bits.setdefault(name, []).append(torch.cat(in_parts(r, f, x, r.bits)).double().sum(-1).float().cpu())
                if name == "all":
                    bits.setdefault("fm", []).append(mixture_bits(x, f["m"], f["ls"].exp(), f["lw"].exp()).double().sum(-1).float().cpu())
                    source += in_parts(r, f, x, lambda a, b: tuple(t.cpu() for t in seen(r, a, b)))
        gone = {k: torch.from_numpy(np.packbits(g, axis=1)) for k, g in known["gone"].items()}
        out[s] = {"bits": {k: torch.cat(b) for k, b in bits.items()}, "weights": torch.cat([a for a, _ in source]), "far": torch.cat([b for _, b in source]),
                  "since": torch.from_numpy(known["since"]), "d2": torch.from_numpy(known["d2"]),
                  "wide_kin": torch.from_numpy(known["kin"].sum(1).astype(np.int16)), "short": torch.from_numpy(known["short"]), "gone": gone,
                  "looks": {k: torch.from_numpy(v) for k, v in known["looks"].items()},             # [n, 2] of each memory: the candidates' mean distance, how many are relatives
                  "part_rows": rows["all"][s]["part_rows"], "drawn": rows["all"][s]["drawn"]}
    return out


def totals(parts: list, rows=None) -> dict:
    """{stream, "main": {"fm", memory: bits}} of a scene, the drawn rows of its parts standing for all. Rows that found no 64 candidates without a relative count in none of them. `rows` (of a part's
    stream): which of the others count, the same scale for each."""
    total = {}
    for got in parts:
        for s, v in got.items():
            ok = ~v["short"]
            scale = v["part_rows"] / max(int(ok.sum()), 1)
            ok = ok if rows is None else ok & rows(v)
            for k, b in v["bits"].items():
                for at in (s, "main"):
                    total.setdefault(at, {}).setdefault(k, 0.0)
                    total[at][k] += float(b[ok].double().sum()) * scale
    return total


def savings(parts: list) -> dict:
    """{stream, "main": {memory: percent of FM's bits that the head takes off with it}} of a scene."""
    return {at: {m: 100 * (1 - t[m] / t["fm"]) for m in MEASURED if m in t} for at, t in totals(parts).items()}


@torch.no_grad()
def scene_rows(model, extras: dict, readers: dict, folder: Path, rows: int, seed: int, reach: dict, log=print) -> tuple:
    """(per part `measured`, how many Gaussians) of the scene that gsclab.family_tree left in `folder`."""
    from . import fcgs_bridge as fb
    from . import fcgs_lean as lean
    from . import fcgs_scene_errors as SE
    from . import fcgs_scene_memory as SM
    from .fcgs_error_train import draw_of

    xyz, fea = fb.read_gaussians_cpu(folder / "point_cloud" / "iteration_30000" / "point_cloud.ply")
    table = dict(np.load(folder / "family.npz"))
    assert len(table["who"]) == len(xyz), (len(table["who"]), len(xyz))
    count, sid = -(-len(xyz) // fb.STEP), about(folder)["scene"]
    _, generator = draw_of(seed, sid, count)
    kinship = Kinship(table, seed)
    heads = {m: {s: Kin(s, m, kinship, **reach) for s in STREAMS} for m in MEMORIES}
    parts, frames, lie, out = [], [], [], []
    for part in range(count):
        sl, t0 = slice(part * fb.STEP, (part + 1) * fb.STEP), time.time()
        lie.append(SE.part_sites(xyz[sl]))
        p = lean.prepared(model, xyz[sl], fea[sl])
        frames.append(SM.part_frame(model, p))
        SE.same_places(lie[part], frames[part])
        parts.append(lean.parked(p))
        del p
        order = coded_order(xyz[sl])
        same_rows(xyz[sl][order], fea[sl][order], frames[part][0], parts[part])
        kinship.add(table["who"][sl][order], parts[part])
        torch.cuda.empty_cache()
        drawn = SE.drawn_rows(model, extras, heads, parts, frames, part, rows, generator, True, True, lie)
        out.append(measured(readers, drawn, kinship))
        del drawn
        torch.cuda.empty_cache()
        log(f"[kin] {sid[:12]} part {part + 1} of {count}: {savings(out[-1:])['main']}, {time.time() - t0:.0f} s, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB")
    return out, len(xyz)


def same_rows(xyz: torch.Tensor, fea: torch.Tensor, world: np.ndarray, p: dict) -> None:
    """The Gaussians in the coding order are the part's coded rows: their places to within a voxel, and their opacity, scale and rotation to within half a step."""
    box = (xyz.amax(0) - xyz.amin(0)).double().numpy()
    assert (np.abs(world - xyz.double().numpy()) <= box * 2.0 ** -15).all(), "the positions are not in the coding order"
    off, half = (fea[:, 48:].double() - p["geo_q"].double()).abs(), 0.5 * p["q_geo"].double()
    share = float((off <= half * (1 + 1e-3) + 1e-5).double().mean())    # (FCGS clamps the farthest symbols of a part)
    assert share > 0.999, f"only {100 * share:.2f} % of the values are where the coding order puts them"


# ---------------------------------------------------------------- all scenes

def positions(head, grids, cum, view, frame=None):
    got = POSITIONS(head, grids, cum, view, frame)
    return KinPositions(got, head) if isinstance(head, Kin) else got


POSITIONS = None


def run(cfg: dict) -> dict:
    global POSITIONS
    from . import fcgs_combined_train as CT
    from . import fcgs_refined_train, main_memory
    from . import fcgs_scene_errors as SE

    if POSITIONS is None:
        POSITIONS, SE.positions = SE.positions, positions
    CT.reader_of = fcgs_refined_train.reader_of
    out, arm, seed = Path(cfg["data.model_path"]), str(cfg["arm"]), int(cfg["seed"])
    folders = [Path(cfg["models"]) / f"seed{int(cfg['grown_seed'])}" / sid for sid in cfg["scenes"]]
    readers, own = CT.load_readers(str(cfg["checkpoint"]).format(seed=seed), [arm])
    assert int(own["seed"]) == seed and own["memory"] == "R", (own["seed"], own["memory"])
    model, extras, _ = CT.frozen("R", seed, own)
    reach = {**own["reach"], "chunk": CT.file_rows_of(own)}
    out.mkdir(parents=True, exist_ok=True)
    result = {}
    for folder in folders:
        target = out / f"{folder.name}.json"
        if not target.exists():
            size, t0 = about(folder)["here"]["gaussians"], time.time()
            main_memory.wait_for(2.5 + 2.5 * size / 1e6 + 2.5, f"the rows of {folder.name}")
            parts, n = scene_rows(model, extras, readers[arm], folder, int(cfg["rows"]), seed, reach, lambda t: print(t, flush=True))
            torch.save(parts, target.with_suffix(".tmp"))
            target.with_suffix(".tmp").replace(target.with_suffix(".pt"))
            target.write_text(json.dumps({"gaussians": n, "savings": savings(parts), "fm_bits": {s: round(v["fm"]) for s, v in totals(parts).items()}, "seconds": round(time.time() - t0)}) + "\n")
        result[folder.name] = json.loads(target.read_text())
        print(f"[kin] {folder.name}: {result[folder.name]}", flush=True)
    return {"arm": arm, "seed": seed, "checkpoint": str(cfg["checkpoint"]).format(seed=seed), "scenes": result, "peak_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)}


def main(argv=None) -> int:
    from .fcgs_train import load_config

    argv = sys.argv[1:] if argv is None else argv
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    cfg = load_config(argv[0], argv[1:])
    result = run(cfg)
    (Path(cfg["data.model_path"]) / "results.json").write_text(json.dumps({"kin": result}, indent=1) + "\n")
    (Path(cfg["data.model_path"]) / "per_view.json").write_text(json.dumps({"kin": {}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
