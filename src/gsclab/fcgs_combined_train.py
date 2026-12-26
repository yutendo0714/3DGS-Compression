"""The readers of gsclab.fcgs_combined_reader over E084's memory M, E085's scene memory S or E087's window memory W: their row
files, training and measurement. gsclab.fcgs_error_train (E091) with any of the memories and the two-pass reader; one memory a run
(`memory`), its arms side by side.

An arm is "<E|V|C|F>[P][A][D][K][G][L].<form>": E keeps FM's predictions beside the symbols, V the symbols only; C is E whose memory is a context
only (no copies in the mixture), F reads no other row (the control without a memory); P infers the copies' source from the row's symbols decoded before; A reads FM's errors on them as a plain context;
D does without the memory's own head (the candidates are weighed by their distance only, fcgs_combined_reader.by_distance);
K lets geo's head read the decoded colours (gsclab.fcgs_colours; the row files need them: `colours`); G lets every head read how the
decoded positions lie around the row and its candidates (gsclab.fcgs_sites; in the row files with `sites`); L adds the regression between the row's channels
that its candidates' errors show (gsclab.fcgs_local);
form const, net or att. `blocks` (per stream; none: fcgs_combined_reader.BLOCK): the live channels a coder call takes; `file_rows`: the
rows of a stage that a file of such calls holds (fcgs_scene_errors.BlockFiles, the codec's piece). `pass_rows`: the rows of a batch
the training passes at a time, `graphs`: as captured CUDA graphs (gsclab.fcgs_passes). `bare`: the rows that have no candidates (stage 0 of a scene's first part) are drawn, learnt and coded by the
heads as well, their memory covered; without it they keep FM's mixture, as in E091.

    mode=rows    split=train|dev: the row files of a memory (fcgs_scene_errors.drawn_rows; the rows drawn are those of E091's files of
                 M, which an arm over M reads as they are), or of several (`memory` "R,M") from one pass, in rows_dir/<memory>.
                 `colours`: with geo's colours; `sites`: with the lie of the positions; `rows_from`: E091's files, where they exist, are taken from there and get the colours only;
    mode=train   the arms on the same batches (fcgs_error_train.fit: resumable with the same bits), then the bits of FM, the memory
                 itself ("M" in the records of row files, whichever memory it is) and every arm on dev's row files;
    mode=scenes  FM, the memory and the arms of a checkpoint on whole scenes (fcgs_scene_errors.scene_record); with `share` n the memory's
                 own mixture and the arms `everywhere` on every row, the others on one file in n ("on_share" in the records: every
                 name's bits there; without any arm `everywhere`, over a memory of REACH, the other files are not measured at all); with `graphs`
                 the readers answer from captured graphs (gsclab.fcgs_passes.Answers).
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import yaml

from . import fcgs_bridge as fb
from . import fcgs_error_train as ET
from . import fcgs_lean as lean
from . import fcgs_memory_train as T
from . import fcgs_scene_errors as SE
from . import fcgs_scene_memory as SM
from . import fcgs_window_memory as WM
from .exact_resume import ExactResume
from .fcgs_colours import Tints, in_steps
from .fcgs_combined_reader import CombinedReader
from .fcgs_error_memory import LIVE, STREAMS, pack
from .fcgs_head_learning import learning, split
from .fcgs_memory import NEAR, Positions
from .fcgs_passes import Answers, Passes
from .fcgs_train import parts_of, scene_id, splits
from .fcgs_train import trained as base_of

ROOT = Path(__file__).resolve().parents[2]
GAPS = {"M": 3, "S": 4, "W": 5, "R": 5, "Rn": 5, "Rp": 5}               # the values of a candidate's gap
# the memories without a head of their own: `reach` of the config, and what the two controls change of it
REACH = {"R": {}, "Rn": {"real": False}, "Rp": {"bank": False, "grow": None}}      # Rn: near in FCGS's frame; Rp: the part's earlier stages only


def lam_of(cfg: dict) -> float:
    """The rate of the frozen FM (E069 has 1e-4, 4e-4 and 16e-4; the memories with a head of their own 4e-4 only)."""
    lam = float(cfg.get("lam") or 0.0004)
    assert lam == 0.0004 or cfg["memory"] in REACH, (lam, cfg["memory"])
    return lam


def checkpoint_of(memory: str, seed: int, lam: float = 0.0004) -> Path:
    if memory in REACH:
        return T.E069.parent / f"lmb{lam}" / f"FM_seed{seed}_80k" / "checkpoint.pt"
    runs = {"M": ET.E084, "S": ROOT / "outputs" / "E085" / "phase1" / "lmb0.0004", "W": ROOT / "outputs" / "E087" / "phase1" / "lmb0.0004"}
    return runs[memory] / f"{memory}_seed{seed}_40k" / "checkpoint.pt"


def frozen(memory: str, seed: int, cfg: dict) -> tuple:
    """(model, extras, the memory's heads) of the seed, frozen; those of REACH have none, their candidates are fcgs_scene_errors.Reach's."""
    if memory == "M":
        return ET.frozen(seed)
    if memory in REACH:
        lam = lam_of(cfg)
        base = T.base(seed) if lam == 0.0004 else base_of({**yaml.safe_load(T.E069_CONFIG.read_text()), "arm": "FM", "lam": lam, "seed": seed,
                                                           "checkpoint": str(checkpoint_of("R", seed, lam))})
        return (*base, {s: SE.Reach(s, chunk=file_rows_of(cfg), **{**(cfg.get("reach") or {}), **REACH[memory]}) for s in STREAMS})
    if memory == "W":
        state = torch.load(checkpoint_of("W", seed), map_location="cuda", weights_only=False)
        heads = WM.frozen(WM.window_heads(seed, state["cfg"]), state)
        for h in heads.values():
            h.sub_stages = int(state["cfg"]["sub_stages"])
        return (*T.base(seed), heads)
    cfg = yaml.safe_load((ROOT / "configs" / "fcgs" / "e085.yaml").read_text())
    model, extras, variants = SM.loaded_heads({**cfg, "arm": "S", "seed": seed, "checkpoint": str(checkpoint_of("S", seed))})
    return model, extras, variants["S"][0]


def file_rows_of(cfg: dict) -> int:
    rows = int(cfg.get("file_rows") or ET.PIECE)
    assert rows == ET.PIECE or cfg["memory"] != "W", "W's sub-stages end at the measurement's pieces"
    return rows


def reader_of(name: str, stream: str, memory: str, seed: int, cfg: dict) -> CombinedReader:
    kind, form = name.split(".")
    rest = kind[1:].removesuffix("L").removesuffix("G").removesuffix("K")
    assert kind[0] in "EVCF" and rest in (("", "A") if kind[0] == "F" else ("", "P", "A", "PA", "D", "PD", "AD", "PAD")), name
    assert memory not in REACH or "D" in kind or kind[0] == "F", f"{name}: {memory} has no head to go by"
    r = CombinedReader(stream, form, kind[0] != "V", "P" in kind, gaps=GAPS[memory], seed=1000 * seed + STREAMS.index(stream), hidden=int(cfg["hidden"]),
                       rep=int(cfg["rep"]), emb=int(cfg["emb"]), heads=int(cfg["heads"]), key_dim=int(cfg["key_dim"]), past="A" in kind,
                       blind=kind[0] == "F", copies=kind[0] != "C", block=(cfg.get("blocks") or {}).get(stream), alone="D" in kind,
                       colour="K" in kind and stream == "geo", around="G" in kind, local="L" in kind)
    r.bare = bool(cfg.get("bare"))
    return r


def readers_of(arms: list[str], memory: str, seed: int, cfg: dict) -> dict:
    """{arm: {stream: reader}}. Arms that are the same head on a stream (K is for geo only) share its reader: it is trained, measured and
    coded once for all of them."""
    made, out = {}, {}
    for a in arms:
        kind, form = a.split(".")
        same = {s: (a if s == "geo" else f"{kind.replace('K', '')}.{form}", s) for s in STREAMS}
        for s, key in same.items():
            if key not in made:
                made[key] = reader_of(a, s, memory, seed, cfg)
        out[a] = {s: made[key] for s, key in same.items()}
    return out


# ---------------------------------------------------------------- the row files of S and W

def with_colours(model, known: dict, p: dict, rows: int, generator: torch.Generator) -> dict:
    """E091's row file of a part (`known`) with what the decoded colours say of its geo rows, drawn again as the file drew them."""
    for n in (int(p["mask_fea"].sum()), int(p["mask_feq"].sum()), p["n"]):                          # fea's, feq's, geo's
        drawn = torch.randperm(n, generator=generator)[:rows].sort().values
    cum, live = [int(c) for c in p["sn"]], list(LIVE["geo"])
    mine = drawn[drawn >= cum[1]]
    x = torch.round(p["geo_q"][mine][:, live] / p["q_geo"][0, live])
    assert torch.equal(x.to(torch.int16), known["geo"]["x"]), "not the rows of the file"
    found = Positions(p["norm_xyz"], cum).near(mine.numpy(), NEAR)
    known["geo"]["f"].update(pack(Tints(in_steps(p["fe_final"], "cuda")).cues(mine.cuda(), found)))
    return known


def make_rows(cfg: dict) -> dict:
    """fcgs_error_train.make_rows for any of the memories: per scene the parts up to the ones it draws from (M: only those), prepared
    once and kept on the CPU. `memory` "R,M": the files of each from one pass over the scene, in rows_dir/<memory>. The next scene is read
    and the last one's files are written while the card works on this one."""
    seed, split, memories = int(cfg["seed"]), cfg["split"], [m.strip() for m in str(cfg["memory"]).split(",")]
    several, model, extras = {}, None, None
    for m in memories:
        model, extras, several[m] = frozen(m, seed, cfg)
    folder = {m: ET.row_files({**cfg, "rows_dir": str(Path(cfg["rows_dir"]) / m) if len(memories) > 1 else cfg["rows_dir"]}, split) for m in memories}
    done, t0, way, colours, bare = 0, time.time(), ET.guest(cfg), bool(cfg.get("colours")), bool(cfg.get("bare"))
    todo = []
    for at, (_, ply, _) in enumerate(folder[memories[0]]):
        base = {m: folder[m][at][0] for m in memories}
        base = {m: b for m, b in base.items() if not b.with_name(b.name + ".done").exists()}
        if base:
            todo.append((ply, base))
    reader, writer, ahead, last = ThreadPoolExecutor(1), ThreadPoolExecutor(1), None, None         # (they finish what they do at an exit)
    scene = any(SE.of_scene(h["geo"]) for h in several.values())

    def loaded(ply) -> tuple:
        """The scene, the parts to draw from, the generator of the rows, and with `sites` the lie of the positions of the parts it needs."""
        xyz, fea, count = parts_of(ply, "cpu")
        chosen, generator = ET.draw_of(seed, scene_id(ply), count)
        want = range(count) if split == "dev" else [chosen]
        lie = [SE.part_sites(xyz[k * fb.STEP: (k + 1) * fb.STEP]) if scene or k in want else None for k in range(max(want) + 1)] if cfg.get("sites") else None
        return xyz, fea, count, want, generator, lie

    def written(files: list, marks: dict) -> None:
        for f, res in files:
            ET.stored(res, f.with_suffix(".tmp"))
            f.with_suffix(".tmp").replace(f)
        for mark, text in marks.items():
            mark.write_text(text)

    for at, (ply, base) in enumerate(todo):
        if way is not None:
            way.check()
        t1, sid = time.time(), scene_id(ply)
        for b in base.values():
            b.parent.mkdir(parents=True, exist_ok=True)
        xyz, fea, count, want, generator, lie = (ahead or reader.submit(loaded, ply)).result()
        ahead = reader.submit(loaded, todo[at + 1][0]) if at + 1 < len(todo) else None
        names, parts, frames, files = {m: [] for m in base}, [], [], []
        before = Path(cfg["rows_from"]) / f"seed{seed}" / split if cfg.get("rows_from") else None
        before = before if before is not None and (before / f"{sid}.done").exists() else None
        for part in range(max(want) + 1):
            if part not in want and not scene:
                parts.append(None)
                frames.append(None)
                continue
            sl = slice(part * fb.STEP, (part + 1) * fb.STEP)
            p = lean.prepared(model, xyz[sl], fea[sl])
            frames.append(SM.part_frame(model, p))
            if lie is not None:
                SE.same_places(lie[part], frames[part])
            parts.append(lean.parked(p))
            del p
            torch.cuda.empty_cache()
            if part not in want:
                continue
            if before is not None:
                assert memories == ["M"] and colours and not bare
                known = torch.load(before / f"{sid}_{part}.pt", weights_only=True, map_location="cpu")
                res = {"M": with_colours(model, known, parts[part], int(cfg["rows"]), generator)}
            else:
                res = SE.drawn_rows(model, extras, {m: several[m] for m in base}, parts, frames, part, int(cfg["rows"]), generator, bare, colours, lie)
            for m, b in base.items():
                files.append((b.with_name(f"{b.name}_{part}.pt"), res[m]))
                names[m].append(files[-1][0].name)
        if last is not None:
            last.result()
        last = writer.submit(written, files, {b.with_name(b.name + ".done"): json.dumps({"files": names[m], "parts": count, "seconds": round(time.time() - t1, 1)})
                                              for m, b in base.items()})
        done += 1
        off = {m: max(abs(v["e084_bits"]["m_live"] - ET.m_bits(v)) / v["e084_bits"]["m_live"] for v in r.values()) for m, r in res.items()}
        print(f"[rows] {split} {sid[:12]}: parts {[n[-4:-3] for n in names[next(iter(base))]]} of {count}, {time.time() - t1:.1f} s, "
              + ", ".join(f"{m}'s bits off by {v:.1e}" for m, v in off.items()) + f", peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
        del res, xyz, fea, parts, frames, files, lie
        torch.cuda.empty_cache()
    if last is not None:
        last.result()
    return {"split": split, "seed": seed, "made": done, "seconds": round(time.time() - t0)}


# ---------------------------------------------------------------- training

def train(cfg: dict) -> dict:
    """mode=train: fcgs_error_train.train for this module's readers."""
    seed, out, memory = int(cfg["seed"]), Path(cfg["data.model_path"]), cfg["memory"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    arms = [a.strip() for a in str(cfg["arms"]).split(",")]
    torch.manual_seed(seed)
    readers = readers_of(arms, memory, seed, cfg)
    for per in readers.values():
        for r in per.values():
            r.to(device)
    resume = ExactResume(out, cfg, int(cfg["save_every"]))
    ended, answers = resume.finished(), None
    if ended is None:
        rows = int(cfg["batch"]) // int(cfg["buffer_scenes"]) * int(cfg["buffer_scenes"])              # (RowBuffer.batch's)
        passes = Passes(readers, rows, int(cfg.get("pass_rows") or rows), float(cfg["clip"]), device, bool(cfg.get("graphs")))
        answers = Answers(passes.graphs, pool=passes.pool)
        seconds = ET.fit(cfg, readers, out, resume, device, passes, answers)
        del passes
        gc.collect()                                                    # the graphs' memory, before the measurement
        torch.cuda.empty_cache()
    else:                                                               # stopped in the measurement below
        seconds = ended["train_seconds"]
        for a, per in readers.items():
            for s, r in per.items():
                r.load_state_dict(ended["readers"][a][s])
    return {"seed": seed, "memory": memory, "arms": arms, "train_seconds": seconds,
            "parameters": {a: {s: sum(p.numel() for p in r.parameters()) for s, r in per.items()} for a, per in readers.items()},
            "dev_rows": ET.measure_rows(readers, cfg, device, answers or Answers(bool(cfg.get("graphs")) and device == "cuda")),
            "peak_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3) if device == "cuda" else 0, **resume.summary()}


def load_readers(path: str, arms: list[str], device="cuda") -> tuple[dict, dict]:
    """({arm: {stream: reader}}, the run's config) of a checkpoint."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    cfg = state["cfg"]
    out = readers_of(arms, cfg["memory"], int(cfg["seed"]), cfg)
    for a, per in out.items():
        for s, r in per.items():
            r.load_state_dict(state["readers"][a][s])
            r.to(device).eval().requires_grad_(False)
    return out, cfg


# ---------------------------------------------------------------- whole scenes

def points(rec: dict, name: str, over: str) -> float:
    """What `name` takes off the ideal bits of `over` in a scene's record, in points of FM's bits, on the rows where `name` was measured on
    every stream (the share's, if one of its heads was asked there only)."""
    of = [rec[s] for s in STREAMS]
    if any(name not in r["ideal"] for r in of):
        of = [r["on_share"] for r in of]
    return 100 * sum(r["ideal"][over] - r["ideal"][name] for r in of) / sum(r["ideal"]["FM"] for r in of)


def plys_of(name: str) -> list[Path]:
    """The scenes of a set: `dev` (E069's 20), `official` (FCGS's own test list, 100 scenes of DL3DV-GS), `standard` (3DGS's public models of the papers' 13
    scenes), or one of gsclab.dl3dv_gs_heldout_late's draws."""
    if name in ("dev", "official"):
        return splits()["dev" if name == "dev" else "test"]
    if name == "standard":
        from .standard_scenes import SCENES, model_ply

        return [model_ply(s) for s in SCENES]
    from .dl3dv_gs_heldout_late import plys

    return plys(name)


def asked_readers(path: str, arms: list[str], everywhere: list[str], share: int, extras_of) -> tuple[dict, dict, object]:
    """load_readers for names that may go on learning while they are measured (`EPADKG.att@head=3e-4+ramp=64`, gsclab.fcgs_head_learning: a reader of its own,
    which must see every file). `extras_of(config)`: what fcgs_combined_train.frozen gives for the checkpoint's run."""
    names = {a: split(a) for a in arms}
    trained, cfg = load_readers(path, list(dict.fromkeys(base for base, _ in names.values())))
    frozen_ = extras_of(cfg)
    out = {}
    for a, (base, learn) in names.items():
        assert not learn or not share or a in everywhere, f"{a} learns on every file: it cannot be measured on a share of them"
        out[a] = learning(trained[base], learn, frozen_[1], cfg, file_rows_of(cfg)) if learn else trained[base]
    return out, cfg, frozen_


def scenes(cfg: dict) -> dict:
    """mode=scenes: the set `scene_set` (plys_of) under FM, the memory and `arms` of `checkpoint`; `coded`: the names whose coder's bits are
    counted ("M", "S" or "W" is the memory itself)."""
    from .scene_store import SceneStore

    name = str(cfg["scene_set"])
    plys = plys_of(name)
    if cfg.get("scene"):
        plys = [p for p in plys if scene_id(p).startswith(str(cfg["scene"]))]
    plys = plys[: int(cfg["limit"])] if cfg.get("limit") else plys
    missing = [str(p) for p in plys if not p.exists()]
    assert plys and not missing, f"{name}: no scenes or missing plys {missing[:3]}"
    arms, coded = ([a.strip() for a in str(cfg.get(k) or "").split(",") if a.strip()] for k in ("arms", "coded"))
    seed, memory = int(cfg["seed"]), cfg["memory"]
    share, everywhere = int(cfg.get("share") or 0), [a.strip() for a in str(cfg.get("everywhere") or "").split(",") if a.strip()]
    assert set(everywhere) <= set(arms) and (share or not everywhere), (share, everywhere)
    lam = {"lam": cfg["lam"]} if cfg.get("lam") else {}                 # (`lam`: the arms at another rate)
    if arms:
        readers, trained, (model, extras, heads) = asked_readers(str(cfg["checkpoint"]), arms, everywhere, share, lambda c: frozen(memory, seed, {**c, **lam}))
        assert (int(trained["seed"]), trained["memory"]) == (seed, memory), (trained["seed"], trained["memory"])
    else:
        readers, trained, (model, extras, heads) = {}, None, frozen(memory, seed, {**cfg, **lam})
    as_trained = {**(trained or cfg), **lam}
    on_share = tuple(a for a in arms if share and a not in everywhere)
    store = SceneStore(cfg["data.model_path"], cfg, plys, [*([cfg["checkpoint"]] if arms else []), checkpoint_of(memory, seed, lam_of(as_trained))])
    answers = Answers(bool(cfg.get("graphs")))
    for ply in plys:
        if store.has(ply):
            continue
        rec = SE.scene_record(model, extras, heads, readers, ply, coded, memory, file_rows_of(as_trained), share, on_share, answers)
        store.keep(ply, rec)
        print(f"[scenes] {scene_id(ply)[:12]}: {rec['parts']} parts, {rec['seconds']} s, peak {rec['peak_gib']} GiB; ideal bits, points of FM's: "
              f"{memory} {points(rec, memory, 'FM'):+.3f}; less than {memory}: " + ", ".join(f"{a} {points(rec, a, memory):+.3f}" for a in arms), flush=True)
    return {"seed": seed, "memory": memory, "set": name, "arms": arms, "coded": coded, "checkpoint": str(cfg.get("checkpoint")),
            "scenes": store.records_of(plys), "scenes_kept_from_earlier_attempts": store.reused}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    fraction = os.environ.get("GSCLAB_GPU_FRACTION")
    if fraction:
        torch.cuda.set_per_process_memory_fraction(float(fraction))
    cfg = T.load_config(argv[0], argv[1:])
    out = Path(cfg["data.model_path"])
    out.mkdir(parents=True, exist_ok=True)
    info = {"rows": make_rows, "train": train, "scenes": scenes}[cfg["mode"]](cfg)
    (out / "results.json").write_text(json.dumps({"fcgs": info}, indent=1))
    (out / "per_view.json").write_text(json.dumps({"fcgs": {}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
