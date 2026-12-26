"""E091 hand probes 8 and 9, their rows (drawn again as E091's row files drew them: the same generator, checked against the files'
symbols). FCGS codes fea, then feq, then geo, so the decoder has
  - every colour of a part before the first geometry symbol, and FM's contexts of geo read none of them: for the geo rows the row's
    own decoded colours and those of its 64 candidates, and which of them came through fea's latents (probe 8);
  - the colours of all fea rows, of every stage, before the first feq symbol, and the memory of feq holds feq rows only: for the feq
    rows the 64 nearest fea rows of the part (decoded colours, squared distances, positions relative to the row), and the distances
    and positions of E084's 64 candidates (probe 9).
Colours are in the steps of feq's quantiser (2-byte floats). One file per row file, about 90 MB.

Usage (PYTHONPATH src): python e091_colour_rows.py cap_gb rows_dir out_dir probe2.json [dev files [train files]]
"""
import json
import sys
import time
from pathlib import Path

import torch

from gsclab import fcgs_bridge as fb
from gsclab import fcgs_error_train as ET
from gsclab.fcgs_entropy import prepare
from gsclab.fcgs_error_memory import STREAMS, Columns
from gsclab.fcgs_memory import NEAR, Positions
from gsclab.fcgs_train import scene_id, splits


def fea_sources(p: dict, colours: torch.Tensor, drawn: torch.Tensor) -> dict:
    """For the drawn feq rows with a memory: E084's candidates' distances, and the 64 nearest rows among all the part's fea rows."""
    from scipy.spatial import cKDTree

    cum, xyz = [int(c) for c in p["tn"]], p["norm_xyz"][p["mask_feq"]]
    mine = drawn[drawn >= cum[1]].numpy()
    pos = Positions(xyz, cum)
    found = pos.near(mine, NEAR)
    assert found["valid"].all()
    others = p["norm_xyz"][p["mask_fea"]].double().cpu().numpy()
    d, i = cKDTree(others).query(pos.xyz[mine], k=NEAR, workers=4)
    x = torch.round(p["fe_q"][torch.from_numpy(mine).cuda()] / p["q_fe"][0])
    return {"x": x.to(torch.int16).cpu(), "a_d2": torch.from_numpy(found["d2"]).float(), "a_diff": torch.from_numpy(pos.offsets(mine, found)).float(),
            "b_d2": torch.from_numpy(d ** 2).float(), "b_diff": torch.from_numpy(others[i] - pos.xyz[mine][:, None]).float(),
            "b_c": colours[p["mask_fea"]][torch.from_numpy(i).cuda()].cpu()}


@torch.no_grad()
def colours(model, xyz, fea, part: int, rows: int, generator: torch.Generator) -> dict:
    sl = slice(part * fb.STEP, (part + 1) * fb.STEP)
    p = prepare(model, xyz[sl].cuda(), fea[sl].cuda())
    for s in STREAMS:                                                   # fcgs_error_train.drawn_rows' draws, geo's last
        n = {"fea": int(p["mask_fea"].sum()), "feq": int(p["mask_feq"].sum()), "geo": p["n"]}[s]
        drawn = torch.randperm(n, generator=generator)[:rows].sort().values
        if s == "feq":
            feq_rows = drawn
    cum = [int(c) for c in p["sn"]]
    mine = drawn[drawn >= cum[1]]
    found = Positions(p["norm_xyz"], cum).near(mine.numpy(), NEAR)
    assert found["valid"].all()
    i, mine = torch.from_numpy(found["i"]).cuda(), mine.cuda()
    unit = p["q_fe"][0]                                                 # [48], one step per coefficient for all rows
    c = (p["fe_final"] / unit).clamp(-30000, 30000).half()
    col = Columns("geo", "cuda")
    x = torch.round(p["geo_q"][mine][:, col.live] / p["q_geo"][0][col.live])
    out = {"feq": fea_sources(p, c, feq_rows), "own": c[mine].cpu(), "cand": c[i].cpu(), "own_fea": p["mask_fea"][mine].cpu(), "cand_fea": p["mask_fea"][i].cpu(), "x": x.to(torch.int16).cpu(),
           "unit": unit.cpu()}
    del p, c, i
    return out


def main() -> None:
    cap, rows_dir, out = float(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    wanted = json.load(open(sys.argv[4]))["train_files"]
    limits = [int(v) for v in sys.argv[5:7]] + [None, None]
    torch.cuda.set_per_process_memory_fraction(cap / 23.99)
    model, _, _ = ET.frozen(0)
    t0 = time.time()
    ply_of = {scene_id(ply): (split, ply) for split in ("dev", "train") for ply in splits()[split]}
    dev = [m.stem for m in sorted((rows_dir / "seed0" / "dev").glob("*.done"))][: limits[0]]
    train = [n[:-3].rsplit("_", 1)[0] for n in wanted][: limits[1]]
    for sid in (*dev, *train):
        split, ply = ply_of[sid]
        where = out / split
        where.mkdir(parents=True, exist_ok=True)
        mark = json.loads((rows_dir / "seed0" / split / f"{sid}.done").read_text())
        if all((where / n).exists() for n in mark["files"]):
            continue
        xyz, fea, count = ET.parts_of(ply, device="cpu")
        chosen, generator = ET.draw_of(0, sid, count)
        for part in (range(count) if split == "dev" else [chosen]):
            name = f"{sid}_{part}.pt"
            assert name in mark["files"], (name, mark["files"])
            res = colours(model, xyz, fea, part, 8192, generator)
            known = torch.load(rows_dir / "seed0" / split / name, weights_only=True, map_location="cpu", mmap=True)
            assert torch.equal(res["x"], known["geo"]["x"]) and torch.equal(res["feq"]["x"], known["feq"]["x"]), f"{name}: not the rows of the file"
            torch.save(res, (where / name).with_suffix(".tmp"))
            (where / name).with_suffix(".tmp").replace(where / name)
            torch.cuda.empty_cache()
        print(f"{split} {sid[:10]}: {count if split == 'dev' else 1} parts, {time.time() - t0:.0f} s, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
