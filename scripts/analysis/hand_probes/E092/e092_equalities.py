"""Checks of E092's code on real networks and scenes cut small (parts of `STEP` Gaussians, the first three of a dev scene; not an
experiment, no criterion). gsclab.fcgs_scene_errors against what is measured already:

  1. M on a part: FM's and M's bits, ideal and coded, as fcgs_error_train.stream_bits gives them;
  2. S on a part with an earlier one: FM's and S's bits, ideal and coded, as fcgs_scene_memory.stream_bits_scene gives them;
  3. the drawn rows under M: fcgs_error_train.drawn_rows' tensors;
  4. the drawn rows under S (every row drawn): S's bits, the predictions kept of the earlier parts and the readers' bits as
     stream_bits gives them on the whole part;
  5. a reader going block by block, as the codec does, against the whole row at once.

Usage (PYTHONPATH src): python e092_equalities.py cap_gb [scene]
"""
import sys
import time

import torch

from gsclab import fcgs_bridge as fb
from gsclab import fcgs_combined_train as CT
from gsclab import fcgs_error_train as ET
from gsclab import fcgs_memory_train as T
from gsclab import fcgs_scene_errors as SE
from gsclab import fcgs_scene_memory as SM
from gsclab.fcgs_combined_reader import CombinedReader
from gsclab.fcgs_entropy import prepare
from gsclab.fcgs_error_memory import STREAMS, unpack
from gsclab.fcgs_train import parts_of, scene_id, splits

STEP = 40_000


def relative(a: float, b: float) -> str:
    return f"{abs(a - b) / max(abs(b), 1e-30):.1e}"


@torch.no_grad()
def main() -> None:
    torch.cuda.set_per_process_memory_fraction(float(sys.argv[1]) / 23.99)
    t0, name = time.time(), sys.argv[2] if len(sys.argv) > 2 else ""
    ply = [p for p in splits()["dev"] if scene_id(p).startswith(name)][0]
    xyz, fea, _ = parts_of(ply, device="cpu")
    xyz, fea, fb.STEP = xyz[: 3 * STEP].clone(), fea[: 3 * STEP].clone(), STEP
    model, extras, m_heads = CT.frozen("M", 0)
    _, _, s_heads = CT.frozen("S", 0)
    print(f"{scene_id(ply)[:12]}: networks ready, {time.time() - t0:.0f} s", flush=True)
    parts, frames = [], []
    for k in range(3):
        p = prepare(model, xyz[k * STEP: (k + 1) * STEP].cuda(), fea[k * STEP: (k + 1) * STEP].cuda())
        frames.append(SM.part_frame(model, p))
        parts.append(T.parked(p))
        del p
    cfg = {"candidates": 64, "eval_chunk": ET.PIECE, "seed": 0}
    readers = {}
    for i, arm in enumerate(("E.net", "EP.net", "VP.const", "EPA.att", "EA.net")):
        kind, form = arm.split(".")
        readers[arm] = {s: CombinedReader(s, form, kind[0] == "E", "P" in kind, gaps=4, seed=i, past="A" in kind).cuda() for s in STREAMS}
        g = torch.Generator().manual_seed(i)
        for r in readers[arm].values():
            for prm in r.parameters():
                prm.add_(0.02 * torch.randn(prm.shape, generator=g).cuda())
    banks, records = {s: SM.Bank() for s in STREAMS}, {s: SE.KeptScene() for s in STREAMS}
    for k in range(3):                                                 # the scene as scene_record walks it
        kept = {}
        for s in STREAMS:
            view = banks[s].view(*frames[k][1:]) if len(banks[s]) >= 64 else None
            p = T.stream_view(parts[k], s)
            got, kept[s] = SE.stream_bits(model, extras[s], s_heads[s], readers if k == 2 else {}, p, s, ["S", *readers] if k == 2 else ["S"], "S",
                                          view, records[s], keep=True)
            ref = SM.stream_bits_scene(model, extras[s], {"S": (s_heads[s], "scene")}, p, s, cfg, view, f"x/{k}", True)["stages"]
            fm, own, coded = (sum(st[key] for st in ref) for key in ("fm", "S", "S_coded"))
            print(f"part {k} {s}: FM off {relative(got['ideal']['FM'], fm)}, S off {relative(got['ideal']['S'], own)}, coded {got['coded']['S']} "
                  f"against {coded}{'' if got['coded']['S'] == coded else ' UNEQUAL'}", flush=True)
            if k == 0:                                                 # 1 and 3
                a, _ = SE.stream_bits(model, extras[s], m_heads[s], {}, p, s, ["M"], "M")
                b = ET.stream_bits(model, extras[s], m_heads[s], {}, p, s, ["M"])
                print(f"part 0 {s}, memory M: equal to fcgs_error_train's {a == b}", flush=True)
            if k == 2:
                print(f"part 2 {s}: coded/ideal " + ", ".join(f"{a} {got['coded'][a] / got['ideal'][a]:.4f}" for a in ("S", *readers))
                      + "; ideal less than S (%) " + ", ".join(f"{a} {100 * (1 - got['ideal'][a] / got['ideal']['S']):+.2f}" for a in readers), flush=True)
                kept[s] = (kept[s], got, len(view))
        if k < 2:
            SM.add_part(banks, parts[k], frames[k][0])
            for s in STREAMS:
                records[s].add(kept[s].e, kept[s].lk)
    a = SE.drawn_rows(model, extras, m_heads, parts, frames, 0, 3000, torch.Generator().manual_seed(5))
    b = ET.drawn_rows(model, extras, m_heads, xyz, fea, 0, 3000, torch.Generator().manual_seed(5))
    same = [torch.equal(a[s]["x"], b[s]["x"]) and all(torch.equal(a[s]["f"][q], b[s]["f"][q]) for q in b[s]["f"]) and a[s]["fm0"] == b[s]["fm0"]
            and a[s]["e084_bits"] == b[s]["e084_bits"] for s in STREAMS]
    print("the drawn rows under M equal fcgs_error_train's:", same, flush=True)
    rows = SE.drawn_rows(model, extras, s_heads, parts, frames, 2, 10 ** 9, torch.Generator().manual_seed(5))        # 4: every row
    for s in STREAMS:
        v, (whole, got, bank) = rows[s], kept[s]
        n = v["x"].shape[0]
        off = relative(ET.m_bits(v), v["e084_bits"]["m_live"])
        sums = dict.fromkeys(readers, 0.0)
        blocks = {}
        for i in range(0, n, 2048):
            f, x = unpack({q: t[i: i + 2048] for q, t in v["f"].items()}, "cuda"), v["x"][i: i + 2048].cuda().float()
            for a, per in readers.items():
                sums[a] += per[s].bits(f, x).double().sum().item()
                if i == 0:                                             # 5
                    r, now = per[s], None
                    ev, full = r.begin(len(x), "cuda"), r(f, x)
                    worst = 0.0
                    for b, here in enumerate(r.by_block.here):
                        j = int(r.by_block.group[b])
                        now = r.group(f, j) if now is None or now["j"] != j else now
                        worst = max([worst, *(float((p - q[:, here]).abs().max()) for p, q in zip(r.block(now, ev, b), full))])
                        r.decoded(now, ev, b, x[:, here])
                    blocks[a] = f"{worst:.1e}"
        dead = got["ideal"]["S"] - v["e084_bits"]["m_live"]            # the channels that never move keep S's bits
        print(f"rows {s}: {n} of {v['part_rows']}, {float((v['f']['gap'] == 3).float().mean()):.3f} of the candidates from earlier parts; S's bits off "
              f"{off} (packed), {relative(v['e084_bits']['m_all'], got['ideal']['S'])} (all channels); the readers' off "
              + ", ".join(f"{a} {relative(sums[a] + dead, got['ideal'][a])}" for a in readers) + "; block by block off " + str(blocks), flush=True)
    print(f"done, {time.time() - t0:.0f} s, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
