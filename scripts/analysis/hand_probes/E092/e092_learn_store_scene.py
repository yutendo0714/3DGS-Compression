"""store_scene.py <cap GB> <checkpoint> <arm> <folder> <a:b of dev> [parts]: the rows of dev's scenes as the whole-scene measurement (gsclab.fcgs_scene_errors.scene_record) shows them to a head
that goes on learning, a coder file each: <folder>/<scene>/<stream>_<file>.pt {f, x} and <scene>/part.json with FM's bits (of the live channels), the rows and the stage of every file. FM's
output networks and the channels' steps lie in <folder>/shared.pt. For the heads that ask for more than store_part.py's (the lie of the positions, files of 8,192 rows)."""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch
P = Path("/workspace/3DGS-Compression")
sys.path.insert(1, str(P / "src"))
from gsclab import fcgs_combined_train as CT
from gsclab import fcgs_error_train as ET
from gsclab import fcgs_final as FN
from gsclab import fcgs_head_learning as HL
from gsclab import fcgs_scene_errors as SE
from gsclab.fcgs_error_memory import STREAMS, mixture_bits, pack
from gsclab.fcgs_passes import Answers
from gsclab.fcgs_train import scene_id, splits


class Storer(HL.LearningReader):
    """Keeps the files it would have learnt from."""
    def __init__(self, reader, stream, file_rows, pool):
        super().__init__(reader, {"head": 1e-3}, file_rows, graphs=False)
        self.name, self.writers, self.folder, self.waits, self.meta = stream, pool, None, [], None

    def begin(self, folder):
        self.folder, self.stage, self.meta = folder, -1, {"FM": [], "rows": [], "stage": []}

    @torch.no_grad()
    def follow(self, f, x, at, stage_rows):
        """(The pieces of a file go to the main memory one by one: a file of 8,192 feq rows, twice while it is put together, does not fit beside the rest on the card.)"""
        self.stage += at == 0
        if f is None:
            assert not self.held
            return
        x = x.float()
        f = {**f, "bare": x.new_zeros(len(x))} if "bare" not in f else f
        fm = float(mixture_bits(x, f["m"], torch.exp(f["ls"]), torch.exp(f["lw"])).double().sum())
        self.held.append(({k: v.cpu() for k, v in pack(f).items()}, x.to(torch.int16).cpu(), fm))
        end = at + len(x)
        if end % self.file_rows and end < stage_rows:
            return
        n, held, self.held = len(self.meta["rows"]), self.held, []
        f, x = {k: torch.cat([h[0][k] for h in held]) for k in held[0][0]}, torch.cat([h[1] for h in held])
        self.waits.append(self.writers.submit(ET.stored, {"f": f, "x": x}, self.folder / f"{self.name}_{n:03d}.pt", 2))
        self.meta["FM"].append(sum(h[2] for h in held))
        self.meta["rows"].append(len(x))
        self.meta["stage"].append(self.stage)
        while sum(not w.done() for w in self.waits) > 2:                 # (main memory)
            time.sleep(0.05)

    def end(self):
        for w in self.waits:
            w.result()
        self.waits = []


def main():
    cap, checkpoint, arm, folder, span = float(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4]), sys.argv[5]
    most = int(sys.argv[6]) if len(sys.argv) > 6 else 1
    torch.cuda.set_per_process_memory_fraction(cap / 23.99)
    torch.set_num_threads(3)
    FN.install()
    trained, cfg = CT.load_readers(checkpoint, [arm])
    model, extras, heads = CT.frozen(cfg["memory"], int(cfg["seed"]), cfg)
    pool, file_rows = ThreadPoolExecutor(2), CT.file_rows_of(cfg)
    keepers = {s: Storer(trained[arm][s], s, file_rows, pool) for s in STREAMS}
    parts_of = SE.parts_of

    def few(ply, **kw):
        xyz, fea, count = parts_of(ply, **kw)
        return xyz, fea, min(count, most)

    SE.parts_of = few
    a, b = (int(v) for v in span.split(":"))
    for ply in splits()["dev"][a:b]:
        t0, here = time.time(), folder / scene_id(ply)
        if (here / "part.json").exists():
            continue
        here.mkdir(parents=True, exist_ok=True)
        for k in keepers.values():
            k.begin(here)
        rec = SE.scene_record(model, extras, heads, {arm: keepers}, ply, [], cfg["memory"], file_rows, answers=Answers(True))
        for k in keepers.values():
            k.end()
        torch.save({"heads_out": {s: extras[s].heads_out.cpu() for s in STREAMS}, "q": {s: keepers[s].q.cpu() for s in STREAMS}}, folder / "shared.pt")
        for s in STREAMS:
            extras[s].heads_out.cuda()
        (here / "part.json").write_text(json.dumps({s: keepers[s].meta for s in STREAMS}))
        print(f"{scene_id(ply)[:10]} " + ", ".join(f"{s} {len(keepers[s].meta['rows'])} files, {sum(keepers[s].meta['rows'])} rows, FM {sum(keepers[s].meta['FM']) / rec[s]['ideal']['FM']:.4f} of its bits, "
              f"still {100 * (1 - rec[s]['ideal'][arm] / rec[s]['ideal']['FM']):.2f}" for s in STREAMS) + f"; {time.time() - t0:.0f} s, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
