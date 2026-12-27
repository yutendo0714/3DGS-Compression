"""e092_learn_store.py <cap GB> <checkpoint> <arm> <folder> <a:b of dev>: every row of the first part of dev's scenes as the head is given it, a coder file at a time in the coding order
(e092_adapt_probe.first_part's), so that looks at ways of learning need neither FCGS nor the search again: <folder>/<scene>/<stream>_<file>.pt {f, x}, and <scene>/part.json with FM's bits,
the rows and the stage of every file. FM's output networks and the channels' steps lie in <folder>/shared.pt."""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch
P = Path("/workspace/3DGS-Compression")
sys.path.insert(1, str(P / "src")); sys.path.insert(1, str(P / "scripts/analysis/hand_probes/E092"))
import e092_adapt_probe as AP
from gsclab import fcgs_combined_train as CT
from gsclab import fcgs_error_train as ET
from gsclab.fcgs_error_memory import STREAMS, pack
from gsclab.fcgs_train import scene_id, splits


class Keeper:
    """Stands where e092_adapt_probe.Learner stands."""
    readers, warmed = {"still": None}, True

    def __init__(self, stream, pool):
        self.stream, self.pool, self.folder, self.waits, self.q = stream, pool, None, [], None

    def begin(self):
        self.n = 0

    def file(self, given):
        x = given["_x"].to(torch.int16)
        assert torch.equal(x.float(), given["_x"].float())
        item = {"f": pack({k: v for k, v in given.items() if not k.startswith("_")}), "x": x.cpu()}
        self.q = given["_q"][0].clone().cpu()
        self.waits.append(self.pool.submit(ET.stored, item, self.folder / f"{self.stream}_{self.n:03d}.pt", 2))
        self.n += 1
        while sum(not w.done() for w in self.waits) > 3:                 # (main memory)
            time.sleep(0.05)
        return [torch.zeros((), dtype=torch.float64, device="cuda")]

    def end(self):
        for w in self.waits:
            w.result()
        self.waits = []


def main():
    cap, checkpoint, arm, folder, span = float(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4]), sys.argv[5]
    torch.cuda.set_per_process_memory_fraction(cap / 23.99)
    torch.set_num_threads(3)
    _, cfg = CT.load_readers(checkpoint, [arm])
    model, extras, heads = CT.frozen(cfg["memory"], int(cfg["seed"]), cfg)
    pool = ThreadPoolExecutor(2)
    keepers = {s: Keeper(s, pool) for s in STREAMS}
    a, b = (int(v) for v in span.split(":"))
    for ply in splits()["dev"][a:b]:
        t0, here = time.time(), folder / scene_id(ply)
        if (here / "part.json").exists():
            continue
        here.mkdir(parents=True, exist_ok=True)
        for k in keepers.values():
            k.folder = here
        rec = AP.first_part(model, extras, heads, keepers, ply, cfg)
        torch.save({"heads_out": {s: extras[s].heads_out.cpu() for s in STREAMS}, "q": {s: k.q for s, k in keepers.items()}}, folder / "shared.pt")
        for s in STREAMS:
            extras[s].heads_out.cuda()
        (here / "part.json").write_text(json.dumps({s: {k: rec[s][k] for k in ("FM", "rows", "stage")} for s in STREAMS}))
        print(f"{scene_id(ply)[:10]} {({s: (len(rec[s]['rows']), sum(rec[s]['rows'])) for s in STREAMS})}, {time.time() - t0:.0f} s, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
