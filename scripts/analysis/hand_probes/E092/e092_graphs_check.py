"""The training passes as captured CUDA graphs (gsclab.fcgs_passes) against the same passes handed over kernel by kernel, on the row
files of the small trial (e092_small_trial.py; not an experiment, no criterion): 24 steps of a few arms without graphs, with them,
and with them stopped in step 17 and resumed from step 10's save; the readers, the records and dev's bits must be equal.

Usage (PYTHONPATH src): python e092_graphs_check.py cap_gb rows_dir work_dir [arms [key=value of the config ...]]
"""
import json
import sys
import time
from pathlib import Path

import torch

from gsclab import fcgs_combined_train as CT
from gsclab import fcgs_error_train as ET
from gsclab import fcgs_memory_train as T


def main() -> None:
    cap, rows, work = float(sys.argv[1]), Path(sys.argv[2]).resolve(), Path(sys.argv[3])
    arms = sys.argv[4] if len(sys.argv) > 4 else "EPA.net,FA.net,EPA.att,EPAD.att"
    torch.cuda.set_per_process_memory_fraction(cap / 23.99)
    cfg = T.load_config("/workspace/3DGS-Compression/configs/fcgs/e091.yaml",
                        ["memory=M", "seed=0", f"arms={arms}", f"rows_dir={rows}", "rows=4096", "steps=24", "batch=1024", "train_scenes=4",
                         "buffer_scenes=2", "refresh_every=5", "log_every=4", "curve_every=12", "save_every=10", "curve_scenes=1", "dev_scenes=1",
                         "blocks={fea: 1, feq: 1, geo: 1}", "file_rows=8192", "pass_rows=512", *sys.argv[5:]])

    def run(name: str, graphs: bool) -> dict:
        out, t = work / name, time.time()
        out.mkdir(parents=True, exist_ok=True)
        torch.cuda.reset_peak_memory_stats()
        r = CT.train({**cfg, "graphs": graphs, "data.model_path": str(out)})
        records = [{k: v for k, v in json.loads(line).items() if k != "seconds"} for line in (out / "metrics.jsonl").read_text().splitlines()]
        print(f"{name}: {time.time() - t:.0f} s with the measurement, training {r['train_seconds']} s, peak {r['peak_gib']} GiB, "
              f"{ {k: v for k, v in r.items() if k == 'earlier_attempt'} }", flush=True)
        return {"readers": torch.load(out / "checkpoint.pt", weights_only=False, map_location="cpu")["readers"], "records": records, "dev": r["dev_rows"]}

    def compare(a: dict, b: dict, what: str) -> None:
        pairs = [(v, b["readers"][arm][s][k]) for arm, per in a["readers"].items() for s, st in per.items() for k, v in st.items()]
        print(f"{what}: readers equal {all(torch.equal(p, q) for p, q in pairs)} (largest difference {max(float((p - q).abs().max()) for p, q in pairs):.1e}), "
              f"records equal {a['records'] == b['records']}, dev's bits equal {a['dev'] == b['dev']}", flush=True)

    plain, graphs = run("plain", False), run("graphs", True)
    compare(plain, graphs, "without graphs against with them")

    class Cut(ET.RowBuffer):                                            # the machine stops in step 17: the last save is step 10's
        taken = 0

        def next(self):
            Cut.taken += 1
            if Cut.taken == 17:
                self.close()
                raise KeyboardInterrupt
            return super().next()

    buffer, ET.RowBuffer = ET.RowBuffer, Cut
    try:
        run("cut", True)
    except KeyboardInterrupt:
        pass
    ET.RowBuffer = buffer
    compare(graphs, run("cut", True), "at once against stopped and resumed")


if __name__ == "__main__":
    main()
