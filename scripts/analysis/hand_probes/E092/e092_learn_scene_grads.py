"""scene_grads.py <cap GB> <checkpoint> <arm> <folder of store_part.py (for q and FM's networks)> <out folder> [every n-th training file] [first] [streams]: what every training scene would
change in the trained head. For each row file the mean slope of the bits at the trained weights over each quarter of its 8,192 rows, per stream, in the coordinates in which the layers'
inputs and slopes are white and scaled by the root of a row's information per tensor, so that a scene's best change of the weights is (to second order) minus the slope, and half its square the
gain in nats a row. The quarters share the scene's change, not the noise."""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent))
import look4b as L                                                         # (e092_learn_look_coordinates.py and the class Posterior of e092_learn_look_few_steps.py)
from look4b import CT, ET, FN, HL, Reader, STREAMS, whitened


def main():
    cap, checkpoint, arm, folder, out = float(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4]), Path(sys.argv[5])
    every, first = int(sys.argv[6]) if len(sys.argv) > 6 else 3, int(sys.argv[7]) if len(sys.argv) > 7 else 0
    streams = sys.argv[8].split(",") if len(sys.argv) > 8 else list(STREAMS)
    torch.cuda.set_per_process_memory_fraction(cap / 23.99)
    torch.set_num_threads(3)
    FN.install()
    trained, cfg = CT.load_readers(checkpoint, [arm])
    shared = torch.load(folder / "shared.pt", map_location="cpu", weights_only=False)
    here = Path(__file__).parent
    readers = {}
    for s in streams:
        heads_out, q = shared["heads_out"][s].cuda(), shared["q"][s].cuda()
        moments = {k: v.cuda() for k, v in torch.load(here / f"moments_{s}.pt", weights_only=True).items()}
        slopes = {k: v.cuda() for k, v in torch.load(here / f"slopes_{s}.pt", weights_only=True).items()}
        a, b = (whitened(m, moments, prefix, 0.03, slopes, 0.03) for m, prefix in ((trained[arm][s], "reader."), (heads_out, "fm.")))
        r = Reader(a, {"head": 1e-3, "fm": 1e-4}, CT.file_rows_of(cfg), float(cfg["constants_lr"]), 1e9, heads_out=b)      # (a pool of its own: the streams' graphs take turns)
        r.add_means([])
        r.begin_stream(0, q)
        readers[s] = r
    out.mkdir(parents=True, exist_ok=True)
    files = sorted((L.P / "outputs/E092/rows/R/seed0/train").glob("*.pt"))[first::every]
    names = {s: [n for ps in r.clipped for p in ps for n, w in r.named_parameters() if w is p] for s, r in readers.items()}
    sizes = {s: [p.numel() for ps in r.clipped for p in ps] for s, r in readers.items()}
    grads = {s: torch.zeros(len(files), 4, sum(sizes[s]), dtype=torch.float32) for s in streams}
    squares = {s: [torch.zeros_like(p) for ps in r.clipped for p in ps] for s, r in readers.items()}
    steps, rows = {s: 0 for s in streams}, {s: [] for s in streams}
    t0 = time.time()
    with ThreadPoolExecutor(3) as reading:
        ahead = [reading.submit(ET.loaded, p) for p in files[:4]]
        for i in range(len(files)):
            item = ahead.pop(0).result()
            if i + 4 < len(files):
                ahead.append(reading.submit(ET.loaded, files[i + 4]))
            for s, r in readers.items():
                x = item[s]["x"]
                n = len(x) // 4096 * 1024                                       # the rows of a quarter (2,048)
                r.of_step.fill_(1024)
                params = [p for ps in r.clipped for p in ps]
                for half in range(4):
                    total = [torch.zeros_like(p) for p in params]
                    for at in range(half * n, half * n + n, 1024):
                        part, xs = {k: v[at: at + 1024].cuda() for k, v in item[s]["f"].items()}, x[at: at + 1024].cuda().float()
                        for k in range(0, 1024, r.rows):
                            r._show(part, xs, slice(k, k + r.rows))
                            if not r.captured:                                  # once without a graph: CUDA's libraries wake up
                                with torch.enable_grad():
                                    r._pass()
                                torch._foreach_zero_([p.grad for p in params])
                                r.captured = True
                            with torch.enable_grad():
                                r._do("pass", r._pass)
                        g = [p.grad for p in params]
                        torch._foreach_add_(total, g)
                        torch._foreach_addcmul_(squares[s], g, g)               # of a step's mean slope: its information
                        steps[s] += 1
                        torch._foreach_zero_(g)
                    grads[s][i, half] = torch.cat([v.flatten() for v in total]).cpu() / max(1, n // 1024)
                rows[s].append(n)
            if i % 10 == 9 or i == 1:
                print(f"{i + 1} of {len(files)} files, {time.time() - t0:.0f} s, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
    for s in streams:
        torch.save({"grads": grads[s], "names": names[s], "sizes": sizes[s], "squares": torch.cat([v.flatten() for v in squares[s]]).cpu() / steps[s], "files": [p.name for p in files],
                    "piece": rows[s]}, out / f"{s}.pt")
    print("done", f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
