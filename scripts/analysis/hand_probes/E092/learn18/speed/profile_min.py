"""profile_min.py <cap GB> <out folder> [streams]: which kernels the final head's answers and a learner's pass spend the card's time in. The same work is profiled REPEATS times and every kernel (they come
in the same order each time) counts with its shortest run, so that the time slices of the other jobs on the card do not count. Summed by operation and input shapes."""
import json, os, sys
from collections import defaultdict
from pathlib import Path
P = Path("/workspace/3DGS-Compression")
sys.path.insert(0, str(P / "src"))
import torch
from torch.profiler import ProfilerActivity, profile, record_function
from gsclab import fcgs_combined_train as CT, fcgs_error_train as ET, fcgs_final as FN, fcgs_passes as PS, fcgs_replay as RP
from gsclab.fcgs_error_memory import unpack

REPEATS = 8
ARM, CK = os.environ.get("ARM", "VPADKGL.att+AT"), os.environ.get("CK", str(P / "outputs/E092/_interim/checkpoint.pt"))
PARTS = P / "outputs/E092/_parts18"


def shortest(work) -> list:
    """[(op, shapes, kernel, least microseconds)] of the kernels of `work`, in their order."""
    runs = []
    for _ in range(REPEATS):
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
            work()
            torch.cuda.synchronize()
        run = []
        for e in sorted((e for e in prof.events() if e.device_type.name == "CPU" and e.kernels), key=lambda e: e.time_range.start):
            for k in e.kernels:
                run.append((e.name, str(e.input_shapes)[:160], k.name[:60], k.duration))
        runs.append(run)
    n = max({len(r) for r in runs}, key=[len(r) for r in runs].count)       # (the profiler loses a kernel at times)
    runs = [r for r in runs if len(r) == n]
    assert len(runs) >= 3, [len(r) for r in runs]
    return [(*runs[0][i][:3], min(r[i][3] for r in runs)) for i in range(n)]


def table(kernels: list, title: str, most: int = 32) -> str:
    by = defaultdict(lambda: [0.0, 0])
    for op, shapes, _, us in kernels:
        by[op, shapes][0] += us
        by[op, shapes][1] += 1
    total = sum(k[3] for k in kernels)
    lines = [f"==== {title}: {len(kernels)} kernels, {total / 1e3:.2f} ms"]
    for (op, shapes), (us, n) in sorted(by.items(), key=lambda v: -v[1][0])[:most]:
        lines.append(f"{us / 1e3:8.3f} ms {100 * us / total:5.1f} %  {n:4d}x  {op:34s} {shapes}")
    return "\n".join(lines)


def main():
    cap, out = float(sys.argv[1]), Path(sys.argv[2])
    streams = (sys.argv[3] if len(sys.argv) > 3 else "feq,fea,geo").split(",")
    torch.cuda.set_per_process_memory_fraction(cap / 23.99)
    torch.set_num_threads(3)
    out.mkdir(parents=True, exist_ok=True)
    FN.install()
    trained, cfg = CT.load_readers(CK, [ARM])
    shared = torch.load(PARTS / "shared.pt", map_location="cpu", weights_only=False)
    scene = sorted(d for d in PARTS.iterdir() if (d / "part.json").exists())[0]
    for s in streams:
        r = RP.ReplayingReader(trained[ARM][s], {"head": 1e-3, "fm": 1e-4, "mean": 1}, CT.file_rows_of(cfg), float(cfg["constants_lr"]), float(cfg["clip"]), heads_out=shared["heads_out"][s].cuda(), graphs=False)
        q = shared["q"][s].cuda()
        r.begin_stream(0, q)
        item = ET.loaded(scene / f"{s}_009.pt")
        f, x = unpack({k: v[:2048].cuda() for k, v in item["f"].items()}, "cuda"), item["x"][:2048].cuda().float()
        r.of_step.fill_(1024)
        r._show({**{k: v[:256] for k, v in f.items()}, **({} if "bare" in f else {"bare": x.new_zeros(256)})}, x[:256], slice(0, 256))

        def learn():
            with torch.enable_grad():
                r._pass()

        def ask():
            with torch.no_grad():
                PS.answer(r, f, x, q)

        text = []
        for name, work in (("a learner's pass (256 rows, forward and backward)", learn), ("an answer (2,048 rows)", ask), ("a step", r._step)):
            for _ in range(2):
                work()
            torch.cuda.synchronize()
            text.append(table(shortest(work), f"{s}: {name}"))
        (out / f"{s}.txt").write_text("\n\n".join(text) + "\n")
        print("\n".join(t.split("\n")[0] for t in text), flush=True)
        del r
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
