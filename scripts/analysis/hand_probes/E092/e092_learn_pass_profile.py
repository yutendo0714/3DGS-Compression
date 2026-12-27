"""pass_profile.py <cap GB> <out.txt> [streams] [rows]: where the time of a learner's pass (forward and backward) goes: torch.profiler over uncaptured passes of the production learner on a stored
file, the kernels' own time summed by operation and by the code line of the head that called it"""
import os, sys, time
from pathlib import Path
P = Path("/workspace/3DGS-Compression")
sys.path.insert(0, str(P / "src"))
import torch
from torch.profiler import ProfilerActivity, profile
from gsclab import fcgs_combined_train as CT, fcgs_error_train as ET, fcgs_final as FN, fcgs_replay as RP
from gsclab.fcgs_error_memory import unpack


def main():
    cap, out = float(sys.argv[1]), Path(sys.argv[2])
    streams, rows = (sys.argv[3] if len(sys.argv) > 3 else "feq,geo").split(","), int(sys.argv[4]) if len(sys.argv) > 4 else 256
    torch.cuda.set_per_process_memory_fraction(cap / 23.99)
    torch.set_num_threads(3)
    FN.install()
    arm, checkpoint = os.environ.get("ARM", "EPADK.att"), os.environ.get("CK", str(P / "outputs/E092/_probe14/R/checkpoint.pt"))
    parts = Path(os.environ.get("PARTS", P / "outputs/E092/_parts/R"))
    trained, cfg = CT.load_readers(checkpoint, [arm])
    shared = torch.load(parts / "shared.pt", map_location="cpu", weights_only=False)
    scene = sorted(d for d in parts.iterdir() if (d / "part.json").exists())[0]
    text = []
    for s in streams:
        r = RP.ReplayingReader(trained[arm][s], {"head": 1e-3, "fm": 1e-4, "mean": 1}, CT.file_rows_of(cfg), float(cfg["constants_lr"]), float(cfg["clip"]),
                               heads_out=shared["heads_out"][s].cuda(), graphs=False, rows=rows)
        r.begin_stream(0, shared["q"][s].cuda())
        item = ET.loaded(scene / f"{s}_005.pt")
        f, x = unpack({k: v[:rows].cuda() for k, v in item["f"].items()}, "cuda"), item["x"][:rows].cuda().float()
        r.of_step.fill_(1024)
        r._show({**f, **({} if "bare" in f else {"bare": x.new_zeros(len(x))})}, x, slice(0, rows))
        for _ in range(3):
            with torch.enable_grad():
                r._pass()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True, with_stack=False) as prof:
            for _ in range(3):
                with torch.enable_grad():
                    r._pass()
            torch.cuda.synchronize()
        text.append(f"==== {s}, {rows} rows a pass, 3 passes, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB")
        text.append(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=22, max_name_column_width=44))
        text.append(prof.key_averages(group_by_input_shape=True).table(sort_by="self_cuda_time_total", row_limit=28, max_name_column_width=40, max_shapes_column_width=90))
        del r
        torch.cuda.empty_cache()
    out.write_text("\n".join(text))
    print("written", out, flush=True)


if __name__ == "__main__":
    main()
