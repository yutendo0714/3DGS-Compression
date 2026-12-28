"""The heads' training step (gsclab.fcgs_passes.Passes, as gsclab.fcgs_combined_train and fcgs_refined_train run it) with torch.compile's fused kernels: are the gradients the plain ones but for
their last bits, are they the same twice, and how long does a step take. The arms of a run on rows of one training file, plain and fused taking turns step by step; no optimiser's step (it is the
same for both), so every step starts from the same weights.

    e098_fused_training.py <out.json> [arms, default the final head's two] [steps, default 40] [pass_rows, default 512; 512,1024: the fused steps also with 1,024 rows a pass]
                           [tuned: 1 = the kernels without a choice yet are timed] [streams, default all]
                                                                                                                                                      (a guest of the card: 3.5 GB)
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
KEPT = Path.home() / ".cache/gsclab/compiled"
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(KEPT / "inductor"))
os.environ.setdefault("TRITON_CACHE_DIR", str(KEPT / "triton"))
import torch  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))
from gsclab import fcgs_combined_train as CT  # noqa: E402
from gsclab import fcgs_error_train as ET  # noqa: E402
from gsclab import fcgs_fused_kernels as K  # noqa: E402
from gsclab import fcgs_fused_train as FT  # noqa: E402
from gsclab import fcgs_passes, fcgs_refined_train  # noqa: E402

BATCH = 1024


def main() -> None:
    out, arms = Path(sys.argv[1]), (sys.argv[2:] or ["EPADKGL.att+AT,VPADKGL.att+AT"])[0].split(",")
    steps, tuned = int((sys.argv[3:] or ["40"])[0]), bool(int((sys.argv[5:] or ["0"])[0]))
    pass_rows, *more = map(int, (sys.argv[4:] or ["512"])[0].split(","))
    streams = (sys.argv[6:] or [",".join(ET.STREAMS)])[0].split(",")
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    torch.set_num_threads(2)
    if not tuned:
        K.settle()
    CT.reader_of = fcgs_refined_train.reader_of
    fcgs_passes.STREAMS = tuple(streams)                                 # (a part of the work for a first look)
    begun, plainly = time.time(), FT.FusedPasses._pass

    def told(self, reader, s, *into):                                    # (ten arms take long to compile: say which one is through)
        new, t0 = reader not in self.__dict__.get("made", {}), time.time()
        plainly(self, reader, s, *into)
        if new:
            torch.cuda.synchronize()
            print(f"{(time.time() - begun) / 60:6.1f} min: {next(a for a, per in self.readers.items() if per.get(s) is reader)} {s} compiled in {time.time() - t0:.0f} s", flush=True)

    FT.FusedPasses._pass = told
    cfg = yaml.safe_load((ROOT / "configs/fcgs/e093.yaml").read_text())
    item = ET.loaded(sorted((Path(cfg["rows_dir"]) / "seed0/train").glob("*.pt"))[0])
    batches = [{s: {**{k: v[a: a + BATCH] for k, v in item[s]["f"].items()}, "x": item[s]["x"][a: a + BATCH]} for s in streams} for a in range(0, 8 * BATCH, BATCH)]
    ways = {}
    for name, passes, rows in (("plain", fcgs_passes.Passes, pass_rows), ("fused", FT.FusedPasses, pass_rows), *((f"fused, {n} rows", FT.FusedPasses, n) for n in more)):
        K.ask(name != "plain")
        torch.manual_seed(0)
        readers = {a: {s: r.cuda() for s, r in per.items() if s in streams} for a, per in CT.readers_of(arms, "R", 0, cfg).items()}
        ways[name] = passes(readers, BATCH, rows, 1.0, "cuda", True), readers
    rec = {"arms": arms, "pass_rows": pass_rows, "tuned": tuned, "streams": streams}
    grads = lambda name: {f"{a} {s} {k}": p.grad.detach().clone() for a, per in ways[name][1].items() for s, r in per.items() for k, p in r.named_parameters()}  # noqa: E731
    took, first = {n: [] for n in ways}, {}
    for i in range(steps):
        for name in list(ways)[:: 1 if i % 2 else -1]:
            K.ask(name != "plain")
            torch.cuda.synchronize()
            t0 = time.time()
            bits = ways[name][0](batches[i % len(batches)])
            torch.cuda.synchronize()
            if i < 2:
                rec[f"{name}: s of step {i}"] = round(time.time() - t0, 1)
                print(name, "step", i, rec[f"{name}: s of step {i}"], "s", [round(v, 6) for v in bits.tolist()], flush=True)
            else:
                took[name].append(1e3 * (time.time() - t0))
            if i in (0, 8):                                              # (the same batch: without and with the captured graphs)
                first[name, i] = grads(name)
    for name in ways:
        rec[f"{name}: ms a step"], rec[f"{name}: median ms a step"] = round(sum(took[name]) / len(took[name]), 1), round(sorted(took[name])[len(took[name]) // 2], 1)
        rec[f"{name}: the same twice"] = all(torch.equal(v, first[name, 8][k]) for k, v in first[name, 0].items())
    whole = lambda d: torch.cat([v.flatten() for v in d.values()]).double()  # noqa: E731
    a, b = whole(first["plain", 8]), whole(first["fused", 8])
    rec["gradients apart, as a share of their norm"] = float((a - b).norm() / a.norm())
    rec["of each arm and stream"] = {f"{arm} {s}": round(float((whole(of("fused")) - whole(of("plain"))).norm() / whole(of("plain")).norm()), 6) for arm in arms for s in streams
                                     for of in [lambda name: {k: v for k, v in first[name, 8].items() if k.startswith(f"{arm} {s} ")}]}  # noqa: B023
    rec["the largest share of a parameter's"] = max((float((first["fused", 8][k].double() - v.double()).norm() / v.double().norm().clamp_min(1e-12)), k) for k, v in first["plain", 8].items())
    rec["peak GiB"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    print(json.dumps(rec, indent=1), flush=True)
    found = json.loads(out.read_text()) if out.exists() else {}
    found[f"{','.join(arms)} {pass_rows} {'tuned' if tuned else 'settled'} {os.getpid()}"] = rec
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(found, indent=1))


if __name__ == "__main__":
    main()
