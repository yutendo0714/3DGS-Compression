"""The learner's steps (gsclab.fcgs_replay, `learning` as E093 measures it but on every row) with torch.compile's fused kernels: do two learners from the same start end in the same weights, in one
process and (by the digests) in two, how far are they from the plain one, and how long does a step take. On the first files of a dev scene's stored rows.

    e098_fused_learner.py <out.json> [streams, default geo,feq,fea] [files, default 24] [tuned: 1 = every kernel's configuration is picked by a timing at its first use and kept beside it;
                          0 (default) = one configuration a kernel, by the compiler's rule] [ways, default plain,fused,fused again; "fused x2": twice the rows a pass]          (a guest of the card: 3.5 GB)
"""
import hashlib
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

sys.path.insert(0, str(ROOT / "src"))
from gsclab import fcgs_combined_train as CT  # noqa: E402
from gsclab import fcgs_error_train as ET  # noqa: E402
from gsclab import fcgs_final as FN  # noqa: E402
from gsclab import fcgs_fused as FU  # noqa: E402
from gsclab import fcgs_fused_kernels as K  # noqa: E402
from gsclab import fcgs_replay as RP  # noqa: E402
from gsclab.fcgs_error_memory import unpack  # noqa: E402

ARM, CHECKPOINT = "VPADKGL.att+AT", str(ROOT / "outputs/E093/head/seed0/checkpoint.pt")
WORDS = {"head": 1e-3, "fm": 1e-4, "ramp": 64, "decay": 300, "mean": 1, "white": 1, "const": 10}


def main() -> None:
    out, streams = Path(sys.argv[1]), (sys.argv[2:] or ["geo,feq,fea"])[0].split(",")
    files, tuned = int((sys.argv[3:] or ["24"])[0]), bool(int((sys.argv[4:] or ["0"])[0]))
    ways = (sys.argv[5:] or ["plain,fused,fused again"])[0].split(",")
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    torch.set_num_threads(2)
    if tuned:
        os.environ[K.TUNE] = "1"
    FU.install()
    trained, cfg = CT.load_readers(CHECKPOINT, [ARM])
    parts = ROOT / "outputs/E092/_parts18"
    shared = torch.load(parts / "shared.pt", map_location="cpu", weights_only=False)
    scene = sorted(d for d in parts.iterdir() if d.is_dir())[0]
    found = json.loads(out.read_text()) if out.exists() else {}
    for s in streams:
        q, heads_out = shared["q"][s].cuda(), shared["heads_out"][s].cuda()
        coords = FN.coordinates_of(CHECKPOINT, ARM)[s]
        rec, ends, learners, took, steps = {"tuned": tuned, "files": files}, {}, {}, {n: [] for n in ways}, []
        for i in range(files):                                          # (every file in turn by all of them, so that the card's other work and its temperature weigh on all alike; one file in main
            item = ET.loaded(scene / f"{s}_{i:03d}.pt")                 #  memory at a time: 24 of feq are 5.3 GB)
            f, x = unpack(item["f"], "cuda"), item["x"].cuda().float()
            del item
            for name in ways if i % 2 else ways[::-1]:
                t0, fuse = time.time(), name != "plain"
                K.ask(fuse)
                if name not in learners:
                    learners[name] = RP.ReplayingReader(trained[ARM][s], {**WORDS, **({"fuse": 1} if fuse else {})}, CT.file_rows_of(cfg), float(cfg["constants_lr"]), float(cfg["clip"]),
                                                        rows=RP.ROWS[s] * int((name.split(" x")[1:] or [1])[0]), heads_out=heads_out, white=coords)
                    torch.cuda.reset_peak_memory_stats()
                    learners[name].begin_stream(0, q)
                torch.cuda.synchronize()
                t1 = time.time()
                with torch.enable_grad():
                    learners[name]._file(f, x)
                torch.cuda.synchronize()
                if i == 0:
                    rec[f"{name}: s until the first file is learnt"], rec[f"{name}: GiB, all learners so far"] = round(time.time() - t0, 1), round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
                    print(s, name, rec[f"{name}: s until the first file is learnt"], "s until the first file is learnt", flush=True)
                elif i >= 4:                                            # (the first files wake, compile and capture)
                    took[name].append(1e3 * (time.time() - t1) / -(-len(x) // learners[name].step))
        for name, r in learners.items():
            rec[f"{name}: ms a step"], rec[f"{name}: median ms a step"] = round(sum(took[name]) / len(took[name]), 1), round(sorted(took[name])[len(took[name]) // 2], 1)
            ends[name] = {k: v.detach().clone() for k, v in r.state_dict().items()}
            rec[f"{name}: digest"] = hashlib.sha256(b"".join(v.cpu().numpy().tobytes() for v in ends[name].values())).hexdigest()[:16]
            print(s, name, {k: v for k, v in rec.items() if k.startswith(f"{name}:")}, f"peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
        del learners
        torch.cuda.empty_cache()
        far = lambda a, b: max(float((ends[a][k].double() - ends[b][k].double()).abs().max()) for k in ends[a]) if a in ends and b in ends else None  # noqa: E731
        moved = max(float((next(iter(ends.values()))[k].double() - v.double()).abs().max()) for k, v in {f"reader.{k}": v for k, v in trained[ARM][s].state_dict().items()}.items() if k in next(iter(ends.values())))
        rec.update({"weights apart, plain and fused": far("plain", "fused"), "weights apart, fused twice": far("fused", "fused again"), "how far learning moved a weight": moved})
        print(s, json.dumps({k: v for k, v in rec.items() if "apart" in k or "far" in k}), flush=True)
        found[f"{s} {'tuned' if tuned else 'one configuration'} {os.getpid()}"] = rec
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(found, indent=1))


if __name__ == "__main__":
    main()
