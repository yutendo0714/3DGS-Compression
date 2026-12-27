"""check.py <cap GB> <stream> <out.json> [files]: the learner whose step is one graph (the copy's gsclab.fcgs_replay) beside the present one (src's) on the first files of a stored part, two of
them cut short: the bits they are asked for on the way, the weights at the end, and the seconds each takes for a file (answers and steps, the two taking turns at who comes first)."""
import importlib.util, json, sys, time
from pathlib import Path
HERE, P = Path(__file__).resolve().parent, Path("/workspace/3DGS-Compression")
sys.path[:] = [str(HERE)] + [p for p in sys.path if not p.rstrip("/").endswith("3DGS-Compression/src")]
import torch
import gsclab
assert gsclab.__file__.startswith(str(HERE)), gsclab.__file__
from gsclab import fcgs_combined_train as CT, fcgs_error_train as ET, fcgs_final as FN, fcgs_head_learning as HL, fcgs_replay as NEW
from gsclab.fcgs_error_memory import unpack
from gsclab.fcgs_passes import Answers

spec = importlib.util.spec_from_file_location("gsclab.fcgs_replay_before", P / "src/gsclab/fcgs_replay.py")
OLD = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = OLD
spec.loader.exec_module(OLD)
assert not hasattr(OLD.ReplayingReader, "_whole") and hasattr(NEW.ReplayingReader, "_whole")

ARM = "EPADKGL.att+T@head=1e-3+fm=1e-4+const=10+decay=300+ramp=64+mean=1+white=1+thin=262144+geo:thin=524288"
CK = P / "outputs/E092/_refined/L_4800/checkpoint.pt"
PARTS = P / "outputs/E092/_parts18"
SHORT = {3: 5000, 5: 2700}


def main():
    cap, s, out, many = float(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 14
    torch.cuda.set_per_process_memory_fraction(cap / 23.99)
    torch.set_num_threads(3)
    FN.install()
    arm, words = HL.split(ARM)
    trained, cfg = CT.load_readers(CK, [arm])
    shared = torch.load(PARTS / "shared.pt", map_location="cpu", weights_only=False)
    scene = sorted(d for d in PARTS.iterdir() if (d / "part.json").exists())[0]
    q, heads_out, coords = shared["q"][s].cuda(), shared["heads_out"][s].cuda(), FN.coordinates_of(CK, arm)[s]
    pool = torch.cuda.graph_pool_handle()
    own = NEW.words_of(words, s)
    learners = {name: M.ReplayingReader(trained[arm][s], own, CT.file_rows_of(cfg), float(own.get("const") or cfg["constants_lr"]), float(cfg["clip"]), heads_out=heads_out, white=coords, pool=pool)
                for name, M in (("before", OLD), ("one graph", NEW))}
    answers = {name: Answers(True, pool=pool) for name in learners}
    took, asked, steps = {n: [] for n in learners}, {n: [] for n in learners}, []
    for r in learners.values():
        r.begin_stream(0, q)
    for i in range(many):
        item = ET.loaded(scene / f"{s}_{i:03d}.pt")
        f, x = unpack(item["f"], "cuda"), item["x"].cuda().float()
        f, x = {k: v[: SHORT.get(i, len(x))] for k, v in f.items()}, x[: SHORT.get(i, len(x))]
        torch.cuda.synchronize()
        for name in list(learners)[:: 1 if i % 2 else -1]:
            r, t = learners[name], time.time()
            b = [answers[name]({name: r}, {a: v[k: k + ET.PIECE] for a, v in f.items()}, x[k: k + ET.PIECE], q)[name][0] for k in range(0, len(x), ET.PIECE)]
            asked[name].append(torch.cat(b).double().cpu())
            t1 = time.time()
            r.follow(f, x, 0, len(x))
            handed = time.time() - t1
            torch.cuda.synchronize()
            took[name].append([round(t1 - t, 3), round(handed, 3), round(time.time() - t1, 3)])
        steps.append(-(-len(x) // 1024))
    ends = {n: {k: v.detach().clone() for k, v in r.state_dict().items()} for n, r in learners.items()}
    warm = range(4, many)                                               # (the first files wake CUDA's libraries and capture)
    rec = {"stream": s, "files": many, "steps": steps, "same bits asked": all(torch.equal(a, b) for a, b in zip(*asked.values())),
           "same weights": all(torch.equal(v, ends["one graph"][k]) for k, v in ends["before"].items()), "weights moved": max(float((v - learners["before"].start[k]).abs().max()) for k, v in ends["before"].items() if v.is_floating_point()),
           "bits": {n: float(sum(b.sum() for b in v)) for n, v in asked.items()}, "steps taken": {n: r.steps for n, r in learners.items()},
           "ms a step, until all is done": {n: round(1e3 * sum(took[n][i][2] for i in warm) / sum(steps[i] for i in warm), 1) for n in learners},
           "ms a step, until the CPU is free": {n: round(1e3 * sum(took[n][i][1] for i in warm) / sum(steps[i] for i in warm), 1) for n in learners},
           "seconds a file (answers, steps handed over, steps done)": took, "peak GiB": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "reserved GiB": round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)}
    out.write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: v for k, v in rec.items() if not k.startswith("seconds a file")}), flush=True)


if __name__ == "__main__":
    main()
