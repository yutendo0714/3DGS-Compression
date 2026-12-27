"""shape_check.py <stream> <out.json> [files]: on the CPU, is the head's final mixture calibrated? On stored rows of dev's first scene (probe 14's head) the normal scores z of the two edges of each
symbol's bin in the head's mixture. If the mixture is right the scores are N(0, 1). A map of the scores learnt by counting (a histogram of the bins' mass over 64 equal parts of probability,
per channel, with a prior of `P0` symbols of the uniform) on the first half of the files gives the second half's bits: what an "SSE / APM" stage at the end could take away without any network.
Contexts: none; the size of the mixture's spread against a step (3 classes); the previous channel's score (3 classes)."""
import json, math, os, sys, time
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
sys.path.insert(0, str(Path(__file__).parent))
import look4b as L                                                         # (e092_learn_look_coordinates.py and the class Posterior of e092_learn_look_few_steps.py)
from look4b import CT, ET, FN
from gsclab.fcgs_error_memory import unpack, mixture_bits
from gsclab.fcgs_refined_reader import score

s, out, many = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 16
torch.set_num_threads(4)
FN.install()
trained, cfg = CT.load_readers(str(L.P / "outputs/E092/_probe14/R/checkpoint.pt"), ["EPADK.att"], device="cpu")
head = trained["EPADK.att"][s].cpu()
scene = sorted(d for d in (L.P / "outputs/E092/_parts/R").iterdir() if (d / "part.json").exists())[0]
meta = json.loads((scene / "part.json").read_text())[s]
n = len(meta["rows"])
pick = [round(i * (n - 1) / (many - 1)) for i in range(many)]
low, high, bits, spread, t0 = [], [], [], [], time.time()
with torch.no_grad():
    for i in pick:
        item = ET.loaded(scene / f"{s}_{i:03d}.pt")
        x = item["x"].float()
        f = {**item["f"], **({} if "bare" in item["f"] else {"bare": x.new_zeros(len(x))})}
        for k in range(0, len(x), 128):
            part = unpack({a: v[k: k + 128] for a, v in f.items()}, "cpu")
            m, sc, p = head(part, x[k: k + 128])
            low.append(score(x[k: k + 128] - 0.5, m, sc, p))
            high.append(score(x[k: k + 128] + 0.5, m, sc, p))
            bits.append(mixture_bits(x[k: k + 128], m, sc, p))
            mean = (p * m).sum(-1)
            spread.append(((p * (sc ** 2 + (m - mean[..., None]) ** 2)).sum(-1)).sqrt())
        print(f"file {i}: {time.time() - t0:.0f} s", flush=True)
low, high, bits, spread = (torch.cat(v).double() for v in (low, high, bits, spread))
torch.save({"low": low.float(), "high": high.float(), "bits": bits.float(), "spread": spread.float()}, out.with_suffix(".pt"))
print(f"{s}: {len(bits)} rows, {float(bits.sum(1).mean()):.3f} bits a row")
