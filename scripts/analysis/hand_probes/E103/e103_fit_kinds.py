"""The networks of gsclab.fcgs_restorer taught by rows (e103_fit_sets.py's rows, loss and judgement), several kinds side by side on the same batches: which way of reading the neighbours helps (E103, a
look before its note).

    e103_fit_kinds.py <rows folder> <out.json> <lambda> <kinds: near,pairs,...> <steps> [<width> [<seed> [<training scenes at most> [<every how manieth draw of a training scene>]]]]        needs 4 to 5 GB of the card
"""
import json
import os
import sys
import time
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
import e103_fit_sets as F  # noqa: E402

from gsclab import fcgs_bridge as fb  # noqa: E402
from gsclab.fcgs_restorer import KINDS, Restorer, step_of, through_the_fea_path  # noqa: E402

D = "cuda"


def asked(net, r: dict, i):
    at = r["at"][i]
    if not net.sets:
        return net(r["dec"][at].float(), r["fea"][at])
    near = r["near"][i].long()
    hurt = r["hurt"][near].float() if net.kind == "pairs" else None
    return net(r["dec"][at].float(), r["fea"][at], r["dec"][near].float(), r["fea"][near], r["pos"][near] - r["pos"][at][:, None], hurt)


def main():
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    folder, out, lam, kinds, steps = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]), sys.argv[4].split(","), int(sys.argv[5])
    width, seed, most, every = (int(sys.argv[i]) if len(sys.argv) > i else v for i, v in ((6, 256), (7, 0), (8, 10 ** 6), (9, 1)))
    torch.manual_seed(seed)
    F.asked, t0 = asked, time.time()
    train, dev = F.rows_of(folder / "train", lam, most, "01", every), F.rows_of(folder / "dev", lam, sets="01")
    model = fb.codec(lam)
    step = step_of(model)
    if "pairs" in kinds:
        for r in (train, dev):
            r["hurt"] = r["dec"][:, :48].clone()
            for i in (~r["fea"]).nonzero()[:, 0].split(1 << 16):
                with torch.no_grad():
                    r["hurt"][i] = through_the_fea_path(model, r["dec"][i].float()).half()
    del model
    torch.cuda.empty_cache()
    n = len(train["at"])
    some = torch.arange(0, n, max(1, n // 200000), device=D)
    x, want, f, w = train["dec"][train["at"][some]].float(), train["want"][some].float(), train["fea"][train["at"][some]], train["seen"][some, None]
    error = torch.stack([((want.pow(2) * w)[r].sum(0) / w[r].sum()).sqrt() for r in (f, ~f)])
    nets = {k: Restorer(x.mean(0), x.std(0).clamp_min(1e-4), error, step, k, width).to(D) for k in kinds}
    opts = {k: torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3) for k, net in nets.items()}
    plans = [torch.optim.lr_scheduler.OneCycleLR(o, 2e-3, total_steps=steps, pct_start=0.1) for o in opts.values()]
    print(f"{n} rows to learn from, {len(train['dec'])} in the table, {len(dev['at'])} of dev, step {step:.4f}, numbers {({k: sum(p.numel() for p in v.parameters()) for k, v in nets.items()})}, read in "
          f"{time.time() - t0:.0f} s, {torch.cuda.memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
    chance = train["seen"].double().sqrt().cumsum(0).float()
    size = sum((F.errors(train, i, -train["want"][i].float()).sum((1, 2)) * train["seen"][i]).sum() for i in some.split(4096)) / w.sqrt().sum()
    curve, t0 = [], time.time()
    for k in range(1, steps + 1):
        i = torch.searchsorted(chance, torch.rand(2048, device=D) * chance[-1]).clamp_max(n - 1)
        for name, net in nets.items():
            wrong = asked(net, train, i) - train["want"][i].float()
            loss = ((F.errors(train, i, wrong).sum((1, 2)) + 0.01 * wrong.pow(2).sum(1)) * train["seen"][i].sqrt()).mean() / size
            opts[name].zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opts[name].step()
        for plan in plans:
            plan.step()
        if k % max(1, steps // 6) == 0:
            curve.append({"step": k, "seconds": round(time.time() - t0), **{name: F.judged(net, dev) for name, net in nets.items()}})
            print(json.dumps({"step": k, "seconds": curve[-1]["seconds"], **{name: [curve[-1][name]["both"], curve[-1][name]["fea"], curve[-1][name]["feq"], curve[-1][name]["scenes"]] for name in nets}}),
                  flush=True)
    rows = torch.randperm(n, device=D)[: 100000]
    rec = {"lambda": lam, "steps": steps, "width": width, "seed": seed, "rows": n, "curve": curve, "train": {name: F.judged(net, train, rows) for name, net in nets.items()}}
    print("on rows they learnt from:", {name: v["both"] for name, v in rec["train"].items()}, flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
    torch.save({"nets": {k: net.state_dict() for k, net in nets.items()}, "step": step, "width": width, "lam": lam, "seed": seed}, out.with_suffix(".pt"))


if __name__ == "__main__":
    main()
