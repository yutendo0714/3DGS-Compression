"""The scene's own last layer as the experiment would send it (exploratory, dev only): gsclab.fcgs_sent_layer's solution on the training views' renderings, rounded and written by gsclab.table_coder, read back, and
the test views' pictures with it. Real bytes, the real module.

    e103_sent.py <checkpoint> <rates> <dev's scenes, by size, or a name's beginning> <kinds> [key=value ...]      steps=600 lr=0.002 views=0 (0: all training views) at=0.02,0.05

kinds: near, own, dict of the checkpoint; none: no network at all, the layer reads the row's 56 decoded numbers; means: these and averages of its neighbours'; rand-near, rand-own: networks that nobody has
taught; near+means: both at once (what the network's last layer reads and what `means` reads: 536 numbers). With options of the solution behind a colon each: `ridge=0.1` (Layer.solve), `moved=2` (two cameras beside every training view's as well: gsclab.fcgs_sent_layer.moved with far=1, turned=8),
`steps=`, `lr=`, `views=`, `axes=own` (the axes of the scene's own rows in the place of the shared ones).

Prints per scene, rate and kind the pictures' error over the test views (% of the decoder's own), PSNR's gain, the bytes: of the shared network alone, with the layer not rounded, and at each step.

(Ran with gsclab.fcgs_sent_layer and gsclab.fcgs_restorer as commit cd73237 has them.)
"""
import copy
import json
import os
import sys
import time

import torch
from torch import nn

from gsclab import fcgs_bridge as fb
from gsclab import fcgs_render as fr
from gsclab import fcgs_restorer as RS
from gsclab.fcgs_rapid_near import program
from gsclab.fcgs_rate_quality import views_of
from gsclab.fcgs_sent_layer import Layer, read, written
from gsclab.fcgs_train import scene_id, splits


class Both(RS.Restorer):
    """A network of the checkpoint whose last layer reads the untaught kind's numbers as well (its own weights for them are 0: by itself it corrects what the network does)."""

    def __init__(self, net, numbers):
        nn.Module.__init__(self)
        self.net, self.numbers, self.sets, self.kind, self.rates, self.width = net, numbers, max(net.sets, numbers.sets), "both", net.rates, net.width + numbers.width
        for k in RS.UNITS:
            self.register_buffer(k, getattr(net, k))
        self.last, self.form = nn.Sequential(nn.Identity(), nn.Linear(self.width, 96)).cuda(), nn.Linear(self.width, 16).cuda()
        for mine, its in ((self.last[-1], net.last[-1]), (self.form, net.form)):
            mine.weight.data.zero_()
            mine.weight.data[:, : net.width] = its.weight.data
            mine.bias.data = its.bias.data.clone()
        self.reads = nn.Identity()                                      # (the module's later form looks here at what the last layer reads: gsclab.fcgs_restorer.Asked)
        self.register_buffer("axes", torch.zeros(self.rates, 2, self.width + 1, self.width + 1, device="cuda"))

    def forward(self, own, fea, rate, dec=None, other=None, off=None, change=None):
        read = []
        hooks = [n.last[-1].register_forward_pre_hook(lambda m, a: read.append(a[0].float())) for n in (self.net, self.numbers)]
        for n in (self.net, self.numbers):
            n(own, fea, rate, dec, other, off) if n.sets else n(own, fea, rate)
        for h in hooks:
            h.remove()
        return self.out(torch.cat(read, 1), fea, rate, change)


def of_kind(state: dict, kind: str):
    units = state["nets"][next(iter(state["nets"]))]
    if "+" in kind:
        return Both(*(RS.made(state, k) for k in kind.split("+"))).eval()
    if not kind.startswith("rand-"):
        return RS.made(state, kind)
    torch.manual_seed(0)
    net = RS.Restorer(units, kind[5:], state["width"]).cuda().eval()
    for m in net.modules():                                             # (PyTorch's own beginning shrinks what goes through a layer to a third: after five layers all rows would look alike)
        if isinstance(m, nn.Linear) and m is not net.last[-1] and m is not net.form:
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
    return net


def main():
    path, rates, which, kinds = sys.argv[1], [float(v) for v in sys.argv[2].split(",")], sys.argv[3].split(","), sys.argv[4].split(",")
    w = {"steps": "600", "lr": "0.002", "views": "0", "at": "0.02,0.05", "test": "12", "ridge": "0", "moved": "0", "far": "1", "turned": "8", "axes": "shared", **dict(x.split("=") for x in sys.argv[5:])}
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    fb.fcgs()
    state, run = torch.load(path, map_location="cpu", weights_only=False), program("cuda")
    models, nets = {lam: fb.codec(lam) for lam in rates}, {k: of_kind(state, k) for k in dict.fromkeys(v.split(":")[0] for v in kinds)}
    dev = sorted(splits()["dev"], key=lambda p: p.stat().st_size)
    for name in which:
        ply = dev[int(name)] if len(name) < 3 else next(p for p in dev if scene_id(p).startswith(name))
        xyz, fea = fb.read_gaussians_cpu(ply)
        everyone = RS.training_views(ply)
        vs, want = views_of(ply), None
        vs = vs[:: max(1, -(-len(vs) // int(w["test"])))]
        for lam in rates:
            torch.cuda.empty_cache()
            s = RS.Decoded(models[lam], run, state["rates"].index(lam), xyz, fea, max(n.sets for n in nets.values()))
            want = fr.pictures(s.pos, s.own_geo, vs, s.own.float()) if want is None else want
            base, lost = RS.judged(s, {"": lambda: s.dec.float()}, vs, want=want)[""], RS.decoder_error(s, RS.spread(everyone, 8)) + RS.FLOOR
            print(json.dumps({"scene": scene_id(ply)[:12], "rate": lam, "gaussians": len(xyz), "psnr": round(base["psnr"], 3), "training views": len(everyone)}), flush=True)

            def told(what: str, make, size: int = 0, **more):
                got = RS.judged(s, {"x": make}, vs, want=want)["x"]
                print(json.dumps({"what": what, "error": round(100 * (got["error"] / base["error"] - 1), 2), "psnr": round(got["psnr"] - base["psnr"], 4), "kB": round(size / 1000, 2), **more}), flush=True)

            told("the true colours", lambda: s.own.float())
            for kind in kinds:
                torch.cuda.empty_cache()
                net, o = nets[kind.split(":")[0]], {**w, **dict(x.split("=") for x in kind.split(":")[1:])}
                views = RS.spread(everyone, int(o["views"])) if int(o["views"]) else everyone
                views = RS.beside(views, int(o["moved"]), float(o["far"]), float(o["turned"]))
                if o["axes"] == "own":
                    net = copy.deepcopy(net)
                    net.axes.zero_()
                t0, layer = time.time(), Layer(s, net)
                z = layer.solve(views, int(o["steps"]), float(o["lr"]), lost, ridge=float(o["ridge"]))
                torch.cuda.synchronize()
                took = round(time.time() - t0, 1)
                made = lambda q: (lambda d: (s.dec.float() + d[:, :48], s.geo + d[:, 48:]))(layer.corrections(q))        # noqa: E731
                if ":" not in kind:
                    told(f"{kind}: shared alone", lambda: s.better(net))
                told(f"{kind}: not rounded", lambda: made(z), seconds=took, moved=round(float(z.pow(2).sum()) / 56, 3))
                for step in (float(v) for v in w["at"].split(",")):
                    codes = written(z, step)
                    back = read(codes, z.shape[1])
                    told(f"{kind}: step {step}", lambda: made(back), len(codes), zero=round(float((back == 0).float().mean()), 3))
                del layer, z
            print(json.dumps({"peak GiB": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}), flush=True)
            del s


if __name__ == "__main__":
    main()
