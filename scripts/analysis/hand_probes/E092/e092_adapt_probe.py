"""E091 hand probe 11 (registered in docs/experiments/E091_fcgs_error_memory.md before it ran): the networks go on learning on the scene's
rows while they are decoded (E084's hand probes 7-10 did it with FM's output networks under FM's and M's mixtures; here the trained head and
what it reads).

The decoder has a file's symbols once the file is decoded, so both sides can take the same steps on them; nothing is sent. On the first part of
dev's scenes every row is passed in the coding order, a coder file (8,192 rows of a stage) at a time as the codec does: first the file's
bits under the weights as they are, then one step per 1,024 rows on the file (Adam, fresh at every scene, the head's numbers per channel 10 times
faster, as in the training; the training's loss: the bits under the head's mixture). A `ramp` of n: the rates grow from 0 over a scene's first n
steps of a stream (Adam's first steps are as large as its later ones whatever the gradient's size). `prior`: Adam begins with the gradients' mean
squares over training rows (PRIOR_FILES of the head's row files, steps of the same size, at the trained weights) instead of zeros, so that a number the
training rows leave noisy moves little from the first step on; `decay` n: the rates fall as 1 / (1 + steps / n). The variants run side by side on the same
rows, each from the trained weights (SETS): `still` takes no step (the control: what E092 codes); the others move the head (`head`: its rate),
the head's numbers per channel alone (`numbers`) and the output networks of FM's fourth component (`fm`: E084's form H); the variant `other`
takes no step and has the weights the set's last learning variant left behind after the scene before: is it this scene, or more training?

What the memory keeps of the decoded rows (FM's errors) is the frozen FM's in every variant. Passes and steps are captured CUDA graphs
(gsclab.fcgs_passes: the same bits as without). A head that has not learnt the rows without a candidate (no `bare` in its config: E091's) leaves them
to FM, in every variant.

Usage (PYTHONPATH src): python e092_adapt_probe.py cap_gb checkpoint arm out.json set scenes ("4": dev's first four; "2:20") [rows of a part; default
1,000,000, less for a trial]. A results file with scenes in it is gone on with (the scene before is learnt again where `other` needs it).
"""
import copy
import gc
import json
import os
import sys
import time
from pathlib import Path

import torch

from gsclab import fcgs_bridge as fb
from gsclab import fcgs_combined_train as CT
from gsclab import fcgs_error_train as ET
from gsclab import fcgs_lean as lean
from gsclab import fcgs_memory_train as T
from gsclab import fcgs_scene_errors as SE
from gsclab import fcgs_scene_memory as SM
from gsclab.fcgs_error_memory import STREAMS, unpack
from gsclab.fcgs_train import parts_of, scene_id, splits

LOOK, ROWS, STEP = 1024, 256, 1024                 # rows of a pass that only looks, of one that learns (memory: a step's gradients add up), of a step
PRIOR_FILES = 24
STILL = {}
SETS = {
    # which rates? (two scenes, to choose from)
    "rates": {"still": STILL, "head 3e-4": {"head": 3e-4}, "head 1e-3 ramp": {"head": 1e-3, "ramp": 64}, "numbers ramp": {"numbers": 1e-3, "ramp": 64},
              "both ramp": {"head": 1e-3, "fm": 1e-4, "ramp": 64}, "other": STILL},
    # Adam from zeros or from the training rows' mean squares? (the same two scenes)
    "prior": {"still": STILL, "prior 1e-4": {"head": 1e-4, "prior": True}, "prior 3e-4": {"head": 3e-4, "prior": True}, "prior 1e-3": {"head": 1e-3, "prior": True},
              "prior 1e-3 decay": {"head": 1e-3, "prior": True, "decay": 100}, "other": STILL},
}


class Learner:
    """One stream's heads and copies of FM's output networks of all variants with their optimisers, and the captured graphs of a
    pass's bits, of a pass's gradients and of a step."""

    def __init__(self, stream: str, readers: dict, variants: dict, extra, cfg: dict, pool):
        self.stream, self.readers, self.variants, self.cfg = stream, readers, variants, cfg
        self.slices, self.live = SE.group_slices(stream), SE.Columns(stream, "cuda").live
        self.source = [v for v, o in variants.items() if o][-1]         # whose weights `other` takes over
        self.out = {v: copy.deepcopy(extra.heads_out).cuda().float().requires_grad_(True) for v, o in variants.items()
                    if o.get("fm") or (v == "other" and variants[self.source].get("fm"))}
        fresh = copy.deepcopy(extra.heads_out).cuda().float()
        self.start = [{k: v.clone() for k, v in m.state_dict().items()} for m in (readers["still"], fresh)]
        self.learn, self.opts, self.rates = {}, {}, {}
        for v, o in variants.items():
            groups = []
            head = o.get("head") or o.get("numbers")
            if head:
                groups.append((readers[v].constants(), head * float(cfg["constants_lr"])))
            if o.get("head"):
                groups.append((readers[v].network(), head))
            clipped = [[p for ps, _ in groups for p in ps]] if groups else []                                                  # (clipped apart from FM's)
            if o.get("fm"):
                groups.append((list(self.out[v].parameters()), o["fm"]))
                clipped.append(groups[-1][0])
            if groups:
                self.learn[v], self.rates[v] = clipped, [lr for _, lr in groups]
                self.opts[v] = torch.optim.Adam([{"params": ps, "lr": torch.tensor(lr, device="cuda")} for ps, lr in groups], fused=True, capturable=True)
                for ps in clipped:
                    for p in ps:
                        p.grad = torch.zeros_like(p)
        self.graphs, self.pool, self.warmed, self.captured, self.left, self.steps = {}, pool, False, False, None, 0
        self.given = {}                                                 # what the captured pieces read, for LOOK and for ROWS rows
        self.of_step = torch.ones((), device="cuda")                    # the rows of the step a pass belongs to
        self.sums = {v: torch.zeros((), dtype=torch.float64, device="cuda") for v in readers}
        self.squares = None                                             # `prior`: per clipped group of a learning variant its gradients' mean squares

    def _state(self, v: str) -> list:
        return [self.readers[v].state_dict(), *([self.out[v].state_dict()] if v in self.out else [])]

    def begin(self) -> None:
        """The weights of a scene's beginning, the optimisers as new."""
        self.steps = 0
        with torch.no_grad():
            for v in self.readers:
                source = self.left if v == "other" and self.left is not None else self.start
                for state, of in zip(self._state(v), source):
                    for k, p in state.items():
                        p.copy_(of[k])
        for opt in self.opts.values():
            for state in opt.state.values():
                for t in state.values():
                    t.zero_()
        for v in (v for v in self.opts if self.variants[v].get("prior") and self.squares is not None):
            for p, square in zip((p for ps in self.learn[v] for p in ps), self.squares[v]):
                self.opts[v].state[p]["exp_avg_sq"].copy_(square)
                self.opts[v].state[p]["step"].fill_(1e5)                # (no correction for a beginning at zero)

    def end(self) -> None:
        self.left = [{k: v.clone() for k, v in state.items()} for state in self._state(self.source)]

    def _do(self, key, work) -> None:
        if not self.captured:
            return work()
        if key not in self.graphs:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.pool):
                work()
            self.graphs[key] = graph
        self.graphs[key].replay()

    def _row_bits(self, v: str, size: int) -> torch.Tensor:
        given = self.given[size]
        f = {k: t for k, t in given.items() if not k.startswith("_")}
        if v in self.out:                                               # FM's fourth component by the variant's copy (fcgs_error_memory.in_steps)
            four = {}
            for name in ("mean", "scale", "logit"):
                t = f["m"].new_empty(size, sum(len(range(c.start, c.stop, c.step or 1)) for c in self.slices))
                for j, c in enumerate(self.slices):
                    t[:, c] = self.out[v][name](given[f"_y{j}"])[:, : len(range(c.start, c.stop, c.step or 1))]
                four[name] = t[:, self.live]
            scale = (torch.nn.functional.softplus(four["scale"]) + 1e-6).clamp_min(1e-9)
            f["m"] = torch.cat([f["m"][..., :-1], (four["mean"] / given["_q"][0])[..., None]], -1)
            f["ls"] = torch.cat([f["ls"][..., :-1], torch.log(scale / given["_q"][0])[..., None]], -1)
            f["lw"] = torch.log_softmax(torch.cat([given["_logits"][..., :-1], four["logit"][..., None]], -1), -1)
        return self.readers[v].bits(f, given["_x"]) * given["_mask"]

    def _bits(self, v: str) -> None:
        with torch.no_grad():
            self.sums[v] += self._row_bits(v, LOOK).double().sum()

    def _pass(self, v: str) -> None:
        (self._row_bits(v, ROWS).sum() / self.of_step).backward()

    def _step(self, v: str) -> None:
        for ps in self.learn[v]:
            torch.nn.utils.clip_grad_norm_(ps, float(self.cfg["clip"]))
        self.opts[v].step()
        torch._foreach_zero_([p.grad for ps in self.learn[v] for p in ps])

    def _show(self, given: dict, at: slice, size: int) -> None:
        n = given["_x"][at].shape[0]
        steps = torch.arange(size, device="cuda")
        fill = steps.clamp_max(n - 1) + at.start                        # the last row again, its bits not counted
        rows = {k: t[fill] for k, t in given.items()} | {"_mask": (steps < n).float()[:, None]}
        if size not in self.given:
            self.given[size] = {k: t.clone() for k, t in rows.items()}
        for k, t in rows.items():
            self.given[size][k].copy_(t)

    def file(self, given: dict) -> list[torch.Tensor]:
        """A file's bits under every variant's weights, then the steps on it."""
        for t in self.sums.values():
            t.zero_()
        n = len(given["_x"])
        for i in range(0, n, LOOK):
            self._show(given, slice(i, min(i + LOOK, n)), LOOK)
            for v in self.readers:
                self._do(("bits", v), lambda: self._bits(v))
        out = [t.clone() for t in self.sums.values()]
        for i in range(0, n, STEP):
            self.of_step.fill_(min(STEP, n - i))
            for k in range(i, min(i + STEP, n), ROWS):
                self._show(given, slice(k, min(k + ROWS, n)), ROWS)
                for v in self.opts:
                    self._do(("pass", v), lambda: self._pass(v))
            self.steps += 1
            for v, opt in self.opts.items():
                part = min(1.0, self.steps / self.variants[v].get("ramp", 1)) / (1 + (self.steps - 1) / self.variants[v].get("decay", 1e30))
                for group, lr in zip(opt.param_groups, self.rates[v]):
                    group["lr"].fill_(lr * part)
                self._do(("step", v), lambda: self._step(v))
        return out

    def warm(self, given: dict) -> None:
        """The first calls of CUDA's libraries, which cannot be captured; the weights as they were."""
        for p in (p for r in self.readers.values() for p in r.parameters()):
            p.requires_grad_(False)
        for ps in (ps for v in self.learn for ps in self.learn[v]):
            for p in ps:
                p.requires_grad_(True)
        self.file({k: t[: 2 * STEP] for k, t in given.items()})
        if any(o.get("prior") for o in self.variants.values()):
            self.squares = self.mean_squares(rows_of(self.cfg, self.stream))
        self.begin()
        self.warmed, self.captured = True, os.environ.get("PLAIN") is None  # (PLAIN=1: no graphs, to check that they give the same bits)


    def mean_squares(self, files) -> dict:
        """The gradients' mean squares over steps on training rows, at the trained weights (clipped as the steps are)."""
        self.begin()
        out, n = {v: [torch.zeros_like(p) for ps in self.learn[v] for p in ps] for v in self.learn}, 0
        self.of_step.fill_(STEP)
        for given in files:
            for i in range(0, len(given["_x"]) - STEP + 1, STEP):
                for k in range(i, i + STEP, ROWS):
                    self._show(given, slice(k, k + ROWS), ROWS)
                    for v in self.learn:
                        self._pass(v)
                for v in self.learn:
                    for ps in self.learn[v]:
                        torch.nn.utils.clip_grad_norm_(ps, float(self.cfg["clip"]))
                    grads = [p.grad for ps in self.learn[v] for p in ps]
                    torch._foreach_addcmul_(out[v], grads, grads)
                    torch._foreach_zero_(grads)
                n += 1
        for v in out:
            torch._foreach_div_(out[v], n)
        print(f"{self.stream}: the gradients' mean squares over {n} steps of {STEP} training rows", flush=True)
        return out


def rows_of(cfg: dict, stream: str):
    """The drawn rows of PRIOR_FILES of the head's training files, one stream's, as the probe shows them (FM's own networks are not asked)."""
    files = sorted((Path(cfg["rows_dir"]) / f"seed{cfg['seed']}" / "train").glob("*.pt"))[:PRIOR_FILES]
    assert len(files) == PRIOR_FILES, (cfg["rows_dir"], len(files))
    for f in files:
        rows = ET.loaded(f)[stream]
        yield {**unpack(rows["f"], "cuda"), "_x": rows["x"].to("cuda").float()}


def first_part(model, extras, heads, learners: dict, ply, cfg: dict) -> dict:
    xyz, fea, _ = parts_of(ply, device="cpu")
    p = lean.prepared(model, xyz[: fb.STEP], fea[: fb.STEP])
    frame, whole = SM.part_frame(model, p), lean.parked(p)
    del p
    torch.cuda.empty_cache()
    around = [SE.part_sites(xyz[: fb.STEP])] if cfg.get("sites") else None
    if around:
        SE.same_places(around[0], frame)
    banks, out = {s: SM.Bank() for s in STREAMS}, {}
    for s in STREAMS:
        head, learner, t0 = heads[s], learners[s], time.time()
        view = SE.bank_view(head, banks[s], frame) if SE.of_scene(head) else None
        makers = SE.cue_makers(s, [whole], around, bool(cfg.get("colours")), "cuda")
        st = SE.Stream(model, lean.stream_view(whole, s), s)
        col, cum = st.col, st.cum
        kept = SE.Kept(SE.read_rows(head, cum, False), len(col.live), st.dev)
        learner.begin()
        rec = {"FM": [], "rows": [], "stage": [], **{v: [] for v in learner.readers}}
        for g, rows, found, offsets in ET.searched(SE.positions(head, st.grids, cum, view, frame), cum):
            idx, given = torch.from_numpy(rows).to(st.dev), None
            with torch.no_grad():
                r = st.rows(g, idx)
                comps, ys = T.base_components(model, extras[s], s, r)
                x = st.steps(r)
                if rows[-1] < len(kept.e):
                    kept.write(slice(int(rows[0]), int(rows[-1]) + 1), slice(None), x, *SE.moments(*SE.in_steps(comps, st.q, col.live)))
                f = None
                if bool(found["valid"].all()):
                    f, _ = SE.features(s, col, head, comps, ys, st.x_all, st.q, found, offsets, kept, view, None)
                    f = {**f, **SE.told(makers, idx, found), "bare": torch.zeros(len(x), device=st.dev)}
                else:
                    assert not found["valid"].any()
                    if cfg.get("bare"):
                        f = {**SE.bare_features(col, head, comps, ys, st.q), **SE.told(makers, idx, None)}
                fm = sum(SE.group_bits(r["x"][:, c], r["q"][:, c], [(a[:, c], b[:, c], l[:, c]) for a, b, l in comps], None)[:, own].double().sum()
                         for c, own in zip(SE.group_slices(s), col.own))
                if f is not None:
                    given = {**ET.rounded(f), "_x": x.float(), "_q": st.ql[None].expand(len(x), -1), "_logits": torch.stack([c[2][:, col.live] for c in comps], -1),
                             **{f"_y{j}": y.float() for j, y in enumerate(ys)}}
            if given is not None and not learner.warmed:
                learner.warm(given)
            for v, b in zip(learner.readers, learner.file(given) if given is not None else [fm] * len(learner.readers)):
                rec[v].append(b)
            rec["FM"].append(fm)
            rec["rows"].append(len(rows))
            rec["stage"].append(g)
            f = given = None
            del r, comps, ys
        learner.end()
        out[s] = {k: (torch.stack(t).tolist() if torch.is_tensor(t[0]) else t) for k, t in rec.items()} | {"seconds": round(time.time() - t0)}
        del st, kept, view, makers
        torch.cuda.empty_cache()
    return out


def main() -> None:
    cap, checkpoint, arm, out, which = float(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4]), sys.argv[5]
    of = [int(i) if i else None for i in ("0:" + sys.argv[6] if ":" not in sys.argv[6] else sys.argv[6]).split(":")]
    fb.STEP = int(sys.argv[7]) if len(sys.argv) > 7 else fb.STEP
    variants = SETS[which]
    torch.cuda.set_per_process_memory_fraction(cap / 23.99)
    trained, cfg = CT.load_readers(checkpoint, [arm])
    memory, seed = cfg["memory"], int(cfg["seed"])
    model, extras, heads = CT.frozen(memory, seed, cfg)
    learners, pool = {}, torch.cuda.graph_pool_handle()                 # (nothing a graph makes is read after it: one memory for all)
    for s in STREAMS:
        readers = {v: CT.reader_of(arm, s, memory, seed, cfg).to("cuda") for v in variants}
        for r in readers.values():
            r.load_state_dict(trained[arm][s].state_dict())
        learners[s] = Learner(s, readers, variants, extras[s], cfg, pool)
    del trained
    head = {"arm": arm, "checkpoint": checkpoint, "set": which, "variants": variants, "step_rows": STEP, "part_rows": fb.STEP}
    res, t0 = {**head, "scenes": {}}, time.time()
    if out.exists():
        res = json.loads(out.read_text())
        assert {k: res[k] for k in head} == head, "another probe's results"
    plys = splits()["dev"][slice(*of)]
    todo = [p for p in plys if scene_id(p) not in res["scenes"]]
    ahead = [] if "other" not in variants or not todo else [plys[plys.index(todo[0]) - 1]]           # (`other` of the first scene: what the one before left)
    for n, ply in enumerate([*ahead, *todo]):
        rec = first_part(model, extras, heads, learners, ply, cfg)
        seconds = "/".join(str(rec[s]["seconds"]) for s in STREAMS)
        if n < len(ahead):
            print(f"{scene_id(ply)[:10]} learnt for `other`, {seconds} s", flush=True)
            continue
        res["scenes"][scene_id(ply)] = rec
        total = {k: sum(sum(rec[s][k]) for s in STREAMS) for k in ("FM", *variants)}
        print(scene_id(ply)[:10], ", ".join(f"{v} {100 * (total['still'] - total[v]) / total['FM']:+.3f}" for v in variants if v != "still"),
              f"(points of FM's bits less than still; still {100 * (total['FM'] - total['still']) / total['FM']:.2f} fewer than FM), {seconds} s, "
              f"peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
        out.write_text(json.dumps(res))
        gc.collect()
    print(f"done, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
