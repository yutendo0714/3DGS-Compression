"""The combined reader goes on learning on a scene's rows while they are decoded (E091's hand probe 11).

Once a coder file is decoded, the decoder has its symbols, so the encoder and the decoder can take the same steps on them: nothing is
sent. `LearningReader` stands for a trained gsclab.fcgs_combined_reader.CombinedReader wherever that is asked: in the whole-scene
measurement (fcgs_scene_errors.stream_bits) and in the codec (gsclab.fcgs_combined_codec). It answers with its weights as they are,
and is shown the rows once they are decoded (`follow`). When a file of a stage is full, it takes one step for every `step` of the
file's rows, in the coding order: the training's loss (the bits under the head's mixture), Adam from the scene's first row on,
the numbers per channel `constants_lr` times faster, as in the training (`learn`):

    head      the rate of the whole head's step, or `numbers` that of its numbers per channel alone;
    fm        that of the output networks of FM's fourth component, of which the head then reads a copy of its own (what the memory
              keeps of the rows stays the frozen FM's);
    ramp n    the rates grow from 0 over the first n steps; decay n: they fall as 1 / (1 + steps / n);
    squares   Adam starts from these mean squares of the gradients (over training rows at the trained weights: `mean_squares`)
              instead of from zeros, so that a number the training rows leave noisy moves little from the first step on.

The steps are captured CUDA graphs (gsclab.fcgs_passes: the same bits as without, many times faster), `rows` rows a pass (a step's
gradients add up). A scene begins with the trained weights and a fresh Adam (`begin_stream` of its first part); its later parts go on
where the part before left off.
"""
from __future__ import annotations

import copy

import torch
from torch import nn

from .fcgs_error_memory import Columns
from .fcgs_memory import as_slice, group_slices
from .fcgs_passes import captured

FULL = 1e5                                          # the count of steps Adam believes in when it starts from `squares` (no correction)


def split(name: str) -> tuple[str, dict]:
    """`EPADKG.att@head=1e-3+ramp=64`: the reader's name and what it learns with ({}: nothing after the @)."""
    name, _, words = name.partition("@")
    return name, {k: float(v) for k, v in (w.split("=") for w in words.split("+"))} if words else {}


def learning(readers: dict, learn: dict, extras: dict, cfg: dict, file_rows: int) -> dict:
    """A run's trained readers of one arm (one per stream) as readers that go on learning with `learn`: the rates' ratio and the clipping of
    its training, one memory pool for the captured steps of all."""
    pool = torch.cuda.graph_pool_handle() if torch.cuda.is_available() else None
    return {s: LearningReader(r, learn, file_rows, float(cfg["constants_lr"]), float(cfg["clip"]), pool=pool,
                              heads_out=extras[s].heads_out if learn.get("fm") else None) for s, r in readers.items()}


class LearningReader(nn.Module):
    """`reader`: the trained head of one stream, `heads_out`: FM's output networks of the stream (Extra.heads_out; asked only if `learn`
    has a rate for them), `file_rows`: the rows of a coder file. The memory of the captured steps is shared by the readers that are given
    the same `pool` (torch.cuda.graph_pool_handle())."""

    def __init__(self, reader, learn: dict, file_rows: int, constants_lr: float = 10.0, clip: float = 1.0, step: int = 1024, rows: int = 256,
                 heads_out=None, squares: dict | None = None, graphs: bool = True, pool=None):
        super().__init__()
        unknown = set(learn) - {"head", "numbers", "fm", "ramp", "decay"}
        assert not unknown and file_rows % step == 0 and step % rows == 0 and not ("head" in learn and "numbers" in learn), (learn, file_rows, step, rows)
        self.reader, self.learn, self.file_rows, self.clip, self.step, self.rows = copy.deepcopy(reader).float(), dict(learn), file_rows, clip, step, rows
        self.device = next(reader.parameters()).device
        self.fm = nn.ModuleDict({k: copy.deepcopy(m) for k, m in heads_out.items()}).float().to(self.device) if learn.get("fm") else None
        self.still = copy.deepcopy(self.fm).requires_grad_(False) if self.fm is not None else None
        self.requires_grad_(False)
        groups, self.clipped, head = [], [], learn.get("head") or learn.get("numbers")
        if head:
            groups.append(("numbers", self.reader.constants(), head * constants_lr))
        if learn.get("head"):
            groups.append(("network", self.reader.network(), head))
        groups = [g for g in groups if g[1]]
        if groups:
            self.clipped.append([p for _, ps, _ in groups for p in ps])                    # (as in the training; FM's are clipped apart)
        if self.fm is not None:
            groups.append(("fm", list(self.fm.parameters()), learn["fm"]))
            self.clipped.append(groups[-1][1])
        assert groups, learn
        self.rates = [lr for *_, lr in groups]
        for ps in self.clipped:
            for p in ps:
                p.requires_grad_(True)
                p.grad = torch.zeros_like(p)
        cuda = self.device.type == "cuda"
        self.opt = torch.optim.Adam([{"params": ps, "lr": torch.tensor(lr, device=self.device) if cuda else lr} for _, ps, lr in groups],
                                    **({"fused": True, "capturable": True} if cuda else {}))
        self.start = {k: v.detach().clone() for k, v in self.state_dict().items()}
        self.squares = squares
        self.graphs, self.captured, self.warmed, self.kept = {}, False, False, graphs and cuda
        self.pool = pool if pool is not None or not self.kept else torch.cuda.graph_pool_handle()
        self.given, self.of_step = None, torch.ones((), device=self.device)
        col = Columns(reader.stream, self.device)
        self.groups = [(as_slice(range(*c.indices(10 ** 6))), here, own) for c, here, own in zip(group_slices(reader.stream), col.here, col.own)]
        self.held, self.steps, self.q = [], 0, None

    def __getattr__(self, name: str):                                   # all else is the head's own
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name in ("reader", "fm", "still"):
                raise
            return getattr(super().__getattr__("reader"), name)

    # ------------------------------------------------------------ the head, asked as it is

    def corrected(self, f: dict) -> dict:
        """The features with FM's fourth component moved by what its output networks have learnt since the scene began (in steps: `q`)."""
        if self.fm is None:
            return f
        m, ls, lw = (f[k].clone() for k in ("m", "ls", "lw"))
        for j, (_, here, own) in enumerate(self.groups):
            y = f["y"][:, j]
            new, old = ({k: net(y)[:, own] for k, net in side.items()} for side in (self.fm, self.still))
            scale_new, scale_old = (nn.functional.softplus(v["scale"]) + 1e-6 for v in (new, old))
            m[:, here, -1] = m[:, here, -1] + (new["mean"] - old["mean"]) / self.q[here]
            ls[:, here, -1] = ls[:, here, -1] + torch.log(scale_new / scale_old)
            lw[:, here, -1] = lw[:, here, -1] + (new["logit"] - old["logit"])
        return {**f, "m": m, "ls": ls, "lw": torch.log_softmax(lw, -1)}

    def forward(self, f: dict, x: torch.Tensor | None = None) -> tuple:
        return self.reader(self.corrected(f), x)

    def bits(self, f: dict, x: torch.Tensor) -> torch.Tensor:
        return self.reader.bits(self.corrected(f), x)

    def group(self, f: dict, j: int) -> dict:
        return self.reader.group(self.corrected(f), j)

    # ------------------------------------------------------------ the scene

    def begin_stream(self, part: int, q: torch.Tensor | None = None) -> None:
        """The stream of a part of the scene begins. `q`: the steps of its live channels (asked if FM's networks learn)."""
        assert not self.held, "a stage ended inside a file"
        if part == 0:
            self.begin_scene(q)

    @torch.no_grad()
    def begin_scene(self, q: torch.Tensor | None = None) -> None:
        """The trained weights and a fresh Adam."""
        for k, v in self.state_dict().items():
            v.copy_(self.start[k])
        for state in self.opt.state.values():
            for t in state.values():
                t.zero_()
        self.held, self.steps = [], 0
        if q is not None:                                               # (the captured steps keep reading the same tensor)
            self.q = q.clone() if self.q is None else self.q.copy_(q)
        if self.squares is not None and self.warmed:
            self._start_from_squares()

    def _start_from_squares(self) -> None:
        for p, square in zip((p for ps in self.clipped for p in ps), self.squares):
            self.opt.state[p]["exp_avg_sq"].copy_(square)
            self.opt.state[p]["step"].fill_(FULL)

    def follow(self, f: dict | None, x: torch.Tensor, at: int, stage_rows: int) -> None:
        """Rows of a stage (the first of them its row `at`) are decoded: their features as the head was given them and their symbols (steps)."""
        if f is None:                                                   # rows the head has no mixture for: FM's own
            assert not self.held
            return
        self.held.append(({**f, "bare": x.new_zeros(len(x))} if "bare" not in f else f, x.float()))
        end = at + len(x)
        if end % self.file_rows and end < stage_rows:
            return
        f, x = {k: torch.cat([h[0][k] for h in self.held]) for k in self.held[0][0]}, torch.cat([h[1] for h in self.held])
        self.held = []
        with torch.enable_grad():
            self._file(f, x)

    def _file(self, f: dict, x: torch.Tensor) -> None:
        if not self.warmed:                                             # the first calls of CUDA's libraries cannot be captured; then all as it was
            assert self.steps == 0, "the reader's first file is not the scene's first"
            self._steps({k: v[: 2 * self.step] for k, v in f.items()}, x[: 2 * self.step])
            self.warmed = True
            self.begin_scene()
            self.captured = self.kept
        self._steps(f, x)

    def _steps(self, f: dict, x: torch.Tensor) -> None:
        for i in range(0, len(x), self.step):
            n = min(self.step, len(x) - i)
            self.of_step.fill_(n)
            for k in range(i, i + n, self.rows):
                self._show(f, x, slice(k, min(k + self.rows, i + n)))
                self._do("pass", self._pass)
            self.steps += 1
            part = min(1.0, self.steps / (self.learn.get("ramp") or 1)) / (1 + (self.steps - 1) / (self.learn.get("decay") or 1e30))
            for group, lr in zip(self.opt.param_groups, self.rates):
                if torch.is_tensor(group["lr"]):
                    group["lr"].fill_(lr * part)
                else:
                    group["lr"] = lr * part
            self._do("step", self._step)

    def _show(self, f: dict, x: torch.Tensor, at: slice) -> None:
        """A pass's rows in the tensors the captured steps read (short of `rows`: the last one again, its bits not counted)."""
        n, place = at.stop - at.start, torch.arange(self.rows, device=self.device)
        rows = {k: v[place.clamp_max(n - 1) + at.start] for k, v in {**f, "_x": x}.items()}
        rows["_counted"] = (place < n).float()[:, None]
        if self.given is None or (not self.captured and self.given.keys() != rows.keys()):               # (training rows may lack a cue)
            self.given = {k: v.clone() for k, v in rows.items()}
        for k, v in rows.items():
            self.given[k].copy_(v)

    def _do(self, key: str, work) -> None:
        if not self.captured:
            return work()
        if key not in self.graphs:
            self.graphs[key] = captured(work, self.pool)
        self.graphs[key].replay()

    def _pass(self) -> None:
        f = {k: v for k, v in self.given.items() if not k.startswith("_")}
        ((self.bits(f, self.given["_x"]) * self.given["_counted"]).sum() / self.of_step).backward()

    def _step(self) -> None:
        for ps in self.clipped:
            torch.nn.utils.clip_grad_norm_(ps, self.clip)
        self.opt.step()
        torch._foreach_zero_([p.grad for ps in self.clipped for p in ps])

    def mean_squares(self, files) -> list:
        """The mean squares of the steps' gradients (clipped as a step's are) over training rows at the trained weights: `files` gives (features,
        symbols) of the rows of a file each. One tensor per learning parameter, for `squares`."""
        params = [p for ps in self.clipped for p in ps]
        out, n = [torch.zeros_like(p) for p in params], 0
        self.of_step.fill_(self.step)
        for f, x in files:
            for i in range(0, len(x) - self.step + 1, self.step):
                for k in range(i, i + self.step, self.rows):
                    self._show(f, x.float(), slice(k, k + self.rows))
                    self._pass()
                with torch.no_grad():
                    for ps in self.clipped:
                        torch.nn.utils.clip_grad_norm_(ps, self.clip)
                    grads = [p.grad for p in params]
                    torch._foreach_addcmul_(out, grads, grads)
                    torch._foreach_zero_(grads)
                n += 1
        torch._foreach_div_(out, n)
        return out
