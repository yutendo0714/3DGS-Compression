"""look.py <cap GB> <checkpoint> <arm> <folder of store_part.py> <out.json> <variants: "name:learn words;name:learn words"> [files of a stream at most] [streams]: ways of learning while
decoding side by side on the stored rows, by the very classes that would code (gsclab.fcgs_replay): a file's bits under every variant's weights as they are, then its steps. A variant with mean=1
gives two rows, "<name>~" the bits under the running mean of the weights and "<name>" those under the learning weights themselves (the way of the same variant without the mean)."""
import copy, json, math, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch
P = Path("/workspace/3DGS-Compression")
SRC = Path("/tmp/claude-0/-workspace-3DGS-Compression/9509fbe3-0ee3-460b-a4f5-fea0f5240a57/scratchpad/learn/frozen")
sys.path.insert(1, str(SRC))
from gsclab import fcgs_combined_train as CT
from gsclab import fcgs_error_train as ET
from gsclab import fcgs_final as FN
from gsclab import fcgs_replay as RP
from gsclab.fcgs_error_memory import STREAMS, unpack
from gsclab.fcgs_head_learning import split
from gsclab import fcgs_head_learning as HL
from gsclab import fcgs_passes
from gsclab.fcgs_passes import Answers

_captured = fcgs_passes.captured


def captured(work, pool):
    """What the first calls without capture left cached cannot be freed during a capture: it goes before."""
    torch.cuda.empty_cache()
    return _captured(work, pool)


fcgs_passes.captured = HL.captured = captured


KEEP = os.environ.get("KEEP", "0") == "1"
STOP = int(os.environ.get("STOP", "-1"))
DOWN = ("bias", "lin", "emb", "lin_own", "lin_past", "lin_local", "lin_at", "bias_local", "lin_third", "emb_third", "net", "read_past", "read_lay", "read_hue", "net_local", "read_third", "third")


def last_forward(self, f, x=None):
    """The head's first pass, the evidence and the candidates' weights as the taught head has them, without gradients (`first`: that head); the second pass's last stage with the numbers that
    learn. FM's corrected component (m_, ls_, lw_ if `late`) enters the coded mixture only."""
    first = self.first
    with torch.no_grad():
        g, s = first.read({k: v for k, v in f.items() if not k.endswith("_")})
        one = first.mixture(g, s, first.by_group, wide=first.post) if first.post or not first.past else None
        update = first.so_far(first.evidence(g, s, one, x, slice(None)), f=g)
    late = {k: f[k + "_"] if k + "_" in f else f[k] for k in ("m", "ls", "lw")}
    got = self.mixture({**g, **late}, s, self.by_block, update=update)
    return got["means"], got["scales"], got["probs"]


def lastly(reader):
    """The reader with only its last stage's numbers left to learn."""
    r = copy.deepcopy(reader)
    r.first = copy.deepcopy(reader).requires_grad_(False)
    of = type(r)

    def constants(self):
        down = {id(p) for n, p in self.named_parameters() if n.split(".")[0] in DOWN}
        return [p for p in of.constants(self) if id(p) in down]

    def network(self):
        own = {id(p) for p in of.constants(self)}
        return [p for n, p in self.named_parameters() if n.split(".")[0] in DOWN and id(p) not in own]

    r.__class__ = type("Last" + of.__name__, (of,), {"forward": last_forward, "constants": constants, "network": network})
    return r


def apart_forward(self, f, x=None):
    """The whole head learns, but FM's corrected component (m_, ls_, lw_) enters the coded mixture only: no gradient goes back through the candidates' errors to FM's networks."""
    g, s = self.read({k: v for k, v in f.items() if not k.endswith("_")})
    one = self.mixture(g, s, self.by_group, wide=self.post) if self.post or not self.past else None
    late = {k: f[k + "_"] if k + "_" in f else f[k] for k in ("m", "ls", "lw")}
    got = self.mixture({**g, **late}, s, self.by_block, update=self.so_far(self.evidence(g, s, one, x, slice(None)), f=g))
    return got["means"], got["scales"], got["probs"]


def apartly(reader):
    r = copy.deepcopy(reader)
    r.__class__ = type("Apart" + type(r).__name__, (type(r),), {"forward": apart_forward})
    return r


class Fast:
    """A learning reader asked with the weights that learn (`which` None), or with one of its further means, not with its own mean."""
    def __init__(self, of, which=None):
        self.__dict__.update(of=of, which=which)

    def __getattr__(self, k):                                           # (its stream, blocks and letters)
        return getattr(self.__dict__["of"], k)

    def weights(self):
        if self.which is None:
            return self.of.fast, self.of.fast_fm
        slow = self.of.others[self.which]
        return slow[0], slow[1] if len(slow) > 1 else None


class Reader(RP.ReplayingReader):
    """Shown its rows in the types of the files (a file of feq is 440 MB in single precision), in single precision a pass at a time. `caps`: further running means of the same learning
    weights, each with the largest weight that it keeps of itself (the production's: 0.99)."""

    def add_means(self, caps) -> None:
        self.caps = [float(c) for c in caps]
        self.others = torch.nn.ModuleList()
        self.links = []
        for _ in self.caps:
            slow = torch.nn.ModuleList([copy.deepcopy(self.fast), *([copy.deepcopy(self.fast_fm)] if self.fast_fm is not None else [])]).requires_grad_(False)
            self.others.append(slow)
            fast = [self.fast, *([self.fast_fm] if self.fast_fm is not None else [])]
            self.links.append([list(ps) for ps in zip(*((a, b) for m, n in zip(slow, fast) for a, b in zip(m.parameters(), n.parameters())))])
        self.shares = [torch.zeros((), device=self.device) for _ in self.caps]
        self.start = {k: v.detach().clone() for k, v in self.state_dict().items()}

    late = False

    def corrected(self, f: dict) -> dict:
        """`late`: FM's corrected component beside FM's own, for the last stage only."""
        out = super().corrected(f)
        return {**f, **{k + "_": out[k] for k in ("m", "ls", "lw")}} if self.late and self.fm is not None else out

    # ---- `split`: stage 0, where FM has no context yet, and the later stages have learners of their own; the captured graphs read the same tensors, so a turn exchanges what is in them

    def everything(self) -> list:
        return [*self.state_dict().values(), *(t for s in self.opt.state.values() for t in s.values())]

    @torch.no_grad()
    def turn(self, regime: int) -> None:
        if regime == getattr(self, "now", 0):
            return
        here, self.now = getattr(self, "now", 0), regime
        if not hasattr(self, "saved"):
            self.saved = {}
        self.saved[here] = ([t.clone() for t in self.everything()], self.steps, self.taken, self.seen_rows)
        if regime in self.saved:
            values, self.steps, self.taken, self.seen_rows = self.saved[regime]
            for t, v in zip(self.everything(), values):
                t.copy_(v)
        else:                                                           # (the trained weights and a fresh Adam; the decoded rows of its own regime)
            for k, v in self.state_dict().items():
                v.copy_(self.start[k])
            for state in self.opt.state.values():
                for t in state.values():
                    t.zero_()
            self.steps = self.taken = self.seen_rows = 0
        self.known = self.stores[regime]

    def _do(self, key, work):
        if key == "step":
            for cap, share in zip(self.caps, self.shares):
                share.fill_(1 - min(cap, (2 + self.taken) / (11 + self.taken)))
        super()._do(key, work)

    grow, first, thin, seen_rows = 0, 16384, 0, 0                       # (no `grow`, no `thin`: the steps are as many as the rows)

    def _steps(self, f, x):
        """`grow`: as many steps for every doubling of the decoded rows (and for the first `first` of them), on rows drawn from all that the store has, instead of steps in proportion to the rows."""
        if not self.warmed or not (self.grow or self.thin):
            return super()._steps(f, x)
        self.seen_rows += len(x)
        if self.thin:
            """`thin`: a step for every 1,024 new rows up to `thin` rows; then as many for every e-fold of the rows as those took, on the first rows of a file that is due."""
            n, b, at = self.seen_rows, self.thin, 0
            due = min(n, b) / self.step * (1 + max(0.0, math.log(n / b)))
            while self.steps < due - 1e-9 and at < len(x):
                HL.LearningReader._steps(self, {k: v[at: at + self.step] for k, v in f.items()}, x[at: at + self.step])
                at += self.step
            return
        n, b = self.seen_rows, self.first
        due = self.grow * (min(n, b) / b + max(0.0, math.log2(n / b)))
        while self.steps < due - 1e-9:
            HL.LearningReader._steps(self, *self.known.draw(self.step, self.device))

    def add_dictionary(self, d: dict, alone: bool, info: float = 1) -> None:
        """The scene's change of the weights along the training scenes' directions (scene_dict.py), by the posterior's mean after every step on new rows; `alone`: nothing else learns."""
        self.atoms, self.known_rows, self.information, self.alone = d["D"].to(self.device), torch.zeros((), device=self.device), d["m"].to(self.device), alone
        self.info, self.coefficients = float(info), torch.zeros(self.atoms.shape[1], device=self.device)
        self.h_seen, self.h_squares = torch.zeros_like(self.coefficients), torch.zeros_like(self.coefficients)
        self.level_sum, self.level_n = torch.zeros((), device=self.device), torch.zeros((), device=self.device)      # (how many times m a row of this scene tells)
        params = [p for ps in self.clipped for p in ps]
        names = {id(p): n for n, p in self.named_parameters()}
        self.twins = None
        if self.pairs is not None:
            twin = {id(f): s for s, f in zip(*self.pairs)}
            self.twins = [twin[id(p)] for p in params]
        assert [names[id(p)].split(".", 1)[-1] for p in params] == [n.split(".", 1)[-1] for n in d["names"]], "another head's dictionary"

    def begin_scene(self, q=None) -> None:
        super().begin_scene(q)
        self.seen_rows = 0
        if getattr(self, "atoms", None) is not None:
            for t in (self.known_rows, self.coefficients, self.h_seen, self.h_squares, self.level_sum, self.level_n):
                t.zero_()

    def _pass(self) -> None:
        """With a dictionary: the pass's own slopes along the atoms, whose spread over a step's passes gives the level of this scene's information."""
        super()._pass()
        if getattr(self, "atoms", None) is not None:
            with torch.no_grad():
                h = -(torch.cat([p.grad.flatten() for ps in self.clipped for p in ps]) @ self.atoms) * (self.of_step * math.log(2))
                self.h_squares += (h - self.h_seen).square()
                self.h_seen.copy_(h)

    @torch.no_grad()
    def _infer(self) -> None:
        params, n = [p for ps in self.clipped for p in ps], self.of_step / self.rows              # n passes a step
        h = self.h_seen.clone()
        self.level_sum += ((self.h_squares - h.square() / n) / (n - 1) / (self.rows * self.information)).mean()
        self.level_n += 1
        self.h_seen.zero_()
        self.h_squares.zero_()
        self.known_rows += self.of_step
        c = h / (1 + self.known_rows * self.information * (self.info * self.level_sum / self.level_n))
        self.coefficients += c
        self.moves = [v.view_as(p) for v, p in zip((self.atoms @ c).split([p.numel() for p in params]), params)]

    def _step(self) -> None:
        if getattr(self, "atoms", None) is not None:
            self._infer()
            if self.alone:
                torch._foreach_zero_([p.grad for ps in self.clipped for p in ps])
        super()._step()
        if getattr(self, "atoms", None) is not None:
            with torch.no_grad():
                torch._foreach_add_([p for ps in self.clipped for p in ps], self.moves)
                if self.twins is not None:
                    torch._foreach_add_(self.twins, self.moves)
        with torch.no_grad():
            for (slow, fast), share in zip(self.links, self.shares):
                far = torch._foreach_sub(fast, slow)
                torch._foreach_mul_(far, share)
                torch._foreach_add_(slow, far)

    def _show(self, f: dict, x: torch.Tensor, at: slice) -> None:
        super()._show(unpack({k: v[at] for k, v in f.items()}, "cuda"), x[at], slice(0, at.stop - at.start))


class Posterior:
    """In Adam's place: every parameter keeps the information that the scene's rows gave about it, S = t0 v0 + the sum of the steps' squared slopes, and moves by -slope / S. Where the slopes
    of a layer are white this is the mean of a Gaussian posterior (recursive least squares) under a prior worth t0 steps of 1,024 rows; v0: the mean squares of a step's slopes over the
    training scenes. `wide`: the parameters with one S for the whole tensor (the layers in white coordinates); the others have one for each number. Slopes in nats, summed over a step's rows."""
    def __init__(self, params: list, v0: list, t0: list, wide: list, device, rows: int = 1024):
        self.params, self.scale = params, rows * math.log(2)
        self.param_groups = [{"params": params, "lr": torch.ones((), device=device)}]
        self.base = [t * self.scale ** 2 * (v.mean() if w else 0.9 * v + 0.1 * v.mean()) for v, t, w in zip(v0, t0, wide)]
        self.wide = wide
        self.state = {p: {"sum": torch.zeros_like(b)} for p, b in zip(params, self.base)}

    @torch.no_grad()
    def step(self):
        lr = self.param_groups[0]["lr"]
        for p, b, w in zip(self.params, self.base, self.wide):
            g, have = p.grad * self.scale, self.state[p]["sum"]
            have.add_(g.square().mean() if w else g.square())
            p.sub_(lr * g / (have + b))


def bayesian(r, squares: list, own: dict) -> None:
    """The learner's Adam gives way to `Posterior`: kal=<t0 of the head>, kalfm=<t0 of FM's networks>."""
    params = [p for ps in r.clipped for p in ps]
    names = {id(p): n for n, p in r.named_parameters()}
    fm = [names[id(p)].split(".")[0] in ("fast_fm", "fm") for p in params]
    wide = [names[id(p)].endswith(".W") for p in params]
    r.opt = Posterior(params, squares, [own["kalfm"] if f else own["kal"] for f in fm], wide, r.device)
    r.rates = [1.0]
    r.clip = 4 * max(float(sum(squares[i].sum() for i in range(len(params)) if fm[i] == side)) ** 0.5 for side in set(fm))


class Shared(RP.Decoded):
    """One learner's draws from the rows that all learners of the look share (each would keep the same ones: some GB of main memory)."""
    def __init__(self, of):
        self.of = of
        super().__init__(of.most, of.seed)

    rows = property(lambda self: self.of.rows, lambda self, v: None)
    types = property(lambda self: self.of.types)
    n = property(lambda self: self.of.n, lambda self, v: None)

    def add(self, f, x):
        pass


def roots(M: torch.Tensor, damping: float) -> tuple:
    """(T, its inverse): T = the inverse root of M (up to `damping` of its mean eigenvalue), of a size that keeps the energy of what M is the second moment of."""
    d, mean = len(M), M.diagonal().mean()
    val, vec = torch.linalg.eigh(M / mean)
    val = val.clamp_min(0) + damping
    T, back = (vec * val ** -0.5) @ vec.T, (vec * val ** 0.5) @ vec.T
    size = ((T @ (M / mean) @ T).diagonal().sum() / d) ** -0.5
    return T * size, back / size


class White(torch.nn.Module):
    """A linear layer that learns in the coordinates in which the training scenes' inputs (with a constant 1 beside them for the bias) are white, up to `damping` times their mean
    eigenvalue: weight = W T. The same function at the start; with isotropic inputs the same learner. With `slopes` (the second moment of the loss's slopes at its outputs): weight = U W T, the
    slopes white too, so that Adam's steps are near the natural gradient's (K-FAC's two factors as coordinates)."""
    def __init__(self, of: torch.nn.Linear, moment: torch.Tensor, damping: float, slopes: torch.Tensor | None = None, damping_out: float = 0.03):
        super().__init__()
        self.inputs, bias = of.in_features, of.bias is not None
        self.in_features, self.out_features = of.in_features, of.out_features
        M = moment.double() if bias else moment.double()[:-1, :-1]
        T, back = roots(M, damping)
        W = torch.cat([of.weight.double(), of.bias.double()[:, None]], 1) if bias else of.weight.double()
        W = W @ back
        U = None
        if slopes is not None:
            U, undo = roots(slopes.double(), damping_out)
            W = undo @ W
        self.register_buffer("U", None if U is None else U.float())
        self.register_buffer("T", T.float())
        self.W = torch.nn.Parameter(W.float())
        self.has_bias = bias

    def forward(self, x):
        w = self.W @ self.T
        w = self.U @ w if self.U is not None else w
        return torch.nn.functional.linear(x, w[:, :self.inputs], w[:, self.inputs] if self.has_bias else None)


def linears(module):
    return [(n, m) for n, m in module.named_modules() if isinstance(m, torch.nn.Linear)]


def whitened(module, moments: dict, prefix: str, damping: float, slopes: dict | None = None, damping_out: float = 0.03):
    module = copy.deepcopy(module)
    for n, m in linears(module):
        parent = module.get_submodule(n.rpartition(".")[0]) if "." in n else module
        white = White(m, moments[prefix + n], damping, slopes[prefix + n] if slopes else None, damping_out).to(m.weight.device)
        if isinstance(parent, torch.nn.Sequential):
            parent[int(n.rpartition(".")[2])] = white
        elif isinstance(parent, torch.nn.ModuleDict):
            parent[n.rpartition(".")[2]] = white
        else:
            setattr(parent, n.rpartition(".")[2], white)
    return module


@torch.no_grad()
def moments_of(reader, heads_out, stream: str, q, scenes: int = 24, rows: int = 2048) -> dict:
    """The second moments of every linear layer's inputs (a 1 beside them) over rows of the training scenes (E092's row files)."""
    sums, counts, hooks = {}, {}, []

    def hook(name):
        def see(_, args):
            x = args[0].detach().reshape(-1, args[0].shape[-1])
            if len(x) > 65536:
                x = x[:: len(x) // 65536 + 1]
            x = torch.cat([x, torch.ones_like(x[:, :1])], 1).double()
            sums[name] = sums.get(name, 0) + x.T @ x
            counts[name] = counts.get(name, 0) + len(x)
        return see

    for prefix, module in (("reader.", reader), ("fm.", heads_out)):
        hooks += [m.register_forward_pre_hook(hook(prefix + n)) for n, m in linears(module)]
    files = [p for p in sorted((P / "outputs/E092/rows/R/seed0/train").glob("*.pt"))][:: 480 // scenes]
    with ThreadPoolExecutor(1) as reading:
        ahead = [reading.submit(ET.loaded, p) for p in files[:1]]
        for i in range(len(files)):
            item = ahead.pop(0).result()[stream]
            if i + 1 < len(files):
                ahead.append(reading.submit(ET.loaded, files[i + 1]))
            pick = slice(i % 4, None, len(item["x"]) // rows)
            f = unpack({k: v[pick].cuda() for k, v in item["f"].items()}, "cuda")
            x = item["x"][pick].cuda().float()
            for k in range(0, len(x), 256):
                part = {a: v[k: k + 256] for a, v in f.items()}
                (reader.bits if "T" in getattr(reader, "letters", "") else reader)(part, x[k: k + 256])      # (a third stage reads the coded mixture: it is part of the bits only)
                for net in heads_out.values():
                    net(part["y"].reshape(-1, part["y"].shape[-1]))
    for h in hooks:
        h.remove()
    return {k: (v / counts[k]).cpu() for k, v in sums.items()}


def training_rows(stream: str, scenes: int = 24, rows: int = 2048):
    """(features, symbols) of some rows of the training scenes, a file each, on the card in the files' types."""
    files = [p for p in sorted((P / "outputs/E092/rows/R/seed0/train").glob("*.pt"))][3 :: 480 // scenes]
    with ThreadPoolExecutor(1) as reading:
        ahead = [reading.submit(ET.loaded, p) for p in files[:1]]
        for i in range(len(files)):
            item = ahead.pop(0).result()[stream]
            if i + 1 < len(files):
                ahead.append(reading.submit(ET.loaded, files[i + 1]))
            pick = slice(i % 4, None, len(item["x"]) // rows)
            yield {k: v[pick].cuda() for k, v in item["f"].items()}, item["x"][pick].cuda().float()


def slopes_of(r, stream: str, scenes: int = 24, rows: int = 512) -> dict:
    """The second moments of the loss's slopes at every linear layer's outputs (`r`: a learner with the trained weights) over rows of the training scenes."""
    sums, counts, seen, hooks = {}, {}, [], []
    fast, fm = (r.fast, r.fast_fm) if r.pairs is not None else (r.reader, r.fm)
    for prefix, module in (("reader.", fast), ("fm.", fm)):
        hooks += [m.register_forward_hook(lambda _, a, out, n=prefix + n: seen.append((n, out))) for n, m in linears(module)]
    files = [p for p in sorted((P / "outputs/E092/rows/R/seed0/train").glob("*.pt"))][:: 480 // scenes]
    asked = r.reader, r.fm
    r.reader, r.fm = fast, fm
    with ThreadPoolExecutor(1) as reading:
        ahead = [reading.submit(ET.loaded, p) for p in files[:1]]
        for i in range(len(files)):
            item = ahead.pop(0).result()[stream]
            if i + 1 < len(files):
                ahead.append(reading.submit(ET.loaded, files[i + 1]))
            pick = slice(i % 4, None, len(item["x"]) // rows)
            f, x = {k: v[pick] for k, v in item["f"].items()}, item["x"][pick]
            for k in range(0, len(x), 256):
                part = unpack({a: v[k: k + 256].to(r.device) for a, v in f.items()}, str(r.device))
                seen.clear()
                with torch.enable_grad():
                    loss = r.bits({**part, **({"bare": x.new_zeros(len(part["A"]), device=r.device).float()} if "bare" not in part else {})}, x[k: k + 256].to(r.device).float()).sum()
                    grads = torch.autograd.grad(loss, [o for _, o in seen], allow_unused=True)
                for (n, _), g in zip(seen, grads):
                    if g is not None:
                        g = g.reshape(-1, g.shape[-1]).double()
                        sums[n] = sums.get(n, 0) + g.T @ g
                        counts[n] = counts.get(n, 0) + len(g)
    r.reader, r.fm = asked
    for h in hooks:
        h.remove()
    return {k: (v / counts[k]).cpu() for k, v in sums.items()}


def state_of(r) -> dict:
    """What a learner is between two files."""
    return {"tensors": [t.detach().cpu() for t in r.everything()], "steps": r.steps, "taken": r.taken, "seen": r.seen_rows, "now": getattr(r, "now", 0),
            "saved": {g: ([t.cpu() for t in ts], *rest) for g, (ts, *rest) in getattr(r, "saved", {}).items()}, "gens": {g: s.gen.get_state() for g, s in r.stores.items()}}


def gone_on(r, s: dict, f: dict, x: torch.Tensor) -> None:
    """A new learner as `state_of` one that was stopped: the steps that wake CUDA's libraries first (on the rows of the file to come; they leave nothing), then its numbers."""
    with torch.enable_grad():
        r._steps({k: v[: 2 * r.step] for k, v in f.items()}, x[: 2 * r.step])
    r.warmed = True
    r.begin_scene()
    r.captured = r.kept
    with torch.no_grad():
        every = r.everything()
        assert len(every) == len(s["tensors"])
        for t, v in zip(every, s["tensors"]):
            t.copy_(v)
    r.steps, r.taken, r.seen_rows, r.now = s["steps"], s["taken"], s["seen"], s["now"]
    r.saved = {g: ([t.to(r.device) for t in ts], *rest) for g, (ts, *rest) in s["saved"].items()}
    for g, v in s["gens"].items():
        r.stores[g].gen.set_state(v)


def refilled(store, paths: list, counts: list) -> None:
    """A store of decoded rows as it was after the files `paths` of `counts` rows: the last ones again, in the places they had."""
    first, rows = len(paths), 0
    while first and rows < store.most:
        first -= 1
        rows += counts[first]
    before = sum(counts[:first])
    store.at, store.n = before % store.most, min(before, store.most)
    for p in paths[first:]:
        item = ET.loaded(p)
        store.add(item["f"], item["x"].float())


def main():
    cap, checkpoint, arm, folder, out, words = float(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4]), Path(sys.argv[5]), sys.argv[6]
    most = int(sys.argv[7]) if len(sys.argv) > 7 else 10 ** 6
    streams = sys.argv[8].split(",") if len(sys.argv) > 8 else STREAMS
    torch.cuda.set_per_process_memory_fraction(cap / 23.99)
    torch.set_num_threads(3)
    FN.install()
    plain = fcgs_passes.answer

    def answer(reader, f, x, q):                                       # (a head with a third stage is asked for more than its mixture)
        if not isinstance(reader, Fast):
            return plain(reader, f, x, q)
        of = reader.of
        asked = of.reader, of.fm
        of.reader, of.fm = reader.weights()
        try:
            return plain(of, f, x, q)
        finally:
            of.reader, of.fm = asked

    fcgs_passes.answer = answer
    ways, own = {}, {}
    for name, learn in (w.split(":") for w in words.split(";")):
        parts = [p.split("=") for p in learn.strip().split("+")]
        own[name.strip()] = {k: (v.split("/") if k == "caps" else float(v)) for k, v in parts if k in ("white", "caps", "split", "slopes", "const", "kal", "kalfm", "dict", "alone", "grow", "first", "info", "thin", "last")}
        ways[name.strip()] = split("x@" + "+".join(f"{k}={v}" for k, v in parts if k not in ("white", "caps", "split", "slopes", "const", "kal", "kalfm", "dict", "alone", "grow", "first", "info", "thin", "last")))[1]
    trained, cfg = CT.load_readers(checkpoint, [arm])
    shared = torch.load(folder / "shared.pt", map_location="cpu", weights_only=False)
    rows_kept, every = int(os.environ.get("KEPT", RP.KEPT)), int(os.environ.get("EVERY", 1))
    res = json.loads(out.read_text()) if out.exists() else {}
    scenes = [d for d in sorted(folder.iterdir()) if (d / "part.json").exists()]
    for d in scenes:
        rec = res.setdefault(d.name, {})
        meta = json.loads((d / "part.json").read_text())
        for s in streams:
            if s in rec:
                continue
            t0, q = time.time(), shared["q"][s].cuda()
            learners, pool = {}, torch.cuda.graph_pool_handle()            # (a pool all of whose graphs are gone cannot be used again)
            for name, learn in ways.items():
                start = CT.reader_of(arm, s, cfg["memory"], int(cfg["seed"]), cfg).cuda().eval().requires_grad_(False) if learn.get("fresh") else trained[arm][s]
                heads_out = shared["heads_out"][s].cuda()
                if "white" in own[name]:
                    where = out.parent / f"moments_{s}.pt"
                    if not where.exists():
                        torch.save(moments_of(trained[arm][s], heads_out, s, q), where)
                    moments = {k: v.cuda() for k, v in torch.load(where, weights_only=True).items()}
                    slopes = None
                    if "slopes" in own[name]:
                        where = out.parent / f"slopes_{s}.pt"
                        if not where.exists():
                            r = Reader(trained[arm][s], {"head": 1e-3, "fm": 1e-4}, CT.file_rows_of(cfg), float(cfg["constants_lr"]), float(cfg["clip"]), heads_out=heads_out, graphs=False)
                            r.begin_stream(0, q)
                            torch.save(slopes_of(r, s), where)
                            del r
                            torch.cuda.empty_cache()
                        slopes = {k: v.cuda() for k, v in torch.load(where, weights_only=True).items()}
                    start, heads_out = (whitened(m, moments, prefix, own[name]["white"], slopes, own[name].get("slopes", 0.03)) for m, prefix in ((start, "reader."), (heads_out, "fm.")))
                if own[name].get("last"):                                # (1: FM's correction enters the coded mixture only; 2: the frozen passes see it too; 3: the whole head, FM's as 1)
                    start = lastly(start) if own[name]["last"] < 3 else apartly(start)
                learners[name] = Reader(start, learn, CT.file_rows_of(cfg), own[name].get("const", float(cfg["constants_lr"])), float(cfg["clip"]), pool=pool,
                                                    heads_out=heads_out if learn.get("fm") else None, kept=rows_kept)
                learners[name].late = own[name].get("last") in (1, 3)
                learners[name].add_means(own[name].get("caps", []))
                learners[name].grow, learners[name].first, learners[name].thin = own[name].get("grow", 0), own[name].get("first", 16384), own[name].get("thin", 0)
                assert not own[name].get("grow") or learners[name].replay, "the steps of `grow` draw from the store: replay=1"
                learners[name].begin_stream(0, q)
                if "kal" in own[name]:
                    r = learners[name]
                    where = out.parent / f"squares_{s}_{own[name].get('white')}_{own[name].get('slopes')}.pt"
                    if not where.exists():
                        keep, r.clip = r.clip, 1e9
                        torch.save([v.cpu() for v in r.mean_squares(training_rows(s))], where)
                        r.clip = keep
                        r.begin_scene()
                    bayesian(r, [v.cuda() for v in torch.load(where, weights_only=True)], own[name])
                if "dict" in own[name]:
                    found = torch.load(Path(os.environ.get("DICT", out.parent)) / f"dict_{s}.pt", weights_only=True)
                    of = found["of"][int(own[name]["dict"])]                 # (`info`: how many times the information estimated from the slopes' spread a row really has)
                    learners[name].add_dictionary({**of, "names": found["names"]}, bool(own[name].get("alone")), own[name].get("info", 1))
            commons = {"all": RP.Decoded(rows_kept), 0: RP.Decoded(rows_kept), 1: RP.Decoded(rows_kept)}      # (of all stages; of a regime's: pages are taken as rows come)
            split_ = {n for n in ways if own[n].get("split")}
            for n, r in learners.items():
                r.stores = {g: Shared(commons[g if n in split_ else "all"]) for g in (0, 1)}
                r.known = r.stores[0]
            asked = {"still": trained[arm][s]}
            for name, r in learners.items():
                asked[name + ("~" if r.pairs is not None else "")] = r
                if r.pairs is not None and os.environ.get("RAW", "1") == "1":
                    asked[name] = Fast(r)
                for i, cap in enumerate(r.caps):
                    asked[f"{name}~{cap}"] = Fast(r, i)
            answers, bits, symbols = Answers(True, pool=pool), {k: [] for k in asked}, {}
            stages, counts = meta[s]["stage"][:most], meta[s]["rows"][:most]
            paths = [d / f"{s}_{i:03d}.pt" for i in range(len(stages))]
            assert not any({"dict", "kal", "grow"} & set(o) for o in own.values()), "their state is not kept"
            kept_at, begin, state = out.parent / f"state_{out.stem}_{d.name[:6]}_{s}.pt", 0, None
            if kept_at.exists():
                state = torch.load(kept_at, weights_only=False)
                assert state["words"] == words, "another look's state"
                begin = state["next"]
                bits = {a: [torch.tensor(v, dtype=torch.double, device="cuda") for v in b] for a, b in state["bits"].items()}
                symbols = state["symbols"]
                for g, store in commons.items():
                    of = [i for i in range(begin) if g == "all" or min(stages[i] % 4, 1) == g]
                    if any(r.replay for n, r in learners.items() if (n in split_) == (g != "all")):
                        refilled(store, [paths[i] for i in of], [counts[i] for i in of])
                print(f"{d.name[:6]} {s}: goes on at file {begin} of {len(paths)}", flush=True)
            saved_at = time.time()
            with ThreadPoolExecutor(1) as reading:
                ahead = [reading.submit(ET.loaded, p) for p in paths[begin: begin + 2]]
                for i, (g, n) in list(enumerate(zip(stages, counts)))[begin:]:
                    if (time.time() - saved_at > 150 and i > begin) or i == STOP:
                        torch.save({"words": words, "next": i, "bits": {a: [float(v) for v in b] for a, b in bits.items()}, "symbols": symbols,
                                    "learners": {n: state_of(r) for n, r in learners.items()}}, kept_at.with_suffix(".tmp"))
                        kept_at.with_suffix(".tmp").rename(kept_at)
                        saved_at = time.time()
                        if i == STOP and begin < STOP:                    # (the check that a stopped look goes on as if it had not been)
                            print(f"stopped before file {i}", flush=True)
                            os._exit(3)
                    item = ahead.pop(0).result()
                    if i + 2 < len(paths):
                        ahead.append(reading.submit(ET.loaded, paths[i + 2]))
                    f, x = {k: v.cuda() for k, v in item["f"].items()}, item["x"].cuda().float()
                    assert len(x) == n
                    if state is not None:
                        for name, r in learners.items():
                            gone_on(r, state["learners"][name], f, x)
                            r.known = r.stores[r.now if name in split_ else 0]
                        state = None
                    for r in (learners[n] for n in split_):
                        r.turn(min(g % 4, 1))                             # (four stages a part)
                    if i % every == 0:                                    # (EVERY=2: every second file is measured, all are learnt)
                        for k in range(0, n, ET.PIECE):                   # (the pieces of the whole-scene measurement)
                            got = answers(asked, unpack({a: v[k: k + ET.PIECE] for a, v in f.items()}, "cuda"), x[k: k + ET.PIECE], q)
                            for a, (b, _) in got.items():
                                bits[a].append(b.double().sum())
                                if KEEP:                                  # (every symbol's bits, for what mixing the probabilities would give)
                                    symbols.setdefault(a, []).append(b.to(torch.float16).cpu())
                        for a in bits:                                    # (one sum a file)
                            pieces = -(-n // ET.PIECE)
                            bits[a] = bits[a][:-pieces] + [torch.stack(bits[a][-pieces:]).sum()]
                    if any(r.replay for n, r in learners.items() if n not in split_):
                        commons["all"].add(f, x)
                    if any(learners[n].replay for n in split_):
                        commons[min(g % 4, 1)].add(f, x)
                    for r in learners.values():
                        with torch.enable_grad():
                            r._file(f, x)                                 # (what `follow` does once a file is full)
            if KEEP:
                torch.save({"stage": stages[::every], "rows": counts[::every], **{a: torch.cat(v) for a, v in symbols.items()}}, out.parent / f"symbols_{out.stem}_{d.name[:6]}_{s}.pt")
            rec[s] = {"FM": meta[s]["FM"][:most][::every], "rows": counts[::every], "stage": stages[::every], **{a: torch.stack(b).tolist() for a, b in bits.items()}, "seconds": round(time.time() - t0)}
            rec[s]["steps taken"] = {n: r.steps for n, r in learners.items()}
            rec[s]["level"] = {n: round(float(r.level_sum / r.level_n), 2) for n, r in learners.items() if getattr(r, "atoms", None) is not None}
            fm = sum(rec[s]["FM"])
            print(f"{d.name[:6]} {s} still {100 * (1 - sum(rec[s]['still']) / fm):.2f}; " + ", ".join(f"{a} {100 * (sum(rec[s]['still']) - sum(rec[s][a])) / fm:+.3f}" for a in bits if a != "still")
                  + f"; {rec[s]['seconds']} s, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
            out.write_text(json.dumps(res))
            kept_at.unlink(missing_ok=True)
            del learners, asked, answers, commons
            torch.cuda.empty_cache()
        if set(rec) == set(STREAMS):
            fm = sum(sum(rec[s]["FM"]) for s in STREAMS)
            print(f"{d.name[:6]} all: " + ", ".join(f"{a} {100 * sum(sum(rec[s]['still']) - sum(rec[s][a]) for s in STREAMS) / fm:+.3f}" for a in rec["geo"] if a not in ("FM", "rows", "stage", "seconds", "still", "steps taken", "level")), flush=True)


if __name__ == "__main__":
    main()
