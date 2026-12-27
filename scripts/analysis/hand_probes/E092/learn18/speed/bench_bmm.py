"""bench_bmm.py: milliseconds (the shortest of 40 runs) of products of many small matrices, in the orientations that give the same numbers: a[B, r, 64] @ f[B, 64, F] and what its gradient asks for."""
import sys, time
import torch
torch.cuda.set_per_process_memory_fraction(1.4 / 23.99)


def least(work, runs=40) -> float:
    out = []
    for _ in range(runs):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); r = work(); b.record()
        b.synchronize()
        out.append(a.elapsed_time(b))
    return min(out)


def main():
    g = torch.Generator(device="cuda").manual_seed(0)
    for B, r, F in ((12288, 7, 4), (12288, 4, 2), (4096, 7, 4), (4096, 4, 2), (2048, 7, 4), (2048, 4, 2), (98304, 7, 4), (98304, 4, 2), (32768, 7, 4), (32768, 4, 2), (16384, 7, 4), (16384, 4, 2)):
        w, f, d = torch.rand(B, r, 64, device="cuda", generator=g), torch.randn(B, 64, F, device="cuda", generator=g), torch.randn(B, r, F, device="cuda", generator=g)
        wt, ft, dt = w.transpose(1, 2), f.transpose(1, 2), d.transpose(1, 2)
        wc, fc, dc = wt.contiguous(), ft.contiguous(), dt.contiguous()
        ways = {
            "forward w@f": lambda: torch.bmm(w, f), "ft@wt": lambda: torch.bmm(ft, wt), "w@fc.t": lambda: torch.bmm(w, fc.transpose(1, 2)), "fc@wt": lambda: torch.bmm(fc, wt), "wc.t@f": lambda: torch.bmm(wc.transpose(1, 2), f),
            "mul-sum": lambda: (w[:, :, None] * fc[:, None]).sum(-1),
            "by w: d@ft": lambda: torch.bmm(d, ft), "f@dt": lambda: torch.bmm(f, dt), "d@fc": lambda: torch.bmm(d, fc), "fc.t@dt": lambda: torch.bmm(fc.transpose(1, 2), dt), "f@dc": lambda: torch.bmm(f, dc),
            "by f: wt@d": lambda: torch.bmm(wt, d), "dt@w": lambda: torch.bmm(dt, w), "wc@d": lambda: torch.bmm(wc, d), "dc@w": lambda: torch.bmm(dc, w)}
        print(f"B {B} r {r} F {F}: " + "; ".join(f"{k} {least(v):.3f}" for k, v in ways.items()), flush=True)
        del w, f, d, wt, ft, dt, wc, fc, dc
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
