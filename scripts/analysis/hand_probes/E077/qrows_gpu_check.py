"""GPU check of fcgs_entropy._quantize_rows (2026-12-24): bit-identical to the one-pass form prepare used before
(model.quantize(_rows_apply(fn, x), model.Q, True)) on FCGS's released lambda 16e-4 network, and the peak memory of
each form. Random rows (the identity holds for any input; the CPU test covers clamped values). Capped at 1 GB."""
import sys
import torch
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[4] / "src"))
torch.cuda.set_per_process_memory_fraction(float(sys.argv[1]))
from gsclab import fcgs_bridge as fb
from gsclab import fcgs_entropy as fe

model = fb.codec(0.0016)
fe.NET_CHUNK = 32768
gen = torch.Generator(device="cuda").manual_seed(5)
res = {}
for name, fn, dim, n in (("Encoder_fea", model.Encoder_fea, 56, 120_000), ("Encoder_fea_hyp", model.Encoder_fea_hyp, 256, 120_000),
                         ("Encoder_fea one piece", model.Encoder_fea, 56, 30_000)):
    x = torch.randn(n, dim, device="cuda", generator=gen) * 2
    with torch.no_grad():
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
        ref = model.quantize(fe._rows_apply(fn, x), model.Q, True)
        torch.cuda.synchronize(); peak_old = torch.cuda.max_memory_allocated() - base
        torch.cuda.reset_peak_memory_stats(); base2 = torch.cuda.memory_allocated()
        got = fe._quantize_rows(model, fn, x)
        torch.cuda.synchronize(); peak_new = torch.cuda.max_memory_allocated() - base2
    out_mib = ref.numel() * 4 / 2**20
    print(f"{name}: n {n}, Q {model.Q}, equal {torch.equal(got, ref)}, output {out_mib:.1f} MiB, "
          f"peak above start: one pass {peak_old / 2**20:.1f} MiB, pieces {peak_new / 2**20:.1f} MiB")
    del x, ref, got
