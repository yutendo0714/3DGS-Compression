"""Run a gsclab module's main() beside the training queues: this process's GPU memory capped, few CPU threads.

    python -m gsclab.capped --gpu-fraction 0.12 --threads 2 gsclab.probes.step_oracle <args...>

The fraction is of the whole card. An oversubscribed GPU under WSL2 spills into shared memory instead of raising
an out-of-memory error and slows every job about 20 times, so probes beside training take a cap that keeps the
card's total below about 22 GB; a probe that needs more fails here with an out-of-memory error instead.
The module's main() return value is not the exit status (main() is called and the process ends normally): a module
that must report failure to a shell script raises SystemExit (gsclab.reco_recode --trial, 2026-12-07).
"""
import argparse
import atexit
import importlib
import os


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpu-fraction", type=float, default=0.08)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--report-peak", action="store_true",
                        help="print the process's peak GPU memory (allocated and reserved by PyTorch) at exit")
    parser.add_argument("module", help="a module with main(argv)")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", str(args.threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(args.threads))
    import torch

    torch.set_num_threads(args.threads)
    torch.cuda.set_per_process_memory_fraction(args.gpu_fraction)
    if args.report_peak:
        atexit.register(lambda: print(f"[capped] peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB "
                                      f"allocated, {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB reserved",
                                      flush=True))
    importlib.import_module(args.module).main(args.args)


if __name__ == "__main__":
    main()
