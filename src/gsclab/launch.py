"""Run one COSA-GS (or COSA-GS-variant) training job with W&B tracking.

The job runs as an unmodified child process (`python -m <module> <config> <overrides>`)
with CWD = the COSA-GS root, so configs' relative `# include` lines resolve. This
process never touches the computation: it tails `<output>/metrics.jsonl` into W&B,
and once the child exits it records results, the exact bitstream ledger and a line
in the run registry (docs/experiments/runs.jsonl).

    python -m gsclab.launch --exp E001 --name mipnerf360/bicycle/lmb0.002 \
        --module scaffold_codec_int.train --config config/codec30k_mipnerf360.yaml \
        --output outputs/E001/mipnerf360/bicycle/lmb0.002 --tags cosa-int,mipnerf360 \
        -- data.source_path=... data.scaffold_model=... train.lambda_rate=0.002
"""
import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import os
import runpy
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from .gpuroom import _start_time
from .paths import COSA_ROOT, LOGS, PYTHON, REGISTRY, ROOT

WANDB_PROJECT = "3dgs-compression-cosa"  # dedicated to this repository


def git_revision(path: Path) -> dict[str, str | bool]:
    def run(*args):
        return subprocess.run(["git", "-C", str(path), *args], capture_output=True,
                              text=True, check=False).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


def torch_versions() -> dict:
    """PyTorch's version and its CUDA's, read from its version.py without importing it."""
    found = runpy.run_path(str(Path(importlib.util.find_spec("torch").origin).with_name("version.py")))
    return {"torch": str(found["__version__"]), "cuda": found["cuda"]}


def gpu_name(folder: Path = Path.home() / ".cache" / "gsclab") -> str | None:
    """The card's name, asked for in a process of its own, once a boot. A launcher lives as long as its job: when it asked by itself (until 2026-12-28), it kept 0.25 GB of the main memory
    for PyTorch and 0.1 GB of the card for the driver all the while."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1"):
        return None
    boot, note = Path("/proc/sys/kernel/random/boot_id"), folder / "gpu_name.json"
    now = boot.read_text().strip() if boot.exists() else None
    try:
        kept = json.loads(note.read_text())
        if now and kept["boot"] == now:
            return kept["name"]
    except (OSError, ValueError, KeyError):
        pass
    asked = subprocess.run([sys.executable, "-c", "import torch; print(torch.cuda.get_device_name() if torch.cuda.is_available() else '')"], capture_output=True, text=True, check=False)
    name = (asked.stdout.strip().splitlines() or [""])[-1] or None
    if now and name:
        folder.mkdir(parents=True, exist_ok=True)
        new = note.with_suffix(f".{os.getpid()}.tmp")
        new.write_text(json.dumps({"boot": now, "name": name}))
        os.replace(new, note)
    return name


def environment() -> dict:
    return {"host": socket.gethostname(), "python": sys.version.split()[0], **torch_versions(), "gpu": gpu_name()}


def quiet_wait(job_type: str, folder: Path = Path.home() / ".cache" / "gsclab") -> str | None:
    """The library that lets a job sleep while it waits for the card (quiet_wait.c), compiled once per content. None for a job that measures time ("time" in its type), with GSCLAB_QUIET_WAIT=0, and
    where it cannot be compiled: such a job waits as the driver does, with the same results."""
    if "time" in job_type or os.environ.get("GSCLAB_QUIET_WAIT") == "0":
        return None
    source = Path(__file__).with_name("quiet_wait.c")
    built = folder / f"quiet_wait_{hashlib.sha256(source.read_bytes()).hexdigest()[:12]}.so"
    if not built.exists():
        folder.mkdir(parents=True, exist_ok=True)
        new = built.with_suffix(f".{os.getpid()}.tmp")
        try:
            subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-o", str(new), str(source), "-ldl"], capture_output=True, check=True)
        except (OSError, subprocess.CalledProcessError):
            return None
        os.replace(new, built)
    return str(built)


LOCK_NAME = "launch.lock"


def acquire_lock(output: Path) -> bool:
    """Claim `output` for this process; False if a live process already holds it.

    Lets several queues share one run list (e.g. a spare GPU slot helping a long queue from
    the other end): a run that another live launcher is training is skipped, and a lock left
    by a process that died (killed queue) is taken over. So is a lock written before the machine
    last started, whatever process has its pid now (a stopped evaluation's folder stays in place
    since 2026-12-25, for its scenes.jsonl, with the lock of a launcher the reboot ended).
    """
    lock = output / LOCK_NAME
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                holder = int(lock.read_text().strip() or 0)
            except (OSError, ValueError):
                holder = 0
            alive = False
            try:
                before = lock.stat().st_mtime < _start_time(1) - 60       # process 1: the last start
            except OSError:
                before = False
            if holder > 0 and not before:
                try:
                    os.kill(holder, 0)
                    alive = True
                except ProcessLookupError:
                    alive = False
                except PermissionError:
                    alive = True
            if alive:
                return False
            lock.unlink(missing_ok=True)       # stale: its launcher is gone
            continue
        with os.fdopen(fd, "w") as handle:
            handle.write(str(os.getpid()))
        return True
    return False


def release_lock(output: Path):
    lock = output / LOCK_NAME
    try:
        if int(lock.read_text().strip() or 0) == os.getpid():
            lock.unlink()
    except (OSError, ValueError):
        pass


def set_earlier_launch_aside(output: Path):
    """An earlier attempt's launch.json (with its W&B run) stays beside the new one, as launch.earlier_<time>.json."""
    earlier = output / "launch.json"
    if earlier.exists():
        stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime(earlier.stat().st_mtime))
        os.replace(earlier, output / f"launch.earlier_{stamp}.json")


def parse_overrides(overrides: list[str]) -> dict[str, str]:
    return dict(item.split("=", 1) for item in overrides)


def flatten(prefix: str, values: dict) -> dict:
    flat = {}
    for key, value in values.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(name + "/", value))
        elif isinstance(value, bool):
            flat[name] = int(value)
        elif isinstance(value, (int, float)):
            flat[name] = value
    return flat


class MetricsTailer:
    """Forward each new line of metrics.jsonl to W&B (train/* or test/* namespace). A training that resumes rewrites
    the file with its records up to its last save (gsclab.fcgs_memory_train.Resume, 2026-12-20): a file replaced
    or shorter than what was read is read again from its start, and lines already forwarded are skipped."""

    def __init__(self, path: Path, run, interval: float = 5.0):
        self.path, self.run, self.interval = path, run, interval
        self.offset = 0
        self.inode = None
        self.sent: set[str] = set()
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)

    def poll(self):
        try:
            file = self.path.open("r", encoding="utf-8")
        except FileNotFoundError:
            return
        with file:
            st = os.fstat(file.fileno())        # the file this poll reads, even if the path is replaced meanwhile
            if self.inode is not None and (st.st_ino != self.inode or st.st_size < self.offset):
                self.offset = 0
            self.inode = st.st_ino
            file.seek(self.offset)
            while True:
                line = file.readline()
                if not line.endswith("\n"):
                    break  # partial line: re-read on the next poll
                self.offset = file.tell()
                if line in self.sent:
                    continue
                self.sent.add(line)
                try:
                    record = json.loads(line)
                except ValueError:
                    print(f"[gsclab] metrics.jsonl: not a record, skipped: {line[:120]!r}", flush=True)
                    continue
                namespace = "test" if any(k.startswith("test_") for k in record) else "train"
                payload = flatten(f"{namespace}/", {k: v for k, v in record.items() if k != "iteration"})
                if "iteration" in record:
                    payload["iteration"] = record["iteration"]
                self.run.log(payload)

    def loop(self):
        while not self.stop_event.wait(self.interval):
            self.poll()
        self.poll()

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join()


def stream_child(process: subprocess.Popen, log_path: Path):
    """Copy the child's combined output to the console and to a log file, byte for byte."""
    with log_path.open("ab") as log:
        while True:
            chunk = os.read(process.stdout.fileno(), 65536)
            if not chunk:
                break
            log.write(chunk)
            log.flush()
            sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()


def append_registry(record: dict):
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    with REGISTRY.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def upsert_registry(record: dict):
    """Replace the registry line of the same output directory, or append."""
    lines = REGISTRY.read_text(encoding="utf-8").splitlines() if REGISTRY.exists() else []
    kept = [line for line in lines if json.loads(line).get("output") != record["output"]]
    if len(kept) == len(lines):
        append_registry(record)
        return
    REGISTRY.write_text("\n".join([*kept, json.dumps(record, ensure_ascii=False)]) + "\n",
                        encoding="utf-8")


def summarize(output: Path, run, int_codec: bool, with_ledger: bool = True) -> dict:
    """Final results, per-view table and bitstream ledger into the W&B summary."""
    summary = {}
    results_path = output / "results.json"
    if results_path.exists():
        results = json.loads(results_path.read_text())
        (key, values), = results.items()
        summary.update(flatten("final/", values))
        summary["final/iteration_key"] = key
        per_view = json.loads((output / "per_view.json").read_text())[key]
        import wandb
        table = wandb.Table(columns=["view", "PSNR", "SSIM", "LPIPS"])
        for view, metrics in per_view.items():
            table.add_data(view, metrics["PSNR"], metrics["SSIM"], metrics["LPIPS"])
        run.log({"final/per_view": table})
    if with_ledger and (output / "scene.bin").exists():
        from .bitstream import components, ledger_for_run
        parts = ledger_for_run(output, int_codec=int_codec)
        summary.update({f"bytes/{name}": value for name, value in components(parts).items()})
        summary["bytes/total"] = parts["total"]
        (output / "ledger.json").write_text(json.dumps(parts, indent=2))
    for name, value in summary.items():
        run.summary[name] = value
    return summary


def start_run(launch: dict):
    """W&B run for one job, from its launch record (also used to replay a finished job)."""
    import wandb
    run = wandb.init(
        project=WANDB_PROJECT,
        group=launch["exp"],
        name=f"{launch['exp']}/{launch['name']}",
        job_type=launch.get("job_type", "train"),
        tags=launch.get("tags", []),
        notes=launch.get("notes") or None,
        dir=str(ROOT),
        config={"launch": {k: v for k, v in launch.items() if k != "wandb"},
                "overrides": parse_overrides(launch["overrides"])},
        # the machine's records once a minute (W&B's own: every 15 s; each asks the GPU driver, from every run)
        settings=wandb.Settings(x_stats_sampling_interval=60.0),
    )
    run.define_metric("iteration")
    run.define_metric("train/*", step_metric="iteration")
    run.define_metric("test/*", step_metric="iteration")
    launch["wandb"] = {"id": run.id, "url": run.url, "path": run.path, "project": WANDB_PROJECT}
    return run


def finish_run(run, output: Path, launch: dict, returncode: int, elapsed: float) -> dict:
    """Summary, files artifact and registry line for a job that has exited."""
    import wandb
    summary = {}
    gave_way = returncode == 75       # a resumable guest that let a queue have the card (hand_probes/ops/give_way.py)
    status = "finished" if returncode == 0 else "gave way" if gave_way else "failed"
    if returncode == 0:
        try:
            summary = summarize(output, run, int_codec=not launch.get("float_codec", False),
                                with_ledger=not launch.get("no_ledger", False))
        except Exception as error:  # the run itself succeeded; keep its record
            print(f"[gsclab] summary failed: {error!r}")
            status = "finished-summary-failed"
    run.summary["wall_seconds"] = elapsed
    if gave_way:
        run.tags = (*(run.tags or ()), "gave-way")
    # Copied into an artifact, never `run.save`d: W&B owns files named config.yaml in
    # its run directory and writes through save-symlinks, clobbering COSA's config.
    artifact = wandb.Artifact(f"run-files-{run.id}", type="run-files")
    for name in ("config.yaml", "launch.json", "results.json", "ledger.json", "per_view.json"):
        if (output / name).exists():
            artifact.add_file(str(output / name), name=name)
    run.log_artifact(artifact)
    upsert_registry({
        "exp": launch["exp"], "name": launch["name"], "status": status, "returncode": returncode,
        "output": str(output.relative_to(ROOT)) if output.is_relative_to(ROOT) else str(output),
        "wandb": run.url, "wandb_id": run.id, "module": launch["module"], "config": launch["config"],
        "overrides": [o for o in launch["overrides"] if not o.startswith("data.model_path=")],
        "project_commit": launch["git"]["project"]["commit"],
        "cosa_commit": launch["git"]["cosa"]["commit"], "started": launch["started"],
        "wall_seconds": round(elapsed, 1),
        "summary": {k: v for k, v in summary.items() if k.startswith(("final/", "bytes/total"))},
    })
    run.finish(exit_code=0 if gave_way else returncode)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp", required=True, help="experiment id, e.g. E001")
    parser.add_argument("--name", required=True, help="run name within the experiment")
    parser.add_argument("--module", required=True, help="python module to run, e.g. scaffold_codec_int.train")
    parser.add_argument("--config", required=True, help="config path relative to the COSA-GS root")
    parser.add_argument("--output", required=True, help="run directory (passed as data.model_path)")
    parser.add_argument("--job-type", default="train")
    parser.add_argument("--tags", default="")
    parser.add_argument("--notes", default="")
    parser.add_argument("--float-codec", action="store_true", help="ledger with the float container")
    parser.add_argument("--no-ledger", action="store_true", help="the job writes no scene.bin")
    parser.add_argument("--force", action="store_true", help="re-run even if results.json exists")
    parser.add_argument("--offline", action="store_true", help="W&B offline mode")
    parser.add_argument("overrides", nargs="*", help="COSA dotlist overrides (after --)")
    args = parser.parse_args(argv)

    output = Path(args.output)
    output = (output if output.is_absolute() else ROOT / output).resolve()
    if (output / "results.json").exists() and not args.force:
        print(f"[gsclab] skip {args.exp}/{args.name}: {output}/results.json exists")
        return 0
    output.mkdir(parents=True, exist_ok=True)
    if not acquire_lock(output):
        print(f"[gsclab] skip {args.exp}/{args.name}: another live launcher is training {output}")
        return 0
    try:
        return run_locked(args, output)
    finally:
        release_lock(output)


def run_locked(args, output: Path) -> int:
    overrides = [*args.overrides, f"data.model_path={output}"]
    command = [str(PYTHON), "-m", args.module, args.config, *overrides]
    launch = {
        "exp": args.exp,
        "name": args.name,
        "module": args.module,
        "config": args.config,
        "overrides": overrides,
        "command": command,
        "output": str(output),
        "started": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git": {"project": git_revision(ROOT), "cosa": git_revision(COSA_ROOT)},
        "env": environment(),
    }

    launch.update(tags=[tag for tag in args.tags.split(",") if tag], job_type=args.job_type,
                  notes=args.notes, float_codec=args.float_codec, no_ledger=args.no_ledger)
    quiet = quiet_wait(args.job_type)
    launch["quiet_wait"] = bool(quiet)
    if args.offline:
        os.environ["WANDB_MODE"] = "offline"
    set_earlier_launch_aside(output)
    run = start_run(launch)
    (output / "launch.json").write_text(json.dumps(launch, indent=2))

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(COSA_ROOT), str(ROOT / "src"), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    env["PYTHONUNBUFFERED"] = "1"
    if quiet:
        env["LD_PRELOAD"] = " ".join(filter(None, [quiet, env.get("LD_PRELOAD", "")]))
        env.setdefault("OMP_WAIT_POLICY", "PASSIVE")     # (the processor's own threads sleep between two loops as well)
    LOGS.mkdir(exist_ok=True)
    print(f"[gsclab] {args.exp}/{args.name}\n[gsclab] {' '.join(command)}\n[gsclab] W&B {run.url}", flush=True)

    tailer = MetricsTailer(output / "metrics.jsonl", run)
    start = time.time()
    process = subprocess.Popen(command, cwd=COSA_ROOT, env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    tailer.start()
    try:
        stream_child(process, output / "stdout.log")
        returncode = process.wait()
    except KeyboardInterrupt:
        process.terminate()
        returncode = process.wait()
    tailer.stop()
    elapsed = time.time() - start

    finish_run(run, output, launch, returncode, elapsed)
    return returncode


if __name__ == "__main__":
    sys.exit(main())
