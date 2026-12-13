"""Build and run queues of COSA-GS jobs through `gsclab.launch`.

Each job is its own `python -m gsclab.launch` process, so one failure (or a W&B
hiccup) cannot take down the rest of a queue; finished jobs are skipped by the
launcher, which makes every queue resumable.

    python -m gsclab.jobs scaffold --dataset mipnerf360 --scenes bicycle garden
    python -m gsclab.jobs cosa --variant int --dataset mipnerf360 --scenes bicycle \
        --lambdas 0.002 0.0006 --exp E001
"""
import argparse
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .paths import CONFIGS, OUTPUTS, PYTHON, ROOT

# variant -> (training module, uses the float bitstream container)
COSA_MODULES = {
    "int": "scaffold_codec_int.train",            # official int codec (QAT)
    "float": "scaffold_codec.train",              # official float codec
    "xint": "gsclab.models.cosa_int",             # int codec + research switches (defaults = official)
    "orbit": "gsclab.models.cosa_orbit",          # float codec + learned coding gauge (E011; defaults = official)
    "set": "gsclab.models.cosa_set",              # float codec + slot-free renderer / canonical slot order (E014)
    "reco": "gsclab.models.cosa_reco",            # float codec + decoder-deterministic region codes (E016; defaults = official)
    "orbit_reco": "gsclab.models.cosa_orbit_reco",  # Orbit-T + ReCo-T in one float codec (E018; defaults = official)
    "orbit_int": "gsclab.models.cosa_orbit_int",    # Orbit-T on the int codec + xint switches (Orbit Phase 2; defaults = official int)
    "orbit_klt": "gsclab.models.cosa_orbit_klt",    # Orbit-T with a fixed KLT basis (control for the learned rotation; defaults = official)
    "orbit_gl": "gsclab.models.cosa_orbit_gl",      # Orbit-L (full linear gauge) and the KLT-started rotation (E021; defaults = official)
    "reco_steps": "gsclab.models.cosa_reco_steps",  # ReCo-S: per-anchor steps from the decoded context, on any Orbit form (defaults = official)
    "prefix": "gsclab.models.cosa_prefix",          # Set-P: prefix-shaped offset mask, official renderer and decoder (defaults = official)
    "orbit_rank": "gsclab.models.cosa_orbit_rank",  # Set-R on Orbit-T: render rows by offset rank, canonical slot order (E031; defaults = Orbit's)
    "reco_steps2": "gsclab.models.cosa_reco_steps2",  # ReCo-S2: ReCo-S with zero-mean steps, detached head, decoder inputs (defaults = ReCo-S)
    "reco_regions": "gsclab.models.cosa_reco_regions",  # ReCo-S2, region form: zero-mean steps from sent block codes (E032; defaults = Orbit)
    "orbit_dict": "gsclab.models.cosa_orbit_dict",      # DCAE's dictionary cross-attention in the fused context (E033; defaults = Orbit)
    "shared": "gsclab.models.cosa_shared",              # render MLPs shared across scenes, frozen, not sent (E035; defaults = official)
    "orbit_slices": "gsclab.models.cosa_orbit_slices",  # DCAE's entropy model: feature slices decoded in order (+ dictionary) (E037; defaults = Orbit)
    "warm": "gsclab.models.warmstart",                  # procedure W: continue a trained run as any float variant (E040; warm.* overrides)
    "shared_prior": "gsclab.models.cosa_shared_prior",  # the entropy model after the coordinate encoder shared, frozen, not sent (E041)
    "orbit_geo": "gsclab.models.cosa_orbit_geo",        # Orbit-T + the decoded anchors' neighbourhood in the context (+ a dictionary)
    "shared_film": "gsclab.models.cosa_shared_film",    # a shared render MLP set (frozen, not sent) with the scene's FiLM (sent) (E042)
    "dict_prior": "gsclab.models.cosa_dict_prior",      # a pretrained dictionary shared, frozen, not sent; COSA's model trained and sent from a pretraining (E048)
    "shared_film_own": "gsclab.models.cosa_shared_film_own",  # the scene's own MLPs for some (sent), the shared set + FiLM for the rest (E072)
}
FLOAT_CONTAINER = {"float", "orbit", "set", "reco", "orbit_reco", "orbit_klt", "orbit_gl", "reco_steps", "prefix", "orbit_rank",
                   "reco_steps2", "reco_regions", "orbit_dict", "shared", "orbit_slices", "warm", "shared_prior",
                   "shared_film", "orbit_geo", "dict_prior", "shared_film_own"}
# Scaffold-GS 15K stage: variant -> (training module, output folder below outputs/, fixed overrides)
SCAFFOLD_MODULES = {"official": ("scaffold.train", "scaffold15k", ()),
                    "set": ("gsclab.models.scaffold_set", "scaffold15k_set", ()),                  # E014
                    "set_uniform": ("gsclab.models.scaffold_set", "scaffold15k_set_uniform",      # E015
                                    ("set.offset_init=uniform",)),
                    "rank": ("gsclab.models.scaffold_rank", "scaffold15k_rank", ()),               # E030
                    "s128f": ("gsclab.models.scaffold_film", "E042/scaffold15k_s128f",           # E042
                              ("data.data_device=cpu", "shared.film=true",
                               f"shared.mlp={OUTPUTS / 'E035' / 'shared' / 's128' / 'shared_mlp.pt'}")),
                    "p128f": ("gsclab.models.scaffold_film", "E044/scaffold15k_p128f",           # E044
                              ("data.data_device=cpu", "shared.film=true",
                               f"shared.mlp={OUTPUTS / 'E044' / 'shared' / 'p128f' / 'shared_mlp.pt'}")),
                    # E070: the stages learnt again with train.seed=1 (E055's official one; A-S128F's new)
                    "official_sg1": ("scaffold.train", "E055/scaffold15k_seed1", ("train.seed=1",)),
                    "s128f_sg1": ("gsclab.models.scaffold_film", "E070/scaffold15k_s128f_seed1",
                                  ("data.data_device=cpu", "shared.film=true",
                                   f"shared.mlp={OUTPUTS / 'E035' / 'shared' / 's128' / 'shared_mlp.pt'}",
                                   "train.seed=1")),
                    # E072: the scene's own opacity MLP, S128 + FiLM for the covariance and colour MLPs
                    "s128fo": ("gsclab.models.scaffold_film_own", "E072/scaffold15k_s128fo",
                               ("data.data_device=cpu", "shared.film=true", "shared.own=opacity",
                                f"shared.mlp={OUTPUTS / 'E035' / 'shared' / 's128' / 'shared_mlp.pt'}"))}


def datasets() -> dict:
    return yaml.safe_load((CONFIGS / "datasets.yaml").read_text())


def scaffold_dir(dataset: str, scene: str, variant: str = "official") -> Path:
    return OUTPUTS / SCAFFOLD_MODULES[variant][1] / dataset / scene


def scaffold_checkpoint(dataset: str, scene: str, variant: str = "official") -> Path:
    return scaffold_dir(dataset, scene, variant) / "point_cloud" / "iteration_15000"


def lambda_tag(value: float) -> str:
    return f"lmb{value:g}"


@dataclass
class Job:
    exp: str
    name: str
    module: str
    config: str
    output: Path
    overrides: list[str]
    tags: list[str]
    job_type: str = "train"
    extra: list[str] = field(default_factory=list)

    def command(self) -> list[str]:
        return [str(PYTHON), "-m", "gsclab.launch", "--exp", self.exp, "--name", self.name,
                "--module", self.module, "--config", self.config, "--output", str(self.output),
                "--job-type", self.job_type, "--tags", ",".join(self.tags), *self.extra,
                "--", *self.overrides]


def scaffold_job(dataset: str, scene: str, exp: str = "E000", overrides=(), variant: str = "official") -> Job:
    spec = datasets()[dataset]
    module, folder, fixed = SCAFFOLD_MODULES[variant]
    return Job(
        exp=exp, name=f"{dataset}/{scene}" + ("" if variant == "official" else f"/scaffold_{variant}"), module=module,
        config=spec["scaffold_config"], output=scaffold_dir(dataset, scene, variant),
        overrides=[f"data.root={ROOT / spec['root']}", f"data.scene={scene}", *fixed, *overrides],
        tags=[folder.replace("/", "-"), dataset, scene], job_type="scaffold", extra=["--no-ledger"])


def cosa_job(dataset: str, scene: str, lambda_rate: float, variant: str = "int",
             exp: str = "E001", overrides=(), suffix: str = "", scaffold: str = "official") -> Job:
    spec = datasets()[dataset]
    name = f"{dataset}/{scene}/{variant}_{lambda_tag(lambda_rate)}{suffix}"
    return Job(
        exp=exp, name=name, module=COSA_MODULES[variant], config=spec["codec_config"],
        output=OUTPUTS / exp / dataset / scene / f"{variant}_{lambda_tag(lambda_rate)}{suffix}",
        overrides=[f"data.source_path={ROOT / spec['root'] / scene}",
                   f"data.scaffold_model={scaffold_checkpoint(dataset, scene, scaffold)}",
                   f"train.lambda_rate={lambda_rate}", *overrides],
        tags=[f"cosa-{variant}", dataset, scene, lambda_tag(lambda_rate)], job_type="codec",
        extra=["--float-codec"] if variant in FLOAT_CONTAINER else [])


def run(jobs: list[Job], dry_run: bool = False) -> int:
    failures = 0
    for job in jobs:
        print("[gsclab.jobs] " + " ".join(job.command()), flush=True)
        if dry_run:
            continue
        if job.job_type != "scaffold":
            dependency = Path(next(o.split("=", 1)[1] for o in job.overrides
                                   if o.startswith("data.scaffold_model=")))
            if not (dependency / "point_cloud.ply").exists():
                print(f"[gsclab.jobs] missing scaffold {dependency}; skipping {job.name}", flush=True)
                failures += 1
                continue
        if subprocess.run(job.command(), cwd=ROOT).returncode != 0:
            failures += 1
    return failures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="kind", required=True)
    for kind in ("scaffold", "cosa"):
        p = sub.add_parser(kind)
        p.add_argument("--dataset", required=True)
        p.add_argument("--scenes", nargs="*", help="default: every scene of the dataset")
        p.add_argument("--exp")
        p.add_argument("--dry-run", action="store_true")
        p.add_argument("--overrides", nargs="*", default=[])
        p.add_argument("--scaffold", choices=sorted(SCAFFOLD_MODULES), default="official",
                       help="Scaffold-GS stage variant (for cosa: which 15K checkpoint to start from)")
        if kind == "cosa":
            p.add_argument("--variant", choices=sorted(COSA_MODULES), default="int")
            p.add_argument("--lambdas", nargs="*", type=float, help="default: the dataset's five")
            p.add_argument("--suffix", default="")
    args = parser.parse_args(argv)
    spec = datasets()[args.dataset]
    scenes = args.scenes or spec["scenes"]
    if args.kind == "scaffold":
        jobs = [scaffold_job(args.dataset, s, args.exp or "E000", args.overrides, args.scaffold) for s in scenes]
    else:
        lambdas = args.lambdas or spec["lambdas"]
        jobs = [cosa_job(args.dataset, s, lam, args.variant, args.exp or "E001",
                         args.overrides, args.suffix, args.scaffold)
                for s in scenes for lam in lambdas]
    return run(jobs, args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
