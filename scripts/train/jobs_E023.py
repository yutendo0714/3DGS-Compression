"""Write the E023 job file for gsclab.pool (docs/experiments/E023_orbit_heldout.md).

54 float runs: O0 (official float) and O3 (Orbit-T) on the nine held-out scenes, three rates, seed 0.
`gb` is each run's estimated peak GPU memory: the peaks of the official int runs of E001 on the same
scenes, read from W&B's system metrics where the run had the GPU to itself (float O3 on garden: 12.1 GB
vs int 11.7–12.3 GB), plus ~0.7 GB; treehill (E001 shared the GPU throughout) is set like flowers, which
has about the same number of anchors. Small and large scenes alternate so that a large run can share the
GPU with a small one; the pool never backfills, so the order is also the start order.

    .venv/bin/python scripts/train/jobs_E023.py > scripts/train/E023.jobs.jsonl
"""
from gsclab.analysis.heldout import ARMS, EXP, HELDOUT, LAMBDAS, ORBIT_OVERRIDES, SEED, run_dir
from gsclab.jobs import cosa_job
from gsclab.pool import job_line

GB = {"bicycle": 15.5, "flowers": 12.0, "treehill": 12.0, "stump": 10.8,
      "bonsai": 8.6, "kitchen": 8.0, "truck": 7.5, "counter": 6.8, "train": 5.0}
DATASET = {scene: dataset for dataset, scenes in HELDOUT.items() for scene in scenes}
SMALL = ("counter", "train", "kitchen", "truck", "bonsai")
LARGE = ("flowers", "bicycle", "stump", "treehill")
ORDER = {"mipnerf360": ("0.002", "0.008", "0.0006"), "tandt": ("0.004", "0.016", "0.001")}   # mid λ first


def scene_jobs(scene: str) -> list[str]:
    dataset = DATASET[scene]
    assert set(ORDER[dataset]) == set(LAMBDAS[dataset])
    lines = []
    for lam in ORDER[dataset]:
        for arm, (variant, suffix) in ARMS.items():
            overrides = [*(ORBIT_OVERRIDES if arm == "O3" else ()), f"train.seed={SEED}"]
            job = cosa_job(dataset, scene, float(lam), variant, EXP, overrides, f"{suffix}_seed{SEED}")
            assert job.output == run_dir(dataset, scene, arm, lam), (job.output, run_dir(dataset, scene, arm, lam))
            lines.append(job_line(job.name, GB[scene], job.command(), job.output))
    return lines


def main():
    small = [line for scene in SMALL for line in scene_jobs(scene)]
    large = [line for scene in LARGE for line in scene_jobs(scene)]
    order = small[:2]
    rest = small[2:]
    for i in range(max(len(large), len(rest))):
        order += large[i:i + 1] + rest[i:i + 1]
    assert len(order) == len(set(order)) == 54
    print("\n".join(order))


if __name__ == "__main__":
    main()
