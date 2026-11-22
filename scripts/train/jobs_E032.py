"""Write the E032 job file for gsclab.pool (docs/experiments/E032_reco_regions.md).

21 float runs: OR2 = Orbit-T (O3's settings) + per-anchor steps from region codes (gsclab.models.cosa_reco_regions,
B = 128, all three streams) on the seven held-out mipnerf360 scenes, three rates, seed 0. `gb` is E023's estimate per
scene (the codes add a few MB at most). Small and large scenes alternate, mid rate first, as in E023.

    .venv/bin/python scripts/train/jobs_E032.py > scripts/train/E032.jobs.jsonl
"""
from gsclab.analysis.heldout import LAMBDAS, ORBIT_OVERRIDES, SEED
from gsclab.analysis.reco_regions_heldout import DATASET, SUFFIX, run_dir
from gsclab.jobs import cosa_job
from gsclab.pool import job_line

GB = {"bicycle": 15.5, "flowers": 12.0, "treehill": 12.0, "stump": 10.8, "bonsai": 8.6, "kitchen": 8.0, "counter": 6.8}
SMALL = ("counter", "kitchen", "bonsai")
LARGE = ("flowers", "bicycle", "stump", "treehill")
ORDER = ("0.002", "0.008", "0.0006")
OVERRIDES = (*ORBIT_OVERRIDES, "model.reco_step_streams=[offset,gaussian_scaling,feat]", "model.reco_step_block=128",
             f"train.seed={SEED}")


def scene_jobs(scene: str) -> list[str]:
    assert set(ORDER) == set(LAMBDAS[DATASET])
    lines = []
    for lam in ORDER:
        job = cosa_job(DATASET, scene, float(lam), "reco_regions", "E032", OVERRIDES, SUFFIX)
        assert job.output == run_dir(scene, "OR2", lam), (job.output, run_dir(scene, "OR2", lam))
        lines.append(job_line(job.name, GB[scene], job.command(), job.output))
    return lines


def main():
    small = [line for scene in SMALL for line in scene_jobs(scene)]
    large = [line for scene in LARGE for line in scene_jobs(scene)]
    order = []
    for i in range(max(len(large), len(small))):
        order += large[i:i + 1] + small[i:i + 1]
    assert len(order) == len(set(order)) == 21
    print("\n".join(order))


if __name__ == "__main__":
    main()
