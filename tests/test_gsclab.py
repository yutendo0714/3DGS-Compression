import json
from pathlib import Path

import pytest

from gsclab import bitstream, jobs, launch
from gsclab.paths import OUTPUTS, ROOT


class FakeRun:
    def __init__(self):
        self.logged = []

    def log(self, payload):
        self.logged.append(payload)


def test_tailer_forwards_complete_lines_only(tmp_path):
    path = tmp_path / "metrics.jsonl"
    run = FakeRun()
    tailer = launch.MetricsTailer(path, run)
    tailer.poll()  # file absent: nothing happens
    path.write_text(json.dumps({"iteration": 500, "loss": 0.1, "mode": "ste", "clipped": True})
                    + "\n" + '{"iteration": 1000, "lo')
    tailer.poll()
    assert run.logged == [{"iteration": 500, "train/loss": 0.1, "train/clipped": 1}]
    with path.open("a") as file:
        file.write('ss": 0.05}\n' + json.dumps({"iteration": 1000, "test_psnr": 30.0}) + "\n")
    tailer.poll()
    assert run.logged[1:] == [{"iteration": 1000, "train/loss": 0.05},
                              {"iteration": 1000, "test/test_psnr": 30.0}]


def test_components_are_disjoint_and_sum_to_total():
    parts = {"header": 28, "entropy_model": 10, "geom": 5, "anchor_latent_0": 2,
             "anchor_latent_1": 3, "anchor_latent": 5, "feat": 7, "stream_framing": 16,
             "total": 71}
    assert sum(bitstream.components(parts).values()) == 71


def test_cosa_job_paths_and_overrides():
    job = jobs.cosa_job("mipnerf360", "bicycle", 0.002)
    assert job.output == OUTPUTS / "E001" / "mipnerf360" / "bicycle" / "int_lmb0.002"
    assert f"data.source_path={ROOT / 'data/mipnerf360/bicycle'}" in job.overrides
    assert "train.lambda_rate=0.002" in job.overrides
    assert job.module == "scaffold_codec_int.train"
    assert jobs.cosa_job("tandt", "train", 0.016, variant="float").extra == ["--float-codec"]


def finished_runs():
    return sorted(path.parent for path in OUTPUTS.glob("E*/*/*/*/scene.bin"))


@pytest.mark.skipif(not finished_runs(), reason="no finished codec run to check")
@pytest.mark.parametrize("run_dir", finished_runs()[:3], ids=lambda p: str(p.relative_to(OUTPUTS)))
def test_ledger_matches_scene_bin(run_dir: Path):
    int_codec = "int_" in run_dir.name
    parts = bitstream.ledger_for_run(run_dir, int_codec=int_codec)
    assert parts["total"] == (run_dir / "scene.bin").stat().st_size
    results = json.loads((run_dir / "results.json").read_text())
    (values,) = results.values()
    assert values["actual_total_bytes"] == parts["total"]


def test_probe_helpers():
    import torch
    from gsclab.probes import pilot0

    assert abs(pilot0.entropy_bits(torch.tensor([0, 1, 2, 3] * 25)) - 2.0) < 1e-12
    generator = torch.Generator().manual_seed(0)
    independent = torch.randn(20000, 4, generator=generator)
    assert abs(pilot0.gaussian_tc_bits(independent)) < 0.01
    correlated = independent.clone()
    correlated[:, 1] = correlated[:, 0] + 0.1 * correlated[:, 1]
    assert pilot0.gaussian_tc_bits(correlated) > 1.0
    x = torch.cat([torch.randn(500, 2, generator=generator) + 10, torch.randn(500, 2, generator=generator) - 10])
    centroids, assign = pilot0.kmeans(x, 2)
    assert sorted(centroids[:, 0].round().tolist()) == [-10.0, 10.0]
    assert len(set(assign[:500].tolist())) == 1 and len(set(assign[500:].tolist())) == 1
